"""
train_efficientnet.py
=====================
Two-stage training strategy:
  Stage 1 — freeze backbone, train classifier head only (5 epochs)
             Fast convergence check. Validates pipeline. ~15 min on A100.
  Stage 2 — unfreeze full network with differential learning rates (20 epochs)
             Lower LR for early layers, higher for later layers and head.
             ~2.5 hrs on A100.

Run (single config, default hyperparameters):
    modal run train_efficientnet.py::main

Run only the label-smoothing sweep config (after run_name fix):
    modal run -d train_efficientnet.py::main --label-smoothing 0.05

Run hyperparameter sweep (4 configs in parallel):
    modal run train_efficientnet.py::run_sweep

    # Or launch in background and disconnect (training continues on Modal):
    modal run --detach train_efficientnet.py::run_sweep

Download results after training:
    modal volume get isic2019 /outputs ./local_outputs

Estimated cost:
    Single run  : ~$12–15  (A100, ~3 hrs total)
    Sweep (x4)  : ~$20–28  (runs in parallel)
"""

import modal
from dataclasses import dataclass, asdict

# ---------------------------------------------------------------------------
# MODAL APP
# ---------------------------------------------------------------------------
vol = modal.Volume.from_name("isic2019")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy>=1.26,<2", "pandas", "pillow", "scikit-learn", "wandb", "tqdm")
    .pip_install("torch==2.2.2", "torchvision==0.17.2", "timm==0.9.16")
    .add_local_file("data_pipeline.py", "/root/data_pipeline.py", copy=True)
    .add_local_file("focal_loss.py",    "/root/focal_loss.py", copy=True)
)

app = modal.App("isic2019-efficientnet-b4")

# ---------------------------------------------------------------------------
# HYPERPARAMETER CONFIG
# ---------------------------------------------------------------------------
@dataclass
class Config:
    # Model
    model_name:    str   = "efficientnet_b4"
    img_size:      int   = 380          # EfficientNet-B4 native resolution
    num_classes:   int   = 8

    # Stage 1 — frozen backbone
    stage1_epochs: int   = 5
    stage1_lr:     float = 1e-3         # higher LR is fine — only head trains

    # Stage 2 — full fine-tune with differential LRs
    stage2_epochs: int   = 20
    stage2_lr_head:    float = 1e-4     # classifier head
    stage2_lr_late:    float = 5e-5     # later backbone layers (blocks 5–7)
    stage2_lr_early:   float = 1e-5     # early backbone layers (blocks 0–4)

    # Regularization
    weight_decay:  float = 1e-4
    focal_gamma:   float = 2.0
    label_smoothing: float = 0.0
    use_alpha:     bool  = True         # inverse-freq class weights in focal loss

    # Training
    batch_size:    int   = 32
    num_workers:   int   = 4
    grad_clip:     float = 1.0          # gradient clipping max norm

    # Paths (inside Modal Volume at /data)
    splits_dir:    str   = "/data/splits"
    img_dir:       str   = "/data/isic2019_images"
    ckpt_dir:      str   = "/data/checkpoints"
    output_dir:    str   = "/data/outputs"

    # W&B
    wandb_project: str   = "isic2019-efficientnet"
    wandb_api_key: str   = ""           # set via Modal secret or paste here


# ---------------------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------------------
def compute_metrics(
    all_labels:  "np.ndarray",
    all_probs:   "np.ndarray",
    all_preds:   "np.ndarray",
    classes:     list[str],
) -> dict:
    """
    Compute balanced multi-class AUROC and per-class F1.
    These are the primary ISIC challenge metrics.
    """
    import numpy as np
    from sklearn.metrics import (
        roc_auc_score, f1_score, classification_report
    )

    metrics = {}

    # sklearn requires probabilities that sum to 1 per row; fp16 softmax can be off slightly
    all_probs = np.asarray(all_probs, dtype=np.float64)
    row_sums = all_probs.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums <= 0, 1.0, row_sums)
    all_probs = all_probs / row_sums

    # Macro-averaged AUROC (primary ISIC metric)
    try:
        auroc = roc_auc_score(
            all_labels, all_probs,
            multi_class="ovr", average="macro"
        )
        metrics["auroc_macro"] = auroc
    except ValueError as e:
        print(f"  AUROC computation failed: {e}")
        metrics["auroc_macro"] = 0.0

    # Per-class AUROC
    for i, cls in enumerate(classes):
        try:
            binary_labels = (all_labels == i).astype(int)
            cls_auroc = roc_auc_score(binary_labels, all_probs[:, i])
            metrics[f"auroc_{cls}"] = cls_auroc
        except ValueError:
            metrics[f"auroc_{cls}"] = 0.0

    # Macro F1
    metrics["f1_macro"] = f1_score(all_labels, all_preds, average="macro",
                                    zero_division=0)

    # Per-class F1
    f1_per_class = f1_score(all_labels, all_preds, average=None,
                             zero_division=0)
    for i, cls in enumerate(classes):
        metrics[f"f1_{cls}"] = f1_per_class[i]

    # Accuracy
    metrics["accuracy"] = (all_labels == all_preds).mean()

    return metrics


def _checkpoint_score(metrics: dict) -> float:
    """Prefer AUROC for model selection; use F1 if AUROC could not be computed."""
    auroc = metrics["auroc_macro"]
    return auroc if auroc > 0 else metrics["f1_macro"]


# ---------------------------------------------------------------------------
# TRAINING FUNCTION
# ---------------------------------------------------------------------------
@app.function(
    gpu="A100",
    image=image,
    volumes={"/data": vol},
    timeout=14400,   # 4 hours — enough for both stages + evaluation
    secrets=[modal.Secret.from_name("wandb-secret")],
)
def train(cfg: Config = Config()):
    import sys, os, json, time
    from pathlib import Path
    sys.path.insert(0, "/root")

    import numpy as np
    import torch
    import torch.nn as nn
    import timm
    from torch.cuda.amp import GradScaler, autocast
    from tqdm import tqdm

    from data_pipeline import build_loaders, CLASSES, NUM_CLASSES
    from focal_loss import build_criterion

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    Path(cfg.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    ls_suffix = f"_ls{cfg.label_smoothing:g}" if cfg.label_smoothing else ""
    run_name = (
        f"effb4_g{cfg.focal_gamma}_lr{cfg.stage2_lr_head}"
        f"_bs{cfg.batch_size}_wd{cfg.weight_decay}{ls_suffix}"
    )
    print(f"\n{'='*55}")
    print(f"  EfficientNet-B4 training — {run_name}")
    print(f"  Device: {DEVICE}  |  GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*55}\n")

    # ------------------------------------------------------------------
    # W&B (optional — gracefully skipped if no API key)
    # ------------------------------------------------------------------
    wandb_run = None
    try:
        import wandb
        api_key = cfg.wandb_api_key or os.environ.get("WANDB_API_KEY", "")
        if api_key:
            wandb.login(key=api_key)
            wandb_run = wandb.init(
                project = cfg.wandb_project,
                name    = run_name,
                config  = asdict(cfg),
            )
            print("W&B run initialized")
        else:
            print("No W&B API key — skipping experiment tracking")
    except Exception as e:
        print(f"W&B init failed ({e}) — continuing without tracking")

    def log(metrics: dict, step: int = None):
        if wandb_run:
            wandb_run.log(metrics, step=step)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    print("[1/5] Building DataLoaders...")
    train_loader, val_loader, _ = build_loaders(
        splits_dir  = cfg.splits_dir,
        img_dir     = cfg.img_dir,
        img_size    = cfg.img_size,
        batch_size  = cfg.batch_size,
        num_workers = cfg.num_workers,
        use_sampler = True,
    )
    print(f"  Train: {len(train_loader.dataset):,}  "
          f"Val: {len(val_loader.dataset):,}")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    print("[2/5] Loading EfficientNet-B4 (pretrained ImageNet)...")
    model = timm.create_model(
        cfg.model_name,
        pretrained  = True,
        num_classes = cfg.num_classes,
    ).to(DEVICE)

    total_params    = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params    : {total_params/1e6:.1f}M")
    print(f"  Trainable params: {trainable_params/1e6:.1f}M")

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    print("[3/5] Building focal loss criterion...")
    criterion = build_criterion(
        gamma              = cfg.focal_gamma,
        use_alpha          = cfg.use_alpha,
        class_weights_path = f"{cfg.splits_dir}/class_weights.npy",
        label_smoothing    = cfg.label_smoothing,
        device             = DEVICE,
    )
    print(f"  Focal loss: gamma={cfg.focal_gamma}, "
          f"alpha={'auto' if cfg.use_alpha else 'none'}, "
          f"label_smoothing={cfg.label_smoothing}")

    # Mixed precision scaler
    scaler = GradScaler()

    # ------------------------------------------------------------------
    # EVAL HELPER
    # ------------------------------------------------------------------
    def evaluate(loader, desc="Val") -> dict:
        model.eval()
        all_labels, all_probs, all_preds = [], [], []
        total_loss = 0.0

        with torch.no_grad():
            for imgs, labels in tqdm(loader, desc=f"  {desc}", leave=False):
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                with autocast():
                    logits = model(imgs)
                    loss   = criterion(logits, labels)

                # Metrics in fp32 so AUROC gets valid probabilities (sum ≈ 1 per row)
                probs = torch.softmax(logits.float(), dim=1)
                preds = logits.argmax(dim=1)

                total_loss  += loss.item() * len(labels)
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

        all_labels = np.array(all_labels)
        all_probs  = np.array(all_probs)
        all_preds  = np.array(all_preds)
        avg_loss   = total_loss / len(all_labels)

        metrics = compute_metrics(all_labels, all_probs, all_preds, CLASSES)
        metrics["loss"] = avg_loss
        return metrics

    # ------------------------------------------------------------------
    # STAGE 1: Freeze backbone, train head only
    # ------------------------------------------------------------------
    print(f"\n[4/5] Stage 1 — frozen backbone ({cfg.stage1_epochs} epochs)")

    # Freeze everything except the classifier head
    for name, param in model.named_parameters():
        param.requires_grad = "classifier" in name

    stage1_trainable = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)
    print(f"  Stage 1 trainable params: {stage1_trainable/1e6:.2f}M "
          f"(head only)")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.stage1_lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.stage1_epochs
    )

    best_auroc = 0.0
    best_score_s1 = -1.0
    best_ckpt_path = None
    global_step = 0

    for epoch in range(1, cfg.stage1_epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for imgs, labels in tqdm(train_loader,
                                  desc=f"  S1 epoch {epoch}/{cfg.stage1_epochs}",
                                  leave=False):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()

            with autocast():
                logits = model(imgs)
                loss   = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss  += loss.item()
            global_step += 1

        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        elapsed  = time.time() - t0

        val_metrics = evaluate(val_loader, "S1 Val")
        auroc = val_metrics["auroc_macro"]
        f1    = val_metrics["f1_macro"]

        print(f"  S1 [{epoch:02d}/{cfg.stage1_epochs}] "
              f"loss={avg_loss:.4f}  "
              f"val_auroc={auroc:.4f}  val_f1={f1:.4f}  "
              f"({elapsed:.0f}s)")

        log({
            "stage": 1, "epoch": epoch,
            "train/loss": avg_loss,
            "val/auroc_macro": auroc,
            "val/f1_macro": f1,
            "val/loss": val_metrics["loss"],
            "lr": scheduler.get_last_lr()[0],
        }, step=global_step)

        score = _checkpoint_score(val_metrics)
        if score > best_score_s1:
            best_score_s1 = score
            best_auroc = auroc
            best_ckpt_path = f"{cfg.ckpt_dir}/{run_name}_stage1_best.pt"
            torch.save({
                "epoch": epoch, "stage": 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "auroc": auroc, "f1": f1,
                "config": asdict(cfg),
            }, best_ckpt_path)
            vol.commit()   # persist to Modal Volume immediately
            print(f"  Saved stage 1 checkpoint (auroc={auroc:.4f}, f1={f1:.4f})")

    print(f"\n  Stage 1 complete. Best val AUROC: {best_auroc:.4f}")

    # ------------------------------------------------------------------
    # STAGE 2: Unfreeze full network with differential LRs
    # ------------------------------------------------------------------
    print(f"\n[5/5] Stage 2 — full fine-tune ({cfg.stage2_epochs} epochs)")
    print("  Differential LR groups:")
    print(f"    Early backbone (blocks 0-4) : lr={cfg.stage2_lr_early}")
    print(f"    Late backbone  (blocks 5-7) : lr={cfg.stage2_lr_late}")
    print(f"    Classifier head             : lr={cfg.stage2_lr_head}")

    # Unfreeze all parameters
    for param in model.parameters():
        param.requires_grad = True

    # EfficientNet-B4 block structure via timm:
    # model.blocks[0..6] = MBConv blocks (7 stages)
    # model.conv_head + model.bn2 = late feature extraction
    # model.classifier = head
    def get_param_groups(model, cfg):
        early_blocks = list(range(5))   # blocks 0–4
        late_blocks  = list(range(5, 7))  # blocks 5–6

        early_params = []
        late_params  = []
        head_params  = []

        for name, param in model.named_parameters():
            is_head  = "classifier" in name or "conv_head" in name or "bn2" in name
            is_early = any(f"blocks.{i}." in name for i in early_blocks)
            is_late  = any(f"blocks.{i}." in name for i in late_blocks)

            if is_head:
                head_params.append(param)
            elif is_late:
                late_params.append(param)
            else:
                early_params.append(param)

        return [
            {"params": early_params, "lr": cfg.stage2_lr_early},
            {"params": late_params,  "lr": cfg.stage2_lr_late},
            {"params": head_params,  "lr": cfg.stage2_lr_head},
        ]

    param_groups = get_param_groups(model, cfg)
    total_s2 = sum(p.numel() for g in param_groups for p in g["params"])
    print(f"\n  Stage 2 trainable params: {total_s2/1e6:.1f}M (all)")

    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.stage2_epochs, eta_min=1e-6
    )

    best_auroc_s2 = 0.0
    best_score_s2 = -1.0
    results_per_epoch = []

    for epoch in range(1, cfg.stage2_epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for imgs, labels in tqdm(train_loader,
                                  desc=f"  S2 epoch {epoch:02d}/{cfg.stage2_epochs}",
                                  leave=False):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()

            with autocast():
                logits = model(imgs)
                loss   = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss  += loss.item()
            global_step += 1

        scheduler.step()
        avg_loss   = epoch_loss / len(train_loader)
        elapsed    = time.time() - t0
        val_metrics = evaluate(val_loader, f"S2 E{epoch:02d}")
        auroc = val_metrics["auroc_macro"]
        f1    = val_metrics["f1_macro"]

        print(
            f"  S2 [{epoch:02d}/{cfg.stage2_epochs}] "
            f"loss={avg_loss:.4f}  "
            f"val_auroc={auroc:.4f}  val_f1={f1:.4f}  "
            f"({elapsed:.0f}s)"
        )

        # Per-class F1 every 5 epochs
        if epoch % 5 == 0:
            print("    Per-class F1:")
            for cls in CLASSES:
                print(f"      {cls:4s}: {val_metrics[f'f1_{cls}']:.4f}")

        results_per_epoch.append({
            "epoch": epoch, "train_loss": avg_loss,
            **{k: v for k, v in val_metrics.items()}
        })

        log({
            "stage": 2, "epoch": epoch,
            "train/loss": avg_loss,
            "val/auroc_macro": auroc,
            "val/f1_macro": f1,
            "val/loss": val_metrics["loss"],
            "lr_head": scheduler.get_last_lr()[0],
            **{f"val/auroc_{c}": val_metrics[f"auroc_{c}"] for c in CLASSES},
            **{f"val/f1_{c}":    val_metrics[f"f1_{c}"]    for c in CLASSES},
        }, step=global_step)

        # Save best checkpoint (AUROC when valid, else F1)
        score = _checkpoint_score(val_metrics)
        if score > best_score_s2:
            best_score_s2 = score
            best_auroc_s2 = auroc
            best_ckpt_path = f"{cfg.ckpt_dir}/{run_name}_best.pt"
            torch.save({
                "epoch": epoch, "stage": 2,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "auroc": auroc, "f1": f1,
                "val_metrics": val_metrics,
                "config": asdict(cfg),
            }, best_ckpt_path)
            vol.commit()
            print(f"  Saved best checkpoint (score={score:.4f}, auroc={auroc:.4f}, f1={f1:.4f})")

        # Save latest checkpoint every 5 epochs (resume safety)
        if epoch % 5 == 0:
            latest_path = f"{cfg.ckpt_dir}/{run_name}_latest.pt"
            torch.save({
                "epoch": epoch, "stage": 2,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_auroc": best_auroc_s2,
                "config": asdict(cfg),
            }, latest_path)
            vol.commit()

    # Always persist final weights (even if no "best" was selected)
    final_ckpt_path = f"{cfg.ckpt_dir}/{run_name}_final.pt"
    torch.save({
        "epoch": cfg.stage2_epochs, "stage": 2,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "auroc": auroc, "f1": f1,
        "val_metrics": val_metrics,
        "config": asdict(cfg),
    }, final_ckpt_path)
    if best_ckpt_path is None:
        best_ckpt_path = final_ckpt_path
    vol.commit()

    # ------------------------------------------------------------------
    # SAVE RESULTS
    # ------------------------------------------------------------------
    results = {
        "run_name":          run_name,
        "config":            asdict(cfg),
        "best_val_auroc":    best_auroc_s2,
        "best_stage1_auroc": best_auroc,
        "best_checkpoint":   best_ckpt_path,
        "epochs":            results_per_epoch,
    }
    results_path = f"{cfg.output_dir}/{run_name}_results.json"
    with open(results_path, "w") as f:
        import json
        json.dump(results, f, indent=2)
    vol.commit()

    if wandb_run:
        wandb_run.summary.update({
            "best_val_auroc": best_auroc_s2,
            "best_checkpoint": best_ckpt_path,
        })
        wandb_run.finish()

    print(f"\n{'='*55}")
    print(f"  Training complete")
    print(f"  Best val AUROC : {best_auroc_s2:.4f}")
    print(f"  Checkpoint     : {best_ckpt_path}")
    print(f"  Final weights  : {final_ckpt_path}")
    print(f"  Results JSON   : {results_path}")
    print(f"{'='*55}")

    return {"run_name": run_name, "best_auroc": best_auroc_s2}


# ---------------------------------------------------------------------------
# HYPERPARAMETER SWEEP — runs 4 configs in parallel on Modal
# ---------------------------------------------------------------------------
SWEEP_CONFIGS = [
    # baseline — gamma=2, no label smoothing
    Config(focal_gamma=2.0, stage2_lr_head=1e-4, label_smoothing=0.0),
    # higher gamma — more focus on hard minority samples
    Config(focal_gamma=3.0, stage2_lr_head=1e-4, label_smoothing=0.0),
    # lower head LR — more conservative fine-tuning
    Config(focal_gamma=2.0, stage2_lr_head=5e-5, label_smoothing=0.0),
    # label smoothing — improves calibration on minority classes
    Config(focal_gamma=2.0, stage2_lr_head=1e-4, label_smoothing=0.05),
]


# ---------------------------------------------------------------------------
# W&B SECRET CHECK (run before a long training job)
# ---------------------------------------------------------------------------
@app.function(
    image=image,
    secrets=[modal.Secret.from_name("wandb-secret")],
    timeout=120,
)
def check_wandb_secret():
    """Verify Modal injects WANDB_API_KEY and that wandb accepts it."""
    import os
    key = os.environ.get("WANDB_API_KEY", "")
    if not key:
        raise RuntimeError(
            "WANDB_API_KEY is missing. In Modal Secrets, name the variable "
            "exactly WANDB_API_KEY inside secret 'wandb-secret'."
        )
    # Show only a fingerprint — never log the full key
    print(f"WANDB_API_KEY present: yes  (length={len(key)}, prefix={key[:4]}…{key[-4:]})")
    import wandb
    wandb.login(key=key, relogin=True)
    # viewer is a property on newer wandb SDKs (not viewer())
    viewer = wandb.Api().viewer
    user = getattr(viewer, "username", None) or getattr(viewer, "entity", None) or str(viewer)
    print(f"wandb.login OK — logged in as: {user}")
    print(f"Project to use: {Config().wandb_project}")
    return {"ok": True, "entity": user}


@app.local_entrypoint()
def check_wandb():
    """Run:  modal run train_efficientnet.py::check_wandb"""
    check_wandb_secret.remote()


# ---------------------------------------------------------------------------
# LOCAL ENTRYPOINTS
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(
    focal_gamma: float = 2.0,
    stage2_lr_head: float = 1e-4,
    label_smoothing: float = 0.0,
):
    """Single training run. Override hyperparameters via CLI flags."""
    cfg = Config(
        focal_gamma=focal_gamma,
        stage2_lr_head=stage2_lr_head,
        label_smoothing=label_smoothing,
    )
    print(
        f"Training: gamma={cfg.focal_gamma}  lr_head={cfg.stage2_lr_head}  "
        f"label_smoothing={cfg.label_smoothing}"
    )
    result = train.remote(cfg)
    print(f"\nRun complete: {result}")


@app.local_entrypoint()
def run_sweep():
    """
    Launch all sweep configs in parallel and wait for them to finish.

    Must be a local entrypoint: if run_sweep returns immediately after spawn(),
    Modal stops the app and cancels the child train jobs (shows as "cancelled").
    """
    print(f"Launching {len(SWEEP_CONFIGS)} training runs in parallel...\n")
    for i, cfg in enumerate(SWEEP_CONFIGS):
        print(f"  Config {i+1}: gamma={cfg.focal_gamma}  "
              f"lr_head={cfg.stage2_lr_head}  "
              f"label_smoothing={cfg.label_smoothing}")

    futures = [train.spawn(cfg) for cfg in SWEEP_CONFIGS]
    print(f"\n{len(futures)} jobs spawned. Waiting for training to complete "
          "(~3 hrs each on A100; runs in parallel).\n"
          "Monitor at https://modal.com/apps\n")

    results = modal.FunctionCall.gather(*futures)

    print("\nAll runs finished:")
    for r in results:
        print(f"  {r}")
    print("\nDownload results:")
    print("  modal volume get isic2019 /outputs ./local_outputs")