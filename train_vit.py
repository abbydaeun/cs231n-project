"""
train_vit.py
============
Phase 5: Fine-tune ViT-B/16 on ISIC 2019 using Modal A100.

Key differences from EfficientNet-B4:
  - Input size: 224x224 (ViT-B/16 patch size = 16, so 224/16 = 14x14 patches)
  - Differential LR groups: patch embedding / transformer blocks / head
  - Attention rollout instead of GradCAM for interpretability
  - Slightly larger batch size fits in A100 memory at 224px vs 380px

Sweep baseline uses gamma=3.0 — the best config from Phase 4.
All other settings held constant to isolate architecture as the variable.

Run sweep (4 configs in parallel, ~$20-28):
    modal run -d train_vit.py::run_sweep

Run single default config (~$12-15):
    modal run -d train_vit.py::main

Download results:
    modal volume get --force isic2019 /outputs local_outputs/
    modal volume get --force isic2019 /checkpoints local_checkpoints/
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

app = modal.App("isic2019-vit-b16")

# ---------------------------------------------------------------------------
# HYPERPARAMETER CONFIG
# ---------------------------------------------------------------------------
@dataclass
class ViTConfig:
    # Model
    model_name:  str = "vit_base_patch16_224"   # timm identifier
    img_size:    int = 224                        # ViT-B/16 native resolution
    num_classes: int = 8

    # Stage 1 — freeze backbone, train head only
    stage1_epochs: int   = 5
    stage1_lr:     float = 1e-3

    # Stage 2 — full fine-tune with differential LRs
    # Note: ViT LRs are generally lower than CNN — transformers are sensitive
    # to large gradient updates, especially in early attention layers
    stage2_epochs:       int   = 20
    stage2_lr_head:      float = 1e-4    # classification head
    stage2_lr_late:      float = 5e-5    # transformer blocks 8-11 (late)
    stage2_lr_early:     float = 1e-5    # patch embed + blocks 0-7 (early)

    # Regularization
    weight_decay:    float = 1e-4
    focal_gamma:     float = 3.0         # best from Phase 4
    label_smoothing: float = 0.0
    use_alpha:       bool  = True

    # Training
    batch_size:  int   = 48              # 224px fits larger batch than 380px
    num_workers: int   = 4
    grad_clip:   float = 1.0
    drop_path:   float = 0.1            # stochastic depth — ViT regularization

    # Paths
    splits_dir:  str = "/data/splits"
    img_dir:     str = "/data/isic2019_images"
    ckpt_dir:    str = "/data/checkpoints"
    output_dir:  str = "/data/outputs"

    # W&B
    wandb_project: str = "isic2019-vit"
    wandb_api_key: str = ""


# ---------------------------------------------------------------------------
# METRICS (same as Phase 4 for fair comparison)
# ---------------------------------------------------------------------------
def compute_metrics(all_labels, all_probs, all_preds, classes):
    import numpy as np
    from sklearn.metrics import roc_auc_score, f1_score

    all_probs = np.asarray(all_probs, dtype=np.float64)
    row_sums = all_probs.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums <= 0, 1.0, row_sums)
    all_probs = all_probs / row_sums

    metrics = {}
    try:
        metrics["auroc_macro"] = roc_auc_score(
            all_labels, all_probs, multi_class="ovr", average="macro"
        )
    except ValueError as e:
        print(f"  AUROC computation failed: {e}")
        metrics["auroc_macro"] = 0.0

    for i, cls in enumerate(classes):
        try:
            metrics[f"auroc_{cls}"] = roc_auc_score(
                (all_labels == i).astype(int), all_probs[:, i]
            )
        except ValueError:
            metrics[f"auroc_{cls}"] = 0.0

    metrics["f1_macro"] = f1_score(
        all_labels, all_preds, average="macro", zero_division=0
    )
    f1_per = f1_score(all_labels, all_preds, average=None, zero_division=0)
    for i, cls in enumerate(classes):
        metrics[f"f1_{cls}"] = f1_per[i]

    metrics["accuracy"] = float((all_labels == all_preds).mean())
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
    timeout=14400,
    secrets=[modal.Secret.from_name("wandb-secret")],
)
def train(cfg: ViTConfig = ViTConfig()):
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
        f"vit_b16_g{cfg.focal_gamma}_lr{cfg.stage2_lr_head}"
        f"_bs{cfg.batch_size}_dp{cfg.drop_path}{ls_suffix}"
    )
    print(f"\n{'='*55}")
    print(f"  ViT-B/16 training — {run_name}")
    print(f"  Device: {DEVICE}  |  GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*55}\n")

    # ------------------------------------------------------------------
    # W&B
    # ------------------------------------------------------------------
    wandb_run = None
    try:
        import wandb
        api_key = cfg.wandb_api_key or os.environ.get("WANDB_API_KEY", "")
        if api_key:
            wandb.login(key=api_key)
            wandb_run = wandb.init(
                project=cfg.wandb_project,
                name=run_name,
                config=asdict(cfg),
            )
    except Exception as e:
        print(f"W&B skipped ({e})")

    def log(metrics, step=None):
        if wandb_run:
            wandb_run.log(metrics, step=step)

    # ------------------------------------------------------------------
    # Data — ViT uses 224px not 380px
    # ------------------------------------------------------------------
    print("[1/5] Building DataLoaders (224px for ViT)...")
    train_loader, val_loader, _ = build_loaders(
        splits_dir  = cfg.splits_dir,
        img_dir     = cfg.img_dir,
        img_size    = cfg.img_size,   # 224 — critical difference from EfficientNet
        batch_size  = cfg.batch_size,
        num_workers = cfg.num_workers,
        use_sampler = True,
    )
    print(f"  Train: {len(train_loader.dataset):,}  "
          f"Val: {len(val_loader.dataset):,}  "
          f"Input size: {cfg.img_size}px")

    # ------------------------------------------------------------------
    # Model — ViT-B/16 pretrained on ImageNet-21K
    # ------------------------------------------------------------------
    print("[2/5] Loading ViT-B/16 (pretrained ImageNet-21K)...")
    model = timm.create_model(
        cfg.model_name,
        pretrained   = True,
        num_classes  = cfg.num_classes,
        drop_path_rate = cfg.drop_path,   # stochastic depth regularization
    ).to(DEVICE)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)
    print(f"  Total params    : {total_params/1e6:.1f}M")
    print(f"  Trainable params: {trainable_params/1e6:.1f}M")
    print(f"  Patch size      : 16x16  ->  {cfg.img_size//16}x{cfg.img_size//16} patches")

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
    scaler = GradScaler()

    # ------------------------------------------------------------------
    # EVAL HELPER
    # ------------------------------------------------------------------
    def evaluate(loader, desc="Val"):
        model.eval()
        all_labels, all_probs, all_preds = [], [], []
        total_loss = 0.0

        with torch.no_grad():
            for imgs, labels in tqdm(loader, desc=f"  {desc}", leave=False):
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                with autocast():
                    logits = model(imgs)
                    loss   = criterion(logits, labels)
                probs = torch.softmax(logits.float(), dim=1)
                preds = logits.argmax(dim=1)
                total_loss  += loss.item() * len(labels)
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

        import numpy as np
        all_labels = np.array(all_labels)
        all_probs  = np.array(all_probs)
        all_preds  = np.array(all_preds)
        metrics = compute_metrics(all_labels, all_probs, all_preds, CLASSES)
        metrics["loss"] = total_loss / len(all_labels)
        return metrics

    # ------------------------------------------------------------------
    # STAGE 1: Freeze transformer blocks, train head only
    # ------------------------------------------------------------------
    print(f"\n[4/5] Stage 1 — frozen backbone ({cfg.stage1_epochs} epochs)")

    # ViT head in timm is model.head
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("head.")

    s1_trainable = sum(p.numel() for p in model.parameters()
                       if p.requires_grad)
    print(f"  Stage 1 trainable: {s1_trainable/1e6:.3f}M (head only)")

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.stage1_lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.stage1_epochs
    )

    best_auroc  = 0.0
    best_score_s1 = -1.0
    global_step = 0

    for epoch in range(1, cfg.stage1_epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for imgs, labels in tqdm(
            train_loader,
            desc=f"  S1 epoch {epoch}/{cfg.stage1_epochs}",
            leave=False
        ):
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
        avg_loss    = epoch_loss / len(train_loader)
        elapsed     = time.time() - t0
        val_metrics = evaluate(val_loader, "S1 Val")
        auroc       = val_metrics["auroc_macro"]
        f1          = val_metrics["f1_macro"]

        print(f"  S1 [{epoch:02d}/{cfg.stage1_epochs}] "
              f"loss={avg_loss:.4f}  val_auroc={auroc:.4f}  "
              f"val_f1={f1:.4f}  ({elapsed:.0f}s)")
        log({"stage":1,"epoch":epoch,"train/loss":avg_loss,
             "val/auroc_macro":auroc,"val/f1_macro":f1,
             "val/loss":val_metrics["loss"]}, step=global_step)

        score = _checkpoint_score(val_metrics)
        if score > best_score_s1:
            best_score_s1 = score
            best_auroc = auroc
            torch.save({
                "epoch":epoch, "stage":1,
                "model_state_dict": model.state_dict(),
                "auroc":auroc, "f1":f1,
                "config": asdict(cfg),
            }, f"{cfg.ckpt_dir}/{run_name}_stage1_best.pt")
            vol.commit()

    print(f"\n  Stage 1 complete. Best val AUROC: {best_auroc:.4f}")

    # ------------------------------------------------------------------
    # STAGE 2: Unfreeze with differential LRs
    # ------------------------------------------------------------------
    print(f"\n[5/5] Stage 2 — full fine-tune ({cfg.stage2_epochs} epochs)")
    print("  Differential LR groups:")
    print(f"    Patch embed + blocks 0-7  : lr={cfg.stage2_lr_early}")
    print(f"    Blocks 8-11               : lr={cfg.stage2_lr_late}")
    print(f"    Classification head       : lr={cfg.stage2_lr_head}")

    for param in model.parameters():
        param.requires_grad = True

    def get_vit_param_groups(model, cfg):
        """
        ViT-B/16 structure in timm:
          model.patch_embed          — patch projection
          model.blocks[0..11]        — 12 transformer blocks
          model.norm                 — final layer norm
          model.head                 — classification head

        Strategy: early blocks get lowest LR (they encode general
        visual features from ImageNet pretraining that we want to
        preserve). Late blocks and head get higher LR (they encode
        task-specific features we want to adapt).
        """
        early_params = []
        late_params  = []
        head_params  = []

        for name, param in model.named_parameters():
            # Only top-level head/norm — not blocks.N.norm1 (would get head LR)
            is_head = name.startswith("head.") or (
                name.startswith("norm.") and "blocks" not in name
            )
            is_late = any(f"blocks.{i}." in name for i in range(8, 12))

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

    param_groups = get_vit_param_groups(model, cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.stage2_epochs, eta_min=1e-6
    )

    best_auroc_s2     = 0.0
    best_score_s2     = -1.0
    best_ckpt_path    = None
    results_per_epoch = []

    for epoch in range(1, cfg.stage2_epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for imgs, labels in tqdm(
            train_loader,
            desc=f"  S2 epoch {epoch:02d}/{cfg.stage2_epochs}",
            leave=False
        ):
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
        avg_loss    = epoch_loss / len(train_loader)
        elapsed     = time.time() - t0
        val_metrics = evaluate(val_loader, f"S2 E{epoch:02d}")
        auroc       = val_metrics["auroc_macro"]
        f1          = val_metrics["f1_macro"]

        print(f"  S2 [{epoch:02d}/{cfg.stage2_epochs}] "
              f"loss={avg_loss:.4f}  val_auroc={auroc:.4f}  "
              f"val_f1={f1:.4f}  ({elapsed:.0f}s)")

        if epoch % 5 == 0:
            print("    Per-class F1:")
            for cls in CLASSES:
                print(f"      {cls:4s}: {val_metrics[f'f1_{cls}']:.4f}")

        results_per_epoch.append({
            "epoch": epoch,
            "train_loss": avg_loss,
            **val_metrics,
        })

        log({
            "stage":2, "epoch":epoch,
            "train/loss": avg_loss,
            "val/auroc_macro": auroc,
            "val/f1_macro": f1,
            "val/loss": val_metrics["loss"],
            **{f"val/auroc_{c}": val_metrics[f"auroc_{c}"] for c in CLASSES},
            **{f"val/f1_{c}":    val_metrics[f"f1_{c}"]    for c in CLASSES},
        }, step=global_step)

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
            print(f"  Saved best checkpoint (score={score:.4f}, auroc={auroc:.4f})")

        if epoch % 5 == 0:
            torch.save({
                "epoch": epoch, "stage": 2,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_auroc": best_auroc_s2,
                "config": asdict(cfg),
            }, f"{cfg.ckpt_dir}/{run_name}_latest.pt")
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
        "model":             "vit_b16",
        "config":            asdict(cfg),
        "best_val_auroc":    best_auroc_s2,
        "best_stage1_auroc": best_auroc,
        "best_checkpoint":   best_ckpt_path,
        "epochs":            results_per_epoch,
    }
    results_path = f"{cfg.output_dir}/{run_name}_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    vol.commit()

    if wandb_run:
        wandb_run.summary.update({
            "best_val_auroc": best_auroc_s2,
            "best_checkpoint": best_ckpt_path,
        })
        wandb_run.finish()

    print(f"\n{'='*55}")
    print(f"  Training complete: {run_name}")
    print(f"  Best val AUROC : {best_auroc_s2:.4f}")
    print(f"  Checkpoint     : {best_ckpt_path}")
    print(f"  Final weights  : {final_ckpt_path}")
    print(f"  Results JSON   : {results_path}")
    print(f"{'='*55}")

    return {"run_name": run_name, "best_auroc": best_auroc_s2}


# ---------------------------------------------------------------------------
# SWEEP — mirrors Phase 4 configs exactly, with gamma=3.0 as baseline
# ---------------------------------------------------------------------------
SWEEP_CONFIGS = [
    # Baseline — gamma=3.0 (best from Phase 4), matched LR
    ViTConfig(focal_gamma=3.0, stage2_lr_head=1e-4, label_smoothing=0.0),
    # Higher focal gamma
    ViTConfig(focal_gamma=4.0, stage2_lr_head=1e-4, label_smoothing=0.0),
    # More conservative head LR
    ViTConfig(focal_gamma=3.0, stage2_lr_head=5e-5, label_smoothing=0.0),
    # Label smoothing
    ViTConfig(focal_gamma=3.0, stage2_lr_head=1e-4, label_smoothing=0.05),
]


# ---------------------------------------------------------------------------
# LOCAL ENTRYPOINTS
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(
    focal_gamma: float = 3.0,
    stage2_lr_head: float = 1e-4,
    label_smoothing: float = 0.0,
):
    """Single ViT training run. Override hyperparameters via CLI flags."""
    cfg = ViTConfig(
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
    Modal stops the app and cancels the child train jobs.
    """
    print(f"Launching {len(SWEEP_CONFIGS)} ViT configs in parallel...\n")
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
    print("  modal volume get --force isic2019 /outputs local_outputs/")
    print("  modal volume get --force isic2019 /checkpoints local_checkpoints/")