"""
eval_test.py
============
Phase 6: Final test set evaluation on Modal A10G.

Loads the best EfficientNet-B4 and ViT-B/16 checkpoints,
runs inference on the held-out test set (never seen during training),
and saves predictions + probabilities for analysis locally.

Run ONCE — after this the test set is no longer held out.
    modal run eval_test.py

Cost: ~$2-4 (A10G, ~20 minutes)

Download results (does not overwrite existing local sweep *_results.json):
    modal volume get isic2019 /outputs/test_eval local_outputs/

Full refresh of all outputs (overwrites local_outputs/outputs/):
    modal volume get --force isic2019 /outputs local_outputs/
"""

import modal
from dataclasses import dataclass

vol = modal.Volume.from_name("isic2019")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy>=1.26,<2", "pandas", "pillow", "scikit-learn", "tqdm")
    .pip_install("torch==2.2.2", "torchvision==0.17.2", "timm==0.9.16")
    .add_local_file("data_pipeline.py", "/root/data_pipeline.py", copy=True)
)

app = modal.App("isic2019-test-eval")


@app.function(
    gpu="A10G",       # A100 not needed for inference — A10G saves ~60%
    image=image,
    volumes={"/data": vol},
    timeout=1800,
)
def run_test_evaluation():
    import sys, json, time
    from pathlib import Path
    sys.path.insert(0, "/root")

    import numpy as np
    import pandas as pd
    import torch
    import timm
    from tqdm import tqdm
    from sklearn.metrics import (
        roc_auc_score, f1_score, confusion_matrix,
        classification_report
    )
    from data_pipeline import build_loaders, CLASSES, NUM_CLASSES

    DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
    CKPT_DIR = Path("/data/checkpoints")
    OUT_DIR      = Path("/data/outputs"); OUT_DIR.mkdir(exist_ok=True)
    TEST_OUT_DIR = OUT_DIR / "test_eval"; TEST_OUT_DIR.mkdir(exist_ok=True)

    print("=" * 55)
    print("  PHASE 6 — Final test set evaluation")
    print(f"  Device: {torch.cuda.get_device_name(0)}")
    print("=" * 55)

    # ------------------------------------------------------------------
    # FIND BEST CHECKPOINTS
    # ------------------------------------------------------------------
    def load_ckpt(path):
        return torch.load(path, map_location="cpu", weights_only=False)

    def find_best_checkpoint(prefix: str) -> Path:
        """Stage-2 *_best.pt only (exclude *_stage1_best.pt)."""
        candidates = [
            f for f in CKPT_DIR.glob(f"{prefix}*_best.pt")
            if f.name.startswith(prefix) and "_stage1_best" not in f.name
        ]
        if not candidates:
            raise FileNotFoundError(
                f"No Stage-2 checkpoints for {prefix!r} in {CKPT_DIR}. "
                "Make sure Phase 4/5 training completed and committed."
            )
        return max(candidates, key=lambda f: load_ckpt(f)["auroc"])

    eff_ckpt_path = find_best_checkpoint("effb4")
    vit_ckpt_path = find_best_checkpoint("vit_b16")
    print(f"\nEfficientNet checkpoint : {eff_ckpt_path.name}")
    print(f"ViT checkpoint          : {vit_ckpt_path.name}")

    # ------------------------------------------------------------------
    # LOAD MODELS
    # ------------------------------------------------------------------
    def load_model(ckpt_path: Path, model_name: str):
        ckpt  = load_ckpt(ckpt_path)
        model = timm.create_model(
            model_name, pretrained=False, num_classes=NUM_CLASSES
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(DEVICE).eval()
        print(f"  Loaded {model_name} "
              f"(val AUROC at save: {ckpt['auroc']:.4f}, "
              f"epoch {ckpt['epoch']})")
        return model, ckpt

    print("\nLoading models...")
    eff_model, eff_ckpt = load_model(eff_ckpt_path, "efficientnet_b4")
    vit_model, vit_ckpt = load_model(vit_ckpt_path, "vit_base_patch16_224")

    # ------------------------------------------------------------------
    # BUILD TEST LOADERS
    # ------------------------------------------------------------------
    print("\nBuilding test loaders...")

    # EfficientNet: 380px, return_path=True for error analysis
    _, _, eff_test = build_loaders(
        splits_dir  = "/data/splits",
        img_dir     = "/data/isic2019_images",
        img_size    = 380,
        batch_size  = 64,
        num_workers = 4,
        use_sampler = False,
    )
    # ViT: 224px
    _, _, vit_test = build_loaders(
        splits_dir  = "/data/splits",
        img_dir     = "/data/isic2019_images",
        img_size    = 224,
        batch_size  = 64,
        num_workers = 4,
        use_sampler = False,
    )

    n_test = len(eff_test.dataset)
    print(f"Test set size: {n_test:,} images")

    # ------------------------------------------------------------------
    # INFERENCE HELPER
    # ------------------------------------------------------------------
    def run_inference(model, loader, desc):
        all_labels, all_probs, all_preds, all_paths = [], [], [], []
        total_loss = 0.0
        t0 = time.time()

        with torch.no_grad():
            for batch in tqdm(loader, desc=f"  {desc}"):
                # test loader returns (imgs, labels, paths)
                if len(batch) == 3:
                    imgs, labels, paths = batch
                    all_paths.extend(paths)
                else:
                    imgs, labels = batch

                imgs   = imgs.to(DEVICE)
                labels = labels.to(DEVICE)

                logits = model(imgs)
                probs  = torch.softmax(logits, dim=1)
                preds  = logits.argmax(dim=1)

                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

        elapsed = time.time() - t0
        print(f"  Inference time: {elapsed:.1f}s  "
              f"({1000*elapsed/len(all_labels):.1f}ms/image)")

        return (
            np.array(all_labels),
            np.array(all_probs),
            np.array(all_preds),
            all_paths,
        )

    # ------------------------------------------------------------------
    # RUN INFERENCE
    # ------------------------------------------------------------------
    print("\nRunning inference on test set...")
    eff_labels, eff_probs, eff_preds, eff_paths = run_inference(
        eff_model, eff_test, "EfficientNet-B4"
    )
    vit_labels, vit_probs, vit_preds, vit_paths = run_inference(
        vit_model, vit_test, "ViT-B/16"
    )

    # ------------------------------------------------------------------
    # COMPUTE METRICS
    # ------------------------------------------------------------------
    def full_metrics(labels, probs, preds, model_name):
        probs = np.asarray(probs, dtype=np.float64)
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums <= 0, 1.0, row_sums)
        probs = probs / row_sums

        results = {"model": model_name}

        try:
            results["auroc_macro"] = roc_auc_score(
                labels, probs, multi_class="ovr", average="macro"
            )
        except ValueError as e:
            print(f"  Warning: macro AUROC failed for {model_name}: {e}")
            results["auroc_macro"] = 0.0

        for i, cls in enumerate(CLASSES):
            try:
                results[f"auroc_{cls}"] = roc_auc_score(
                    (labels == i).astype(int), probs[:, i]
                )
            except ValueError:
                results[f"auroc_{cls}"] = 0.0

        # F1
        results["f1_macro"] = f1_score(
            labels, preds, average="macro", zero_division=0
        )
        f1_per = f1_score(labels, preds, average=None, zero_division=0)
        for i, cls in enumerate(CLASSES):
            results[f"f1_{cls}"] = f1_per[i]

        results["accuracy"] = float((labels == preds).mean())

        # Confusion matrix
        results["confusion_matrix"] = confusion_matrix(
            labels, preds
        ).tolist()

        # Full classification report
        results["classification_report"] = classification_report(
            labels, preds,
            target_names=CLASSES,
            zero_division=0
        )

        return results

    print("\nComputing metrics...")
    eff_metrics = full_metrics(eff_labels, eff_probs, eff_preds, "EfficientNet-B4")
    vit_metrics = full_metrics(vit_labels, vit_probs, vit_preds, "ViT-B/16")

    # ------------------------------------------------------------------
    # PRINT RESULTS
    # ------------------------------------------------------------------
    print("\n" + "=" * 55)
    print("  TEST SET RESULTS")
    print("=" * 55)

    print(f"\n  {'Metric':<20} {'EfficientNet-B4':>16} {'ViT-B/16':>12}")
    print(f"  {'-'*48}")
    print(f"  {'Macro AUROC':<20} "
          f"{eff_metrics['auroc_macro']:>16.4f} "
          f"{vit_metrics['auroc_macro']:>12.4f}")
    print(f"  {'Macro F1':<20} "
          f"{eff_metrics['f1_macro']:>16.4f} "
          f"{vit_metrics['f1_macro']:>12.4f}")
    print(f"  {'Accuracy':<20} "
          f"{eff_metrics['accuracy']:>16.4f} "
          f"{vit_metrics['accuracy']:>12.4f}")

    print(f"\n  Per-class AUROC:")
    print(f"  {'Class':<6} {'EfficientNet':>13} {'ViT':>8} {'Delta':>8}")
    print(f"  {'-'*38}")
    for cls in CLASSES:
        e = eff_metrics[f"auroc_{cls}"]
        v = vit_metrics[f"auroc_{cls}"]
        d = v - e
        print(f"  {cls:<6} {e:>13.4f} {v:>8.4f} {d:>+8.4f}")

    print(f"\n  Per-class F1:")
    print(f"  {'Class':<6} {'EfficientNet':>13} {'ViT':>8} {'Delta':>8}")
    print(f"  {'-'*38}")
    for cls in CLASSES:
        e = eff_metrics[f"f1_{cls}"]
        v = vit_metrics[f"f1_{cls}"]
        d = v - e
        print(f"  {cls:<6} {e:>13.4f} {v:>8.4f} {d:>+8.4f}")

    # ------------------------------------------------------------------
    # SAVE PREDICTIONS CSV — needed for error analysis in notebook
    # ------------------------------------------------------------------
    test_df = pd.read_csv("/data/splits/test.csv")

    for model_name, labels, probs, preds in [
        ("efficientnet", eff_labels, eff_probs, eff_preds),
        ("vit",          vit_labels, vit_probs, vit_preds),
    ]:
        pred_df = test_df.copy()
        pred_df["true_label"]  = [CLASSES[i] for i in labels]
        pred_df["pred_label"]  = [CLASSES[i] for i in preds]
        pred_df["correct"]     = pred_df["true_label"] == pred_df["pred_label"]
        pred_df["confidence"]  = probs.max(axis=1).round(4)

        for i, cls in enumerate(CLASSES):
            pred_df[f"prob_{cls}"] = probs[:, i]
        # Keep full-precision probs (rows sum to 1) for downstream sklearn metrics.

        out_path = TEST_OUT_DIR / f"test_predictions_{model_name}.csv"
        pred_df.to_csv(out_path, index=False)
        print(f"\n  Saved {out_path.name}")

    # ------------------------------------------------------------------
    # SAVE METRICS JSON
    # ------------------------------------------------------------------
    final_results = {
        "efficientnet_b4": {k: v for k, v in eff_metrics.items()
                             if k != "classification_report"},
        "vit_b16":         {k: v for k, v in vit_metrics.items()
                             if k != "classification_report"},
        "test_set_size": n_test,
        "eff_checkpoint":  eff_ckpt_path.name,
        "vit_checkpoint":  vit_ckpt_path.name,
    }
    with open(TEST_OUT_DIR / "test_results_final.json", "w") as f:
        json.dump(final_results, f, indent=2)

    vol.commit()
    print("\n  Saved test_eval/test_results_final.json")
    print("  Saved test_eval/test_predictions_efficientnet.csv")
    print("  Saved test_eval/test_predictions_vit.csv")
    print("\n  Download (keeps existing local sweep metrics):")
    print("  modal volume get isic2019 /outputs/test_eval local_outputs/")
    print("=" * 55)

    return {
        "eff_auroc": eff_metrics["auroc_macro"],
        "vit_auroc": vit_metrics["auroc_macro"],
    }


@app.local_entrypoint()
def main():
    result = run_test_evaluation.remote()
    print(f"\nTest evaluation complete: {result}")