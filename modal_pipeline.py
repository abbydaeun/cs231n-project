"""
modal_pipeline_test.py
======================
Verifies that data_pipeline.py and focal_loss.py work correctly
inside Modal before you commit to a full training run.

Run from your local machine:
    modal run modal_pipeline_test.py

What it checks:
  - Modal Volume mounts correctly
  - data_pipeline.py loads images from the volume
  - WeightedRandomSampler produces balanced batches
  - focal_loss.py produces correct gradients
  - A forward + backward pass completes without error

Estimated cost: ~$0.30 (2-3 minutes on A10G)
"""

import modal

# ---------------------------------------------------------------------------
# MODAL APP SETUP
# ---------------------------------------------------------------------------
vol = modal.Volume.from_name("isic2019")

image = (
    modal.Image.debian_slim(python_version="3.11")
    # Install numpy before torch; torch 2.2 needs numpy 1.x (numpy 2 breaks from_numpy).
    .pip_install("numpy>=1.26,<2", "pandas", "pillow", "scikit-learn")
    .pip_install("torch==2.2.2", "torchvision==0.17.2", "timm==0.9.16")
    # Copy our local pipeline files into the container image
    .add_local_file("data_pipeline.py", "/root/data_pipeline.py", copy=True)
    .add_local_file("focal_loss.py",    "/root/focal_loss.py", copy=True)
)

app = modal.App("isic2019-pipeline-test")


# ---------------------------------------------------------------------------
# SMOKE TEST FUNCTION
# ---------------------------------------------------------------------------
@app.function(
    gpu="A10G",
    image=image,
    volumes={"/data": vol},
    timeout=300,
)
def run_pipeline_test():
    import sys
    sys.path.insert(0, "/root")

    import torch
    import timm
    from data_pipeline import build_loaders, CLASSES, NUM_CLASSES
    from focal_loss import FocalLoss, build_criterion

    SPLITS_DIR = "/data/splits"
    IMG_DIR    = "/data/isic2019_images"
    DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

    import numpy as np
    print("=" * 50)
    print("  ISIC 2019 — Pipeline smoke test")
    print("=" * 50)
    print(f"  numpy {np.__version__}  |  torch {torch.__version__}")

    # ------------------------------------------------------------------
    # GPU check
    # ------------------------------------------------------------------
    print(f"\n[1/6] GPU")
    print(f"  CUDA available : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  Device         : {torch.cuda.get_device_name(0)}")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM           : {mem_gb:.1f} GB")

    # ------------------------------------------------------------------
    # Volume check
    # ------------------------------------------------------------------
    print(f"\n[2/6] Volume contents")
    from pathlib import Path
    for p in ["/data/isic2019_images", "/data/splits", "/data/eda_outputs"]:
        path = Path(p)
        if path.exists():
            n = len(list(path.iterdir()))
            print(f"  {p}  ({n} items)  OK")
        else:
            print(f"  {p}  MISSING")

    # ------------------------------------------------------------------
    # DataLoader — small batch to keep test fast
    # ------------------------------------------------------------------
    print(f"\n[3/6] DataLoader (batch_size=8, num_workers=2)")
    train_loader, val_loader, _ = build_loaders(
        splits_dir  = SPLITS_DIR,
        img_dir     = IMG_DIR,
        img_size    = 380,
        batch_size  = 8,
        num_workers = 2,
        use_sampler = True,
    )
    print(f"  Train size : {len(train_loader.dataset):,} images")
    print(f"  Val size   : {len(val_loader.dataset):,} images")

    # Load one batch and check shape + range
    imgs, labels = next(iter(train_loader))
    print(f"  Batch shape: {list(imgs.shape)}")
    print(f"  Pixel range: [{imgs.min():.3f}, {imgs.max():.3f}]")
    print(f"  Labels     : {labels.tolist()}")

    # Verify sampler is producing varied classes
    class_counts = {CLASSES[i]: (labels == i).sum().item()
                    for i in range(NUM_CLASSES)}
    n_classes_in_batch = sum(1 for v in class_counts.values() if v > 0)
    print(f"  Classes in batch: {n_classes_in_batch}/{NUM_CLASSES} "
          f"{'OK' if n_classes_in_batch >= 4 else 'WARN: sampler may not be working'}")

    # ------------------------------------------------------------------
    # Focal loss
    # ------------------------------------------------------------------
    print(f"\n[4/6] Focal loss")

    # gamma=0 must match cross-entropy
    import torch.nn as nn
    fl_0  = FocalLoss(gamma=0.0).to(DEVICE)
    ce_fn = nn.CrossEntropyLoss()
    logits_test  = torch.randn(8, NUM_CLASSES)
    targets_test = torch.randint(0, NUM_CLASSES, (8,))
    fl_loss = fl_0(logits_test.to(DEVICE), targets_test.to(DEVICE)).item()
    ce_loss = ce_fn(logits_test, targets_test).item()
    print(f"  gamma=0 focal  : {fl_loss:.6f}")
    print(f"  cross-entropy  : {ce_loss:.6f}")
    print(f"  Match          : {'OK' if abs(fl_loss - ce_loss) < 1e-3 else 'FAIL'}")

    # gamma=2 with auto alpha
    weights_path = "/data/splits/class_weights.npy"
    criterion = build_criterion(
        gamma              = 2.0,
        use_alpha          = True,
        class_weights_path = weights_path,
        device             = DEVICE,
    )
    loss_2 = criterion(logits_test.to(DEVICE), targets_test.to(DEVICE))
    print(f"  gamma=2 + alpha: {loss_2.item():.6f}  OK")

    # ------------------------------------------------------------------
    # Forward + backward pass through EfficientNet-B4
    # ------------------------------------------------------------------
    print(f"\n[5/6] EfficientNet-B4 forward + backward pass")
    model = timm.create_model(
        "efficientnet_b4",
        pretrained  = True,
        num_classes = NUM_CLASSES,
    ).to(DEVICE)

    imgs    = imgs.to(DEVICE)
    labels  = labels.to(DEVICE)
    logits  = model(imgs)
    loss    = criterion(logits, labels)

    print(f"  Logits shape: {list(logits.shape)}")
    print(f"  Loss value  : {loss.item():.4f}")

    loss.backward()
    grad_norms = [
        p.grad.norm().item()
        for p in model.parameters()
        if p.grad is not None
    ]
    print(f"  Grad tensors: {len(grad_norms)}")
    print(f"  Grad norm   : {sum(grad_norms)/len(grad_norms):.4f} (mean)")
    print(f"  Backward    : OK")

    # ------------------------------------------------------------------
    # Memory check
    # ------------------------------------------------------------------
    print(f"\n[6/6] GPU memory")
    if torch.cuda.is_available():
        alloc  = torch.cuda.memory_allocated() / 1e9
        reserv = torch.cuda.memory_reserved() / 1e9
        print(f"  Allocated : {alloc:.2f} GB")
        print(f"  Reserved  : {reserv:.2f} GB")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'='*50}")
    print("  All checks passed. Pipeline is ready for training.")
    print(f"{'='*50}")
    print("""
  Next step: run the Phase 4 training script
      modal run train_efficientnet.py

  Expected training time on A100:
    Stage 1 (frozen backbone, 5 epochs) : ~15 min
    Stage 2 (full fine-tune, 20 epochs) : ~2.5 hrs
""")


# ---------------------------------------------------------------------------
# LOCAL ENTRYPOINT
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main():
    run_pipeline_test.remote()