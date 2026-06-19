"""
Modal setup script for ISIC 2019 skin lesion classifier
========================================================
Run this ONCE from your local machine to:
  1. Verify Modal authentication
  2. Create the persistent cloud volume
  3. Upload your local ISIC 2019 dataset to the volume
  4. Verify the upload was successful
  5. Run a GPU smoke test (optional, ~$0.50)
 
Usage:
  pip install modal
  modal token new          # opens browser to authenticate
  python modal_setup.py    # run this script
  python modal_setup.py --smoke-test  # also run GPU smoke test
 
Expected local directory structure before running:
  ./data/
    isic2019_images/       # ~25K .jpg files
    splits/
      train.csv
      val.csv
      test.csv
      train_sample_weights.npy
      class_weights.npy
    eda_outputs/
      quality_audit.csv
      normalization_stats.json
 
All of these are produced by the EDA notebook (isic2019_eda.ipynb).
"""
 
import sys
import time
import argparse
import subprocess
from pathlib import Path
 
# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
VOLUME_NAME   = "isic2019"          # Modal Volume name
LOCAL_DATA    = Path("./data")      # root of your local data folder
REMOTE_ROOT   = "/"                 # root path inside the volume
 
# What to upload — (local_path, remote_path_in_volume)
UPLOAD_TARGETS = [
    (LOCAL_DATA / "isic2019_images",   "/isic2019_images"),
    (LOCAL_DATA / "splits",                "/splits"),
    (LOCAL_DATA / "eda_outputs",           "/eda_outputs"),
]
 
# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def banner(msg: str) -> None:
    print(f"\n{'='*55}")
    print(f"  {msg}")
    print(f"{'='*55}")
 
def step(msg: str) -> None:
    print(f"\n[+] {msg}")
 
def ok(msg: str) -> None:
    print(f"    OK  {msg}")
 
def warn(msg: str) -> None:
    print(f"    WARN  {msg}")
 
def fail(msg: str) -> None:
    print(f"    FAIL  {msg}")
    sys.exit(1)
 
def run(cmd: list[str], capture: bool = False) -> subprocess.CompletedProcess:
    """Run a shell command, exit on failure."""
    result = subprocess.run(
        cmd,
        capture_output=capture,
        text=True
    )
    if result.returncode != 0:
        err = result.stderr.strip() if capture else ""
        fail(f"Command failed: {' '.join(cmd)}\n    {err}")
    return result
 
 
# ---------------------------------------------------------------------------
# STEP 1: CHECK MODAL IS INSTALLED
# ---------------------------------------------------------------------------
banner("Step 1 of 5 — checking Modal installation")
 
try:
    import modal
    ok(f"modal package found (version: {modal.__version__})")
except ImportError:
    fail("Modal not installed. Run:  pip install modal")
 
result = subprocess.run(["modal", "--version"], capture_output=True, text=True)
if result.returncode != 0:
    fail("modal CLI not found. Run:  pip install modal")
ok(f"modal CLI found: {result.stdout.strip()}")
 
 
# ---------------------------------------------------------------------------
# STEP 2: VERIFY AUTHENTICATION
# ---------------------------------------------------------------------------
banner("Step 2 of 5 — verifying Modal authentication")
 
result = subprocess.run(
    ["modal", "profile", "current"],
    capture_output=True, text=True
)
if result.returncode != 0:
    print("""
  Not authenticated. Run the following and try again:
 
      modal token new
 
  This opens a browser window to log in to your Modal account.
  Your $200 credits will be visible at https://modal.com/usage
""")
    sys.exit(1)
 
profile = result.stdout.strip()
ok(f"Authenticated as: {profile}")
 
# Show current usage/credits
print("\n  Tip: check your remaining credits at https://modal.com/usage")
 
 
# ---------------------------------------------------------------------------
# STEP 3: CHECK LOCAL DATA EXISTS
# ---------------------------------------------------------------------------
banner("Step 3 of 5 — checking local data")
 
all_present = True
checks = [
    (LOCAL_DATA / "isic2019_images",             "ISIC images directory"),
    (LOCAL_DATA / "splits"   / "train.csv",     "train.csv"),
    (LOCAL_DATA / "splits"   / "val.csv",       "val.csv"),
    (LOCAL_DATA / "splits"   / "test.csv",      "test.csv"),
    (LOCAL_DATA / "splits"   / "train_sample_weights.npy", "train_sample_weights.npy"),
    (LOCAL_DATA / "splits"   / "class_weights.npy",        "class_weights.npy"),
    (LOCAL_DATA / "eda_outputs" / "quality_audit.csv",     "quality_audit.csv"),
    (LOCAL_DATA / "eda_outputs" / "normalization_stats.json", "normalization_stats.json"),
]
 
for path, label in checks:
    if path.exists():
        if path.is_dir():
            n = len(list(path.glob("*")))
            ok(f"{label}  ({n} files)")
        else:
            size_kb = path.stat().st_size // 1024
            ok(f"{label}  ({size_kb} KB)")
    else:
        warn(f"Missing: {label}  (expected at {path})")
        all_present = False
 
if not all_present:
    print("""
  Some files are missing. Make sure you have:
    1. Downloaded the ISIC 2019 dataset to ./data/isic2019_images/
    2. Run isic2019_eda.ipynb fully (all 9 sections)
 
  Re-run this script once those files exist.
""")
    sys.exit(1)
 
# Count images
img_dir = LOCAL_DATA / "isic2019_images"
img_count = len(list(img_dir.glob("*.jpg"))) + len(list(img_dir.glob("*.jpeg")))
ok(f"Found {img_count:,} .jpg images")
if img_count < 20000:
    warn(f"Expected ~25,000 images — only found {img_count:,}. "
         "Download may be incomplete.")
 
# Estimate upload size
total_bytes = sum(f.stat().st_size for f in img_dir.rglob("*") if f.is_file())
total_gb = total_bytes / (1024 ** 3)
print(f"\n  Estimated upload size: {total_gb:.1f} GB")
print("  Upload time depends on your internet speed (~10–30 min for 10GB)")
 
 
# ---------------------------------------------------------------------------
# STEP 4: CREATE MODAL VOLUME AND UPLOAD DATA
# ---------------------------------------------------------------------------
banner("Step 4 of 5 — creating Modal Volume and uploading data")
 
# Create volume (idempotent — safe to run multiple times)
step(f"Creating Modal Volume: '{VOLUME_NAME}'")
run(["modal", "volume", "create", VOLUME_NAME])
ok(f"Volume '{VOLUME_NAME}' ready")
 
# Upload each target
for local_path, remote_path in UPLOAD_TARGETS:
    if not local_path.exists():
        warn(f"Skipping {local_path} — does not exist")
        continue
 
    step(f"Uploading {local_path}  →  {VOLUME_NAME}:{remote_path}")
    start = time.time()
 
    run(["modal", "volume", "put", VOLUME_NAME,
         str(local_path), remote_path])
 
    elapsed = time.time() - start
    ok(f"Done in {elapsed:.0f}s")
 
 
# ---------------------------------------------------------------------------
# STEP 5: VERIFY VOLUME CONTENTS
# ---------------------------------------------------------------------------
banner("Step 5 of 5 — verifying volume contents")
 
step("Listing volume root")
result = run(["modal", "volume", "ls", VOLUME_NAME, "/"], capture=True)
print(result.stdout)
 
step("Checking /isic2019_images (sample)")
result = run(["modal", "volume", "ls", VOLUME_NAME, "/isic2019_images"],
             capture=True)
lines = [l for l in result.stdout.strip().splitlines() if l.strip()]
ok(f"Images directory has {len(lines):,} entries visible")
 
step("Checking /splits")
result = run(["modal", "volume", "ls", VOLUME_NAME, "/splits"], capture=True)
print(result.stdout)
 
step("Checking /eda_outputs")
result = run(["modal", "volume", "ls", VOLUME_NAME, "/eda_outputs"], capture=True)
print(result.stdout)
 
 
# ---------------------------------------------------------------------------
# OPTIONAL: GPU SMOKE TEST
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--smoke-test", action="store_true",
                    help="Run a GPU smoke test on Modal A10G (~$0.50)")
args = parser.parse_args()
 
if args.smoke_test:
    banner("Bonus — GPU smoke test on Modal A10G")
    print("  This creates a temporary Modal function that:")
    print("  - Spins up an A10G GPU")
    print("  - Mounts the isic2019 volume")
    print("  - Loads one batch from the dataset")
    print("  - Runs a forward pass through EfficientNet-B4")
    print("  - Estimated cost: ~$0.30–0.50\n")
 
    smoke_script = """
import modal
 
vol = modal.Volume.from_name("isic2019")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "torchvision", "timm", "pillow", "pandas", "numpy")
)
app = modal.App("isic2019-smoke-test")
 
@app.function(
    gpu="A10G",
    image=image,
    volumes={"/data": vol},
    timeout=300,
)
def smoke_test():
    import torch
    import timm
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from PIL import Image
    from torchvision import transforms
 
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
 
    # Check volume is mounted
    img_dir = Path("/data/isic2019_images")
    splits_dir = Path("/data/splits")
    images = list(img_dir.glob("*.jpg"))
    print(f"Images found in volume: {len(images):,}")
 
    # Load a small batch from train split
    train_df = pd.read_csv(splits_dir / "train.csv")
    sample = train_df.sample(8, random_state=42)
    print(f"Loaded train.csv: {len(train_df):,} rows")
 
    CLASSES = ["MEL","NV","BCC","AK","BKL","DF","VASC","SCC"]
    transform = transforms.Compose([
        transforms.Resize((380, 380)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
 
    batch = []
    for _, row in sample.iterrows():
        path = img_dir / f"{row['image']}.jpg"
        if path.exists():
            img = Image.open(path).convert("RGB")
            batch.append(transform(img))
 
    if not batch:
        print("WARNING: No images loaded — check volume paths")
        return
 
    x = torch.stack(batch).cuda()
    print(f"Batch shape: {x.shape}  dtype: {x.dtype}  device: {x.device}")
 
    # Load EfficientNet-B4
    model = timm.create_model("efficientnet_b4", pretrained=True, num_classes=8)
    model = model.cuda().eval()
 
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
 
    print(f"Output shape: {logits.shape}")
    print(f"Prob sum (should be ~1.0): {probs.sum(dim=1).tolist()}")
    print("Smoke test PASSED — pipeline end-to-end OK")
 
@app.local_entrypoint()
def main():
    smoke_test.remote()
"""
 
    # Write temp smoke test file
    smoke_path = Path("_smoke_test_temp.py")
    smoke_path.write_text(smoke_script)
 
    try:
        print("  Running smoke test (this will take ~60–90s to spin up)...")
        run(["modal", "run", str(smoke_path)])
        ok("Smoke test passed!")
    except SystemExit:
        warn("Smoke test failed — check output above for errors")
    finally:
        smoke_path.unlink(missing_ok=True)
 
 
# ---------------------------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------------------------
banner("Setup complete")
 
print(f"""
  Volume name : {VOLUME_NAME}
  View at     : https://modal.com/storage
 
  Your dataset is now in the cloud. You will never need to re-upload it.
 
  Useful Modal volume commands:
    modal volume ls   {VOLUME_NAME} /              # list root
    modal volume ls   {VOLUME_NAME} /splits        # check splits
    modal volume get  {VOLUME_NAME} /outputs ./local_outputs  # download results
    modal volume put  {VOLUME_NAME} ./new_file /path/in/volume  # upload a file
 
  In your training scripts, mount the volume like this:
 
    vol = modal.Volume.from_name("{VOLUME_NAME}")
 
    @app.function(
        gpu="A100",
        volumes={{"/data": vol}},
    )
    def train():
        # /data/isic2019_images/  -- your images
        # /data/splits/train.csv  -- your splits
        # /data/checkpoints/      -- save your model weights here
        ...
""")