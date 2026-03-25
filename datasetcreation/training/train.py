"""
YOLOv5 Training Script
Trains on the prepared dataset using data.yaml
and saves best.pt to the models/ folder.
"""

import os
import sys
import glob
import shutil
import subprocess

# Fix Windows encoding issues with UTF-8
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_YAML  = os.path.join(BASE_DIR, "data.yaml")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RUNS_DIR   = os.path.join(BASE_DIR, "training", "runs")

# Pre-trained weights (from the detection app)
PRETRAINED = os.path.join(os.path.dirname(BASE_DIR), "model", "yolov5s.pt")

# YOLOv5 cached repo
YOLOV5_CACHE = None
_cache_root = os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub")
if os.path.isdir(_cache_root):
    for d in os.listdir(_cache_root):
        if "yolov5" in d.lower():
            YOLOV5_CACHE = os.path.join(_cache_root, d)
            break


def ensure_val_not_empty():
    """
    YOLOv5 requires at least 1 image in val.
    If val is empty, copy ONE image+label from train into val as a fallback.
    """
    images_train = os.path.join(BASE_DIR, "images", "train")
    images_val   = os.path.join(BASE_DIR, "images", "val")
    labels_train = os.path.join(BASE_DIR, "labels", "train")
    labels_val   = os.path.join(BASE_DIR, "labels", "val")

    os.makedirs(images_val, exist_ok=True)
    os.makedirs(labels_val, exist_ok=True)

    val_imgs = [f for f in os.listdir(images_val)
                if "." in f and f.rsplit(".", 1)[1].lower() in {"png","jpg","jpeg","bmp","webp"}]

    if val_imgs:
        return  # val already has images

    # Find first train image that has a label
    train_imgs = [f for f in os.listdir(images_train)
                  if "." in f and f.rsplit(".", 1)[1].lower() in {"png","jpg","jpeg","bmp","webp"}]

    for img in train_imgs:
        lbl = os.path.splitext(img)[0] + ".txt"
        lbl_path = os.path.join(labels_train, lbl)
        if os.path.exists(lbl_path):
            # Copy (not move) one image + label into val
            shutil.copy2(os.path.join(images_train, img), os.path.join(images_val, img))
            shutil.copy2(lbl_path, os.path.join(labels_val, lbl))
            print(f"[INFO] Val was empty - copied '{img}' from train into val as fallback.")
            return

    print("[WARNING] No labeled images in train to copy into val.")


def main():
    # -- Validate --
    if not os.path.exists(DATA_YAML):
        print("ERROR: data.yaml not found. Run 'Prepare Dataset' first.")
        sys.exit(1)

    if YOLOV5_CACHE is None or not os.path.isdir(YOLOV5_CACHE):
        print("ERROR: YOLOv5 repo not found in torch hub cache.")
        print("       Run the object detection app once to cache it.")
        sys.exit(1)

    train_py = os.path.join(YOLOV5_CACHE, "train.py")
    if not os.path.exists(train_py):
        print(f"ERROR: train.py not found at {train_py}")
        sys.exit(1)

    # Ensure val folder is not empty (YOLOv5 requirement)
    ensure_val_not_empty()

    weights = PRETRAINED if os.path.exists(PRETRAINED) else "yolov5s.pt"

    # -- Build command --
    cmd = [
        sys.executable, train_py,
        "--img",        "640",
        "--batch",      "8",
        "--epochs",     "50",
        "--data",       DATA_YAML,
        "--weights",    weights,
        "--project",    RUNS_DIR,
        "--name",       "train",
        "--exist-ok",
        "--cache",
    ]

    print("=" * 60)
    print("  YOLOv5 Training")
    print("=" * 60)
    print(f"  Data     : {DATA_YAML}")
    print(f"  Weights  : {weights}")
    print(f"  Epochs   : 50")
    print(f"  Img Size : 640")
    print(f"  Batch    : 8")
    print(f"  Output   : {RUNS_DIR}")
    print("=" * 60)
    print()

    # -- Run training --
    proc = subprocess.Popen(
        cmd,
        stdout=sys.stdout,
        stderr=sys.stderr,
        cwd=YOLOV5_CACHE,
    )
    proc.wait()

    if proc.returncode != 0:
        print(f"\n[FAIL] Training exited with code {proc.returncode}")
        sys.exit(proc.returncode)

    # -- Copy best.pt --
    best_candidates = glob.glob(
        os.path.join(RUNS_DIR, "**", "weights", "best.pt"), recursive=True
    )
    if best_candidates:
        src = best_candidates[-1]  # latest
        dst = os.path.join(MODELS_DIR, "best.pt")
        os.makedirs(MODELS_DIR, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"\n[OK] best.pt saved to: {dst}")
        print(f"     File size: {os.path.getsize(dst) / 1024 / 1024:.1f} MB")
    else:
        # Try last.pt as fallback
        last_candidates = glob.glob(
            os.path.join(RUNS_DIR, "**", "weights", "last.pt"), recursive=True
        )
        if last_candidates:
            src = last_candidates[-1]
            dst = os.path.join(MODELS_DIR, "best.pt")
            shutil.copy2(src, dst)
            print(f"\n[WARN] best.pt not found, using last.pt instead.")
            print(f"       Saved to: {dst}")
        else:
            print("\n[FAIL] No trained weights found after training.")


if __name__ == "__main__":
    main()
