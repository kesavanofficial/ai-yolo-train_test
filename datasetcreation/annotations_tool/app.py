"""
YOLOv5 Dataset Annotation Tool — Flask Backend
Handles image upload, annotation saving, dataset splitting, and training.
"""

import os
import sys
import json
import shutil
import random
import threading
import subprocess
from flask import (
    Flask, render_template, request, jsonify, send_file
)
from werkzeug.utils import secure_filename

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_TRAIN = os.path.join(BASE_DIR, "images", "train")
IMAGES_VAL   = os.path.join(BASE_DIR, "images", "val")
LABELS_TRAIN = os.path.join(BASE_DIR, "labels", "train")
LABELS_VAL   = os.path.join(BASE_DIR, "labels", "val")
MODELS_DIR   = os.path.join(BASE_DIR, "models")
DATA_YAML    = os.path.join(BASE_DIR, "data.yaml")
CLASSES_FILE = os.path.join(BASE_DIR, "classes.json")

for d in [IMAGES_TRAIN, IMAGES_VAL, LABELS_TRAIN, LABELS_VAL, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp", "webp"}


def allowed_file(name):
    return "." in name and name.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# ---------------------------------------------------------------------------
# Persistent class list
# ---------------------------------------------------------------------------
def load_classes():
    if os.path.exists(CLASSES_FILE):
        with open(CLASSES_FILE) as f:
            return json.load(f)
    return []


def save_classes(cls_list):
    with open(CLASSES_FILE, "w") as f:
        json.dump(cls_list, f)


classes = load_classes()

# ---------------------------------------------------------------------------
# Training state
# ---------------------------------------------------------------------------
train_state = {
    "running": False,
    "log": [],
    "finished": False,
    "error": None,
}


# ===================================================================
# ROUTES
# ===================================================================

@app.route("/")
def index():
    return render_template("index.html")


# ---------- Upload ----------
@app.route("/upload", methods=["POST"])
def upload():
    files = request.files.getlist("files")
    saved = []
    for f in files:
        if f and f.filename and allowed_file(f.filename):
            name = secure_filename(f.filename)
            f.save(os.path.join(IMAGES_TRAIN, name))
            saved.append(name)
    if not saved:
        return jsonify({"error": "No valid image files uploaded"}), 400
    return jsonify({"success": True, "files": saved, "count": len(saved)})


# ---------- Image list & serve ----------
@app.route("/images")
def list_images():
    imgs = sorted(
        f for f in os.listdir(IMAGES_TRAIN) if allowed_file(f)
    )
    return jsonify({"images": imgs, "count": len(imgs)})


@app.route("/image/<filename>")
def get_image(filename):
    path = os.path.join(IMAGES_TRAIN, filename)
    if not os.path.exists(path):
        return jsonify({"error": "Not found"}), 404
    return send_file(path)


# ---------- Classes ----------
@app.route("/classes")
def get_classes():
    return jsonify({"classes": classes})


@app.route("/add_class", methods=["POST"])
def add_class():
    name = request.json.get("name", "").strip()
    if not name:
        return jsonify({"error": "Empty class name"}), 400
    if name not in classes:
        classes.append(name)
        save_classes(classes)
    return jsonify({"classes": classes})


@app.route("/delete_class", methods=["POST"])
def delete_class():
    name = request.json.get("name", "").strip()
    if name in classes:
        classes.remove(name)
        save_classes(classes)
    return jsonify({"classes": classes})


# ---------- Annotations ----------
@app.route("/save_annotation", methods=["POST"])
def save_annotation():
    data = request.json
    filename = data.get("filename")
    boxes = data.get("boxes", [])

    if not filename:
        return jsonify({"error": "No filename"}), 400

    # Ensure all class names exist
    for box in boxes:
        cn = box["class_name"]
        if cn not in classes:
            classes.append(cn)
    save_classes(classes)

    # Write YOLO format label file
    label_name = os.path.splitext(filename)[0] + ".txt"
    label_path = os.path.join(LABELS_TRAIN, label_name)

    with open(label_path, "w") as f:
        for box in boxes:
            cid = classes.index(box["class_name"])
            f.write(
                f"{cid} {box['x_center']:.6f} {box['y_center']:.6f} "
                f"{box['width']:.6f} {box['height']:.6f}\n"
            )

    return jsonify({"success": True, "label_file": label_name, "box_count": len(boxes)})


@app.route("/annotations/<filename>")
def get_annotations(filename):
    label_name = os.path.splitext(filename)[0] + ".txt"
    label_path = os.path.join(LABELS_TRAIN, label_name)

    if not os.path.exists(label_path):
        return jsonify({"boxes": []})

    boxes = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cid = int(parts[0])
                cn = classes[cid] if cid < len(classes) else f"class_{cid}"
                boxes.append({
                    "class_name": cn,
                    "x_center": float(parts[1]),
                    "y_center": float(parts[2]),
                    "width": float(parts[3]),
                    "height": float(parts[4]),
                })
    return jsonify({"boxes": boxes})


# ---------- Dataset preparation ----------
@app.route("/prepare_dataset", methods=["POST"])
def prepare_dataset():
    split_ratio = request.json.get("split", 0.8) if request.json else 0.8

    # 1. Move everything from val back to train (fresh start)
    for folder_pair in [(IMAGES_VAL, IMAGES_TRAIN), (LABELS_VAL, LABELS_TRAIN)]:
        src_dir, dst_dir = folder_pair
        for f in os.listdir(src_dir):
            shutil.move(os.path.join(src_dir, f), os.path.join(dst_dir, f))

    # 2. Collect annotated images (have a .txt label file)
    all_images = [f for f in os.listdir(IMAGES_TRAIN) if allowed_file(f)]
    annotated = []
    unannotated = []
    for img in all_images:
        lbl = os.path.splitext(img)[0] + ".txt"
        if os.path.exists(os.path.join(LABELS_TRAIN, lbl)):
            annotated.append(img)
        else:
            unannotated.append(img)

    if not annotated:
        return jsonify({"error": "No annotated images found. Annotate at least a few images first."}), 400

    # 3. Shuffle and split
    random.shuffle(annotated)
    split_idx = max(1, int(len(annotated) * split_ratio))
    train_imgs = annotated[:split_idx]
    val_imgs = annotated[split_idx:]

    # 4. Move val portion
    for img in val_imgs:
        shutil.move(
            os.path.join(IMAGES_TRAIN, img),
            os.path.join(IMAGES_VAL, img),
        )
        lbl = os.path.splitext(img)[0] + ".txt"
        src_lbl = os.path.join(LABELS_TRAIN, lbl)
        if os.path.exists(src_lbl):
            shutil.move(src_lbl, os.path.join(LABELS_VAL, lbl))

    # 5. If val is still empty (too few images), COPY one from train
    val_has_images = any(allowed_file(f) for f in os.listdir(IMAGES_VAL))
    if not val_has_images and train_imgs:
        fallback = train_imgs[0]
        shutil.copy2(
            os.path.join(IMAGES_TRAIN, fallback),
            os.path.join(IMAGES_VAL, fallback),
        )
        lbl = os.path.splitext(fallback)[0] + ".txt"
        src_lbl = os.path.join(LABELS_TRAIN, lbl)
        if os.path.exists(src_lbl):
            shutil.copy2(src_lbl, os.path.join(LABELS_VAL, lbl))
        val_imgs = [fallback]

    # 6. Generate data.yaml
    yaml_text = (
        f"train: {IMAGES_TRAIN}\n"
        f"val: {IMAGES_VAL}\n"
        f"\nnc: {len(classes)}\n"
        f"names: {classes}\n"
    )
    with open(DATA_YAML, "w") as f:
        f.write(yaml_text)

    return jsonify({
        "success": True,
        "train_count": len(train_imgs),
        "val_count": len(val_imgs),
        "unannotated": len(unannotated),
        "classes": classes,
        "nc": len(classes),
    })


# ---------- Dataset stats ----------
@app.route("/stats")
def stats():
    train_imgs = len([f for f in os.listdir(IMAGES_TRAIN) if allowed_file(f)])
    val_imgs = len([f for f in os.listdir(IMAGES_VAL) if allowed_file(f)])
    train_lbls = len([f for f in os.listdir(LABELS_TRAIN) if f.endswith(".txt")])
    val_lbls = len([f for f in os.listdir(LABELS_VAL) if f.endswith(".txt")])
    yaml_exists = os.path.exists(DATA_YAML)
    best_exists = os.path.exists(os.path.join(MODELS_DIR, "best.pt"))
    return jsonify({
        "train_images": train_imgs,
        "val_images": val_imgs,
        "train_labels": train_lbls,
        "val_labels": val_lbls,
        "classes": classes,
        "yaml_ready": yaml_exists,
        "model_ready": best_exists,
    })


# ---------- Training ----------
@app.route("/start_training", methods=["POST"])
def start_training():
    if train_state["running"]:
        return jsonify({"error": "Training already running"}), 400
    if not os.path.exists(DATA_YAML):
        return jsonify({"error": "data.yaml not found. Prepare dataset first."}), 400

    train_state["running"] = True
    train_state["log"] = []
    train_state["finished"] = False
    train_state["error"] = None

    t = threading.Thread(target=_run_training, daemon=True)
    t.start()
    return jsonify({"success": True})


@app.route("/training_status")
def training_status():
    return jsonify(train_state)


def _run_training():
    try:
        script = os.path.join(BASE_DIR, "training", "train.py")
        proc = subprocess.Popen(
            [sys.executable, script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=BASE_DIR,
        )
        for line in proc.stdout:
            stripped = line.strip()
            if stripped:
                train_state["log"].append(stripped)
                # Keep only last 200 lines
                if len(train_state["log"]) > 200:
                    train_state["log"] = train_state["log"][-200:]

        proc.wait()
        if proc.returncode != 0:
            train_state["error"] = "Training process exited with errors."
        else:
            train_state["error"] = None
        train_state["finished"] = True
    except Exception as e:
        train_state["error"] = str(e)
        train_state["finished"] = True
    finally:
        train_state["running"] = False


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"[INFO] Dataset root : {BASE_DIR}")
    print(f"[INFO] Annotation Tool running on http://127.0.0.1:5001")
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
