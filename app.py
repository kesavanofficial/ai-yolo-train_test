"""
Flask + YOLOv5 Object Detection Web Application
Loads yolov5s.pt via torch.hub for inference.
"""

import os
import cv2
import torch
import numpy as np
from flask import (
    Flask, render_template, request, jsonify,
    Response, send_file, url_for
)
from werkzeug.utils import secure_filename

# ---------------------------------------------------------------------------
# App Configuration
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB max upload

ALLOWED_IMAGE_EXT = {"png", "jpg", "jpeg", "bmp", "webp"}
ALLOWED_VIDEO_EXT = {"mp4", "avi", "mov", "mkv", "wmv"}

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# ---------------------------------------------------------------------------
# Load YOLOv5 Model via torch.hub (local cache)
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "yolov5s.pt")
print(f"[INFO] Loading YOLOv5 model from {MODEL_PATH} ...")
model = torch.hub.load("ultralytics/yolov5", "custom", path=MODEL_PATH, force_reload=False)
model.conf = 0.8   # confidence threshold (80%)
model.iou = 0.45   # NMS IoU threshold
print(f"[INFO] Model loaded successfully.  Classes: {len(model.names)}")

# ---------------------------------------------------------------------------
# Global State
# ---------------------------------------------------------------------------
detection_active = False
current_upload = {"filename": None, "type": None}


def allowed_file(filename, allowed_ext):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_ext


# ---------------------------------------------------------------------------
# Routes — Pages
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Routes — File Uploads
# ---------------------------------------------------------------------------
@app.route("/upload_image", methods=["POST"])
def upload_image():
    if "file" not in request.files:
        return jsonify({"error": "No file part in the request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename, ALLOWED_IMAGE_EXT):
        return jsonify({"error": f"Invalid image format. Allowed: {', '.join(ALLOWED_IMAGE_EXT)}"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    current_upload["filename"] = filename
    current_upload["type"] = "image"

    return jsonify({
        "success": True,
        "filename": filename,
        "type": "image",
        "url": url_for("uploaded_file", filename=filename),
    })


@app.route("/upload_video", methods=["POST"])
def upload_video():
    if "file" not in request.files:
        return jsonify({"error": "No file part in the request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename, ALLOWED_VIDEO_EXT):
        return jsonify({"error": f"Invalid video format. Allowed: {', '.join(ALLOWED_VIDEO_EXT)}"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    current_upload["filename"] = filename
    current_upload["type"] = "video"

    return jsonify({
        "success": True,
        "filename": filename,
        "type": "video",
        "url": url_for("uploaded_file", filename=filename),
    })


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    """Serve a raw uploaded file (for preview before detection)."""
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "File not found"}), 404
    return send_file(filepath)


# ---------------------------------------------------------------------------
# Routes — Detection Control
# ---------------------------------------------------------------------------
@app.route("/start_detection", methods=["POST"])
def start_detection():
    global detection_active
    detection_active = True
    return jsonify({"success": True, "detection_active": True})


@app.route("/stop_detection", methods=["POST"])
def stop_detection():
    global detection_active
    detection_active = False
    return jsonify({"success": True, "detection_active": False})


# ---------------------------------------------------------------------------
# Routes — Detection Outputs
# ---------------------------------------------------------------------------
@app.route("/detect_image/<filename>")
def detect_image(filename):
    """Run YOLO on an uploaded image and return annotated JPEG."""
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "File not found"}), 404

    # Read image with OpenCV then convert BGR→RGB for YOLOv5
    img_bgr = cv2.imread(filepath)
    if img_bgr is None:
        return jsonify({"error": "Unable to read image"}), 400

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = model(img_rgb)

    # Render annotated frame (returns RGB numpy array)
    annotated_rgb = np.squeeze(results.render())
    annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)

    # Encode to JPEG
    _, buffer = cv2.imencode(".jpg", annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return Response(buffer.tobytes(), mimetype="image/jpeg")


def generate_video_frames(filepath):
    """Generator that yields MJPEG frames with YOLO detections (loops)."""
    global detection_active

    while detection_active:
        cap = cv2.VideoCapture(filepath)
        if not cap.isOpened():
            break

        while detection_active:
            ret, frame_bgr = cap.read()
            if not ret:
                break  # end of video → will loop

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            results = model(frame_rgb)
            annotated_rgb = np.squeeze(results.render())
            annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)

            _, buffer = cv2.imencode(".jpg", annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_bytes = buffer.tobytes()

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )

        cap.release()
        # Loop back to the start if detection is still active


@app.route("/video_feed/<filename>")
def video_feed(filename):
    """Stream MJPEG video with YOLO detections."""
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "File not found"}), 404

    return Response(
        generate_video_frames(filepath),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
