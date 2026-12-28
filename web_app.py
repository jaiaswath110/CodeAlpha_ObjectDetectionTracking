"""Flask web interface for CodeAlpha Task 4: Object Detection and SORT Tracking."""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

from detector import create_detector
from main import annotate_frame, run_tracking
from tracker import KalmanBoxTracker, SortTracker

BASE_DIR = Path(__file__).resolve().parent
_DETECTOR_CACHE: Dict[str, object] = {}


def _get_detector(backend: str, conf: float):
    key = f"{backend}:{conf:.2f}"
    if key not in _DETECTOR_CACHE:
        _DETECTOR_CACHE[key] = create_detector(backend=backend, conf_threshold=conf)
    return _DETECTOR_CACHE[key]


def create_app() -> Flask:
    """Create and configure the Task 4 Object Detection & Tracking web app."""
    app = Flask(__name__, root_path=str(BASE_DIR))
    outputs_dir = BASE_DIR / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    @app.route("/", methods=["GET"])
    def index():
        return render_template(
            "index.html",
            has_preview=(outputs_dir / "tracked_preview.png").exists(),
            has_video=(outputs_dir / "tracked_demo.mp4").exists(),
            cache_bust=int(time.time()),
        )

    @app.route("/outputs/<path:filename>", methods=["GET"])
    def serve_output(filename: str):
        return send_from_directory(outputs_dir, filename)

    @app.route("/api/detect-image", methods=["POST"])
    def api_detect_image():
        backend = request.form.get("model", "yolo")
        conf = float(request.form.get("conf", "0.35"))
        use_sample = request.form.get("use_sample") == "true"

        if use_sample:
            import ultralytics
            sample_path = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
            frame = cv2.imread(str(sample_path))
        else:
            upload = request.files.get("file")
            if upload is None or not upload.filename:
                return jsonify({"error": "Please upload an image file or click Sample Detection."}), 400
            raw = np.frombuffer(upload.read(), dtype=np.uint8)
            frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Could not decode image."}), 400

        detector = _get_detector(backend, conf)
        KalmanBoxTracker._count = 0
        tracker = SortTracker(max_age=10, min_hits=1, iou_threshold=0.3)
        trails = defaultdict(lambda: deque(maxlen=15))

        t0 = time.perf_counter()
        detections = detector.detect(frame)
        det_array = (
            np.array(
                [[d.x1, d.y1, d.x2, d.y2, d.confidence, d.class_id] for d in detections],
                dtype=np.float64,
            )
            if detections
            else np.empty((0, 6), dtype=np.float64)
        )
        tracks = tracker.update(det_array)
        fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
        annotated = annotate_frame(frame, tracks, detector, trails, fps)

        out_path = outputs_dir / "web_annotated.png"
        cv2.imwrite(str(out_path), annotated)

        items = [
            {
                "track_id": t.track_id,
                "label": detector.class_name(t.class_id),
                "confidence": round(t.confidence, 3),
            }
            for t in tracks
        ]
        stamp = int(time.time() * 1000)
        return jsonify(
            {
                "image_url": f"outputs/web_annotated.png?v={stamp}",
                "objects": items,
                "count": len(items),
            }
        )

    @app.route("/api/track-sample-video", methods=["POST"])
    def api_track_sample_video():
        import ultralytics

        payload = request.get_json(silent=True) or {}
        backend = payload.get("model", "yolo")
        conf = float(payload.get("conf", 0.35))

        asset = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
        img = cv2.imread(str(asset))
        h, w = img.shape[:2]
        sample_vid = outputs_dir / "sample_input.mp4"
        writer = cv2.VideoWriter(str(sample_vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w - 60, h))
        for i in range(25):
            writer.write(img[:, i * 2 : i * 2 + w - 60])
        writer.release()

        out_vid = outputs_dir / "tracked_demo.mp4"
        frames = run_tracking(
            source=str(sample_vid),
            backend=backend,
            conf_threshold=conf,
            output_path=out_vid,
            display=False,
        )

        cap = cv2.VideoCapture(str(out_vid))
        for _ in range(12):
            cap.read()
        ok, preview = cap.read()
        cap.release()
        if ok and preview is not None:
            cv2.imwrite(str(outputs_dir / "tracked_preview.png"), preview)

        stamp = int(time.time() * 1000)
        return jsonify(
            {
                "frames": frames,
                "preview_url": f"outputs/tracked_preview.png?v={stamp}",
                "video_url": f"outputs/tracked_demo.mp4?v={stamp}",
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5004"))
    app.run(host=host, port=port, debug=False)
