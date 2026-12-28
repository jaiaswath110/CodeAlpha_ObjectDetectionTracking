"""Real-time Object Detection and SORT Tracking application using OpenCV."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, Tuple

import cv2
import numpy as np

from detector import BaseDetector, create_detector
from tracker import SortTracker, TrackedObject


def _color_for_id(track_id: int) -> Tuple[int, int, int]:
    """Generate a deterministic high-contrast BGR color for each track ID."""
    rng = np.random.default_rng(track_id * 97 + 13)
    color = rng.integers(70, 255, size=3)
    return int(color[0]), int(color[1]), int(color[2])


def annotate_frame(
    frame: np.ndarray,
    tracks: list[TrackedObject],
    detector: BaseDetector,
    trails: Dict[int, Deque[Tuple[int, int]]],
    fps: float,
) -> np.ndarray:
    """Draw bounding boxes, class labels, tracking IDs, motion trails, and FPS."""
    annotated = frame.copy()

    for trk in tracks:
        x1, y1, x2, y2 = map(int, [trk.x1, trk.y1, trk.x2, trk.y2])
        color = _color_for_id(trk.track_id)
        label = f"ID #{trk.track_id} | {detector.class_name(trk.class_id)} {trk.confidence:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        text_y = max(y1 - 8, th + 6)
        cv2.rectangle(annotated, (x1, text_y - th - 6), (x1 + tw + 8, text_y + 4), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        trails[trk.track_id].append((cx, cy))
        pts = list(trails[trk.track_id])
        for i in range(1, len(pts)):
            cv2.line(annotated, pts[i - 1], pts[i], color, 2)

    hud = f"Tracked Objects: {len(tracks)} | FPS: {fps:.1f}"
    cv2.rectangle(annotated, (10, 10), (340, 42), (20, 20, 20), -1)
    cv2.putText(annotated, hud, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 170), 2)
    return annotated


def create_demo_video(output_path: Path, num_frames: int = 90) -> Path:
    """Create a synthetic moving-shapes video file for testing without a webcam."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 640, 360
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, 24.0, (width, height))

    for idx in range(num_frames):
        frame = np.full((height, width, 3), 240, dtype=np.uint8)
        x1 = 40 + idx * 5
        cv2.rectangle(frame, (x1, 100), (x1 + 70, 210), (30, 80, 200), -1)
        x2 = 540 - idx * 4
        cv2.circle(frame, (x2, 240), 36, (40, 160, 60), -1)
        writer.write(frame)

    writer.release()
    return output_path


def run_tracking(
    source: str | int = 0,
    backend: str = "yolo",
    weights: str = "yolov8n.pt",
    conf_threshold: float = 0.35,
    output_path: Path | None = None,
    display: bool = True,
) -> int:
    """Run real-time detection + SORT tracking loop on webcam or video file."""
    detector = create_detector(backend=backend, conf_threshold=conf_threshold, weights=weights)
    tracker = SortTracker(max_age=20, min_hits=2, iou_threshold=0.3)
    trails: Dict[int, Deque[Tuple[int, int]]] = defaultdict(lambda: deque(maxlen=25))

    cap_source = int(source) if isinstance(source, str) and source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    writer = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 24.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps_in, (w, h))

    frames_processed = 0
    prev_time = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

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

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            annotated = annotate_frame(frame, tracks, detector, trails, fps)
            frames_processed += 1

            if writer is not None:
                writer.write(annotated)

            if display:
                cv2.imshow("CodeAlpha - Object Detection & SORT Tracking", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()

    return frames_processed


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Real-time Object Detection and SORT Tracking")
    parser.add_argument("--source", default="0", help="Webcam index (0) or path to video file.")
    parser.add_argument("--model", choices=["yolo", "fasterrcnn"], default="yolo")
    parser.add_argument("--weights", default="yolov8n.pt", help="YOLO weights path or model name.")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save annotated MP4.")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV GUI window.")
    parser.add_argument("--demo", action="store_true", help="Generate and run on a synthetic demo video.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    src = args.source
    if args.demo:
        demo_path = Path(__file__).resolve().parent / "outputs" / "demo_input.mp4"
        src = str(create_demo_video(demo_path))

    total = run_tracking(
        source=src,
        backend=args.model,
        weights=args.weights,
        conf_threshold=args.conf,
        output_path=args.output,
        display=not args.no_display,
    )
    print(f"Processed {total} frames.")
