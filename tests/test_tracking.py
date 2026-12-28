"""Unit tests for SORT Kalman tracking, Hungarian association, and OpenCV annotation."""

from collections import defaultdict, deque

import numpy as np

from detector import BaseDetector, Detection
from main import annotate_frame
from tracker import KalmanBoxTracker, SortTracker, iou_batch


class DummyDetector(BaseDetector):
    def detect(self, frame):
        return [Detection(10, 10, 60, 60, 0.95, 0, "person")]

    def class_name(self, class_id: int) -> str:
        return "person" if class_id == 0 else "object"


def test_iou_batch_exact_and_disjoint():
    box_a = np.array([[0, 0, 10, 10]], dtype=np.float32)
    box_b = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    iou = iou_batch(box_a, box_b)
    assert np.isclose(iou[0, 0], 1.0)
    assert np.isclose(iou[0, 1], 0.0)


def test_sort_tracker_maintains_consistent_ids_across_frames():
    KalmanBoxTracker._count = 0
    tracker = SortTracker(max_age=5, min_hits=1, iou_threshold=0.3)

    det_frame1 = np.array([[100, 100, 160, 180, 0.9, 0], [300, 120, 360, 200, 0.85, 2]])
    tracks1 = tracker.update(det_frame1)
    assert len(tracks1) == 2
    ids_frame1 = {t.class_id: t.track_id for t in tracks1}

    # Slight motion in frame 2
    det_frame2 = np.array([[104, 102, 164, 182, 0.91, 0], [304, 122, 364, 202, 0.87, 2]])
    tracks2 = tracker.update(det_frame2)
    assert len(tracks2) == 2
    ids_frame2 = {t.class_id: t.track_id for t in tracks2}

    assert ids_frame1 == ids_frame2


def test_annotate_frame_renders_boxes_without_error():
    KalmanBoxTracker._count = 0
    tracker = SortTracker(max_age=5, min_hits=1)
    tracks = tracker.update(np.array([[20, 30, 120, 150, 0.92, 0]]))
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    trails = defaultdict(lambda: deque(maxlen=10))

    out = annotate_frame(frame, tracks, DummyDetector(), trails, fps=30.0)
    assert out.shape == frame.shape
    assert np.any(out > 0)
