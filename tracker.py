"""SORT (Simple Online and Realtime Tracking) with Kalman Filter & Hungarian matching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_batch(bb_test: np.ndarray, bb_gt: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two sets of [x1, y1, x2, y2] boxes."""
    if len(bb_test) == 0 or len(bb_gt) == 0:
        return np.zeros((len(bb_test), len(bb_gt)), dtype=np.float32)

    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    intersection = w * h

    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])
    union = area_test + area_gt - intersection
    return np.where(union > 0, intersection / union, 0.0)


def _bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [cx, cy, area, aspect_ratio]."""
    w = max(1e-6, bbox[2] - bbox[0])
    h = max(1e-6, bbox[3] - bbox[1])
    cx = bbox[0] + w / 2.0
    cy = bbox[1] + h / 2.0
    s = w * h
    r = w / h
    return np.array([[cx], [cy], [s], [r]], dtype=np.float64)


def _z_to_bbox(x: np.ndarray) -> np.ndarray:
    """Convert Kalman state [cx, cy, s, r, ...] back to [x1, y1, x2, y2]."""
    s = max(1e-6, float(x[2, 0]))
    r = max(1e-6, float(x[3, 0]))
    w = np.sqrt(s * r)
    h = s / w
    cx = float(x[0, 0])
    cy = float(x[1, 0])
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=np.float64)


class KalmanBoxTracker:
    """Tracks a single bounding box using a constant-velocity Kalman filter."""

    _count = 0

    def __init__(self, bbox: np.ndarray, class_id: int = 0, confidence: float = 1.0) -> None:
        KalmanBoxTracker._count += 1
        self.id = KalmanBoxTracker._count
        self.class_id = int(class_id)
        self.confidence = float(confidence)

        # State vector: [cx, cy, s, r, vx, vy, vs]
        self.x = np.zeros((7, 1), dtype=np.float64)
        self.x[:4] = _bbox_to_z(bbox)

        self.F = np.eye(7, dtype=np.float64)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0
        self.F[2, 6] = 1.0

        self.H = np.zeros((4, 7), dtype=np.float64)
        self.H[:4, :4] = np.eye(4, dtype=np.float64)

        self.P = np.eye(7, dtype=np.float64) * 10.0
        self.P[4:, 4:] *= 100.0

        self.R = np.eye(4, dtype=np.float64)
        self.R[2:, 2:] *= 10.0

        self.Q = np.eye(7, dtype=np.float64) * 0.01
        self.Q[4:, 4:] *= 0.01
        self.Q[6, 6] *= 0.01

        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 0

    def predict(self) -> np.ndarray:
        """Advance state one time step and return predicted [x1, y1, x2, y2]."""
        if self.x[6, 0] + self.x[2, 0] <= 0:
            self.x[6, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return _z_to_bbox(self.x)

    def update(self, bbox: np.ndarray, class_id: int = 0, confidence: float = 1.0) -> None:
        """Update Kalman filter state with matched detection."""
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.class_id = int(class_id)
        self.confidence = float(confidence)

        z = _bbox_to_z(bbox)
        y = z - self.H @ self.x
        s = self.H @ self.P @ self.H.T + self.R
        k = self.P @ self.H.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        identity = np.eye(7, dtype=np.float64)
        self.P = (identity - k @ self.H) @ self.P

    def get_state(self) -> np.ndarray:
        """Return current [x1, y1, x2, y2] estimate."""
        return _z_to_bbox(self.x)


@dataclass(frozen=True)
class TrackedObject:
    """Output representation of an actively tracked object."""

    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int
    confidence: float


def associate_detections_to_trackers(
    detections: np.ndarray,
    trackers: np.ndarray,
    iou_threshold: float = 0.3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match detections to predicted tracker boxes using the Hungarian algorithm."""
    if len(trackers) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(len(detections), dtype=int),
            np.empty((0,), dtype=int),
        )
    if len(detections) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.empty((0,), dtype=int),
            np.arange(len(trackers), dtype=int),
        )

    iou_matrix = iou_batch(detections, trackers)
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)

    matches: List[List[int]] = []
    unmatched_detections = set(range(len(detections)))
    unmatched_trackers = set(range(len(trackers)))

    for r, c in zip(row_ind, col_ind):
        if iou_matrix[r, c] >= iou_threshold:
            matches.append([int(r), int(c)])
            unmatched_detections.discard(int(r))
            unmatched_trackers.discard(int(c))

    matched_arr = np.array(matches, dtype=int) if matches else np.empty((0, 2), dtype=int)
    return (
        matched_arr,
        np.array(sorted(unmatched_detections), dtype=int),
        np.array(sorted(unmatched_trackers), dtype=int),
    )


class SortTracker:
    """Multi-object SORT tracker maintaining persistent IDs across video frames."""

    def __init__(self, max_age: int = 15, min_hits: int = 2, iou_threshold: float = 0.3) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers: List[KalmanBoxTracker] = []
        self.frame_count = 0

    def update(self, detections: np.ndarray) -> List[TrackedObject]:
        """Update tracks with detections of shape (N, 6): [x1, y1, x2, y2, conf, class_id]."""
        self.frame_count += 1
        dets = np.asarray(detections, dtype=np.float64)
        if dets.size == 0:
            dets = np.empty((0, 6), dtype=np.float64)

        predicted_boxes = []
        valid_trackers: List[KalmanBoxTracker] = []
        for trk in self.trackers:
            pos = trk.predict()
            if not np.any(np.isnan(pos)):
                predicted_boxes.append(pos)
                valid_trackers.append(trk)
        self.trackers = valid_trackers

        trk_arr = np.array(predicted_boxes, dtype=np.float64) if predicted_boxes else np.empty((0, 4))
        det_boxes = dets[:, :4] if len(dets) > 0 else np.empty((0, 4))

        matched, unmatched_dets, _ = associate_detections_to_trackers(
            det_boxes, trk_arr, iou_threshold=self.iou_threshold
        )

        for det_idx, trk_idx in matched:
            conf = float(dets[det_idx, 4]) if dets.shape[1] > 4 else 1.0
            cls_id = int(dets[det_idx, 5]) if dets.shape[1] > 5 else 0
            self.trackers[trk_idx].update(dets[det_idx, :4], class_id=cls_id, confidence=conf)

        for det_idx in unmatched_dets:
            conf = float(dets[det_idx, 4]) if dets.shape[1] > 4 else 1.0
            cls_id = int(dets[det_idx, 5]) if dets.shape[1] > 5 else 0
            self.trackers.append(KalmanBoxTracker(dets[det_idx, :4], class_id=cls_id, confidence=conf))

        active_tracks: List[TrackedObject] = []
        remaining: List[KalmanBoxTracker] = []
        for trk in self.trackers:
            if trk.time_since_update <= self.max_age:
                remaining.append(trk)
            if trk.time_since_update == 0 and (
                trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            ):
                box = trk.get_state()
                active_tracks.append(
                    TrackedObject(
                        track_id=trk.id,
                        x1=float(box[0]),
                        y1=float(box[1]),
                        x2=float(box[2]),
                        y2=float(box[3]),
                        class_id=trk.class_id,
                        confidence=trk.confidence,
                    )
                )

        self.trackers = remaining
        return active_tracks
