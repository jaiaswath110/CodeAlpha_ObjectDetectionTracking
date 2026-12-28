"""Pre-trained object detection backends (YOLOv8 and Faster R-CNN)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import cv2
import numpy as np
import torch


COCO_CLASSES: List[str] = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign", "parking meter",
    "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "N/A", "backpack", "umbrella", "N/A", "N/A", "handbag", "tie", "suitcase",
    "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "N/A", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "N/A", "dining table", "N/A", "N/A", "toilet", "N/A", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "N/A", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


@dataclass(frozen=True)
class Detection:
    """Single object detection output."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


class BaseDetector:
    """Common interface for pre-trained object detectors."""

    def detect(self, frame: np.ndarray) -> List[Detection]:
        raise NotImplementedError

    def class_name(self, class_id: int) -> str:
        raise NotImplementedError


class YOLODetector(BaseDetector):
    """Pre-trained Ultralytics YOLOv8 detector."""

    def __init__(self, weights: str = "yolov8n.pt", conf_threshold: float = 0.35) -> None:
        from ultralytics import YOLO

        self.conf_threshold = conf_threshold
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = YOLO(weights)
        self.names: Dict[int, str] = self.model.names

    def class_name(self, class_id: int) -> str:
        return str(self.names.get(class_id, f"class_{class_id}"))

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )
        detections: List[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(xyxy, confs, classes):
            detections.append(
                Detection(
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                    confidence=float(conf),
                    class_id=int(cls_id),
                    class_name=self.class_name(int(cls_id)),
                )
            )
        return detections


class FasterRCNNDetector(BaseDetector):
    """Pre-trained Torchvision Faster R-CNN (ResNet50-FPN v2) detector."""

    def __init__(self, conf_threshold: float = 0.5) -> None:
        from torchvision.models.detection import (
            FasterRCNN_ResNet50_FPN_V2_Weights,
            fasterrcnn_resnet50_fpn_v2,
        )

        self.conf_threshold = conf_threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = fasterrcnn_resnet50_fpn_v2(weights=weights).to(self.device)
        self.model.eval()
        self.categories = weights.meta.get("categories", COCO_CLASSES)

    def class_name(self, class_id: int) -> str:
        if 0 <= class_id < len(self.categories):
            return str(self.categories[class_id])
        return f"class_{class_id}"

    def detect(self, frame: np.ndarray) -> List[Detection]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(self.device)
        with torch.no_grad():
            outputs = self.model([tensor])[0]

        boxes = outputs["boxes"].cpu().numpy()
        scores = outputs["scores"].cpu().numpy()
        labels = outputs["labels"].cpu().numpy().astype(int)

        detections: List[Detection] = []
        for box, score, cls_id in zip(boxes, scores, labels):
            if score < self.conf_threshold:
                continue
            detections.append(
                Detection(
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                    confidence=float(score),
                    class_id=int(cls_id),
                    class_name=self.class_name(int(cls_id)),
                )
            )
        return detections


def create_detector(backend: str = "yolo", conf_threshold: float = 0.35, weights: str = "yolov8n.pt") -> BaseDetector:
    """Factory returning the requested object detection backend."""
    normalized = backend.lower().strip()
    if normalized == "yolo":
        return YOLODetector(weights=weights, conf_threshold=conf_threshold)
    if normalized == "fasterrcnn":
        return FasterRCNNDetector(conf_threshold=conf_threshold)
    raise ValueError(f"Unsupported detector backend: '{backend}'. Choose 'yolo' or 'fasterrcnn'.")
