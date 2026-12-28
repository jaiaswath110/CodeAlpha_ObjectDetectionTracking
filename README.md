# CodeAlpha — Task 4: Object Detection and Tracking

A real-time **Object Detection & Multi-Object Tracking** system built with **OpenCV**, pre-trained **YOLOv8** or **Faster R-CNN**, and a custom **SORT (Kalman Filter + Hungarian Algorithm)** tracker.

## Features
- **Video Input**: Supports live webcam (`--source 0`), local video files (`--source path/to/video.mp4`), or synthetic demo video (`--demo`).
- **Pre-trained Detectors (`detector.py`)**:
  - **YOLOv8** (`--model yolo`, default `yolov8n.pt`)
  - **Faster R-CNN** (`--model fasterrcnn`, Torchvision `fasterrcnn_resnet50_fpn_v2`)
- **SORT Multi-Object Tracking (`tracker.py`)**: Constant-velocity Kalman Filter state estimation paired with IoU Hungarian linear assignment for persistent tracking IDs across frames.
- **Real-Time Visualization (`main.py`)**: Draws color-coded bounding boxes, class labels, confidence scores, tracking IDs, motion trails, and live FPS.

## Setup & Run

```bash
pip install -r requirements.txt

# Webcam tracking with YOLOv8
python main.py --source 0 --model yolo

# Video file tracking and save annotated output
python main.py --source sample.mp4 --output outputs/tracked.mp4

# Faster R-CNN backend
python main.py --source sample.mp4 --model fasterrcnn
```

Press `q` or `Esc` to exit the live display window.

## Run Tests
```bash
pytest -v
```
