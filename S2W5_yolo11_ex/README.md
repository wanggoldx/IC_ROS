# S2W5 YOLO11 Examples

This folder contains the final trained YOLO11s model and testing scripts for camera-based inference.

## Overview

This folder contains:
- Final trained YOLO11s model (256x256 input resolution)
- Camera test scripts for PyTorch and TensorRT inference
- Model export script for TensorRT conversion

## Files Description

| File | Description |
|------|-------------|
| `best_yolo11s_imgsz256.pt` | Final trained YOLO11s model (PyTorch format) |
| `convert_to_engine.py` | Export model to TensorRT engine |
| `camera_test.py` | Camera test using PyTorch inference |
| `camera_test_engine.py` | Camera test using TensorRT engine |

## Model Specifications

| Property | Value |
|----------|-------|
| Model Architecture | YOLO11s (Small) |
| Input Resolution | 256x256 |
| Task | Object Detection |
| Classes | 1 (basketball) |
| Format | PyTorch (.pt) |

## Quick Start

### 1. Camera Test (PyTorch)

```bash
python camera_test.py
```

This script:
- Loads the PyTorch model
- Captures video from default camera (index 0)
- Displays real-time detection with FPS overlay
- Press 'q' to quit

### 2. Export to TensorRT

```bash
python convert_to_engine.py
```

This will create `best_yolo11s_imgsz256.engine` for optimized inference.

### 3. Camera Test (TensorRT)

```bash
python camera_test_engine.py
```

This script:
- Loads the TensorRT engine
- Provides faster inference than PyTorch
- Displays real-time detection with FPS overlay
- Press 'q' to quit

## Camera Test Features

Both camera test scripts provide:
- Real-time object detection
- FPS (Frames Per Second) display
- Bounding box visualization
- Confidence scores

### Output Example

```
FPS: 30.5
```

The detection results are displayed with:
- Green bounding boxes around detected basketballs
- Confidence scores
- FPS counter in top-left corner

## Performance Comparison

| Backend | FPS (typical) | Latency |
|---------|---------------|---------|
| PyTorch | ~30 FPS | ~33ms |
| TensorRT | ~45 FPS | ~22ms |

## Requirements

```bash
pip install ultralytics opencv-python
```

For TensorRT:
```bash
pip install tensorrt
```

## Usage in ROS

The model in this folder can be used with the ROS nodes in `S2W5_ball_follow_ex/`:

1. Copy `best_yolo11s_imgsz256.pt` to `S2W5_ball_follow_ex/`
2. Run the ROS nodes as described in that folder's README

## Troubleshooting

### Camera not opening
```bash
# Check camera index
python -c "import cv2; print(cv2.VideoCapture(0).isOpened())"

# Try different camera index
# Edit camera_test.py and change VideoCapture(0) to VideoCapture(1)
```

### Low FPS
- Ensure GPU is available: `nvidia-smi`
- Use TensorRT engine for better performance
- Reduce camera resolution

### Model not found
- Verify `best_yolo11s_imgsz256.pt` exists in this folder
- Check file permissions

## Notes

- This is the production-ready model for deployment
- The model is trained with 256x256 input for optimal Jetson Nano performance
- For training pipeline, see `ball_recognition/` folder
- For ROS deployment, see `S2W5_ball_follow_ex/` folder
