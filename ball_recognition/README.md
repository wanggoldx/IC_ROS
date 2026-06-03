# Ball Recognition Training Pipeline

This folder contains the early-stage training pipeline for basketball detection using YOLOv5 and TensorRT conversion.

## Overview

This is the initial development folder where the training pipeline was built and tested. It includes:
- Training scripts with CLI interface
- Model conversion utilities (PyTorch → ONNX → TensorRT)
- TensorRT inference wrapper
- Camera-based evaluation scripts

**Note:** For the final production model, see `S2W5_yolo11_ex/` folder.

## Files Description

| File | Description |
|------|-------------|
| `train.py` | Main training script with CLI arguments |
| `train_by_yolo.py` | Simple YOLO training script |
| `evaluate_model.py` | Camera-based model evaluation |
| `convert_to_onnx.py` | PyTorch to ONNX conversion |
| `onnx2tensorRT.py` | ONNX to TensorRT conversion |
| `yolov5_tensorrt.py` | TensorRT inference wrapper class |
| `JetsonYolo2.py` | Jetson Nano inference script |
| `trt_inference.py` | TensorRT inference test |
| `dataset.yaml` | Dataset configuration |
| `classes_names.txt` | Class names file |
| `instructions.txt` | Environment setup guide |
| `activate.bat` | Conda environment activation script |

## Quick Start

### 1. Environment Setup

```bash
# Create conda environment
conda create -n ball_recognition python=3.10 -y
conda activate ball_recognition

# Install dependencies
conda install -c pytorch -c nvidia -c conda-forge pytorch torchvision pytorch-cuda=12.4 ultralytics
```

Or use the provided batch file:
```bash
activate.bat
```

### 2. Prepare Dataset

Place your training images and annotations in `input_files/`:
```
input_files/
├── image1.jpg
├── image1.txt    # YOLO format annotation
├── image2.jpg
├── image2.txt
└── ...
```

Update `dataset.yaml` with correct paths:
```yaml
train: /path/to/your/input_files
val: /path/to/your/input_files
nc: 1
names:
  - basketball
```

### 3. Train Model

#### Option A: Simple Training
```bash
python train_by_yolo.py
```

#### Option B: Advanced Training
```bash
python train.py \
    -i input_files \
    -m yolov5s.pt \
    -o best.pt \
    -e 100 \
    -b 16 \
    -c classes_names.txt \
    -d 0
```

### 4. Convert Model

#### PyTorch to ONNX
```bash
python convert_to_onnx.py -i best.pt -o best.onnx -s 1x3x256x256
```

#### ONNX to TensorRT
```bash
python onnx2tensorRT.py -i best.onnx -o best.trt
```

### 5. Test Inference

#### Using PyTorch
```bash
python evaluate_model.py
```

#### Using TensorRT
```bash
python trt_inference.py
```

## Training Script Arguments

### train.py

| Argument | Description | Example |
|----------|-------------|---------|
| `-i` | Input folder path | `-i ./input_files` |
| `-m` | Reference model | `-m yolov5s.pt` |
| `-o` | Output file | `-o best.pt` |
| `-e` | Epochs | `-e 100` |
| `-b` | Batch size | `-b 16` |
| `-c` | Classes file | `-c classes_names.txt` |
| `-t` | Training output folder | `-t ./output` |
| `-x` | Conversion only | `-x` |
| `-f` | Freeze layers | `-f 10` |
| `-d` | Device | `-d 0` |

## Model Formats

The pipeline supports three model formats:

1. **PyTorch (.pt)**: Original training format
2. **ONNX (.onnx)**: Interoperable format
3. **TensorRT (.trt/.engine)**: Optimized for NVIDIA GPUs

## TensorRT Inference Wrapper

The `yolov5_tensorrt.py` provides a `Yolov5TensorRT` class for efficient inference:

```python
from yolov5_tensorrt import Yolov5TensorRT

# Initialize
yolov5 = Yolov5TensorRT("best.trt", 640, 1)
yolov5.class_names = ["basketball"]

# Detect
import cv2
img = cv2.imread("test.jpg")
results = yolov5.detect(img)
boxes, confs, classes = yolov5.post_process(img, results, 0.5)
```

## Jetson Nano Deployment

For Jetson Nano inference, use `JetsonYolo2.py`:

```bash
python JetsonYolo2.py
```

This script:
- Automatically detects platform (Windows/Linux)
- Uses GStreamer pipeline for CSI camera on Jetson
- Displays real-time detection results

## Dataset Format

### Images
- Format: JPG or PNG
- Recommended size: 640x640 or larger
- Naming: `img_XXXX.jpg`

### Annotations (YOLO format)
```
class_id x_center y_center width height
```

Example (`img_0001.txt`):
```
0 0.5 0.5 0.3 0.4
```

All coordinates are normalized (0-1).

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `YOLOV5_ENV_NAME` | `ball_recognition` | Conda environment name |
| `YOLOV5_FOLDER` | `yolov5` | YOLOv5 folder path |
| `VERBOSE` | `False` | Enable verbose output |

## Troubleshooting

### Common Issues

1. **CUDA not found**
   ```bash
   # Check CUDA installation
   nvcc --version
   
   # Reinstall CUDA toolkit
   conda install nvidia::cuda-toolkit -y
   ```

2. **TensorRT import error**
   ```bash
   # Install TensorRT wheels
   pip install tensorrt-10.4.0-cp310-none-win_amd64.whl
   ```

3. **Training stuck**
   - Check GPU usage: `nvidia-smi`
   - Reduce batch size
   - Check dataset path in `dataset.yaml`

4. **Camera not opening**
   - Check camera permissions
   - Verify camera index (0 for default)

## Performance Tips

1. **Use GPU**: Ensure CUDA is properly installed
2. **Batch Size**: Start with batch=8, increase if memory allows
3. **Freeze Layers**: Use `-f 10` to freeze early layers for faster training
4. **Image Size**: Use 160x160 for fastest training, 256x256 for better accuracy

## Notes

- This folder contains early development code
- For production use, see `S2W5_yolo11_ex/` folder
- The `input_files/` folder is excluded from git (see `.gitignore`)
- Model files (.pt, .onnx, .trt) are included in the repository
