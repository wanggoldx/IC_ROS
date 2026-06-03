# IC_ROS - Basketball Detection and Following Robot

A real-time basketball detection and autonomous following robot system using YOLO object detection, TensorRT acceleration, and ROS (Robot Operating System) on NVIDIA Jetson Nano.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              IC_ROS System                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐         │
│  │   Training      │    │  Model Export    │    │  ROS Deployment │         │
│  │   Pipeline      │───▶│  & Conversion   │───▶│  on Jetson Nano │         │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘         │
│         │                        │                        │                  │
│         ▼                        ▼                        ▼                  │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐         │
│  │  ball_recognition│    │ S2W5_yolo11_ex  │    │S2W5_ball_follow  │         │
│  │                 │    │                 │    │      _ex        │         │
│  │ - YOLOv5 train  │    │ - YOLO11s final │    │                 │         │
│  │ - Dataset prep  │    │ - Engine export │    │ - YOLO ROS node │         │
│  │ - ONNX/TRT conv │    │ - Camera tests  │    │ - Ball follower │         │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘         │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘

Data Flow:
━━━━━━━━━━
Camera Input ──▶ YOLO Detection ──▶ Bounding Box ──▶ Ball Position ──▶ Robot Motion
(USB/GStreamer)   (YOLO11s)        Processing       Calculation      (/cmd_vel)
                                         │
                                         ▼
                                   ROS Topics:
                                   /usb_cam/image_raw
                                   /yolo/metadata
                                   /cmd_vel
```

## Project Structure

```
IC_ROS/
├── README.md                    # This file
├── .gitignore                   # Git ignore rules
│
├── ball_recognition/            # Training pipeline (early stage)
│   ├── README.md               # Training documentation
│   ├── train.py                # Main training script (CLI)
│   ├── train_by_yolo.py        # Simple YOLO training
│   ├── evaluate_model.py       # Camera-based evaluation
│   ├── convert_to_onnx.py      # PyTorch → ONNX conversion
│   ├── onnx2tensorRT.py        # ONNX → TensorRT conversion
│   ├── yolov5_tensorrt.py      # TensorRT inference wrapper
│   ├── JetsonYolo2.py          # Jetson inference script
│   ├── trt_inference.py        # TensorRT inference test
│   ├── dataset.yaml            # Dataset configuration
│   ├── classes_names.txt       # Class names (basketball)
│   ├── instructions.txt        # Environment setup guide
│   ├── activate.bat            # Conda environment activation
│   ├── best.pt                 # Trained PyTorch model
│   ├── best.onnx               # ONNX exported model
│   ├── best.trt                # TensorRT engine
│   └── best.engine             # TensorRT engine (alternate)
│
├── S2W5_yolo11_ex/             # Final model & testing
│   ├── README.md               # Model testing documentation
│   ├── best_yolo11s_imgsz256.pt  # Final YOLO11s model (256x256)
│   ├── convert_to_engine.py    # Export to TensorRT engine
│   ├── camera_test.py          # Camera test with PyTorch
│   └── camera_test_engine.py   # Camera test with TensorRT
│
└── S2W5_ball_follow_ex/        # ROS deployment on Jetson Nano
    ├── README.md               # ROS deployment documentation
    ├── yolo_ros_node.py        # YOLO detection ROS node
    ├── ball_following_node.py  # Ball following control node
    └── best_yolo11s_imgsz256.pt  # Model for deployment
```

## Prerequisites

### Hardware
- NVIDIA Jetson Nano (for deployment)
- USB camera or CSI camera (for Jetson)
- Robot base with differential drive

### Software

#### Windows (Training)
- Python 3.10+
- CUDA 12.4+
- cuDNN
- TensorRT 10.4+
- Anaconda/Miniconda

#### Jetson Nano (Deployment)
- JetPack 4.6.1 (includes TensorRT 8.2.1)
- ROS Melodic/Noetic
- Python 3.6+
- Ultralytics YOLO

## Installation

### 1. Windows Training Environment

```bash
# Create conda environment
conda create -n ball_recognition python=3.10 -y
conda activate ball_recognition

# Install CUDA toolkit
conda install nvidia::cuda-toolkit -y
pip3 install cuda-python --no-input

# Install PyTorch with CUDA support
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch -c nvidia -y

# Install Ultralytics YOLO
conda install -c conda-forge ultralytics

# Or install everything at once
conda install -c pytorch -c nvidia -c conda-forge pytorch torchvision pytorch-cuda=12.4 ultralytics
```

### 2. Jetson Nano Deployment

```bash
# Install ROS (if not already installed)
# Follow ROS installation guide for your JetPack version

# Install Python dependencies
pip3 install ultralytics
pip3 install opencv-python
pip3 install cv_bridge rospy sensor_msgs std_msgs geometry_msgs
```

## Usage

### Training a Model (Windows)

#### Option 1: Simple Training
```bash
cd ball_recognition
python train_by_yolo.py
```

#### Option 2: Advanced Training with CLI
```bash
cd ball_recognition

# Train with custom parameters
python train.py \
    -i path/to/training/images \
    -m yolov5s.pt \
    -o best.pt \
    -e 100 \
    -b 16 \
    -c classes_names.txt \
    -t training_output
```

#### Training Arguments
| Argument | Description | Default |
|----------|-------------|---------|
| `-i` | Input folder with images + annotations | Required |
| `-m` | Reference model (.pt) | Required |
| `-o` | Output file path (.pt/.onnx/.trt) | Required |
| `-e` | Number of epochs | Required |
| `-b` | Batch size | Required |
| `-c` | Classes names file (.txt) | Required |
| `-t` | Training output folder | Optional |
| `-x` | Conversion only (no training) | Flag |
| `-f` | Freeze layers | Optional |
| `-d` | Device (cpu, 0, 1, ...) | Optional |

### Model Conversion

#### PyTorch → ONNX
```bash
cd ball_recognition
python convert_to_onnx.py -i best.pt -o best.onnx -s 1x3x256x256
```

#### ONNX → TensorRT
```bash
cd ball_recognition
python onnx2tensorRT.py -i best.onnx -o best.trt
```

#### Using Ultralytics Export
```bash
cd S2W5_yolo11_ex
python convert_to_engine.py
```

### Testing the Model

#### Camera Test (PyTorch)
```bash
cd S2W5_yolo11_ex
python camera_test.py
```

#### Camera Test (TensorRT)
```bash
cd S2W5_yolo11_ex
python camera_test_engine.py
```

### ROS Deployment (Jetson Nano)

#### 1. Start YOLO Detection Node
```bash
cd S2W5_ball_follow_ex
python yolo_ros_node.py
```

#### 2. Start Ball Following Node
```bash
cd S2W5_ball_follow_ex
python ball_following_node.py
```

#### 3. Launch Both Nodes
```bash
# In separate terminals or using launch file
rosrun your_package yolo_ros_node.py &
rosrun your_package ball_following_node.py
```

## ROS Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/usb_cam/image_raw` | `sensor_msgs/Image` | Camera input from USB camera |
| `/usb_cam/detected_image` | `sensor_msgs/Image` | Annotated image with detections |
| `/yolo/metadata` | `std_msgs/String` | Detection results (JSON) |
| `/cmd_vel` | `geometry_msgs/Twist` | Robot velocity commands |

## Detection Output Format

The `/yolo/metadata` topic publishes JSON in the following format:

```json
{
  "detections": [
    {
      "class": 0,
      "label": "basketball",
      "confidence": 0.95,
      "box": [x_min, y_min, x_max, y_max]
    }
  ],
  "fps": 30.5
}
```

## Ball Following Logic

The ball following node implements a simple proportional controller:

1. **Center Region (30%-70% of frame width)**: Robot stops rotating
2. **Left of Center**: Robot rotates clockwise (positive angular.z)
3. **Right of Center**: Robot rotates counterclockwise (negative angular.z)
4. **No Detection (timeout)**: Robot stops

## Dataset Format

The training dataset uses YOLO format:

```
input_files/
├── img_0001.jpg      # Image file
├── img_0001.txt      # Annotation file (class x_center y_center width height)
├── img_0002.jpg
├── img_0002.txt
└── ...
```

Annotation format (normalized coordinates):
```
0 0.5 0.5 0.3 0.4
│ │   │   │   │
│ │   │   │   └── height (normalized)
│ │   │   └────── width (normalized)
│ │   └────────── y_center (normalized)
│ └────────────── x_center (normalized)
└──────────────── class_id
```

## Troubleshooting

### Common Issues

1. **Camera not opening**
   ```bash
   # Check camera permissions
   sudo usermod -aG video $USER
   
   # Test camera
   python -c "import cv2; cap = cv2.VideoCapture(0); print(cap.isOpened())"
   ```

2. **CUDA out of memory**
   - Reduce batch size
   - Use smaller input resolution (160 or 256)
   - Close other GPU applications

3. **TensorRT engine build fails**
   - Ensure CUDA and TensorRT versions are compatible
   - Check `nvidia-smi` for driver status

4. **ROS node not subscribing**
   - Verify ROS master is running: `roscore`
   - Check topic names: `rostopic list`
   - Monitor topic data: `rostopic echo /yolo/metadata`

### Performance Optimization

- **Input Resolution**: Use 256x256 for faster inference on Jetson Nano
- **Batch Size**: Use batch=1 for real-time inference
- **TensorRT**: Convert to TensorRT for 2-5x speedup
- **FP16**: Enable FP16 mode for Jetson Nano

## Model Performance

| Model | Input Size | FPS (Jetson Nano) | mAP |
|-------|------------|-------------------|-----|
| YOLOv5s | 160x160 | ~45 FPS | 0.85 |
| YOLO11s | 256x256 | ~30 FPS | 0.92 |

## License

[Add your license here]

## Contributing

[Add contributing guidelines here]

## Contact

[Add contact information here]
