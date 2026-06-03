# S2W5 Ball Following - ROS Deployment

This folder contains the ROS (Robot Operating System) nodes for real-time basketball detection and autonomous following on NVIDIA Jetson Nano.

## Overview

The system consists of two ROS nodes working together:
1. **YOLO Detection Node** (`yolo_ros_node.py`): Detects basketball using camera input
2. **Ball Following Node** (`ball_following_node.py`): Controls robot to follow the detected ball

## Files Description

| File | Description |
|------|-------------|
| `yolo_ros_node.py` | YOLO detection ROS node |
| `ball_following_node.py` | Ball following control node |
| `best_yolo11s_imgsz256.pt` | Trained YOLO11s model |

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        ROS Ball Following System                        │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐            │
│  │   Camera    │      │   YOLO      │      │   Ball      │            │
│  │   Input     │─────▶│   Node      │─────▶│   Follower  │            │
│  │             │      │             │      │   Node      │            │
│  └─────────────┘      └─────────────┘      └─────────────┘            │
│         │                    │                    │                     │
│         ▼                    ▼                    ▼                     │
│  /usb_cam/image_raw    /yolo/metadata        /cmd_vel                 │
│                        /usb_cam/detected_    (Twist)                   │
│                          image                                        │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

## ROS Topics

### Subscribed Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/usb_cam/image_raw` | `sensor_msgs/Image` | Camera image input |

### Published Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/usb_cam/detected_image` | `sensor_msgs/Image` | Annotated image with detections |
| `/yolo/metadata` | `std_msgs/String` | Detection results (JSON format) |
| `/cmd_vel` | `geometry_msgs/Twist` | Robot velocity commands |

## Detection Output Format

The `/yolo/metadata` topic publishes JSON:

```json
{
  "detections": [
    {
      "class": 0,
      "label": "basketball",
      "confidence": 0.95,
      "box": [120.5, 80.2, 250.3, 220.1]
    }
  ],
  "fps": 30.5
}
```

### Box Format
- `box[0]`: x_min (left edge)
- `box[1]`: y_min (top edge)
- `box[2]`: x_max (right edge)
- `box[3]`: y_max (bottom edge)

## Prerequisites

### Hardware
- NVIDIA Jetson Nano
- USB camera or CSI camera
- Differential drive robot base

### Software
- JetPack 4.6.1+
- ROS Melodic/Noetic
- Python 3.6+
- Ultralytics YOLO
- OpenCV
- cv_bridge

### Install Dependencies

```bash
# ROS packages
sudo apt-get install ros-$ROS_DISTRO-cv-bridge
sudo apt-get install ros-$ROS_DISTRO-sensor-msgs
sudo apt-get install ros-$ROS_DISTRO-std-msgs
sudo apt-get install ros-$ROS_DISTRO-geometry-msgs

# Python packages
pip3 install ultralytics
pip3 install opencv-python
```

## Usage

### 1. Start ROS Core

```bash
roscore
```

### 2. Start Camera Node

```bash
# For USB camera
rosrun usb_cam usb_cam_node

# Or for CSI camera on Jetson
rosrun usb_cam usb_cam_node _video_device:=/dev/video0
```

### 3. Start YOLO Detection Node

```bash
cd S2W5_ball_follow_ex
python yolo_ros_node.py
```

### 4. Start Ball Following Node

```bash
cd S2W5_ball_follow_ex
python ball_following_node.py
```

### 5. Monitor Topics

```bash
# View detection metadata
rostopic echo /yolo/metadata

# View detected image
rosrun image_view image_view image:=/usb_cam/detected_image

# View robot commands
rostopic echo /cmd_vel
```

## Ball Following Logic

The ball following node implements a simple proportional controller:

### Decision Matrix

| Ball Position | Action | Angular Velocity |
|---------------|--------|------------------|
| Center (30%-70% of frame) | Stop rotating | 0.0 rad/s |
| Left of center | Rotate clockwise | +0.4 rad/s |
| Right of center | Rotate counterclockwise | -0.4 rad/s |
| No detection (timeout) | Stop robot | 0.0 rad/s |

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `screen_width` | 640 | Camera frame width |
| `center_region` | 30%-70% | Center zone width |
| `detection_timeout` | 1.0 sec | Stop if no detection |
| `publish_rate` | 30 Hz | Velocity command rate |

## Configuration

### Adjusting Sensitivity

Edit `ball_following_node.py` to adjust:

```python
# Center region (percentage of screen width)
self.center_region = (self.screen_width * 0.3, self.screen_width * 0.7)

# Rotation speed
self.twist.angular.z = 0.4  # Clockwise
self.twist.angular.z = -0.4  # Counterclockwise

# Detection timeout
self.detection_timeout = 1.0  # seconds
```

### Changing Camera Source

Edit `yolo_ros_node.py`:

```python
# Default USB camera topic
self.image_sub = rospy.Subscriber("/usb_cam/image_raw", Image, self.image_callback)
```

## Troubleshooting

### Common Issues

1. **Node not subscribing to camera**
   ```bash
   # Check if camera topic exists
   rostopic list | grep image
   
   # Check topic frequency
   rostopic hz /usb_cam/image_raw
   ```

2. **No detections published**
   ```bash
   # Check YOLO node is running
   rosnode list | grep yolo
   
   # Monitor metadata
   rostopic echo /yolo/metadata
   ```

3. **Robot not moving**
   ```bash
   # Check cmd_vel topic
   rostopic echo /cmd_vel
   
   # Verify robot base is connected
   rostopic list | grep cmd_vel
   ```

4. **Model not found error**
   ```bash
   # Verify model file exists
   ls -la best_yolo11s_imgsz256.pt
   
   # Check file permissions
   chmod 644 best_yolo11s_imgsz256.pt
   ```

5. **Low FPS**
   - Use TensorRT engine instead of PyTorch
   - Reduce camera resolution
   - Close other processes

### Debug Mode

Add debug output to `yolo_ros_node.py`:

```python
# In image_callback method
print(f"Detected {len(detections)} objects")
print(f"FPS: {fps:.2f}")
```

## Performance Optimization

1. **Use TensorRT**: Convert model to engine for 2-5x speedup
2. **Reduce Resolution**: Use 256x256 input for faster inference
3. **GPU Acceleration**: Ensure CUDA is available
4. **Batch Processing**: Process frames in batches if needed

## Integration with Robot Base

To integrate with a real robot, you need to:

1. **Subscribe to `/cmd_vel`** in your robot base driver
2. **Implement differential drive kinematics**:
   ```python
   # Linear velocity (forward/backward)
   linear_x = 0.0  # Add distance-based control if needed
   
   # Angular velocity (rotation)
   angular_z = msg.angular.z  # From ball_follower
   ```

3. **Add safety features**:
   - Emergency stop button
   - Obstacle detection
   - Battery monitoring

## ROS Launch File (Optional)

Create `ball_following.launch`:

```xml
<launch>
    <!-- Camera node -->
    <node pkg="usb_cam" type="usb_cam_node" name="usb_cam">
        <param name="video_device" value="/dev/video0"/>
    </node>
    
    <!-- YOLO detection node -->
    <node pkg="your_package" type="yolo_ros_node.py" name="yolo_detector"/>
    
    <!-- Ball following node -->
    <node pkg="your_package" type="ball_following_node.py" name="ball_follower"/>
</launch>
```

Launch with:
```bash
roslaunch your_package ball_following.launch
```

## Notes

- This folder is designed for Jetson Nano deployment
- The model is optimized for 256x256 input resolution
- For training pipeline, see `ball_recognition/` folder
- For model testing, see `S2W5_yolo11_ex/` folder
