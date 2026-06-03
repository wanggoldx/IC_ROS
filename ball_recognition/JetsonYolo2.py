import cv2
import numpy as np
import os
from ultralytics import YOLO

Object_classes = ['basketball']

Object_colors = list(np.random.rand(80,3)*255)
Object_detector = YOLO('data/best.pt')

def gstreamer_pipeline(
    capture_width=1280,
    capture_height=720,
    display_width=1280,
    display_height=720,
    framerate=60,
    flip_method=0,
):
    return (
        "nvarguscamerasrc sensor-id=0 ! "
        "video/x-raw(memory:NVMM), "
        "width=(int)%d, height=(int)%d, "
        "format=(string)NV12, framerate=(fraction)%d/1 ! "
        "nvvidconv flip-method=%d ! "
        "video/x-raw, width=(int)%d, height=(int)%d, format=(string)BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=(string)BGR ! appsink"
        % (
            capture_width,
            capture_height,
            framerate,
            flip_method,
            display_width,
            display_height,
        )
    )


# To flip the image, modify the flip_method parameter (0 and 2 are the most common)

if os.name == 'nt':
    # Running on Windows
    cap = cv2.VideoCapture(0)
elif os.name == 'posix':
    # Running on Linux
    print(gstreamer_pipeline(flip_method=0))
    cap = cv2.VideoCapture(gstreamer_pipeline(flip_method=0), cv2.CAP_GSTREAMER)

    log_file = "data/gstreamer_log.txt"
    os.environ['GST_DEBUG_FILE'] = log_file
    os.environ['GST_DEBUG'] = '3'  # Set the desired level


if cap.isOpened():
    window_handle = cv2.namedWindow("CSI Camera", cv2.WINDOW_AUTOSIZE)
    # Window
    while cv2.getWindowProperty("CSI Camera", 0) >= 0:
        ret, frame = cap.read()
        if ret:
            # detection process
            objs = Object_detector(frame)[0]

            # plotting
            max_score = 0
            summary_max = None
            for obj in objs:
                for summary in obj.summary():
                    score = summary['confidence']
                    if score < 0.5:
                        continue

                    if score > max_score:
                        summary_max = summary
                        max_score = score

            if summary_max:
                label = summary_max['name']
                box = summary_max['box']
                index = summary_max['class']
                xmin = int(box["x1"])
                ymin = int(box["y1"])
                xmax = int(box["x2"])
                ymax = int(box["y2"])
                color = Object_colors[index]
                frame = cv2.rectangle(frame, (xmin,ymin), (xmax,ymax), color, 2)
                frame = cv2.putText(frame, f'{label} ({str(max_score)})', (xmin,ymin), cv2.FONT_HERSHEY_SIMPLEX , 0.75, color, 1, cv2.LINE_AA)

        cv2.imshow("CSI Camera", frame)
        keyCode = cv2.waitKey(30)
        if keyCode == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
else:
    print("Unable to open camera")
