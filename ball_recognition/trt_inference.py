import cv2
import os
from yolov5_tensorrt import Yolov5TensorRT

PROJECT_FOLDER = os.path.dirname(os.path.realpath(__file__))
engine_path = os.path.abspath(os.path.join(PROJECT_FOLDER,"best_gpu.trt"))

def gstreamer_pipeline(
    capture_width=1280,
    capture_height=720,
    display_width=1280,
    display_height=720,
    framerate=60,
    flip_method=0,
):
    return (
        "nvarguscamerasrc ! "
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


def main():
    
    if os.name == 'nt':
        # Running on Windows
        cap = cv2.VideoCapture(0)
    elif os.name == 'posix':
        # Running on Linux
        print(gstreamer_pipeline(flip_method=0))
        cap = cv2.VideoCapture(gstreamer_pipeline(flip_method=0), cv2.CAP_GSTREAMER)

    yolov5 = Yolov5TensorRT(engine_path, 640, 1)
    yolov5.class_names = ["basketball"]

    cap = cv2.VideoCapture(0)

    if cap.isOpened():
        window_handle = cv2.namedWindow("CSI Camera", cv2.WINDOW_AUTOSIZE)
        # Window
        while cv2.getWindowProperty("CSI Camera", 0) >= 0:
            ret, frame = cap.read()
            if ret:
                outputs = yolov5.detect(img)
                boxes, confs, classes, frame = yolov5.post_process_new(img, outputs, 0.5)

            cv2.imshow("CSI Camera", frame)
            keyCode = cv2.waitKey(1)
            if keyCode == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        print("Unable to open camera")

if __name__ == "__main__":
    main()
