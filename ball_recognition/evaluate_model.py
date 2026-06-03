import os.path

import cv2
from ultralytics import YOLO
import os

# Initialize the camera (0 is usually the default camera)
cap = cv2.VideoCapture(0)
model_path = os.path.abspath("best.pt") # it was: "best.onnx"
print("what is:"+model_path)
model = YOLO(model_path,task="detect")

# Check if the camera opened successfully
if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # If the frame was not captured successfully, break the loop
    if not ret:
        print("Error: Could not read frame.")
        break

    # Display the resulting frame
    res = model(frame)
    frame_new = res[0].plot()


    cv2.imshow('Camera Stream', frame_new)

    # Press 'q' to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()