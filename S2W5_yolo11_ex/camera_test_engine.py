import cv2, time
from ultralytics import YOLO
model, cap = YOLO("best_yolo11s_imgsz256.engine"), cv2.VideoCapture(0)
if not cap.isOpened(): exit("Camera error")
while True:
    ret, frame = cap.read()
    if not ret: break
    fps = 1 / (time.time() - (start := time.time()))
    # results = model.predict(source=frame, device=0, save=False, verbose=False)
    results = model.predict(source=frame, device=0,imgsz=(256, 256), save=False, verbose=False)
    cv2.putText((frame := results[0].plot()),f"FPS: {fps:.2f}", (10,30), cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    cv2.imshow("YOLO Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release(), cv2.destroyAllWindows()
