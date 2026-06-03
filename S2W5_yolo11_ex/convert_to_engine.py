from ultralytics import YOLO
model = YOLO("best_yolo11s_imgsz256.pt")
model.export(format="engine") 
