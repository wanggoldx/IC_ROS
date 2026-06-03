import os

from ultralytics import YOLO
import shutil


def main():

    model_path = os.path.abspath("best.pt")

    if not os.path.isfile(model_path):
        # Load a model
        model = YOLO("yolov5s.pt")  # load a pretrained model (recommended for training)

        # Train the model
        dataset = os.path.abspath("dataset.yaml")
        out_folder = os.path.abspath("train_out")
        results = model.train(data=dataset, epochs=10, freeze=24,project=out_folder,batch=10)
        shutil.copyfile(model.model.pt_path,model_path)

    model = YOLO(model_path)
    model.export(format="onnx",dynamic=False)
    #model.export(format="engine",dynamic=False,imgsz=160,batch=1)

    print("Done")



if __name__ == '__main__':
    main()