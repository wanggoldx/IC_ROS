import cv2
import sys
import os

import tensorrt as trt
import pycuda.autoinit
import pycuda.driver as cuda

import numpy as np
import math

import json


# Simple helper data class that's a little nicer to use than a 2-tuple.
class HostDeviceMem:
    def __init__(self, host_mem, device_mem):
        self.host = host_mem
        self.device = device_mem

    def __str__(self):
        return "Host:\n" + str(self.host) + "\nDevice:\n" + str(self.device)

    def __repr__(self):
        return self.__str__()


def sigmoid_v(array):
    return np.reciprocal(np.exp(-array) + 1.0)


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def non_max_suppression(boxes, confs, classes, iou_thres=0.6):
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = confs.flatten().argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= iou_thres)[0]
        order = order[inds + 1]
    boxes = boxes[keep]
    confs = confs[keep]
    classes = classes[keep]
    return boxes, confs, classes


def xywh2xyxy(x):
    # Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2] where xy1=top-left, xy2=bottom-right
    y = np.zeros_like(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
    y[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
    y[:, 2] = x[:, 0] + x[:, 2] / 2  # bottom right x
    y[:, 3] = x[:, 1] + x[:, 3] / 2  # bottom right y
    return y


def nms(pred, iou_thres=0.6):
    boxes = xywh2xyxy(pred[..., 0:4])
    # best class only
    confs = np.amax(pred[:, 5:], 1, keepdims=True)
    classes = np.argmax(pred[:, 5:], axis=-1)
    return non_max_suppression(boxes, confs, classes)


def make_grid(nx, ny):
    """
    Create scaling tensor based on box location
    Source: https://github.com/ultralytics/yolov5/blob/master/models/yolo.py
    Arguments
        nx: x-axis num boxes
        ny: y-axis num boxes
    Returns
        grid: tensor of shape (1, 1, nx, ny, 80)
    """
    nx_vec = np.arange(nx)
    ny_vec = np.arange(ny)
    yv, xv = np.meshgrid(ny_vec, nx_vec)
    grid = np.stack((yv, xv), axis=2)
    grid = grid.reshape(1, 1, ny, nx, 2)
    return grid


class Yolov5TensorRT:
    def __init__(self, model, input_size, classes_num, verbose=True):
        self.trt_version = None
        self.use_trt = False
        self.model_path = model
        self.input_size = input_size
        self.classes_num = classes_num
        self.cuda_ctx = None
        self.verbose = verbose
        if not os.path.isfile(model):
            print("     ERROR: the file doesn't exists: "+str(model))

        if self.model_path.lower().endswith(".trt"):
            self.use_trt = True
            self.init_trt()
        # elif self.model_path.lower().endswith(".onnx"):
        #     self.init_onnx()
        else:
            print("     ERROR: unsupported format for: "+str(model))

        # post processing config
        self.strides = np.array([8., 16., 32.])
        anchors = np.array([
            [[10, 13], [16, 30], [33, 23]],
            [[30, 61], [62, 45], [59, 119]],
            [[116, 90], [156, 198], [373, 326]],
        ])
        self.nl = len(anchors)
        self.nc = self.classes_num  # classes
        self.no = self.nc + 5  # outputs per anchor
        self.na = len(anchors[0])
        a = anchors.copy().astype(np.float32)
        a = a.reshape(self.nl, -1, 2)
        self.anchors = a.copy()
        self.anchor_grid = a.copy().reshape(self.nl, 1, -1, 1, 1, 2)

        w = self.input_size
        h = self.input_size
        if isinstance(self.input_size,list):
            w = self.input_size[0]
            h = self.input_size[1]
        self.output_shapes = [
            (1, 3, int(w / 8), int(h / 8), self.no),
            (1, 3, int(w / 16), int(h / 16), self.no),
            (1, 3, int(w / 32), int(h / 32), self.no)
        ]


    def __call__(self, image):
        results = self.detect(image)
        return results

    def __del__(self):
        if self.cuda_ctx is not None:
            self.cuda_ctx.pop()
            del self.cuda_ctx

    # def init_onnx(self):
    #     EP_list = ['CUDAExecutionProvider'] # , 'CPUExecutionProvider']
    #     self.session = onnxruntime.InferenceSession(self.model_path, providers=EP_list)

    def init_trt(self):
        self.cuda_ctx = cuda.Device(0).make_context()
        stream = cuda.Stream()

        self.trt_version = trt.__version__
        TRT_LOGGER = trt.Logger(trt.Logger.ERROR)

        with open(self.model_path, 'rb') as f:
            data = f.read()
        runtime = trt.Runtime(TRT_LOGGER)
        engine = runtime.deserialize_cuda_engine(data)
        self.context = engine.create_execution_context()
        # allocate memory
        inputs, outputs, bindings = [], [], []
        # cuda.init()
        # self.cuda_ctx.push()
        for binding in engine:
            size = trt.volume(engine.get_binding_shape(binding))
            dtype = trt.nptype(engine.get_binding_dtype(binding))
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            bindings.append(int(device_mem))
            if engine.binding_is_input(binding):
                inputs.append(HostDeviceMem(host_mem, device_mem))
            else:
                outputs.append(HostDeviceMem(host_mem, device_mem))

        # save to class
        self.inputs = inputs
        self.outputs = outputs
        self.bindings = bindings
        self.stream = stream

    def pre_process(self,img_in):
        if isinstance(self.input_size,list):
            w = self.input_size[0]
            h = self.input_size[1]
        else:
            w = h = self.input_size
        img_in = cv2.resize(img_in, (w, h), interpolation=cv2.INTER_LINEAR)
        # img_in = cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB)
        # img = img.transpose((2, 0, 1)).astype(np.float16)
        img_in = np.transpose(img_in, (2, 0, 1)).astype(np.uint8)
        img_in = np.expand_dims(img_in, axis=0)
        img_in = (img_in / 255.0).astype(np.float32)
        img_in = np.ascontiguousarray(img_in)
        return img_in

    @staticmethod
    def _multiplyList(my_list):
        result = 1
        for x in list(my_list):
            result = result * x
        return result

    def detect(self, img):
        shape_orig_WH = (img.shape[1], img.shape[0])
        resized = self.pre_process(img)


        outputs = self.inference(resized)
        if len(outputs) == 4:
            outputs = outputs[:-1]
        elif len(outputs) == 1:
            raw_values = outputs[0].flatten()
            outputs = []
            for s in self.output_shapes:
                size = self._multiplyList(s)
                slice = np.array(raw_values[:size],dtype=np.float32)
                outputs.append(slice)

        # reshape from flat to (1, 3, x, y, 85)
        reshaped = []
        for output, shape in zip(outputs, self.output_shapes):
            reshaped.append(output.reshape(shape))
        return reshaped

    def inference(self, img):
        # copy img to input memory
        # self.inputs[0]['host'] = np.ascontiguousarray(img)

        if self.use_trt:
            self.cuda_ctx.push()
            self.inputs[0].host = np.ravel(img)
            # transfer data to the gpu
            [cuda.memcpy_htod_async(inp.device, inp.host, self.stream) for inp in self.inputs]
            # run inference
            self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
            # fetch outputs from gpu
            [cuda.memcpy_dtoh_async(out.host, out.device, self.stream) for out in self.outputs]
            # synchronize stream
            self.stream.synchronize()
            self.cuda_ctx.pop()
            return [out.host for out in self.outputs]
        else:
            # input_name = self.session.get_inputs()[0].name
            data = json.dumps({'data': img.tolist()})
            data = np.array(json.loads(data)['data']).astype('float32')

            input_name = self.session.get_inputs()[0].name
            output_names = [o.name for o in self.session.get_outputs()]
            result = self.session.run(output_names[1:], {input_name: data})
            return result

    def post_process(self, image, outputs, conf_thres=0.2,input_size=160):
        """
        Transforms raw output into boxes, confs, classes
        Applies NMS thresholding on bounding boxes and confs
        Parameters:
            output: raw output tensor
        Returns:
            boxes: x1,y1,x2,y2 tensor (dets, 4)
            confs: class * obj prob tensor (dets, 1)
            classes: class type tensor (dets, 1)
        """
        scaled = []
        grids = []
        for out in outputs:
            out = sigmoid_v(out)
            _, _, width, height, _ = out.shape
            grid = make_grid(width, height)
            grids.append(grid)
            scaled.append(out)
        z = []
        for out, grid, stride, anchor in zip(scaled, grids, self.strides, self.anchor_grid):
            _, _, width, height, _ = out.shape
            out[..., 0:2] = (out[..., 0:2] * 2. - 0.5 + grid) * stride
            out[..., 2:4] = (out[..., 2:4] * 2) ** 2 * anchor

            out = out.reshape((1, 3 * width * height, self.no))
            z.append(out)
        pred = np.concatenate(z, 1)
        xc = pred[..., 4] > conf_thres
        pred = pred[xc]
        boxes, confs, classes = nms(pred)

        width = image.shape[1]
        height = image.shape[0]
        boxes_norm = boxes.copy()
        for i in range(len(boxes)):
            boxes_norm[i] = [
                float(boxes[i][0] / input_size),
                float(boxes[i][1] / input_size),
                float(boxes[i][2] / input_size),
                float(boxes[i][3] / input_size),
            ]

        boxes_th = np.array([], dtype=float).reshape(0,4)
        classes_th = np.array([], dtype=int)
        confs_th = np.array([], dtype=float)
        for i, conf in enumerate(confs):
            if conf >= conf_thres:
                boxes_th = np.append(boxes_th,boxes_norm[i].reshape(1,4),0)
                confs_th = np.append(confs_th,confs[i])
                classes_th = np.append(classes_th,classes[i])

        return list(boxes_th), list(confs_th), list(classes_th)


def main():
    MODEL = "best_gpu.trt"
    yolov5 = Yolov5TensorRT(MODEL, 640, 1)
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    outputs = yolov5.detect(img)
    boxes, confs, classes = yolov5.post_process(img, outputs, 0.5)


if __name__ == "__main__":
    main()