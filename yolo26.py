#===----------------------------------------------------------------------===#
# YOLO26 ONNXRuntime Inference Script 
#===----------------------------------------------------------------------===#

import os
import time
import cv2
import argparse
import numpy as np
import onnxruntime as ort
import logging

from postprocess_numpy import PostProcess
from utils import COCO_CLASSES, COLORS

logging.basicConfig(level=logging.INFO)


class YOLO26:
    def __init__(self, args):
        providers = ['CPUExecutionProvider']
        if args.use_cuda:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

        self.session = ort.InferenceSession(args.onnx, providers=providers)

        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.input_shape = self.session.get_inputs()[0].shape  # [B,3,H,W]

        self.batch_size = self.input_shape[0] if self.input_shape[0] else 1
        self.net_h = self.input_shape[2]
        self.net_w = self.input_shape[3]

        logging.info(f"Load ONNX success: {args.onnx}")
        logging.info(f"Input shape: {self.input_shape}")
        logging.info(f"Providers: {self.session.get_providers()}")

        self.conf_thresh = args.conf_thresh
        self.postprocess = PostProcess(
            conf_thresh=self.conf_thresh,
            agnostic=False,
            multi_label=False,
            max_det=300,
        )

        self.preprocess_time = 0.0
        self.inference_time = 0.0
        self.postprocess_time = 0.0

    def init(self):
        self.preprocess_time = 0.0
        self.inference_time = 0.0
        self.postprocess_time = 0.0

    def preprocess(self, ori_img):
        img, ratio, (pad_w, pad_h) = self.letterbox(
            ori_img,
            new_shape=(self.net_h, self.net_w),
            color=(114, 114, 114),
            auto=False,
            scaleFill=False,
            scaleup=True,
            stride=32
        )

        img = img.transpose((2, 0, 1))[::-1]  # BGR → RGB, HWC → CHW
        img = img.astype(np.float32) / 255.0
        img = np.ascontiguousarray(img)
        return img, ratio, (pad_w, pad_h)

    def letterbox(self, im, new_shape=(640, 640), color=(114, 114, 114),
                  auto=False, scaleFill=False, scaleup=True, stride=32):
        shape = im.shape[:2]  # h,w
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)

        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        if not scaleup:
            r = min(r, 1.0)

        ratio = (r, r)
        new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]

        if auto:
            dw, dh = np.mod(dw, stride), np.mod(dh, stride)
        elif scaleFill:
            dw, dh = 0, 0
            new_unpad = new_shape
            ratio = (new_shape[1] / shape[1], new_shape[0] / shape[0])

        dw /= 2
        dh /= 2

        if shape[::-1] != new_unpad:
            im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        im = cv2.copyMakeBorder(im, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=color)
        return im, ratio, (dw, dh)

    def predict(self, input_img, img_num):
        start = time.time()
        outputs = self.session.run(self.output_names, {self.input_name: input_img})
        self.inference_time += time.time() - start
        return [o[:img_num] for o in outputs]

    def __call__(self, img_list):
        ori_size_list, ratio_list, pwd_wh_list, imgs = [], [], [], []

        for img in img_list:
            h, w = img.shape[:2]
            ori_size_list.append((w, h))

            start = time.time()
            img_p, ratio, pad_wh = self.preprocess(img)
            self.preprocess_time += time.time() - start

            imgs.append(img_p)
            ratio_list.append(ratio)
            pwd_wh_list.append(pad_wh)

        img_num = len(imgs)
        input_img = np.zeros((self.batch_size, 3, self.net_h, self.net_w), dtype=np.float32)
        input_img[:img_num] = np.stack(imgs)

        outputs = self.predict(input_img, img_num)

        start = time.time()
        results = self.postprocess(outputs, ori_size_list, ratio_list, pwd_wh_list)
        self.postprocess_time += time.time() - start

        return results


def draw_numpy(image, boxes, masks=None, classes_ids=None, conf_scores=None):
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i].astype(np.int32)
        color = COLORS[int(classes_ids[i]) + 1]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image,
            f"{COCO_CLASSES[int(classes_ids[i]) + 1]}:{conf_scores[i]:.2f}",
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )
    return image


def main(args):
    if not os.path.exists(args.onnx):
        raise FileNotFoundError(args.onnx)
    if not os.path.exists(args.data):
        raise FileNotFoundError(args.data)

    output_dir = "./results/images"
    os.makedirs(output_dir, exist_ok=True)

    yolo26 = YOLO26(args)
    yolo26.init()

    decode_time = 0.0
    img_paths = []

    # 判断是文件夹还是单张图像
    if os.path.isdir(args.data):
        for fn in sorted(os.listdir(args.data)):
            if fn.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.webp')):
                img_paths.append(os.path.join(args.data, fn))
    elif os.path.isfile(args.data):
        img_paths.append(args.data)
    else:
        raise FileNotFoundError(f"{args.data} not found.")

    logging.info(f"Total images to process: {len(img_paths)}")

    imgs, names = [], []
    for cn, path in enumerate(img_paths, 1):
        logging.info(f"{cn}, {path}")
        t0 = time.time()
        img = cv2.imdecode(np.fromfile(path, np.uint8), -1)
        decode_time += time.time() - t0

        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        imgs.append(img)
        names.append(os.path.basename(path))

        if len(imgs) == yolo26.batch_size:
            results = yolo26(imgs)
            for i, det in enumerate(results):
                keep = det[:, -2] > args.conf_thresh
                draw = draw_numpy(imgs[i], det[keep, :4],
                                  classes_ids=det[keep, -1],
                                  conf_scores=det[keep, -2])
                cv2.imwrite(os.path.join(output_dir, names[i]), draw)
            imgs.clear()
            names.clear()

    # 处理剩余不足 batch_size 的图片
    if imgs:
        results = yolo26(imgs)
        for i, det in enumerate(results):
            keep = det[:, -2] > args.conf_thresh
            draw = draw_numpy(imgs[i], det[keep, :4],
                              classes_ids=det[keep, -1],
                              conf_scores=det[keep, -2])
            cv2.imwrite(os.path.join(output_dir, names[i]), draw)

    logging.info("-------------- Speed Info --------------")
    logging.info(f"decode(ms): {decode_time * 1000:.2f}")
    logging.info(f"preprocess(ms): {yolo26.preprocess_time * 1000:.2f}")
    logging.info(f"inference(ms): {yolo26.inference_time * 1000:.2f}")
    logging.info(f"postprocess(ms): {yolo26.postprocess_time * 1000:.2f}")


def argsparser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default="data",help='image directory or single image path')
    parser.add_argument('--onnx', type=str, default="yolo26s.onnx",help='onnx model path')
    parser.add_argument('--conf_thresh', type=float, default=0.25)
    parser.add_argument('--use_cuda', action='store_true')
    return parser.parse_args()


if __name__ == "__main__":
    args = argsparser()
    main(args)
    print("all done.")
