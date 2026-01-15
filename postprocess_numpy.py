#===----------------------------------------------------------------------===#
#
# Copyright (C) 2022 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#
import numpy as np
import cv2

class PostProcess:
    def __init__(self, conf_thresh=0.001, nms_thresh=0.7, agnostic=False, multi_label=True, max_det=300):
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.agnostic_nms = agnostic
        self.multi_label = multi_label
        self.max_det = max_det

    def  __call__(self, preds_batch, org_size_batch, ratios_batch, pad_wh_batch):
        """
        post-processing
        输出格式: [x1, y1, x2, y2, score, class]
        :param preds_batch:     list of predictions in a batch
        :param org_size_batch:  list of (org_img_w, org_img_h) in a batch
        :param ratios_batch:    list of (ratio_x, ratio_y) in a batch when resize-and-center-padding
        :param pad_wh_batch:    list of (pad_w, pad_h) in a batch when resize-and-center-padding
        :return:
        """
        
         
        if isinstance(preds_batch, list) and len(preds_batch) == 1:
            # 1 output
            dets = np.concatenate(preds_batch)
        else:
            print('preds_batch type: '.format(type(preds_batch)))
            raise NotImplementedError

        batch = dets.shape[0]
        outs = [np.zeros((0, 6))] * batch
        for xi, det in enumerate(dets):
            
            # 保留概率大于阈值的框
            out = det[det[:, 4] > self.conf_thresh]

            # Rescale boxes from img_size to im0 size
            ratio, (pwd_w, pwd_h) =  ratios_batch[xi], pad_wh_batch[xi]
            
            out[:, [0, 2]] -= pwd_w
            out[:, [1, 3]] -= pwd_h
            out[:, [0, 2]] /= ratio[0]
            out[:, [1, 3]] /= ratio[1]

            outs[xi] = out
    

        return outs

