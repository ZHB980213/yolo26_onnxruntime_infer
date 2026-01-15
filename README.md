# YOLO26 ONNXRuntime 推理脚本说明文档

## 1. 概述

该脚本基于 **ONNXRuntime** 实现了 YOLO26 模型的推理功能，支持批量图像检测。主要特点包括：

*   **支持 CPU 和 GPU（CUDA）推理；**
*   **支持批量处理图像；**
*   **图像前处理（letterbox、归一化、BGR → RGB 转换）；**
*   **后处理功能;**
*   **支持绘制检测结果（目标框、类别标签、置信度）并保存；**
*   **可输出推理过程中的时间统计信息。**

***



## 2. 环境依赖


*   Python 3.8+
*   OpenCV (`cv2`)
*   NumPy (`numpy`)
*   ONNXRuntime (`onnxruntime`)
*   logging（标准库）
*   其他辅助模块：

    *   `postprocess_numpy.py`（YOLO26 后处理模块）
    *   `utils.py`（包含 COCO_CLASSES 和 COLORS 配置）

安装示例：

    pip install opencv-python-headless numpy onnxruntime

若需使用 GPU 推理，需安装带 CUDA 支持的 ONNXRuntime：

    pip install onnxruntime-gpu


***



## 3. 脚本文件结构



*   `yolo26_infer.py`：主推理脚本
*   `postprocess_numpy.py`：YOLO26 后处理实现
*   `utils.py`：包含 COCO_CLASSES（类别列表）和 COLORS（绘图颜色）

