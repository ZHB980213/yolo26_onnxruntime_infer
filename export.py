from ultralytics import YOLO,RTDETR

# Load a model
model = YOLO(r"D:\yolo\script\yolo26l.pt")  # load an official model
#model = RTDETR("/data/data4/zhb/yolo/yolo_script/rtdetr-l.pt")
# Export the model
model.export(format="onnx",dynamic=False,batch=4,imgsz=640,opset=11)