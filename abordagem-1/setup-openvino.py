import torch
torch.backends.nnpack.set_flags(False)  # silencia o aviso do NNPACK

from ultralytics import YOLO; YOLO('yolo26s.pt').export(format='openvino', imgsz=1024)
