from enum import Enum
from ultralytics import YOLO


class YOLO_Type(Enum):
    YOLO26N = "yolo26n.pt"
    YOLO26S = "yolo26s.pt"
    YOLO26M = "yolo26m.pt"
    YOLO26L = "yolo26l.pt"
    YOLO26X = "yolo26x.pt"


class Yolo(object):
    def __init__(self, ModelType: YOLO_Type):
        self.model = YOLO(ModelType.value)

    def forward(self, x):
        results = self.model(x)
        return results

    def train(self, data: str, epochs: int = 3):
        results = self.model.train(data=data, epochs=epochs)
        return results

    def val(self):
        results = self.model.val()
        return results

    def export(self, format: str = "onnx"):
        success = self.model.export(format=format)
        return success