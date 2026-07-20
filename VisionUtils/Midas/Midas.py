from enum import Enum
import torch
import numpy as np


class MIDAS_Type(Enum):
    DPT_LARGE = "DPT_Large"      # MiDaS v3 - Large, highest accuracy, slowest
    DPT_HYBRID = "DPT_Hybrid"    # MiDaS v3 - Hybrid, medium accuracy/speed
    MIDAS_SMALL = "MiDaS_small"  # MiDaS v2.1 - Small, lowest accuracy, fastest


class MIDAS(object):
    def __init__(self, ModelType:MIDAS_Type):
        self.midas = torch.hub.load("intel-isl/MiDaS", ModelType.value)
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.midas.to(self.device)
        self.midas.eval()

        self.midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")

        if ModelType == MIDAS_Type.DPT_LARGE or ModelType == MIDAS_Type.DPT_HYBRID:
            self.transform = self.midas_transforms.dpt_transform
        else:
            self.transform = self.midas_transforms.small_transform

    def forward(self, x):
        inpBatch = self.transform(x).to(self.device)
        with torch.no_grad():
            prediction = self.midas(inpBatch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=x.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        return prediction.cpu().numpy()
