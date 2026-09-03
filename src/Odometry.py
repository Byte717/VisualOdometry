import cv2
from typing import *
from universal.structures import CamConfig, InterestPoints
from Transforms.transform import motionFind

class Odometry(object):
    def __init__(self, defaultPose: Tuple[float, float, float]=(0, 0, 0), depthEstimator: Any=None, interestPointAlgorithm: Any=None) -> None:
        self.numCameras = 0
        self.cameras : Dict[int, Tuple[CamConfig, cv2.VideoCapture]] = {}
        self.pose = defaultPose
        self.depthEstimator = depthEstimator
        self.interestPointAlgorithm = interestPointAlgorithm if interestPointAlgorithm is not None else cv2.goodFeaturesToTrack
        
    def addCamera(self,camConfig: CamConfig, videoCapture: cv2.VideoCapture):
        self.cameras[self.numCameras] = (camConfig, videoCapture)
        self.numCameras += 1

    def update(self) -> None:
        
