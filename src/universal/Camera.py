import cv2
import time
from typing import *

class Camera(object):
    def __init__(self, idx:int=0, mirror=False, grayscale=True,width=640, height=480):
        self.cam = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        # set attributes
        self.mirror = mirror
        self.gray = grayscale
        self.prevTime = -1
        self.width, self.height = width, height
    
    
    def getFrame(self) -> Tuple[bool, float, cv2.typing.MatLike]:
        returnCode, frame = self.cam.read()
        if self.mirror:
            frame = cv2.flip(frame, flipCode=1)
        if self.gray:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fps = Camera.calculateFps(self.prevTime, time.time()) if self.prevTime != -1 else 0
        self.prevTime = time.time()
        return (returnCode, fps, frame)

    @staticmethod
    def calculateFps(prevTime, curtime):
        dt = float((curtime-prevTime))
        return 0 if dt == 0 else 1/dt