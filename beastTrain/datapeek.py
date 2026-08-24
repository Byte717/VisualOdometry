import PIL
import numpy as np
import torch
from pathlib import Path
import cv2
IMG = "test3Ans.png"

def imageToNP(image_path: Path) -> np.ndarray:
    # black and white image
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    image = np.array(image)
    return image

def fiveNumSummary(image: np.ndarray):
    pixels = image.flatten()

    return {
        "min": np.min(pixels),
        "Q1": np.percentile(pixels, 25),
        "median": np.median(pixels),
        "Q3": np.percentile(pixels, 75),
        "max": np.max(pixels)
    }

def pixelFrequency(image: np.ndarray) -> np.ndarray:
    return np.bincount(image.flatten(), minlength=256)

def main(argc:int, *argv:str) -> int: 
    img = imageToNP(Path(IMG))
    print(f"Image shape: {img.shape}")
    print(f"Five-number summary: {fiveNumSummary(img)}")
    print(f"{img[240,320]}")
    print(f"Pixel frequency: {pixelFrequency(img)}")
    return 0

if __name__ == "__main__":
    arv = __import__('sys').argv
    exit(main(len(arv), *arv))