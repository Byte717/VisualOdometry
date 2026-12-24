"""train_c1.py panel ..., with each photo first put through the steps the training views went through (long side at most 700 pixels, JPEG 95)."""
import sys

import cv2

import train_c1 as t

_prep = t.prep


def prep(im):
    k = 700/max(im.shape[:2]); im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im
    return _prep(cv2.imdecode(cv2.imencode('.jpg', im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1], 1)[..., ::-1])


if __name__ == '__main__':
    argv = sys.argv; assert argv[1] == 'panel'; t.prep = prep
    exit(t.main(len(argv), *argv))
