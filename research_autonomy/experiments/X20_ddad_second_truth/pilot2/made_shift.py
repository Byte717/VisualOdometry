"""X20, last pilot: does the measurement notice a laser that does not fit the photo? On the made-up street of the first
pilot (truth known), the depth file is moved down by 5 rows; the photos stay.   python made_shift.py FROM_TRUTH TO_TRUTH
"""
import glob
import os
import shutil
import sys

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo


def main(argc: int, *argv: str) -> int:
    for f in glob.glob(f'{argv[1]}/val/*/*/depth.png'):
        to = os.path.dirname(f).replace(argv[1], argv[2])
        os.makedirs(to, exist_ok=True)
        for n in ('image.jpg', 'meta.json'):
            shutil.copy(f'{os.path.dirname(f)}/{n}', to)
        im = Image.open(f)
        info = PngInfo()
        for k in ('near', 'far', 'unit'):
            if k in im.info:
                info.add_text(k, im.info[k])
        a = np.asarray(im)
        b = np.zeros_like(a)
        b[5:] = a[:-5]
        Image.fromarray(b).save(f'{to}/depth.png', pnginfo=info)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
