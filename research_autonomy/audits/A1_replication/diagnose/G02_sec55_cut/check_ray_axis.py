"""Diagnosis A1/G02_sec55_cut, row L351.7: ray length over axis depth for DIODE's 1,024 x 768 photos.
Source: code/x12/ray_axis_made_up.py (16-px grid of pixel centres 8, 24, ..., FX 1336, FY 1321; prints median and mean). Here: that grid and all pixels, both lenses.
usage: ~/.venvs/orin/bin/python -I check_ray_axis.py > check_ray_axis.out.txt"""
import numpy as np


def main(argc: int, *argv: str) -> int:
    W, H = 1024, 768
    for name, step, off in (('source grid (every 16 px from 8, centre W/2, H/2)', 16, 8), ('all pixel centres (u+.5, v+.5)', 1, .5)):
        u, v = np.meshgrid(np.arange(off, W, step), np.arange(off, H, step)); u, v = u.ravel() - W / 2, v.ravel() - H / 2
        for fx, fy in ((1336., 1321.), (1321., 1321.)):
            q = np.sqrt(1 + (u / fx) ** 2 + (v / fy) ** 2)
            print(f'{name}, fx {fx:.0f} fy {fy:.0f}: median ratio-1 {100 * (np.median(q) - 1):.2f}%, mean ratio-1 {100 * (q.mean() - 1):.2f}%, mean ln {100 * np.log(q).mean():.2f}%, 1-mean(1/ratio) {100 * (1 - (1 / q).mean()):.2f}%')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
