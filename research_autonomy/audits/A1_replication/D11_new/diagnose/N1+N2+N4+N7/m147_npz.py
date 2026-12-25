"""Diagnose M147.w3: are the four DDAD ids of the two duplicate images (found by md5 of all 1,000 image.jpg on iLab,
see ddad_dups.out.txt) all in the evaluated set, with different published errors? Read-only."""
import numpy as np


def main(argc: int, *argv: str) -> int:
    z = np.load(argv[1]); ds = z['ds'].astype(str); fn = z['fn'].astype(str); runs = [str(r) for r in z['runs']]
    print('DDAD photos in npz:', int((ds == 'DDAD').sum()))
    j = runs.index('moge2'); k = runs.index('unidepth_v2')
    for a, b in (('val/000148/CAMERA_05', 'val/001879/CAMERA_05'), ('val/001705/CAMERA_05', 'val/002506/CAMERA_05')):
        ia = np.where((ds == 'DDAD') & (fn == a))[0]; ib = np.where((ds == 'DDAD') & (fn == b))[0]
        print(f'{a}: rows {ia.tolist()}, {b}: rows {ib.tolist()}; e moge2 {z["E"][ia, j]} vs {z["E"][ib, j]}; '
              f'e unidepth_v2 {z["E"][ia, k]} vs {z["E"][ib, k]}; place labels {z["pl"][ia]} vs {z["pl"][ib]}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
