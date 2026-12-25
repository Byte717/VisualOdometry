"""X20, last pilot: test on a made-up street (truth known; the first pilot's made_chain.py).

python made2.py BASE PART PARTS      makes 16 photos with 1 cm laser noise and measures each with the right depth file
and with the same file moved down by 5 rows (made_shift.py)
"""
import json
import os
import subprocess
import sys

import cv2

import made_chain as C
import run2


def main(argc: int, *argv: str) -> int:
    cv2.setNumThreads(1)
    base, part, parts = argv[1], int(argv[2]), int(argv[3])
    for seed in range(16)[part::parts]:
        scene, cam, b = f'made{seed % 4}', f'C{seed // 4}', f'{base}/{seed}'
        case = ['plain', 'cars', 'plain', 'egoS'][seed // 4]
        os.makedirs(b, exist_ok=True)
        p, c = C.make(case, seed, b, 9 if seed % 3 else 17, scene, cam, .01)
        subprocess.run([sys.executable, 'made_shift.py', f'{b}/truth', f'{b}/moved'], check=True)
        for t in ('truth', 'moved'):
            r = run2.photo(dict(cameras={cam: c}), f'{b}/clips', scene, p, f'{b}/{t}')
            r['id'] = f"{r['id']}/{t}"
            print(json.dumps(dict(seed=seed, case=case, file=t, halves=r['halves'], steady=r['steady_share'], drawn=r['drawn'], change=float(run2.np.median(r['pixels']['change'])) if r['drawn'] else None)), flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
