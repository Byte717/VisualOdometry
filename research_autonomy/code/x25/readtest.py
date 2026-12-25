"""CPU only, no model: is the cut photo of X25's reader the same as X22's, and what does DIODE give? usage: python readtest.py <list.json>"""
import importlib.util
import os
import sys
import numpy as np
VO = os.environ['VO']; s_ = importlib.util.spec_from_file_location('x25_run', f'{VO}/code/x25/run.py'); T = importlib.util.module_from_spec(s_); s_.loader.exec_module(T)


def main(argc: int, *argv: str) -> int:
    A, B = T.X.Photos(argv[1]), T.Photos(argv[1])
    for s, v in B.list.items():
        for k in (0, 20):
            b = B.read((s, k))[4]; print(s, k, [(w[0], w[1].shape, int((w[2] > 0).sum()), np.round([w[3][0, 0], w[3][1, 1]], 2).tolist()) for w in b], end=' ')
            if s == 'DIODE': print(T.lens(b[0][3])[[0, 1], [0, 1]]); continue
            r = A.read((s, k)); a = dict(W=r[3:6], L=r[7]); print('same as X22:', all(np.array_equal(a[w[0]][j], w[j+1]) for w in b for j in range(3)))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
