import time
import numpy as np


def main(argc: int, *argv: str) -> int:
    r = np.random.default_rng(1)
    for n in (20, 28):
        t = time.time(); W = r.multinomial(n, np.full(n, 1/n), 1_000_000); print(n, W.shape, time.time()-t)
    t = time.time(); x = np.fft.rfft(np.zeros(2**24)); print('rfft 2^24', time.time()-t)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
