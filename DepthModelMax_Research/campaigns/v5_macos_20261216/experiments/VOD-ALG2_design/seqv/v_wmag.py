"""Magnitude check of the O3 fc2 refits vs the static W-ridge arrays (fp16-range risk) and gamma2 range per block."""
import sys
sys.path.insert(0, '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/seq')
import numpy as np
from seq_common import RIDGE_NPZ, WEIGHTS
import torch


def main(argc, *argv):
    st = np.load(RIDGE_NPZ)
    sp = np.load('/private/tmp/claude-502/s/825626827942/scratchpad/alg2/seq/out/comp_absorb_sp.npz')
    blob = torch.load(WEIGHTS, map_location='cpu', weights_only=True, mmap=True)
    sd = blob['model']
    print('blk |g2| min/med/max   static max|W| max|b|   absorb_sp max|W| max|b|  rel||dW||  max|g2*dW| ')
    for k in range(24):
        g = sd[f'encoder.backbone.blocks.{k}.ls2.gamma'].float().numpy()
        ws, bs = st[f'w{k}'], st[f'b{k}']
        wa, ba = sp[f'w{k}'], sp[f'b{k}']
        dW = wa - ws
        print(f'{k:2d} {np.abs(g).min():.2e}/{np.median(np.abs(g)):.2e}/{np.abs(g).max():.2e}  '
              f'{np.abs(ws).max():9.3f} {np.abs(bs).max():9.3f}   {np.abs(wa).max():9.3f} {np.abs(ba).max():9.3f}  '
              f'{np.linalg.norm(dW) / np.linalg.norm(ws):.3f}  {np.abs(g[:, None] * dW).max():.3e}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
