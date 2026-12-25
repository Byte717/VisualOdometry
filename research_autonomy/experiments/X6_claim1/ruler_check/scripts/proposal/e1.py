# reads the gate adviser's stored scores only; compares near sets, limits, and rules per place
import sys; sys.dont_write_bytecode = True
import glob, os, numpy as np
D = '/private/tmp/claude-501/s/926784174036/scratchpad/gate_adv/'; sys.path.insert(0, D); os.chdir(D)
from w3 import C3, G3, M3, NM3
def load(kind, lo=0, hi=10**9):
    F = sorted((int(f.split('_')[-1][:-4]), f) for f in glob.glob(f'out/v3{kind}_*.npz') if os.path.getsize(f)); F = [(k, f) for k, f in F if lo <= k < hi]; Z = [np.load(f, allow_pickle=True) for _, f in F]; return [k for k, _ in F], np.stack([d['O'] for d in Z]).astype(np.float32), np.stack([d['n'] for d in Z])
ring = ((C3 >= 20) & (G3 <= .25)) | ((C3 == 0) & (G3 >= 2)) | ((C3 == 25) & (G3 == 1))
n5 = ((C3 <= 5) & (G3 == 0)) | ((C3 == 0) & (G3 <= .25)); n5t = (C3 <= 5) & (G3 <= .25); n5t5 = (C3 <= 5) & (G3 <= .5)
print('moves', {k: int(v.sum()) for k, v in dict(ring=ring, n5=n5, n5t=n5t, n5t5=n5t5).items()})
if __name__ == '__main__':
    for kind in ('road', 'foot'):
        K, O, n = load(kind); ok = n >= 50; print(kind, len(K), 'scenes'); print(' '*22, *[f'{q[:7]:>7}' for q in NM3])
        for nm, a in dict(n5=n5, n5t=n5t, n5t5=n5t5).items():
            for m in (1., .97, 1.03):
                for c in (1.3,):
                    A = O[..., a].max(-1); y = (A >= m*O[..., ring].max(-1)) & (A >= c*O[..., ring].mean(-1)); print(f'{nm:6s} margin {m:4.2f}       ', *[f'{y[:, :, j][ok[:, :, j]].mean():7.2f}' for j in range(len(NM3))])
