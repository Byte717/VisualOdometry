"""NYU and iBims (diagnostic only, never used to choose): as is, with the two training-photo constants, with a 3-pixel grey margin."""
import numpy as np
import common as C
from verify import constants
for split in ('nyu', 'ibims'):
    a = np.load(C.HERE / ('%s_clean.npz' % split))
    try:
        b = np.load(C.HERE / ('%s_z0.99.npz' % split))
    except FileNotFoundError:
        b = None
    rows = []
    for m in ('s0', 's1', 's2'):
        size, focal = constants(m)
        q, df = a[m + '_q'].astype(float), a[m + '_df'].astype(float)
        r = [C.absrel(q).mean(), C.absrel(q, -size - focal).mean(), C.absrel(q, -size - focal - .02).mean(), C.absrel(b[m + '_q'].astype(float)).mean() if b is not None else np.nan, C.absrel(q, -df).mean(), C.absrel(q, -df - size).mean()]
        rows.append(r)
        print(split, m, 'guessed: as is %.4f, constants %.4f, constants and -.02 %.4f, grey margin %.4f | camera given: as is %.4f, size constant %.4f' % tuple(r))
    print(split, 'mean', np.round(np.mean(rows, 0), 4))
