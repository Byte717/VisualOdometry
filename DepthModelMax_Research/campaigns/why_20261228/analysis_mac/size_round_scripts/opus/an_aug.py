"""The lean on the training pipeline's own draws, by zoom."""
import numpy as np
import common as C
d = np.load(C.HERE / 'aug.npz')
z, src = d['zoom'], d['source']
print('photos', len(z), 'zoom range', z.min(), z.max(), 'finite', all(np.isfinite(d[k]).all() for k in d.files if d[k].dtype.kind == 'f'))
for m in ('s0', 's1', 's2'):
    s, f = np.median(d[m + '_q'], 1), d[m + '_df']
    print(m, 'all %+.3f' % s.mean(), '| border (zoom<1) size %+.3f focal %+.3f | no border size %+.3f focal %+.3f |' % (s[z < 1].mean(), f[z < 1].mean(), s[z >= 1].mean(), f[z >= 1].mean()),
          'no border by zoom:', ' '.join('%.2f-%.2f %+.3f/%+.3f' % (a, b, s[(z >= a) & (z < b)].mean(), f[(z >= a) & (z < b)].mean()) for a, b in ((1, 1.05), (1.05, 1.1), (1.1, 1.15), (1.15, 1.2), (1.2, 1.26))))
