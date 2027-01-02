"""Two constants per model, fitted on clean training photos: the mean focal error and the mean camera-given size error (rooms weighted
equally, then the two sources equally).  Applied to development with the camera guessed and given; seeds' spread before and after."""
import numpy as np
import common as C
d = np.load(C.HERE / 'clean.npz')
src, grp = d['source'], d['group']
def room_mean(v, name):
    i = src == name
    return np.mean([v[i & (grp == g)].mean() for g in np.unique(grp[i])])
def dev(q, shift):
    x = [C.absrel(q[src == n], shift).mean() for n in ('arkit_dev', 'hypersim_dev')]
    return x + [np.mean(x)]
rows = {}
for m in ('s0', 's1', 's2'):
    q, df = d[m + '_q'].astype(float), d[m + '_df'].astype(float)
    s = np.median(q, 1)
    f = np.mean([room_mean(df, n) for n in ('arkit', 'hypersim')])
    k = np.mean([room_mean(s - df, n) for n in ('arkit', 'hypersim')])
    qk = q - df[:, None]
    print(m, 'fitted: focal %+.3f, size %+.3f' % (-f, -k))
    for tag, a in (('U as is', dev(q, 0)), ('U two constants', dev(q, -f - k)), ('K as is', dev(qk, 0)), ('K size constant', dev(qk, -k))):
        rows.setdefault(tag, []).append(a[2])
        print('   %-16s %.4f %.4f = %.4f' % (tag, *a))
for tag, v in rows.items():
    print('%-16s seeds %s mean %.4f range %.4f sd %.4f' % (tag, np.round(v, 4), np.mean(v), np.ptp(v), np.std(v, ddof=1)))
