"""Blind recount of R (frames L, W) and G (L). Shares only the counting functions of e28_without_diode.py."""
import gzip, json, sys
import numpy as np
sys.path.insert(0, 'research_autonomy/code/x12')
from e28_without_diode import means, mean, gain, read_public, SEVEN

MEM = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
E, ds, block, pl, lost = read_public()
z = np.load('research_autonomy/results/dimed_errors/errors_44runs.npz')
fn = z['fn'].astype(str)[np.isfinite(z['E']).all(1)]
keys = list(zip(ds, fn))

def load(name, keep):
    out = {}
    for r in map(json.loads, gzip.open(f'research_autonomy/results/{name}/records.jsonl.gz', 'rt')):
        if r['cam'] == 'U' and r['model'] in MEM and keep(r):
            k = (r['set'], r['id'], r['model'], r['frame'])
            assert k not in out, k
            out[k] = np.nan if r['e'] is None else r['e']
    return out

low = load('x25', lambda r: r['level'] == 'low')
x22 = load('x22', lambda r: r['frame'] == 'W')

def column(d, m, frame):
    return np.array([d.get((s, f, m, 'W' if s == 'DIODE' else frame), np.nan) for s, f in keys])

for frame in 'LW':
    few = np.mean([column(low, m, frame) for m in MEM], 0)
    if frame == 'L':
        most = np.mean([E[m] for m in MEM], 0)
    else:
        most = np.mean([np.where(ds == 'DIODE', E[m], column(x22, m, 'W')) for m in MEM], 0)
    ok = np.isfinite(few) & np.isfinite(most)
    X = np.abs(np.stack([few, most, E[MEM[0]]], 1))[ok]
    M = means(X, ds[ok], block[ok], sets=SEVEN)
    m = mean(M, SEVEN)
    r = m[:, 0] / m[:, 1]
    print(frame, 'photos', int(ok.sum()), 'lost', int((~ok).sum()), 'unpublished-lost', lost)
    print(frame, 'R %.6f [%.6f, %.6f]' % (r[0], *np.percentile(r[1:], [2.5, 97.5])))
    if frame == 'L':
        print(frame, 'G %.4f [%.4f, %.4f]' % tuple(gain(M, 0, 2, SEVEN)))
        print('A most L %.5f' % m[0, 1])
    print(frame, 'per set', {s: int((ds[ok] == s).sum()) for s in SEVEN})
