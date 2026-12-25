import numpy as np, re, sys
z = np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz')
E, runs, ds, pl, fn = z['E'], list(z['runs']), z['ds'], z['pl'], z['fn']
print(E.shape, 'nan per run:', {r: int(np.isnan(E[:, j]).sum()) for j, r in enumerate(runs) if np.isnan(E[:, j]).any()})
SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
def place(s, f):
    p = f.split('/'); return p[0] if s in ('KITTI', 'ETH3D') else '/'.join(p[1:4]) if s == 'DIODE' else re.match(r'scene\d+', p[0])[0] if s == 'HAMMER' else int(re.findall(r'\d+', f)[-1])//8 if s == 'NYUv2' else int(p[1])//80 if s == 'DDAD' else f
def macro(e, mode):
    out = []
    for s in SEVEN:
        m = (ds == s) & np.isfinite(e)
        if mode == 'photo': out.append(np.abs(e[m]).mean()); continue
        if mode == 'block': keys = [place(s, f) for f in fn[m]]
        else: keys = list(pl[m])
        d = {}
        for k, x in zip(keys, np.abs(e[m])): d.setdefault(k, []).append(x)
        out.append(np.mean([np.mean(v) for v in d.values()]))
    return np.mean(out), out
for r in ['moge2', 'moge2_withK', 'metricanything_pointmap', 'depthpro2_h']:
    e = E[:, runs.index(r)]
    for mode in ('photo', 'block', 'npzplace'):
        m, per = macro(e, mode); print(r, mode, round(m, 4), [round(x, 3) for x in per])
for s in SEVEN:
    m = ds == s; print(s, m.sum(), 'blocks', len({place(s, f) for f in fn[m]}), 'npz places', len(set(pl[m])))
