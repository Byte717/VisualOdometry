import numpy as np, collections, re
z = np.load('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/dimed_errors/errors_44runs.npz')
ds, pl, fn = z['ds'].astype(str), z['pl'].astype(str), z['fn'].astype(str)
def place(s, f):
    p = f.split('/'); return p[0] if s in ('KITTI', 'ETH3D') else '/'.join(p[1:4]) if s == 'DIODE' else re.match(r'scene\d+', p[0])[0] if s == 'HAMMER' else int(re.findall(r'\d+', f)[-1])//8 if s == 'NYUv2' else int(p[1])//80 if s == 'DDAD' else f
for s in ['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']:
    k = ds == s; P = collections.Counter(place(s, f) for f in fn[k]); print(s, len(P), 'npz pl:', len(set(pl[k])), 'min/max photos per place', min(P.values()), max(P.values()))
# DDAD frame ids
d = sorted({int(f.split('/')[1]) for f in fn[ds=='DDAD']}); print('DDAD frames', d[:5], d[-5:], len(d))
print('DDAD cams', collections.Counter(f.split('/')[2] for f in fn[ds=='DDAD']))
print('HAMMER', collections.Counter(f.split('/')[0] for f in fn[ds=='HAMMER']))
print('DIODE scenes', len({'/'.join(f.split('/')[1:3]) for f in fn[ds=='DIODE']}))
