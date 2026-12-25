"""Height or squeeze on things standing up: the truck adviser's stored likeness (hs.pkl), counted with the tilt taken from the road and with the tilt free."""
import pickle, numpy as np
O = pickle.load(open('hs.pkl', 'rb')); J = lambda o, c: o['ch'].startswith(c)
print('keys', len(O))
for how in ('tilt from the road', 'tilt free, one per camera', 'no tilt'):
    T = []
    for k in 'CB':
        for c in ('CAMERA_LEFT', 'CAMERA_RIGHT'):
            Q = [o for o in O if o['k'] == k and J(o, c)]; Rd = [o for o in Q if 'road' in o]
            for nm in ('3-12 m', '12-30 m'):
                R = [o for o in Rd if nm in o]
                if not R: continue
                src = Rd if how == 'tilt from the road' else R; key = 'road' if how == 'tilt from the road' else nm
                j = {m: 6 if how == 'no tilt' else int(np.nanargmax(np.nanmean([o[key][m] for o in src], 0))) for m in ('height', 'scale')}
                d = np.array([o[nm]['height'][j['height']]-o[nm]['scale'][j['scale']] for o in R]); T += [(k+c[7:], x) for x in d if np.isfinite(x)]
    x = np.array([t[1] for t in T]); cams = sorted({t[0] for t in T}); print(f'{how:28s} height better than squeeze in {(x > 0).sum()} of {len(x)}, mean {x.mean():+.4f};', {c: f"{sum(v > 0 for a, v in T if a == c)}/{sum(a == c for a, _ in T)}" for c in cams})
