"""python run.py <seconds> <part 0/1>: works down the job list, one file per scene. The question itself is proto.py's own laid(); I only store every score."""
import os, sys, time; sys.dont_write_bytecode = True
import numpy as np, cv2, w
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/X6_claim1/ruler_check')
import proto as p
from scipy.spatial.transform import Rotation as Ro
t = p.t; I = np.eye(3)
LINE = np.arange(-.15, .151, .025); EX = [np.r_[I[k]*s, 0, 0, 0] for k in range(3) for s in LINE]+[np.r_[0, 0, 0, I[k]*s] for k in range(3) for s in (-1, -.5, -.3, -.2, -.1, .1, .2, .3, .5, 1)]; ALL = np.r_[p.NEAR, p.FAR, np.array(EX)]; RT = Ro.from_rotvec(np.radians(ALL[:, 3:])).as_matrix().astype(np.float32); SH = ALL[:, :3].astype(np.float32)
def score(P, r, img, mask):
    """Every place's score (same sum as laid(); checked against it below)."""
    E, N = p.outlines(P, r, mask)
    if len(E) < 50: return len(E), None
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2*r['wh'][0]/800); G = [cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)]; m = np.hypot(*G); m = m+np.quantile(m, .9)+1e-9; G = [x/m for x in G]; E, N, K = E.astype(np.float32), N.astype(np.float32), np.array(r['K'], np.float32); o = []
    for a in range(0, len(ALL), 128):
        X = np.einsum('mij,nj->mni', RT[a:a+128], E)+SH[a:a+128, None]; z = np.maximum(X[..., 2], .05); u, v = (K[i, i]*X[..., i]/z+K[i, 2] for i in (0, 1)); o.append(abs(cv2.remap(G[0], u, v, 1)*N[:, 0]+cv2.remap(G[1], u, v, 1)*N[:, 1]).mean(1))
    return len(E), np.concatenate(o)
def harm(P, r, true):
    """middle ln error of the truth over the whole photo and near (2-4 m on foot, 5-10 m on trucks)"""
    G = t.cells(P, np.zeros(len(P), bool), r)[0]; h = np.isfinite(G[0]); a, b = (2, 4) if r['set'] == 'wanderland' else (5, 10)
    with np.errstate(all='ignore'): e = np.log(G[0][h]/true(G[1][h], G[2][h]))
    q = lambda m: float(np.nanmedian(e[m])) if m.sum() >= 20 else np.nan; d = G[0][h]; return q(np.isfinite(e)), q((d >= a) & (d < b) & np.isfinite(e))
def rnd(g, cm, deg): a, b = g.normal(size=3), g.normal(size=3); return cm*a/np.linalg.norm(a), deg*b/np.linalg.norm(b)
def conditions(st, i, g):
    o, z = {}, np.zeros(3); o['right'] = z, z; o['2cm'] = rnd(g, 2, .1); o['4cm'] = rnd(g, 4, .2)
    if st == 'trucks':
        a = np.radians((-15, 15)[i]); f = w.yaw(a).T@np.array([0, 0, 1.]); o['low'] = np.array([0, 4.4, 0]), z; o.update({f'late{k}': (f*k, z) for k in (14, 28, 42)}); o['low+late28'] = f*28+np.array([0, 4.4, 0]), z
    else: o['filed'] = np.array([2.7, -4.1, -4.4]), z; o['filed_r'] = np.array([-2.7, 4.1, 4.4]), z
    for n, v in (('side', (1, 0, 0)), ('down', (0, 1, 0)), ('ahead', (0, 0, 1))): o.update({f'{n}{k}': (k*np.array(v, float), z) for k in (10, 15, 25)})
    return o
JOBS = [(k, s, l, None) for s in range(16) for l in ('day', 'blur', 'night') for k in w.FOOT+w.ROAD if l == 'day' or s < 10]+[(k, s, 'day', 380) for s in range(8) for k in w.FOOT]
if __name__ == '__main__':
    t0 = time.time(); os.makedirs('out', exist_ok=True)
    for j, (k, s, l, wide) in enumerate(JOBS):
        f = f'out/{k}_{s}_{l}_{wide or 0}.npz'
        if j % 2 != int(sys.argv[2]) or os.path.exists(f): continue
        if time.time()-t0 > float(sys.argv[1]): print('more'); break
        g = np.random.default_rng([3, s, j]); S = w.scene(k, 1000+s, l, wide); X = w.scene(k, 5000+s, l, wide); o = {}
        for i, (r, img, mask, P, true) in enumerate(S):
            for n, (cm, deg) in conditions(r['set'], i, g).items():
                C = p.shifted(P, cm, deg); q, v = score(C, r, img, mask); o[f'{n}|{i}'] = np.r_[q, harm(C, r, true), v if v is not None else np.full(len(ALL), np.nan)].astype(np.float32)
                if i == 0 and s == 0 and n == '4cm' and v is not None: y = p.laid(C, r, img, mask); assert abs(y['near']-v[:33].max())+abs(y['far']-v[33:7813].max())+abs(y['mean']-v[33:7813].mean()) < 1e-5
            q, v = score(X[i][3], r, img, mask); o[f'other|{i}'] = np.r_[q, harm(X[i][3], r, true), v if v is not None else np.full(len(ALL), np.nan)].astype(np.float32)
            if k == 'city': q, v = score(P, r, img, None); o[f'nomask|{i}'] = np.r_[q, 0, 0, v if v is not None else np.full(len(ALL), np.nan)].astype(np.float32)
        np.savez_compressed(f+'.tmp.npz', **o); os.rename(f+'.tmp.npz', f)
    else: print('all done')
