"""architecture-2. usage: python test.py <normals dir> dev|judge"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); import lib

F3 = lambda f: 'ETH3D' if f.startswith('ETH3D') else f
KS = [0, .3, 1, 3, 10, 30, 100, 300]


def normals(P, s=2):
    """Normals of a point map by central differences, facing the camera, and a mask of smooth interior pixels."""
    n = np.full_like(P, np.nan); dx, dy = P[s:-s, 2*s:]-P[s:-s, :-2*s], P[2*s:, s:-s]-P[:-2*s, s:-s]; c = np.cross(dx, dy); c /= np.linalg.norm(c, axis=-1, keepdims=True)+1e-12; c *= -np.sign(c[..., 2:])
    z = P[s:-s, s:-s, 2]; ok = (abs(dx[..., 2]) < .05*z) & (abs(dy[..., 2]) < .05*z); c[~ok] = np.nan; n[s:-s, s:-s] = c; return n


def read(m, n, mask):
    """Weighted median of the log ratio of tangents; m from the normal head, n from the point map."""
    tm, tn = np.hypot(m[..., 0], m[..., 1]), np.hypot(n[..., 0], n[..., 1]); zm, zn = abs(m[..., 2]), abs(n[..., 2])
    with np.errstate(all='ignore'):
        cos = (m[..., 0]*n[..., 0]+m[..., 1]*n[..., 1])/(tm*tn); r = np.log(tm/zm)-np.log(tn/zn); w = np.sin(2*np.arctan2(tn, zn))**2; ok = mask & np.isfinite(r) & np.isfinite(cos) & (cos > np.cos(np.radians(15))) & (w > 1e-3)
    if ok.sum() < 100:
        return 0., 0.
    v, q = r[ok], w[ok]; i = np.argsort(v); c = np.cumsum(q[i]); W = np.where(ok, w, 0); h, k = [x//16*16 for x in W.shape]; return float(v[i][np.searchsorted(c, c[-1]/2)]), float(W[:h, :k].reshape(h//16, 16, k//16, 16).mean((1, 3)).sum())


def main(argc, *argv):
    d, half = Path(argv[1]), argv[2]; H = lib.half_map(); pk = {(r['family'], r['scene'], r['id']): r for x in lib.VIDEO for r in lib.pack(x, 'all')}; R = []; M = {}
    for r in map(json.loads, open(d/'index.jsonl')):
        k = (r['family'], r['scene'], r['id'])
        if half == 'dev' and H[k[:2]] != 'dev':
            continue
        z = np.load(d/r['file']); P, m = z['points'].astype(np.float64), z['normal'].astype(np.float64); h, w = z['hw']; mask = z['mask'].astype(bool) & np.isfinite(P).all(-1) & (P[..., 2] > 0); P[~mask] = np.nan
        m *= -np.sign(m[..., 2:]); n = normals(P); at = float(np.log((z['K'][0, 0]/w)/z['intrinsics'][0, 0])); Q = P.copy(); Q[..., 2] *= np.exp(at)
        old = M.get(P.shape); M[P.shape] = m; uvz = pk[k].load()['truth_uvz']
        with np.errstate(all='ignore'):
            e = lib.err(np.log(P[..., 2]), uvz)
        R.append(dict(k=k, half=H[k[:2]], f=F3(k[0]), a=at, e=e, main=read(m, n, mask), shuffled=read(old, n, mask) if old is not None else (0., 0.), oracle=read(normals(Q), n, mask)))
    bad = sum(not np.isfinite(r['e']) for r in R); print(len(R), 'images', bad, 'without a depth error; oracle error median %.4f' % np.median([abs(r['oracle'][0]-r['a']) for r in R])); assert not bad
    fams = sorted({r['f'] for r in R}); J = [r for r in R if r['half'] == half]; out = dict(half=half, images=len(J), oracle_abs_err=float(np.median([abs(r['oracle'][0]-r['a']) for r in R])))
    for nm in ('main', 'shuffled', 'offset only'):
        new = {}; o = out[nm] = dict(families={})
        for f in fams:
            tr = [r for r in R if r['half'] == 'dev' and r['f'] != f]; te = [r for r in J if r['f'] == f]; best = (9e9,)
            src = 'main' if nm == 'offset only' else nm
            for kk in KS if nm != 'offset only' else [np.inf]:
                g = lambda q: np.array([0. if np.isinf(kk) else r[src][0]*r[src][1]/(r[src][1]+kk+1e-9) for r in q]); a = np.array([r['a'] for r in tr]); c = float(np.median(g(tr)-a)); L = np.mean([np.mean(abs(g(tr)-c-a)[[r['f'] == x for r in tr]]) for x in {r['f'] for r in tr}]); best = min(best, (L, kk, c), key=lambda x: x[0])
            _, kk, c = best; p = np.array([0. if np.isinf(kk) else r[src][0]*r[src][1]/(r[src][1]+kk+1e-9) for r in te])-c; a = np.array([r['a'] for r in te]); new.update({r['k']: r['e']+x for r, x in zip(te, p)})
            o['families'][f] = dict(images=len(te), spearman=float(spearmanr([r[src][0] for r in te], a)[0]), focal_before=float(np.mean(abs(a))), focal_after=float(np.mean(abs(a-p))), k=kk, offset=c)
        b = {r['k']: r['e'] for r in J}; r3 = lambda E: {(F3(k[0]), k[1], k[2]): v for k, v in E.items()}
        s = lib.judge('architecture-2', b, new, nm) if half == 'judge' else lib.compare(b, new); t = lib.compare(r3(b), r3(new)); o['three_families'] = dict(base=t['macro']['base'], new=t['macro']['new'], gain=[t['macro']['gain_pct'], *t['macro']['ci']], fam={f: v['gain_pct'] for f, v in t['families'].items()})
        print(f"{nm:12s}", ' '.join(f"{f}: rho {v['spearman']:+.2f} focal {v['focal_before']:.3f}->{v['focal_after']:.3f} (k {v['k']})" for f, v in o['families'].items()), '| |e| %.4f -> %.4f %+.1f [%.1f, %.1f]' % (t['macro']['base'], t['macro']['new'], *o['three_families']['gain']), {f: round(v, 1) for f, v in o['three_families']['fam'].items()})
    q = out['main']; two = [f for f in fams if 'Argo' not in f]; out['killed'] = bool(any(q['families'][f]['spearman'] < .3 or 1-q['families'][f]['focal_after']/q['families'][f]['focal_before'] < .15 for f in two) or q['three_families']['gain'][0] < 5 or min(q['three_families']['fam'].values()) < -5); print('killed', out['killed'])
    if half == 'judge':
        json.dump(out, open(Path(__file__).parent/'result.json', 'w'), indent=1, default=str)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
