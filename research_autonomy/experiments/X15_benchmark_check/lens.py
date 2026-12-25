"""Which lens do the DIODE photos have? Part A of RULES.md. Photos only: no depth, no model.
usage: python lens.py run  ROOT NAMES.txt OUT.json [workers]     ROOT holds .../<name>/image.jpg
       python lens.py made CASE ROOT NAMES.txt [workers]         writes made-up photos under the real names; CASE = L887 L1321 EVEN F1100 TURN SQUARE F1345"""
import collections
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

cv2.setNumThreads(1)                                                        # shared machine: one thread per process
W, H, SEED = 1024, 768, 20261224
PPD = W / 60
LENS = dict(L887=(886.81, 927.06), L1321=(1321.38, 1321.74), EVEN=None)
LEVELS, SIGNS = (0, 10, 20, 30, 40, 50), [(a, b) for a in (1, -1) for b in (1, -1)]
CONV = [(a, b, c) for a, b in SIGNS for c in LEVELS]                       # turn sign, tilt sign, code of the level view
COARSE = np.exp(np.arange(np.log(.4), np.log(2.5), .01))


def parse(n):
    a = n.split('_'); return a[0], a[1], int(a[3]), int(a[4])


def pairs(names):
    P = {n: parse(n) for n in names}; by = {v: n for n, v in P.items()}; out = []
    for (sc, sn, y, t), n in sorted(by.items()):
        for kind, dy, dt in (('side', 20, 0), ('tilt', 0, 20), ('side30', 30, 0), ('tilt30', 0, 30), ('diag', 10, 10), ('diag', -10, 10)):
            m = by.get((sc, sn, (y + dy) % 360, t + dt))
            if m: out.append((kind, n, m, dy, t, t + dt))
    return out


# ---- matching ----
def feats(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if path else None
    if g is None: return None
    assert g.shape == (H, W), path
    k, d = cv2.SIFT_create(nfeatures=8000).detectAndCompute(g, None)
    return (np.array([p.pt for p in k], 'f8').reshape(-1, 2), d if d is not None else np.zeros((0, 128), 'f4'))


def match(A, B):
    if A is None or B is None: return None, 'photo missing'
    (pa, da), (pb, db) = A, B
    if min(len(pa), len(pb)) < 10: return None, 'few points'
    bf = cv2.BFMatcher(cv2.NORM_L2); f = bf.knnMatch(da, db, k=2); back = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(db, da, k=1) if m}
    q = [(m[0].queryIdx, m[0].trainIdx) for m in f if len(m) == 2 and m[0].distance < .75 * m[1].distance and back.get(m[0].trainIdx) == m[0].queryIdx]
    if len(q) < 10: return None, 'few matches'
    i, j = np.array(q).T; x, y = pa[i], pb[j]; cv2.setRNGSeed(SEED)
    M, ok = cv2.findHomography(x.astype('f4'), y.astype('f4'), cv2.RANSAC, 3., maxIters=10000, confidence=.99999)
    if M is None: return None, 'no map'
    ok = ok.ravel() > 0; n = int(ok.sum()); cells = len({(int(u // 128), int(v // 128)) for u, v in x[ok]})
    why = 'under 50 points' if n < 50 else 'under 40% of matches' if n < .4 * len(q) else 'under 6 cells' if cells < 6 else None
    return (x[ok], y[ok], M, n, len(q), cells), why


# ---- what each way of cutting predicts ----
def turn(yaw, el):
    """camera (x right, y down, z forward) to world: first tilted up by el, then turned right by yaw, degrees"""
    return Rot.from_euler('y', yaw, degrees=True).as_matrix() @ Rot.from_euler('x', el, degrees=True).as_matrix()


def predict(x, cand, s, dyaw, e1, e2):
    s = np.atleast_1d(s)
    if cand == 'EVEN':
        return x[None] + s[:, None, None] * PPD * np.array([-dyaw, e2 - e1])
    fx, fy = LENS[cand]; R = turn(dyaw, e2).T @ turn(0, e1)
    d = np.stack([(x[None, :, 0] - W / 2) / (fx * s[:, None]), (x[None, :, 1] - H / 2) / (fy * s[:, None]), np.ones((len(s), len(x)))], -1) @ R.T
    z = np.where(d[..., 2] > 1e-3, d[..., 2], 1e-3)
    return np.stack([d[..., 0] / z * fx * s[:, None] + W / 2, d[..., 1] / z * fy * s[:, None] + H / 2], -1)


def miss(x, y, cand, s, dyaw, e1, e2):
    return np.median(np.linalg.norm(predict(x, cand, s, dyaw, e1, e2) - y[None], axis=-1), axis=1)


def best(x, y, cand, *g):
    m = miss(x, y, cand, COARSE, *g); s = COARSE[int(m.argmin())]
    for step in (.001, .0001):
        c = s * np.exp(np.arange(-12, 13) * step); m = miss(x, y, cand, c, *g); s = c[int(m.argmin())]
    return float(s), float(m.min())


def free(x, y, M):
    out = None
    for f0 in (700, 900, 1100, 1300, 1600):
        K = np.array([[f0, 0, W / 2], [0, f0, H / 2], [0, 0, 1.]]); u, _, v = np.linalg.svd(np.linalg.inv(K) @ M @ K); R = u @ v; R = R * np.sign(np.linalg.det(R))

        def res(p):
            f = np.exp(p[0]); d = np.c_[(x - [W / 2, H / 2]) / f, np.ones(len(x))] @ Rot.from_rotvec(p[1:]).as_matrix().T
            return ((d[:, :2] / np.maximum(d[:, 2:], 1e-3)) * f + [W / 2, H / 2] - y).ravel()
        r = least_squares(res, np.r_[np.log(f0), Rot.from_matrix(R).as_rotvec()], loss='soft_l1', f_scale=1., x_scale=[.1, .1, .1, .1], max_nfev=200)
        if out is None or r.cost < out[0]: out = (r.cost, float(np.exp(r.x[0])), float(np.degrees(Rot.from_rotvec(r.x[1:]).magnitude())), float(np.median(np.linalg.norm(res(r.x).reshape(-1, 2), axis=1))))
    return out[1:]


def geo(p, c):
    kind, _, _, dy, t1, t2 = p; a, b, lv = c
    return a * dy, b * (t1 - lv), b * (t2 - lv)


F = {}


def one(p):
    cv2.setNumThreads(1)
    r = dict(kind=p[0], a=p[1], b=p[2], dy=p[3], t=p[4], t2=p[5])
    m, why = match(F[p[1]], F[p[2]])
    if m: r.update(n=m[3], matches=m[4], cells=m[5])
    if why: return dict(r, why=why)
    x, y, M = m[:3]; r['free'] = free(x, y, M); r['cand'] = {}
    for c in LENS:
        q = []
        for conv in CONV:
            g = geo(p, conv); q.append((*best(x, y, c, *g), float(miss(x, y, c, 1., *g)[0])))
        r['cand'][c] = q
    return r


def rng95(v, sc, n=10000):
    """median and rough 95% range, scenes redrawn"""
    v, sc = np.asarray(v, float), np.asarray(sc); S = sorted(set(sc)); g = np.random.default_rng(SEED); by = [v[sc == s] for s in S]
    d = [np.median(np.concatenate([by[i] for i in g.integers(len(S), size=len(S))])) for _ in range(n)]
    return [float(np.median(v)), *map(float, np.percentile(d, [2.5, 97.5]))]


def judge(R):
    dec = [r for r in R if r['kind'] in ('side', 'tilt')]; use = [r for r in dec if 'why' not in r]; out = dict(pairs=len(dec), usable=len(use), kinds=dict(collections.Counter(r['kind'] for r in use)), dropped=dict(collections.Counter(r['kind'] + ': ' + r['why'] for r in dec if 'why' in r)), scenes=dict(collections.Counter(r['a'].split('_')[0] for r in use)))
    kinds = [[r for r in use if r['kind'] == k] for k in ('side', 'tilt')]
    if not all(kinds): return dict(out, winner='open', answer='open')
    pick = {c: int(np.argmin([sum(np.median([r['cand'][c][k][1] for r in q]) for q in kinds) for k in range(len(CONV))])) for c in LENS}
    s = {c: np.array([r['cand'][c][pick[c]][0] for r in use]) for c in LENS}; m1 = {c: np.array([r['cand'][c][pick[c]][2] for r in use]) for c in LENS}; mb = {c: np.array([r['cand'][c][pick[c]][1] for r in use]) for c in LENS}
    side = np.array([r['kind'] == 'side' for r in use]); sc = [r['a'].split('_')[0] for r in use]; f = np.array([r['free'][0] for r in use]); th = np.array([r['free'][1] for r in use]); win = []
    for c in LENS:
        near = (s[c] >= .95) & (s[c] <= 1.05); riv = np.min([m1[o] for o in LENS if o != c], 0)
        q = dict(signs=CONV[pick[c]], near=float(near.mean()), near_side=float(near[side].mean()), near_tilt=float(near[~side].mean()), s_side=rng95(s[c][side], np.array(sc)[side]), s_tilt=rng95(s[c][~side], np.array(sc)[~side]), miss_as_stated=[float(np.median(m1[c][i])) for i in (side, ~side)], miss_best=[float(np.median(mb[c][i])) for i in (side, ~side)], beats_rivals=float((m1[c] < riv).mean()))
        q['m1'] = bool(len(use) >= 100 and side.sum() >= 30 and (~side).sum() >= 30 and len(set(sc)) >= 4)
        q['m2'] = bool(q['near'] >= .9 and q['near_side'] >= .8 and q['near_tilt'] >= .8)
        q['m3'] = bool(max(q['miss_best']) <= 3 and q['beats_rivals'] >= .9); q['exact'] = bool(max(q['miss_as_stated']) <= 3)
        q['m4'] = c == 'EVEN' or bool(all(abs(np.median(f[i]) / v - 1) <= .1 and abs(np.median(th[i]) - 20) <= 1 for i, v in zip((side, ~side), LENS[c])))
        out[c] = q; win += [c] * (q['m1'] and q['m2'] and q['m3'] and q['m4'])
    q = [np.array(sc)[i] for i in (side, ~side)]; out.update(fx=rng95(f[side], q[0]), fy=rng95(f[~side], q[1]), turn_side=rng95(th[side], q[0]), turn_tilt=rng95(th[~side], q[1]), free_miss=float(np.median([r['free'][2] for r in use])), winner=win[0] if len(win) == 1 else 'open')
    out['answer'] = out['winner'] if out['winner'] == 'open' or out[out['winner']]['exact'] else out['winner'] + ', within 5%'
    tab = lambda key: {str(k): dict(n=len(i), **{c: float(np.median(s[c][i])) for c in LENS}, free_f=float(np.median(f[i])), free_turn=float(np.median(th[i]))) for k in sorted({key(r) for r in use}) for i in [[j for j, r in enumerate(use) if key(r) == k]]}
    out['by_scene'], out['by_kind'], out['by_tilt'] = tab(lambda r: r['a'].split('_')[0]), tab(lambda r: r['kind']), tab(lambda r: f"{r['kind']} {r['t']:02d}")
    out['other_pairs'] = {}
    for k in ('side30', 'tilt30', 'diag'):
        o = [r for r in R if r['kind'] == k and 'why' not in r]; out['dropped'].update(collections.Counter(k + ': ' + r['why'] for r in R if r['kind'] == k and 'why' in r))
        if o: out['other_pairs'][k] = dict(n=len(o), all=sum(r['kind'] == k for r in R), **{c: float(np.median([r['cand'][c][pick[c]][0] for r in o])) for c in LENS}, **{c + '_near': float(np.mean([.95 <= r['cand'][c][pick[c]][0] <= 1.05 for r in o])) for c in LENS}, free_f=float(np.median([r['free'][0] for r in o])), free_turn=float(np.median([r['free'][1] for r in o])))
    return out


def run(root, names, outp, workers=12):
    names = [l.strip() for l in open(names) if l.strip()]; path = {}
    for r, _, fs in os.walk(root):
        if 'image.jpg' in fs: path[os.path.basename(r)] = os.path.join(r, 'image.jpg')
    lost = [n for n in names if n not in path]; print(len(names), 'names,', len(lost), 'photos missing', flush=True)
    with Pool(workers) as po: F.update(zip(names, po.map(feats, [path.get(n) for n in names], chunksize=4)))
    P = pairs(names); assert len(names) == 771 and sum(p[0] in ('side', 'tilt') for p in P) == 675
    with Pool(workers) as po: R = po.map(one, P, chunksize=2)
    J = judge(R); assert J['pairs'] == sum(p[0] in ('side', 'tilt') for p in P) == J['usable'] + sum(v for k, v in J['dropped'].items() if k.split(':')[0] in ('side', 'tilt')); json.dump(dict(judge=J, missing=lost, rows=[{**{k: v for k, v in r.items() if k != 'cand'}, **({'cand': {c: r['cand'][c][CONV.index(tuple(J[c]['signs']))] for c in LENS}} if 'cand' in r and 'L887' in J else {})} for r in R]), open(outp, 'w'))
    print(json.dumps(J, indent=1)); return 0


# ---- made-up photos ----
def pano(seed, ppd=26):
    """round picture, -90..90 up, 360 around, wraps sideways: soft noise of many sizes plus sharp boxes, bars and dots"""
    g = np.random.default_rng(seed); w, h = 360 * ppd, 180 * ppd; im = np.full((h, w, 3), 120, 'f4')
    for n, a in ((24, 45), (96, 30), (400, 18), (1600, 10)):
        q = g.normal(size=(max(2, n // 2), n, 3)).astype('f4'); q = np.concatenate([q[:, -4:], q, q[:, :4]], 1); k = w / n
        im += a * cv2.resize(q, (int(w + 8 * k), h), interpolation=cv2.INTER_CUBIC)[:, int(4 * k):int(4 * k) + w]
    for _ in range(9000):
        x, y, a, b = int(g.integers(w)), int(g.integers(h)), *(int(v) for v in g.integers(4, 90, 2)); col = tuple(float(v) for v in g.uniform(10, 245, 3))
        if g.random() < .5: cv2.rectangle(im, (x, y), (x + a, y + b), col, -1)
        else: cv2.ellipse(im, (x, y), (a // 2 + 2, b // 2 + 2), float(g.uniform(0, 180)), 0, 360, col, -1)
    return np.clip(im, 0, 255).astype('u1')


def cut(P, case, yaw, el):
    ppd = P.shape[1] / 360; u, v = np.meshgrid(np.arange(W, dtype='f8') + .0, np.arange(H, dtype='f8'))
    if case == 'EVEN': az, up = yaw + (u - W / 2) / PPD, el - (v - H / 2) / PPD
    else:
        fx, fy = dict(L887=LENS['L887'], TURN=LENS['L887'], L1321=LENS['L1321'], F1100=(1100., 1100.), SQUARE=(886.81, 886.81), F1345=(1345., 1345.))[case]
        d = np.stack([(u - W / 2) / fx, (v - H / 2) / fy, np.ones_like(u)], -1) @ turn(yaw, el).T
        az, up = np.degrees(np.arctan2(d[..., 0], d[..., 2])), np.degrees(np.arctan2(-d[..., 1], np.hypot(d[..., 0], d[..., 2])))
    return cv2.remap(P, ((az % 360) * ppd).astype('f4'), ((90 - up) * ppd).astype('f4'), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def mk(a):
    case, root, scan, ns = a; cv2.setNumThreads(1); seed = int(scan); P = pano(seed); g = np.random.default_rng(seed + 7)
    k = 1.425 if case == 'TURN' else 1.
    for n in ns:
        _, _, y, t = parse(n); im = cut(P, case, -y * k, (t - 20) * k).astype('f4') * g.uniform(.85, 1.15) + g.normal(0, 4, (H, W, 1))        # turns counted to the left, level = code 20
        os.makedirs(f'{root}/{n}', exist_ok=True); cv2.imwrite(f'{root}/{n}/image.jpg', np.clip(im, 0, 255).astype('u1'), [cv2.IMWRITE_JPEG_QUALITY, 90])


def made(case, root, names, workers=6):
    by = collections.defaultdict(list)
    for l in open(names):
        if l.strip(): by[parse(l.strip())[1]].append(l.strip())
    keep = ('00183', '00186', '00188', '00197', '00200', '00201')                                                        # one scan for each of the 6 scenes
    with Pool(workers) as po: po.map(mk, [(case, root, s, by[s]) for s in keep])
    print(case, sum(len(by[s]) for s in keep), 'photos'); return 0


def main(argc: int, *argv: str) -> int:
    if argv[1] == 'made': return made(argv[2], argv[3], argv[4], int(argv[5]) if argc > 5 else 6)
    return run(argv[2], argv[3], argv[4], int(argv[5]) if argc > 5 else 12)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
