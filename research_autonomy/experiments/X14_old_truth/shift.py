"""Point 6: a number without readers. By which sideways move do the depth outlines lie best on the photo's edges? All outlines, near half and far half apart.
usage: python shift.py test <data dir> <out json> [set ...]     planted faults on photos that the sample leaves out: does the program find them?
       python shift.py sample <data dir> <key.json> <out json>  the drawn sample, once, after SPEC.md is frozen
Reading r = move (px right, px down) that the depth needs to fit."""
import json
import sys
from multiprocessing import Pool

import cv2
import numpy as np

import geo
import sample

REACH = .045                    # largest move tried, share of the photo's width


def field(rgb):
    """Strength of brightness change across x and across y, 0 to 1, weak texture pressed down."""
    w = rgb.shape[1]; g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.2*w/640); G = np.stack([cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)]); m = np.hypot(*G); return abs(G)/(m+np.quantile(m, .9)+1e-6)


def surface(G, q, n, R):
    """Mean edge strength across the outline at every whole-pixel move up to R; each outline point weighs the same, both directions of the outline count equally."""
    h, w = G.shape[1:]; o = np.zeros((2*R+1, 2*R+1)); used = 0; x, y = np.rint(q).astype(int).T; ok = (x >= R) & (x < w-R) & (y >= R) & (y < h-R)
    for ax in (0, 1):
        k = np.flatnonzero(ok & (abs(n[:, ax]) > .7))
        if len(k) < 15:
            continue
        k = np.random.default_rng(0).permutation(k)[:1500]; a, b = x[k], y[k]; r = np.arange(-R, R+1); used += 1
        o += np.array([G[ax][(b+j)[:, None], a[:, None]+r].mean(0) for j in r])
    return o/max(used, 1), used


def best(S):
    R = S.shape[0]//2; T = cv2.GaussianBlur(S, (0, 0), 1.); j, i = np.unravel_index(T.argmax(), T.shape); return [int(i-R), int(j-R)]


def read(rgb, d, sparse, fault=None, unit=0.):
    X, z = geo.points(d); zn = float(np.quantile(z, .25)); q0, n, a, _ = geo.outline(d, sparse); q = geo.moved(q0, a, fault, unit, zn); by = q-q0; G = field(rgb); R = int(round(REACH*d.shape[1])); o = {}; mid = np.median(a) if len(a) else 0
    side = ((q0//(d.shape[1]/8)).astype(int).sum(1) % 2) == 0       # a chess board of eighths of the width
    for name, k in (('all', a > 0), ('near', a <= mid), ('far', a > mid), ('one', side), ('two', ~side)):
        S, used = surface(G, q[k], n[k], R); o[name] = dict(move=best(S) if used == 2 else None, n=int(k.sum()), by=np.median(by[k], 0).round(1).tolist() if k.any() else None)            # by: planted move of these outlines
        if name == 'all':
            o['curve'] = S if used == 2 else None
    return o


def job(a):
    data, npz, s, faults, unit = a; z = np.load(f'{data}/{npz}'); return [read(z['rgb'], z['depth'], s in geo.SPARSE, f, unit[f['kind']] if f else 0.) for f in faults]


def pooled(C):
    """Best common move of several photos: their surfaces, each put to mean 0 and spread 1, are added."""
    C = [(c-c.mean())/(c.std()+1e-9) for c in C if c is not None]; return best(np.mean(C, 0)) if C else None


def test(data, out, sets, U):
    """Left-out photos, unmoved and with planted faults. A planted fault counts as found if the reading itself (not its change) lies within half the fault of what undoes it, and an unmoved photo as clear if its reading is below half of size 1, both up-down.
    halves: two readings from two halves of the outlines of the same photo. Far apart: the program reads noise. Close together but not nought: a real misfit is likely.
    draws: as many photos as the sample has are drawn 400 times from the left-out ones; how often is their common reading right, unmoved and with size 1 planted?"""
    O = []; g = np.random.default_rng(1)
    for s in sets:
        Q = sample.left_out(data, s, True)[:24]; have = {r['id'] for r in Q}; Q += [r for r in sample.left_out(data, s) if r['id'] not in have][:24-len(Q)]; F = [None]+[dict(kind=k, times=t, direction=a) for k in ('turn', 'shift') for t in (1, 2) for a in (90, 270)]; unit = U[s]['unit']; half = unit['turn']/2
        with Pool(8) as P:
            A = P.map(job, [(data, f"{sample.DIRS[s]}/{r['npz']}", s, F, unit) for r in Q], 1)
        A = [a for a in A if a[0]['all']['move']]; u = np.array([a[0]['all']['move'] for a in A]); H = [abs(a[0]['one']['move'][1]-a[0]['two']['move'][1]) for a in A if a[0]['one']['move'] and a[0]['two']['move']]; o = dict(set=s, photos=len(Q), read=len(A), size_1=unit['turn'], unmoved=u.tolist(), clear=float((abs(u[:, 1]) < half).mean()), halves_apart=float(np.median(H)) if H else None, halves_agree=float(np.mean(np.array(H) < half)) if H else None, common=pooled([a[0]['curve'] for a in A]))
        for kind in ('turn', 'shift'):
            for t in (1, 2):
                e = [(a[j]['all' if kind == 'turn' else 'near']['move'], a[j]['all' if kind == 'turn' else 'near']['by']) for j, f in enumerate(F) if f and (f['kind'], f['times']) == (kind, t) for a in A]; o[f'found {kind} {t}'] = float(np.mean([m is not None and abs(m[1]+b[1]) < abs(b[1])/2 for m, b in e]))       # a shift is judged by the near half
        C = [[a[j]['curve'] for a in A] for j in range(3)]; n = sample.REAL[s]; D = [g.choice(len(A), min(n, len(A)), False) for _ in range(400)]; o['draws'] = [float(np.mean([abs(pooled([C[j][i] for i in d])[1]+w) < half for d in D])) for j, w in ((0, 0), (1, unit['turn']), (2, -unit['turn']))]
        O.append(o); json.dump(O, open(out, 'w'), indent=1); print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in o.items() if k != 'unmoved'}, 'unmoved |up-down| median', np.median(abs(u[:, 1])), flush=True)
    return 0


def main(argc, *argv):
    U = {r['set']: r for r in json.load(open('units.json'))}
    if argv[1] == 'test':
        return test(argv[2], argv[3], argv[4:] or list(sample.DIRS), U)
    data, key, out = argv[2:5]; K = [k for k in json.load(open(key)) if k['set'] in U]
    with Pool(8) as P:
        A = P.map(job, [(data, k['npz'], k['set'], [k['fault']], U[k['set']]['unit']) for k in K], 1)
    T = {t['set']: min(t['draws']) for t in json.load(open('shift_test.json'))}; C = {}
    for s in U:                                                   # the common up-down move enters count.py only where the test read it right in nine of ten draws, unmoved and moved
        q = [a[0] for k, a in zip(K, A) if k['set'] == s and k['role'] == 'real']; m = pooled([a['curve'] for a in q]); print(s, 'common move of the unplanted photos', m, 'per photo', [a['all']['move'] for a in q], 'usable', T[s] >= .9)
        if m and T[s] >= .9:
            C[s] = m[1]
    json.dump(dict(common=C, photos=[dict(set=k['set'], id=k['id'], role=k['role'], fault=k['fault'], **{n: a[0][n] for n in ('all', 'near', 'far', 'one', 'two')}) for k, a in zip(K, A)]), open(out, 'w'), indent=1); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
