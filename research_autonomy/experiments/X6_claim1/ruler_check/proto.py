"""PROTOTYPE of the two additions proposed in PROPOSAL.md: (1) the second reading of part (b), (2) the question "does the laser lie on the photo at all?". Made-up scenes only. It calls functions of code/x6_truth.py and changes nothing there. Not used by any step of the run.
usage: python proto.py            two scenes on foot, one from a truck, the second reading, then the limits for a set (under a minute)
       python proto.py limits     only the limits for a set (a second)
What would move into the real code: readings, outlines, places, laid, yes (x6_truth.py) and stops (x6_tau.py)."""
import os
import sys
import time

sys.dont_write_bytecode = True                 # leaves no file beside the real code
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../code'))
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import x6_truth as t

cv2.setNumThreads(1)
FEWEST, PEAK = 50, 1.3                         # outlines a photo needs (as in fit); how far the best near place must stand above the mean of the far ones
HALF = .5                                      # share of the photos of one seat (truck camera; first, middle or last photo on foot) that say no, above which the set stops
SHARE = {'wanderland': .09, 'trucks': None}     # share of the photos that can be asked that say no, above which the set stops: 25 cm hide .10 x root(share), which is .03 at 9%. None: printed only, because a right ring laser gets a no in 18% of made-up photos (PROPOSAL.md, table 3)
PLACES = 20                                    # fewest places where the question could be asked: the plan's own minimum for the ruler
LOST = {'ruler': {'trucks': 1, 'wanderland': 1}, 'scored': {'trucks': None, 'wanderland': 5}}    # places without any yes that a set may have: the plan's own limits for lost places. None: counted and printed, no stop (PROPOSAL.md, table 3)


# ---- one photo: to be moved to x6_truth.py
def readings(P, r, x, V, mask=None, bad=None):
    """Part (b) in two readings, one value per cell, for the move x that fit() found. now: the nearest points of the fitted cloud against the filed cloud, at the pixels of the fitted cloud's cells, as parts() does it. own: the truth's own cells against the fitted cloud at the same pixels, which is what a score sees. A misplaced cloud always lays some near things over farther ones; that makes the filed truth too near whatever the direction. 'own' adds this to the shift as the score does, 'now' takes it off or adds it the wrong way round."""
    bad = np.zeros(len(P), bool) if bad is None else bad; M = t.moved(P, x, V); k = M[:, 2] > .05; filed, fitted = t.cells(P, bad, r, mask)[0], t.cells(M[k], bad[k], r, mask)[0]; return dict(now=t.change(P, r, fitted), own=t.change(M[k], r, filed))


def outlines(P, r, mask=None):
    """The laser's outlines without those on or beside people and vehicles, as fit() takes them."""
    E, N = t.edge_points(P, r); K = np.array(r['K'])
    if mask is not None and len(E):
        m = cv2.erode((mask > 0).astype(np.uint8), np.ones((2*(r['wh'][0]//80)+1,)*2)); u, v = ((K[i, i]*E[:, i]/E[:, 2]+K[i, 2]).round().astype(int).clip(0, r['wh'][i]-1) for i in (0, 1)); s = m[v, u] > 0; E, N = E[s], N[s]
    return E, N


def places():
    """Near and far places as (shift in metres, turn in degrees). Every far place is also tried with small corrections, because the near ones are such corrections of the given place."""
    D = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)], float); D /= np.linalg.norm(D, axis=1)[:, None]; I = np.eye(3); six = [s*e for e in I for s in (-1, 1)]; o = np.zeros(3)
    none, five, axis5, turn = [np.zeros(6)], [np.r_[.05*d, o] for d in D], [np.r_[.05*e, o] for e in six], [np.r_[o, .25*e] for e in six]
    near = none+five+turn
    far = [m for c in (.20, .25, .30, .40) for d in D for k in near+[a+b for a in axis5 for b in turn] for m in [np.r_[c*d, o]+k] if np.linalg.norm(m[:3]) >= .2-1e-9]
    far += [np.r_[o, c*d]+k for c in (2, 3, 4) for d in D for k in none+axis5+turn]+[np.r_[.25*d, e] for d in D for e in six]
    return np.array(near), np.array(far)


NEAR, FAR = places(); MOVES = np.r_[NEAR, FAR]; TURNS = Rotation.from_rotvec(np.radians(MOVES[:, 3:])).as_matrix().astype(np.float32); MOVED = MOVES[:, :3].astype(np.float32)


def laid(P, r, img, mask=None):
    """Before any fit: how well the laser's outlines lie on photo edges of the same direction (the measure of edge_score) at the best near place, at the best far place, and on average over the far ones."""
    E, N = outlines(P, r, mask); q = dict(n=len(E), near=None, far=None, mean=None)
    if len(E) < FEWEST:
        return q
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2*r['wh'][0]/800); G = [cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)]; m = np.hypot(*G); m = m+np.quantile(m, .9)+1e-9; G = [x/m for x in G]
    E, N, K, o = E.astype(np.float32), N.astype(np.float32), np.array(r['K'], np.float32), []
    for a in range(0, len(MOVES), 128):
        X = np.einsum('mij,nj->mni', TURNS[a:a+128], E)+MOVED[a:a+128, None]; z = np.maximum(X[..., 2], .05); u, v = (K[i, i]*X[..., i]/z+K[i, 2] for i in (0, 1))
        o.append(abs(sum(cv2.remap(x, u, v, cv2.INTER_LINEAR)*N[:, k] for k, x in enumerate(G))).mean(1))
    o = np.concatenate(o); n = len(NEAR); return dict(q, near=float(o[:n].max()), far=float(o[n:].max()), mean=float(o[n:].mean()))


def peak(q):
    return q['near'] is not None and q['near'] >= PEAK*q['mean']


def yes(q):
    """A photo with too few outlines cannot be asked: it never says yes."""
    return bool(peak(q) and q['near'] >= q['far'])


# ---- one set: to be moved to x6_tau.py
def stops(Q, kind, listed, what='ruler', gone=()):
    """Q: one row per photo that has truth: place, scene, seat (truck camera; first, middle, last photo on foot) and what laid() gave. listed: every place the plan counts, by name. gone: places lost through missing files.
    Returns what is printed and the reasons to stop (none = go on). A photo that cannot be asked has no (b) either (fit() needs the same 50 outlines): it is left out of the share, but a place where no photo can be asked has no yes. A place whose photos all lost their truth has no (b) to protect: it is named, not counted as a no, but the question must have been asked at PLACES places. Empty data stop."""
    listed, gone, P = set(listed), set(gone), {}; [P.setdefault(q['place'], []).append(q) for q in Q]; stray = sorted((set(P) | gone)-listed)
    if stray:
        raise SystemExit(f'STOP: places that are in no list: {stray}')
    can = lambda v: [q for q in v if q['near'] is not None]; asked = {p: can(v) for p, v in P.items() if can(v)}; empty = sorted(set(p for p, v in P.items() if not any(map(yes, v))) | (gone-set(asked))); nowhere = sorted(p for p, v in asked.items() if not any(map(peak, v))); seats, why, most = {}, [], LOST[what][kind]
    share = float(np.mean([np.mean([np.mean([not yes(q) for q in v if q['scene'] == s]) for s in {q['scene'] for q in v}]) for v in asked.values()])) if asked else None
    for seat in sorted({q['seat'] for q in Q}, key=str):      # scenes equal in a place, places equal
        L = [[q for q in v if q['seat'] == seat] for v in asked.values()]; seats[seat] = float(np.mean([np.mean([np.mean([not yes(q) for q in v if q['scene'] == s]) for s in {q['scene'] for q in v}]) for v in L if v])) if any(L) else None
    if len(asked) < PLACES:
        why.append(f'the question could be asked at {len(asked)} places only, the least is {PLACES}')
    if SHARE[kind] and asked and round(share, 12) > SHARE[kind]:
        why.append(f'{share:.1%} of the photos that can be asked say no, the limit is {SHARE[kind]:.0%}')
    if any(v is not None and round(v, 12) > HALF for v in seats.values()):
        why.append('more than half of the photos say no: '+', '.join(f'{k} {v:.0%}' for k, v in seats.items() if v is not None and round(v, 12) > HALF))
    if most is not None and len(empty) > most:
        why.append(f'{len(empty)} places without a photo that says yes, the limit is {most}')
    if what == 'ruler' and nowhere:
        why.append(f'the laser fits nowhere at {nowhere}')
    return dict(asked=len(asked), share=share, seats=seats, empty=empty, nowhere=nowhere, without_truth=sorted(listed-set(P)-gone), why=why)


# ---- made-up scenes: boxes, posts, signs in the air, painted tiles, things that only the photo or only the laser saw
def cast(d, B, W, o=(0, 0, 0)):
    """Depth in units of d and number of the thing: walls first (axis, value), then boxes."""
    o = np.array(o, np.float32); T = np.full(len(d), np.inf, np.float32); I = np.zeros(len(d), int)
    with np.errstate(all='ignore'):
        i = 1/d
        for k, (a, c) in enumerate(W):
            s = (c-o[a])*i[:, a]; m = (s > 1e-3) & (s < T); T[m] = s[m]; I[m] = k
        for k, b in enumerate(B):
            x, y = (b[:3]-o)*i, (b[3:]-o)*i; lo = np.minimum(x, y).max(1); m = (lo > 1e-3) & (lo <= np.maximum(x, y).min(1)) & (lo < T); T[m] = lo[m]; I[m] = k+len(W)
    return T, I


def scene(seed, kind):
    """A photo's row, the photo, the cloud in the camera's frame (x right, y down, z ahead), and the true depth at a pixel."""
    g = np.random.default_rng([11, seed, kind == 'trucks']); W, h, wide, end, n, z0, z1 = (816, 2.1, (9, 20), (60, 100), 40, 5, 60) if kind == 'trucks' else (760, 1.5, (3, 8), (9, 24), 26, 1.6, 12); big = 2.2 if kind == 'trucks' else 1.; H = W*3//4; f = W/2/t.HALF
    walls = [(1, h), (0, -g.uniform(*wide)), (0, g.uniform(*wide)), (2, g.uniform(*end))]

    def thing():
        z = np.exp(g.uniform(np.log(z0), np.log(z1))); x = g.uniform(-.62, .62)*z; k = g.random(); w, l = (g.uniform(.05, .2),)*2 if k < .35 else g.uniform(.25, 1.2, 2); up = g.uniform(.5, 2.4); y = h if k < .8 else h-big*g.uniform(1, 1.8); x = np.clip(x, walls[1][1]+w*big, walls[2][1]-w*big)
        return np.array([x-big*w/2, y-big*up*(1 if k < .8 else .25), z, x+big*w/2, y, z+big*l], np.float32)
    B = [thing() for _ in range(n)]; eye, las = [thing() for _ in range(2)], [thing()]; r = dict(id='made up', set=kind, scene='s', K=[[f, 0, (W-1)/2], [0, f, (H-1)/2], [0, 0, 1.]], wh=[W, H]); K = np.array(r['K'])
    ray = lambda u, v: np.stack([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], np.ones(len(u))], -1).astype(np.float32); v, u = np.mgrid[:H, :W]; d = ray(u.ravel(), v.ravel()); T, I = cast(d, B+eye, walls); X = d*T[:, None]; j = np.floor(X/np.where(I < 4, .9, .3)[:, None]+7.3); q = np.sin(j@np.array([12.99, 78.23, 37.72])+4.1*I)*43758.5; q -= np.floor(q)
    im = g.uniform(45, 205, 4+n+2)[I]+np.where(q > .6, 120*(q-.8), 0)+6*np.sin(3*X[:, 0]+2*X[:, 2]); im = cv2.GaussianBlur(im.reshape(H, W).astype(np.float32), (0, 0), .7)+g.normal(0, 2.5, (H, W)); P = []
    for o in [(.1, -.1, 0)] if kind == 'trucks' else [(0, .05, -.05), (.3, 0, -1.), (-.3, 0, .8)]:
        d = g.normal(size=(160000, 3)).astype(np.float32); d[:, 2] = abs(d[:, 2])*1.3; d[:, 1] *= .5; d /= np.linalg.norm(d, axis=1)[:, None]; s, _ = cast(d, B+las, walls, o); k = np.isfinite(s); P.append(np.array(o)+d[k]*(s[k]+g.normal(0, .008, k.sum()))[:, None])
    return r, cv2.cvtColor(im.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), np.concatenate(P), lambda u, v: cast(ray(u, v), B+las, walls)[0]


def shifted(P, cm=(0, 0, 0), deg=(0, 0, 0)):
    P = Rotation.from_euler('xyz', deg, degrees=True).apply(P)+np.array(cm)/100; return P[P[:, 2] > .05]


def show(seed, kind, part_b=False):
    """One made-up photo with clouds in the right place, a little off, 25 cm off and of another place. part_b: also what the truth is off at 2 to 4 m, and what part (b) of today says."""
    r, img, P, true = scene(seed, kind); other = scene(seed+50, kind)[2]; print(f"\n{'on foot' if kind == 'wanderland' else 'truck'}, made-up scene {seed}"); good = []
    for name, C, want in (('right place', P, True), ('4 cm and .2 degrees off', shifted(P, (2.5, -2.5, 2), (.1, -.1, .1)), True), ('25 cm down', shifted(P, (0, 25, 0)), False), ('25 cm ahead', shifted(P, (0, 0, 25)), False), ('25 cm to the side', shifted(P, (25, 0, 0)), False), ('laser of another place', other, False)):
        q = laid(C, r, img); e = t.edge_score(C, r, img); say = yes(q); good.append(say == want); more = ''
        if part_b and name in ('right place', '25 cm down', 'laser of another place'):
            bad = np.zeros(len(C), bool); G = t.cells(C, bad, r)[0]; h = np.isfinite(G[0]); err = np.full(h.shape, np.nan); err[h] = np.log(G[0][h]/true(G[1][h], G[2][h])); x, V, _ = t.fit(C, r, img); b = t.change(C, r, t.cells(t.moved(C, x, V), bad, r)[0]); m = h & (G[0] >= 2) & (G[0] < 4); size = lambda a: float(np.median(abs(a[m & np.isfinite(a)])))
            more = f' | 2 to 4 m, middle size: truth is off by {size(err):.3f}, (b) says {size(b):.3f}'
        print(f"  {name:24s} new question: {'yes' if say else 'NO ':3s} (outlines {q['n']}, near {q['near'] or 0:.2f}, far {q['far'] or 0:.2f}, mean {q['mean'] or 0:.2f}) | today's check: {'cannot be asked' if e is None else 'yes' if e[0] >= 1.1*e[1] else 'no'}{more}")
    return good


def second(seeds=(0, 1), kind='wanderland'):
    """The second reading of (b): a cloud 5 cm too high and 5 cm too near, and the same the other way round. Wanted: 'own' misses the true error of the photo's median by under .01, and shows the bad direction, which 'now' does not."""
    good = []; print("\npart (b) in two readings, middle ln error of a photo's truth")
    for seed in seeds:
        r, img, P, true = scene(seed, kind)
        for name, cm in (('right place', (0, 0, 0)), ('5 cm up, 5 cm back', (0, -5, -5)), ('5 cm down, 5 cm ahead', (0, 5, 5))):
            C = shifted(P, cm); G = t.cells(C, np.zeros(len(C), bool), r)[0]; h = np.isfinite(G[0]); e = float(np.median(np.log(G[0][h]/true(G[1][h], G[2][h])))); x, V, _ = t.fit(C, r, img); o = {k: t.mid(v) for k, v in readings(C, r, x, V).items()}; good.append(abs(o['own']-e) < .01); print(f"  scene {seed}, {name:22s} the truth is off by {e:+.3f} | read as now {o['now']:+.3f} | at the truth's own cells {o['own']:+.3f}")
    return good


def limits():
    """The rule for a set on answers with known results."""
    Y, N, F, X = (dict(n=n, near=a, far=b, mean=c) for n, a, b, c in ((300, .5, .4, .2), (300, .4, .5, .2), (300, .2, .4, .2), (20, None, None, None)))       # yes; far place better; no peak; cannot be asked
    name = lambda p: f'p{p:03d}'
    def made(have, photos, wrong): return [dict(wrong.get((p, i), wrong.get(p, Y)), place=name(p), scene=f's{p}', seat=i) for p in have for i in range(photos)]
    foot, road, W, T = range(31), range(26), 'wanderland', 'trucks'
    L = [('all photos say yes', foot, 3, {}, W, 'ruler', 31, (), False), ('one place 25 cm off: named, but no stop', foot, 3, {4: N}, W, 'ruler', 31, (), False), ('two places 25 cm off', foot, 3, {4: N, 9: N}, W, 'ruler', 31, (), True), ('one place off, another lost through missing files', range(30), 3, {4: N}, W, 'ruler', 31, (30,), True), ('one place with the laser of another', road, 2, {4: F}, T, 'ruler', 26, (), True),
         ('one small photo of three cannot be asked anywhere', foot, 3, {(p, 1): X for p in foot}, W, 'ruler', 31, (), False), ('two places that cannot be asked', foot, 3, {4: X, 9: X}, W, 'ruler', 31, (), True), ('one truck camera of two off everywhere', road, 2, {(p, 1): N for p in road}, T, 'ruler', 26, (), True), ('the last photo off everywhere on foot', foot, 3, {(p, 2): N for p in foot}, W, 'ruler', 31, (), True), ('foot, one photo of three off at 8 of 31 places: 8.6%', foot, 3, {(p, p % 3): N for p in range(8)}, W, 'ruler', 31, (), False), ('the same at 9 of 31: 9.7%', foot, 3, {(p, p % 3): N for p in range(9)}, W, 'ruler', 31, (), True), ('exactly 9%', range(100), 3, {(p, p % 3): N for p in range(27)}, W, 'scored', 100, (), False), ('one truck photo of two off at 8 of 26 places: 15%, printed only', road, 2, {(p, p % 2): N for p in range(8)}, T, 'ruler', 26, (), False), ('one truck camera off at 13 of 26 places: exactly half', road, 2, {(p, 1): N for p in range(13)}, T, 'ruler', 26, (), False), ('the same at 14 of 26', road, 2, {(p, 1): N for p in range(14)}, T, 'ruler', 26, (), True),
         ('no data at all', (), 3, {}, W, 'ruler', 31, (), True), ('11 places without truth, 20 left: named, no stop', range(20), 3, {}, W, 'ruler', 31, (), False), ('12 places without truth, 19 left', range(19), 3, {}, W, 'ruler', 31, (), True),
         ('scored trucks, one camera off at all 75 places', range(75), 2, {(p, 0): N for p in range(75)}, T, 'scored', 75, (), True), ('scored trucks, 6 of 75 places without a yes: printed only', range(75), 2, {p: N for p in range(6)}, T, 'scored', 75, (), False), ('scored foot, 5 of 104', range(104), 3, {p: N for p in range(5)}, W, 'scored', 104, (), False), ('scored foot, 6 of 104', range(104), 3, {p: N for p in range(6)}, W, 'scored', 104, (), True)]
    print('\nlimits for a set'); good = []
    for text, have, m, wrong, kind, what, n, gone, want in L:
        o = stops(made(have, m, wrong), kind, map(name, range(n)), what, map(name, gone)); good.append(bool(o['why']) == want); print(f"  {'as wanted' if good[-1] else 'WRONG':9s} | {text}: {'STOP, '+'; '.join(o['why']) if o['why'] else 'goes on'}{', without truth: '+str(len(o['without_truth'])) if o['without_truth'] else ''}")
    try: stops([dict(Y, place='elsewhere', scene='s', seat=0)], W, map(name, foot)); good.append(False)
    except SystemExit: good.append(True)
    print(f"  {'as wanted' if good[-1] else 'WRONG':9s} | a place that is in no list: refused"); return good


def main(argc: int, *argv: str) -> int:
    t0 = time.time(); print('places tried: near', len(NEAR), 'far', len(FAR)); more = 'limits' not in argv; good = show(0, 'wanderland', True)+show(1, 'wanderland')+show(0, 'trucks') if more else []; photos = len(good); two = second() if more else []; good += two+limits()
    k = photos+len(two); print(f'\nphotos answered as wanted {sum(good[:photos])} of {photos}, second reading {sum(two)} of {len(two)}, limits {sum(good[k:])} of {len(good)-k} | {time.time()-t0:.0f} s'); return int(not all(good[photos:]))


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
