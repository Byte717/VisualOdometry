"""ML-2 step 0 (version 2, after two reviews): count NYUv2 test rooms with a usable ruler (counters, kitchen islands, desks, doors, tables
measured over the floor in the benchmark's own truth), measure the ruler's noise where a truth error cannot enter, decide go/no-go by simulation.
Rules: experiments/ML2_nyu_ruler/RULES.md ("R§n" below). No model is run; no ruler value is compared between rooms (that is step 1).
usage (on ilab3, with the cluster's environment: numpy, scipy, h5py, PIL; the selftest also runs on the Mac):
  python -I -B ml2_step0.py selftest                      made-up photos with known heights; opens no data
  python -I -B ml2_step0.py sim                           the simulation's own checks (coverage, the spec's anchors); opens no data
  python -I -B ml2_step0.py run <nyu_depth_v2_labeled.mat> <moge_eval/NYUv2 folder>    the one run (R§5)"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.stats import chi2

SHA = '2d724b0c0ab358aa1ce5df855e5bd14a2279ab7202efe22f32a30d612dcb86aa'
FLOOR, DOOR = 11, 28; TOP = {7: 'counter', 456: 'kitchen island', 36: 'desk', 19: 'table'}; NAME = {**TOP, DOOR: 'door', FLOOR: 'floor'}
PRIORITY = [7, 456, 36, DOOR, 19]  # one object per room for step 1 (R§2.5)
R0, C0, HH, WW = 8, 8, 464, 624; SEED = 20261225; BAR = .0375; SIGMA_A = .02; ALPHA = .025
TOP_H, DOOR_H, TILT = (.30, 1.40), (1.60, 2.80), 5.


# ---------------------------------------------------------------- geometry (R§2)
def backproject(z, K, mask):
    v, u = np.nonzero(mask); zz = z[v, u]
    return np.c_[((u+.5)-K[0, 2])*zz/K[0, 0], ((v+.5)-K[1, 2])*zz/K[1, 1], zz], v, u


def fit_plane(P):
    c = P.mean(0); n = np.linalg.svd(P-c, full_matrices=False)[2][2]; return n, -n@c


def floor_plane(P):
    """Least-squares plane; twice refitted on the points whose residual lies within 3 x 1.4826 x MAD of the median residual; camera above."""
    n, d = fit_plane(P); keep = np.ones(len(P), bool)
    for _ in range(2):
        r = P@n+d; m = np.median(r[keep]); mad = np.median(np.abs(r[keep]-m)); keep = np.abs(r-m) <= 3*1.4826*mad
        if keep.sum() < 3: return None
        n, d = fit_plane(P[keep])
    if d < 0: n, d = -n, -d
    r = P[keep]@n+d; return n, d, float(np.sqrt(np.mean(r**2))), int(keep.sum())


def top_height(P, n, d):
    """Top set h >= q95 - .04, >= 200 points, tilt <= 5 deg; H re-centred: median of the top set within max(.02, 3 x 1.4826 x MAD) of its median."""
    h = P@n+d; T = h >= np.percentile(h, 95)-.04
    if T.sum() < 200: return None
    nt, _ = fit_plane(P[T])
    if np.degrees(np.arccos(min(1., abs(float(nt@n))))) > TILT: return None
    hT = h[T]; m = np.median(hT); band = max(.02, 3*1.4826*np.median(np.abs(hT-m))); H = float(np.median(hT[np.abs(hT-m) <= band]))
    return H if TOP_H[0] <= H <= TOP_H[1] else None


def door_height(P, n, d, rows, cols, top_label_row, label_top):
    """Per image column, the highest measured door point; H = median over columns with >= 5 points. Usable if |2nd percentile of h| <= .15
    (it reaches the floor), the topmost measured row is within 3 rows of the topmost labelled row, that row is > the photo's first labelled row + 2
    (not cut by the label border), and H lies in 1.60-2.80 m."""
    h = P@n+d
    if abs(np.percentile(h, 2)) > .15 or rows.min() > top_label_row+3 or top_label_row <= label_top+2: return None
    tops = [h[cols == c].max() for c in np.unique(cols) if (cols == c).sum() >= 5]
    if len(tops) < 5: return None
    H = float(np.median(tops)); return H if DOOR_H[0] <= H <= DOOR_H[1] else None


def measure_photo(depth, raw, lab, ins, K, bench=None):
    """Usable floor (bool), share of filled pixels, and usable objects [(class, instance, H, measured pixels)] of one photo (R§2)."""
    fin = np.isfinite(depth) & (depth > 0) & (np.isfinite(bench) if bench is not None else True)
    meas = (raw > 0) & fin; filled = float(1-meas.sum()/max(fin.sum(), 1)); fm = (lab == FLOOR) & meas
    if fm.sum() < 3000: return False, filled, []
    P, _, _ = backproject(depth, K, fm); fp = floor_plane(P)
    if fp is None or fp[3] < 2000 or fp[2] > .020: return False, filled, []
    n, d = fp[0], fp[1]; out = []; lr = np.nonzero(lab > 0)[0]; label_top = int(lr.min()) if len(lr) else 0
    for c in PRIORITY:
        for i in np.unique(ins[lab == c]):
            if i == 0: continue
            obj = (lab == c) & (ins == i); m = obj & meas
            if m.sum() < (800 if c == DOOR else 400): continue
            Q, rows, cols = backproject(depth, K, m)
            H = door_height(Q, n, d, rows, cols, int(np.nonzero(obj)[0].min()), label_top) if c == DOOR else top_height(Q, n, d)
            if H is not None: out.append((c, int(i), H, int(m.sum())))
    return True, filled, out


# ---------------------------------------------------------------- noise and the room value (R§2.5, R§3)
def pairs_obj(objs):
    """(i) Two objects, one photo: per (room, class), the photo whose usable objects of that class have the most measured pixels (>= 2 objects);
    its two largest objects. One pair per (room, class). objs: (photo, room, type, class, inst, H, pixels)."""
    by = {}
    for o in objs: by.setdefault((o[1], o[3], o[0]), []).append(o)
    best = {}
    for (r, c, p), v in sorted(by.items()):
        if len(v) < 2: continue
        if (r, c) not in best or sum(x[6] for x in v) > sum(x[6] for x in best[r, c]): best[r, c] = v
    out = []
    for (r, c), v in sorted(best.items()):
        a, b = sorted(v, key=lambda x: (-x[6], x[4]))[:2]; out.append((r, float(np.log(a[5])-np.log(b[5]))))
    return out


def pairs_photo(objs):
    """(ii) Two photos, one room: per room, the first class in PRIORITY with a usable object in >= 2 photos; the two photos with the most measured
    pixels of that class; a photo's value = ln H of its largest usable object of that class. One pair per room."""
    out = []
    for r in sorted(set(o[1] for o in objs)):
        for c in PRIORITY:
            ph = {}
            for o in objs:
                if o[1] == r and o[3] == c: ph.setdefault(o[0], []).append(o)
            if len(ph) >= 2:
                two = sorted(ph.items(), key=lambda kv: (-sum(x[6] for x in kv[1]), kv[0]))[:2]
                val = [np.log(sorted(v, key=lambda x: (-x[6], x[4]))[0][5]) for _, v in two]; out.append((r, float(val[0]-val[1]))); break
    return out


def room_object(objs):
    """The step-1 value of each room (fixed now, R§2.5): the first class in PRIORITY present, then its object with the most measured pixels."""
    out = {}
    for r in sorted(set(o[1] for o in objs)):
        for c in PRIORITY:
            v = [o for o in objs if o[1] == r and o[3] == c]
            if v: out[r] = sorted(v, key=lambda x: (-x[6], x[0], x[4]))[0]; break
    return out


def sigma(pairs, rng=None, draws=2000):
    d = np.array([x for _, x in pairs]); s = float(np.sqrt(np.mean(d**2)/2)); rob = float(1.4826*np.median(np.abs(d-np.median(d)))/np.sqrt(2))
    kurt = float(np.mean(d**4)/np.mean(d**2)**2) if len(d) > 1 else float('nan')
    if rng is None: return s, rob, None, kurt
    rooms = sorted(set(r for r, _ in pairs)); idx = {r: [k for k, (q, _) in enumerate(pairs) if q == r] for r in rooms}; bs = []
    for _ in range(draws):
        k = np.concatenate([idx[rooms[j]] for j in rng.integers(0, len(rooms), len(rooms))]); bs.append(np.sqrt(np.mean(d[k]**2)/2))
    return s, rob, (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))), kurt


# ---------------------------------------------------------------- go/no-go simulation (R§4)
def bounds(S2, n2, df, M):
    """Graybill-Wang MLS 95% interval (upper end at 97.5%) for sigma_T^2 + sigma_a^2 = E S2 - sigma_m^2; M = inf: sigma_m known."""
    lo1, hi1 = chi2.ppf(ALPHA, df), chi2.ppf(1-ALPHA, df); th = S2-n2
    if np.isinf(M): return S2*df/hi1-n2, S2*df/lo1-n2
    lo2, hi2 = chi2.ppf(ALPHA, M), chi2.ppf(1-ALPHA, M)
    U = th+np.sqrt((S2*(df/lo1-1))**2+(n2*(1-M/hi2))**2); L = th-np.sqrt((S2*(1-df/hi1))**2+(n2*(M/lo2-1))**2); return L, U


def sim(df, sm, M, st, sa, reps=20000, rng=None, bar=BAR, kurt=None):
    """P(step 1 PASSES: upper end of sigma_T^2 + sigma_a^2 < bar^2) and P(lower end > bar^2), sigma_m subtracted from M rooms' pairs.
    kurt: room values drawn from a scaled t distribution with this kurtosis (description), else normal (chi-square)."""
    rng = rng or np.random.default_rng([SEED, 2]); v = st**2+sa**2+sm**2
    if kurt is None or kurt <= 3.05: S2 = v*rng.chisquare(df, reps)/df
    else:
        nu = max(4.2, 4+6/(kurt-3)); y = rng.standard_t(nu, (reps, df+1))*np.sqrt(v*(nu-2)/nu); S2 = y.var(1, ddof=1)
    n2 = np.full(reps, sm**2) if np.isinf(M) else sm**2*rng.chisquare(M, reps)/M
    L, U = bounds(S2, n2, df, M); return float(np.mean(U < bar**2)), float(np.mean(L > bar**2))


def go_table(df, sm, M, kurt):
    print(f'simulation: df {df}, sigma_m {sm:.4f} (from {M} rooms), MLS bound, 20,000 sets each; P(PASS | sigma_T 0) by sigma_a (rows) and bar (columns)')
    for sa in (0., .01, .02, .03):
        row = [sim(df, sm, M, 0., sa, rng=np.random.default_rng([SEED, 2]), bar=b)[0] for b in (.030, BAR, .045)]
        print(f'  sigma_a {sa:.2f}: bar .030 {row[0]:.3f} | .0375 {row[1]:.3f} | .045 {row[2]:.3f}')
    p = sim(df, sm, M, 0., SIGMA_A, rng=np.random.default_rng([SEED, 2]))[0]
    flip = next((sa for sa in np.arange(0, .0376, .0025) if sim(df, sm, M, 0., sa, rng=np.random.default_rng([SEED, 2]))[0] < .80), None)
    print(f'  GO-deciding cell (sigma_a {SIGMA_A}, bar .0375): P(PASS) {p:.3f}; GO flips to NO-GO at sigma_a ~ {flip if flip is None else round(float(flip), 4)}')
    for st in (BAR, .053):
        print(f'  description, sigma_T {st} (sigma_a {SIGMA_A}): P(PASS) {sim(df, sm, M, st, SIGMA_A, rng=np.random.default_rng([SEED, 5]))[0]:.3f}, P(lower end above the bar) {sim(df, sm, M, st, SIGMA_A, rng=np.random.default_rng([SEED, 5]))[1]:.3f}')
    print(f'  description, sigma_m known: P(PASS | 0, sigma_a {SIGMA_A}) {sim(df, sm, np.inf, 0., SIGMA_A, rng=np.random.default_rng([SEED, 6]))[0]:.3f}; heavy tails (kurtosis {kurt:.1f} of the pairs): {sim(df, sm, M, 0., SIGMA_A, rng=np.random.default_rng([SEED, 7]), kurt=kurt)[0]:.3f}')
    return p


def coverage(df=60, M=30):
    """Size at the boundary: sigma_T^2 + sigma_a^2 = bar^2 must pass about 2.5% (MLS), against the plug-in bound of version 1."""
    sa = 0.; st = BAR; p = sim(df, .03, M, st, sa, rng=np.random.default_rng([SEED, 8]))[0]; q = sim(df, .03, np.inf, st, sa, rng=np.random.default_rng([SEED, 8]))[0]
    print(f'coverage check at the boundary (df {df}, M {M}, sigma_m .03): P(PASS) {p:.4f} (estimated sigma_m), {q:.4f} (known); nominal .025'); return p, q


def anchors():
    print('the spec\'s anchors, P(PASS | sigma_T 0, sigma_a 0), MLS, M = N, df = N - 5 (description; the go/no-go uses R§4)')
    for N, sn in ((60, .05), (35, .03)):
        a = sim(N-5, sn, N, 0., 0., rng=np.random.default_rng([SEED, 3, N]))[0]; b = sim(N-5, sn, np.inf, 0., 0., rng=np.random.default_rng([SEED, 3, N]))[0]
        print(f'  N {N}, sigma {sn}: noise estimated {a:.3f}, known {b:.3f}')


# ---------------------------------------------------------------- the run
def read_moge_depth(path):
    from PIL import Image
    im = Image.open(path); assert float(im.info.get('unit', 1)) == 1., 'a depth unit field'
    near, far = float(im.info['near']), float(im.info['far']); d = np.array(im); bad = (d == 0) | (d == 65535)
    x = (d.astype(np.float64)-1)/65533; z = near**(1-x)*far**x; z[bad] = np.nan; return z


def run(mat, folder):
    import h5py
    t0 = time.time(); me = os.path.abspath(__file__)
    print(f'ML-2 step 0, started {time.strftime("%Y-%m-%d %H:%M:%S %Z")}; host {os.uname()[1]}; program sha256 {hashlib.sha256(open(me, "rb").read()).hexdigest()}')
    h = hashlib.sha256()
    with open(mat, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    print(f'file sha256 {h.hexdigest()}: {"as logged" if h.hexdigest() == SHA else "DIFFERENT, STOP"}')
    if h.hexdigest() != SHA: return 1
    f = h5py.File(mat, 'r'); s = lambda ref: ''.join(chr(c) for c in f[ref][:].ravel()); names = [s(r) for r in f['names'][0]]
    bad = [c for c in NAME if names[c-1] != NAME[c]]; print(f'class ids against names: {"all match" if not bad else "MISMATCH " + str(bad) + ", STOP"}')
    if bad: return 1
    scenes = [s(r) for r in f['scenes'][0]]; types = [s(r) for r in f['sceneTypes'][0]]
    test = sorted(int(x) for x in os.listdir(folder) if x.isdigit()); S = set(test)
    T = set(scenes[i] for i in test); R = set(scenes[k] for k in range(len(scenes)) if k not in S)
    print(f'test photos {len(test)}; scenes among them {len(T)}, shared with the other {len(scenes) - len(test)} photos {len(T & R)}; all scenes {len(set(scenes))}')
    if (len(test), len(T), len(T & R)) != (654, 215, 0): print('photo or scene check FAILS: STOP'); return 1
    kw = ('table', 'counter', 'desk', 'island', 'door'); raw_count = {}
    worst, objs, floors, filled, shifted = 0., [], 0, {}, {t: [] for t in (-.10, -.053, .053, .10)}
    for i in test:
        K = np.array(json.load(open(f'{folder}/{i:05d}/meta.json'))['intrinsics'], float); K[0] *= WW; K[1] *= HH
        dep = f['depths'][i].T[R0:R0+HH, C0:C0+WW].astype(np.float64); bench = read_moge_depth(f'{folder}/{i:05d}/depth.png'); m = np.isfinite(bench)
        with np.errstate(divide='ignore', invalid='ignore'): r = bench[m]/dep[m]
        worst = max(worst, float(np.max(np.abs(r-1))) if np.all(np.isfinite(r)) else np.inf)
        raw = f['rawDepths'][i].T[R0:R0+HH, C0:C0+WW]; lab = f['labels'][i].T[R0:R0+HH, C0:C0+WW]; ins = f['instances'][i].T[R0:R0+HH, C0:C0+WW]
        for c in np.unique(lab):
            if c > 0 and any(w in names[c-1] for w in kw): raw_count[names[c-1]] = raw_count.get(names[c-1], 0)+len([k for k in np.unique(ins[lab == c]) if k > 0])
        ok, fl, o = measure_photo(dep, raw, lab, ins, K, bench); floors += ok; filled[i] = fl
        objs += [(i, scenes[i], types[i], c, k, H, px) for c, k, H, px in o]
        for t in shifted: shifted[t] += [(i, c, k) for c, k, _, _ in measure_photo(dep*np.exp(t), raw, lab, ins, K, bench)[2]]
    print(f'Gate A: largest relative difference between the benchmark depth and the official depths (crop) over {len(test)} photos {worst:.2e}: {"holds" if worst <= 1e-4 else "FAILS, STOP"}')
    if worst > 1e-4: return 1
    print('raw label classes whose name holds table/counter/desk/island/door, instances in the 654 test photos: '+', '.join(f'{k} {v}' for k, v in sorted(raw_count.items(), key=lambda x: -x[1])))
    print(f'photos with a usable floor {floors} of {len(test)}; usable objects {len(objs)}')
    rooms = sorted(set(o[1] for o in objs)); N = len(rooms); print(f'usable rooms N = {N} of {len(T)}; test photos in usable rooms {sum(scenes[i] in set(rooms) for i in test)}; blocks of 8 touched {len(set(i // 8 for i in test if scenes[i] in set(rooms)))} of {len(set(i // 8 for i in test))}')
    for c in PRIORITY:
        oc = [o for o in objs if o[3] == c]; print(f'  {NAME[c]}: objects {len(oc)}, photos {len(set(o[0] for o in oc))}, rooms {len(set(o[1] for o in oc))}')
    base = set((o[0], o[3], o[4]) for o in objs)
    for t, v in shifted.items():
        sv = set(v); print(f'  truth scaled by exp({t:+.3f}) in every photo: usable objects {len(sv)} (lost {len(base - sv)}, gained {len(sv - base)}), rooms {len(set(scenes[p] for p, _, _ in sv))}')
    fr = [np.median([filled[i] for i in test if scenes[i] == r]) for r in rooms] or [float('nan')]; print(f'  share of filled (not measured) truth pixels per usable room: median {np.median(fr):.2f}, IQR {np.percentile(fr, 25):.2f}-{np.percentile(fr, 75):.2f}')
    RO = room_object(objs); grp = {}
    for r, o in RO.items(): grp.setdefault((o[3], o[2]), []).append(r)
    big = [g for g, v in grp.items() if len(v) >= 3]; small = set(c for (c, t), v in grp.items() if len(v) < 3); G = len(big)+len(small); df = N-G
    print(f'step-1 room values (one object per room): by class '+', '.join(f'{NAME[c]} {sum(o[3] == c for o in RO.values())}' for c in PRIORITY)+f'; groups {len(big)} (class, room type) with >= 3 rooms + {len(small)} classes for the rest: G {G}, df {df}')
    rt = {}
    for r, o in RO.items(): rt[o[2]] = rt.get(o[2], 0)+1
    print('  usable rooms by room type: '+', '.join(f'{t} {n}' for t, n in sorted(rt.items(), key=lambda x: -x[1])))
    P1, P2 = pairs_obj(objs), pairs_photo(objs); res = {}
    for nm, P in (('(i) two objects, one photo (one pair per room and class)', P1), ('(ii) two photos, one room (one pair per room)', P2)):
        if P: s_, rob, ci, ku = sigma(P, np.random.default_rng([SEED, 1])); res[nm[:4]] = (s_, len(P), ku); print(f'noise {nm}: pairs {len(P)} in {len(set(r for r, _ in P))} rooms; sigma {s_:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]; robust {rob:.4f}; kurtosis {ku:.1f}')
        else: print(f'noise {nm}: no pairs')
    if '(ii)' not in res or res['(ii)'][1] < 15 or df < 5:
        coverage(); anchors(); print(f'VERDICT: NO-GO (sigma_m needs >= 15 rooms with a two-photo pair, and df >= 5; have {res.get("(ii)", (0, 0))[1]} and {df})')
        print(f'runtime {time.time() - t0:.0f} s; EXIT 0'); return 0
    sm, M, ku = res['(ii)']; p = go_table(df, sm, M, ku)
    if '(i)' in res: print(f'  description, sigma_obj {res["(i)"][0]:.4f} as an upper bound of sigma_m + part of sigma_a: P(PASS | 0, sigma_a 0, subtracting it) {sim(df, res["(i)"][0], res["(i)"][1], 0., 0., rng=np.random.default_rng([SEED, 9]))[0]:.3f}')
    print(f'literal reading of the spec (nothing subtracted, R4): P(PASS | sigma_T 0, sigma_a {SIGMA_A}) {sim(df, 0., np.inf, 0., float(np.sqrt(SIGMA_A**2+sm**2)), rng=np.random.default_rng([SEED, 10]))[0]:.3f}')
    coverage(); anchors()
    print(f'VERDICT: {"GO" if p >= .80 else "NO-GO"} (P(PASS | sigma_T 0, sigma_a {SIGMA_A}) = {p:.3f}, needs >= .80; sigma_m = sigma_photo from {M} rooms)')
    print(f'runtime {time.time() - t0:.0f} s; EXIT 0'); return 0


# ---------------------------------------------------------------- self test (R§5)
def scene(scale=1., pitch=0., tilt=0., door_hole=0., tables=((.75, -.5, .4, 1), (.90, .6, 1.4, 2))):
    """Made-up photo: camera 1.5 m over a floor, pitched down by `pitch` deg; table tops (height, x0, x1, instance), the first tilted by `tilt` deg;
    a door 2.03 m high whose top `door_hole` m is unmeasured; depth times scale."""
    K = np.array([[519., 0, WW/2], [0, 519., HH/2], [0, 0, 1]]); v, u = np.mgrid[0:HH, 0:WW]; a = np.radians(pitch)
    d0 = np.stack([(u+.5-K[0, 2])/K[0, 0], (v+.5-K[1, 2])/K[1, 1], np.ones_like(u, float)], -1)
    R = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]]); dw = d0@R.T  # ray in world (y down)
    dep = np.full((HH, WW), np.nan); lab = np.zeros((HH, WW), int); ins = np.zeros((HH, WW), int); raw = np.zeros((HH, WW)); best = np.full((HH, WW), np.inf)
    def put(t, mask, c, k, meas=True):
        m = mask & (t > 0) & (t < best); best[m] = t[m]; dep[m] = t[m]; lab[m] = c; ins[m] = k; raw[m] = 1. if meas else 0.
    with np.errstate(divide='ignore', invalid='ignore'):
        t = 6./dw[..., 2]; put(t, dw[..., 2] > 0, 21, 1)  # a labelled back wall 6 m away (depth = t, since the camera ray has z = 1)
        t = 1.5/dw[..., 1]; put(t, (dw[..., 1] > 0) & (t*dw[..., 2] < 8), FLOOR, 0)
        t = 4./dw[..., 2]; y = dw[..., 1]*t; x = dw[..., 0]*t; door = (x > -1.5) & (x < -.7) & (y > 1.5-2.03) & (y < 1.5)
        put(t, door & (y >= 1.5-2.03+door_hole), DOOR, 1); put(t, door & (y < 1.5-2.03+door_hole), DOOR, 1, meas=False)
        for hgt, x0, x1, k in tables:
            g = np.tan(np.radians(tilt)) if k == 1 else 0.; t = (1.5-hgt)/(dw[..., 1]+g*dw[..., 2]); x = dw[..., 0]*t; z = dw[..., 2]*t
            put(t, (z > 2) & (z < 3) & (x > x0) & (x < x1), 19, k)
    return dep*scale, raw, lab, ins, K


def selftest():
    print('selftest: made-up numbers only')
    get = lambda **kw: {(c, k): H for c, k, H, _ in measure_photo(*scene(**kw))[2]}
    a = get(); print('  heights', {NAME[c]+str(k): round(H, 4) for (c, k), H in a.items()})
    assert abs(a[19, 1]-.75) < .002 and abs(a[19, 2]-.90) < .002, 'table heights'
    assert abs(a[DOOR, 1]-2.03) < .01, 'door height (per-column top edge)'
    p = get(pitch=15.); assert abs(p[19, 1]-.75) < .003 and abs(p[DOOR, 1]-2.03) < .015, ('pitched camera', p)
    b = get(scale=1.05); assert all(abs(np.log(b[k]/a[k])-np.log(1.05)) < 1e-3 for k in a), 'a per-photo scale moves every ln H by ln 1.05'
    assert (19, 1) not in get(tilt=6.), 'a 6 deg tilted top must be rejected'
    assert (DOOR, 1) not in get(door_hole=.13), 'a door whose top is unmeasured must be rejected'
    m = get(tables=((.75, -.5, .4, 1), (.45, .6, 1.4, 2))); assert abs(np.log(m[19, 1]/m[19, 2])-np.log(.75/.45)) < .01, 'mixed pair'
    mk = lambda p, r, H, k=1, c=19, px=500: (p, r, 'kitchen', c, k, H, px)
    O = [mk(1, 'r1', .75), mk(1, 'r1', .90, 2), mk(2, 'r1', .75*1.05), mk(2, 'r1', .90*1.05, 2), mk(3, 'r2', .75, px=900), mk(4, 'r2', .75*1.10)]
    P1 = pairs_obj(O); assert len(P1) == 1 and abs(P1[0][1]-np.log(.75/.90)) < 1e-12, ('(i) one pair per room and class; a per-photo scale cancels', P1)
    O2 = [mk(1, 'r1', .75*1.07), mk(2, 'r1', .75*1.07), mk(3, 'r2', .80), mk(4, 'r2', .80*1.03)]
    P2 = dict(pairs_photo(O2)); assert abs(P2['r1']) < 1e-12 and abs(abs(P2['r2'])-np.log(1.03)) < 1e-12, ('(ii) a per-room scale cancels, a per-photo one does not', P2)
    assert room_object([mk(1, 'r1', .75), mk(1, 'r1', .91, 1, 7), mk(2, 'r1', 2.0, 1, DOOR, 9000)])['r1'][3] == 7, 'room value by class priority'
    cov = coverage(); assert .015 < cov[0] < .040 and .015 < cov[1] < .040, ('MLS coverage near .025', cov)
    hi, _ = sim(995, .01, 1000, 0., 0., reps=4000); lo, _ = sim(25, .08, 10, .053, .02, reps=4000); assert hi > .99 and lo < .2, ('simulation', hi, lo)
    print('selftest: all checks hold'); return 0


def main(argc: int, *argv: str) -> int:
    if argc < 2 or argv[1] not in ('selftest', 'sim', 'run'): print(__doc__); return 2
    if argv[1] == 'selftest': return selftest()
    if argv[1] == 'sim': coverage(); anchors(); return 0
    if argc < 4: print(__doc__); return 2
    return run(argv[2], argv[3])


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
