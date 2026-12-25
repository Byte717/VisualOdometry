"""Second programmer's own code for parts B, C, D of RULES.md (f11b4fd1)."""
import hashlib
import re
import numpy as np
from scipy import stats

MODELS = ['depth_pro', 'depthpro2', 'foundationgeo', 'metricanything_pointmap',
          'moge2', 'moge3', 'unidepth_v2', 'unik3d']
PAIRS = [(i, j) for i in range(8) for j in range(i + 1, 8)]
SEVEN = ['KITTI', 'NYUv2', 'DDAD', 'iBims-1', 'ETH3D', 'HAMMER', 'DIODE']
THREE = ['KITTI', 'NYUv2', 'DDAD']
N_PLACES = {'KITTI': 28, 'NYUv2': 157, 'DDAD': 50, 'iBims-1': 100, 'ETH3D': 10, 'HAMMER': 7, 'DIODE': 6}
FORBIDDEN = ('delivery_area', 'pipes', 'terrace')
SHA = '3a4c1fb53e95c1760082815d90206cfbd97475d31f8aa2656ad7504e863ce04e'
LN2 = float(np.log(2.0))
DRAWS = 10000


def pname(p):
    return f'{MODELS[p[0]]} - {MODELS[p[1]]}'


def place_of(ds, fn):
    """Place label from the file name alone."""
    if ds == 'KITTI':
        return re.fullmatch(r'(\d{4}_\d\d_\d\d_drive_\d{4})/image_0\d/\d+', fn).group(1)
    if ds == 'NYUv2':
        return str(int(fn) // 8)
    if ds == 'DDAD':
        return str(int(re.fullmatch(r'val/(\d+)/CAMERA_\d+', fn).group(1)) // 80)
    if ds == 'iBims-1':
        return fn
    if ds == 'ETH3D':
        return fn.split('/')[0]
    if ds == 'HAMMER':
        return re.match(r'(scene\d+)_', fn).group(1)
    if ds == 'DIODE':
        return re.fullmatch(r'val/\w+/(scene_\d+)/scan_\d+/.+', fn).group(1)
    raise ValueError(ds)


def load(path, check_sha=True):
    if check_sha:
        got = hashlib.sha256(open(path, 'rb').read()).hexdigest()
        if got != SHA:
            raise SystemExit('input sha256 mismatch ' + got)
    z = np.load(path, allow_pickle=False)
    runs = z['runs'].tolist()
    ds, pl, fn = (z[k].tolist() for k in ('ds', 'pl', 'fn'))
    for a, b in zip(pl, fn):
        if any(w in a or w in b for w in FORBIDDEN):
            raise SystemExit('reserved name found, stop')
    if len(set(zip(ds, fn))) != len(fn):
        raise SystemExit('double names')
    e = z['E'][:, [runs.index(m) for m in MODELS]]
    place = np.array([place_of(d, f) for d, f in zip(ds, fn)])
    ds = np.array(ds)
    counts = {h: len(set(place[ds == h])) for h in SEVEN}
    if counts != N_PLACES or set(ds) != set(SEVEN):
        raise SystemExit(f'places differ from the table: {counts}')
    ok = np.isfinite(e).all(1)
    left = [(ds[i].item(), fn[i], [MODELS[k] for k in np.where(~np.isfinite(e[i]))[0]]) for i in np.where(~ok)[0]]
    data = {h: (e[ok & (ds == h)], place[ok & (ds == h)]) for h in SEVEN}
    return data, left


def place_sums(e, place):
    """number of photos (S,) and summed size errors (S, 8) by place."""
    lab, idx = np.unique(place, return_inverse=True)
    n = np.bincount(idx).astype(float)
    a = np.abs(e)
    s = np.stack([np.bincount(idx, weights=a[:, m], minlength=len(lab)) for m in range(a.shape[1])], 1)
    return n, s


def draw_counts(S, seed, draws=DRAWS):
    """(draws, S): how often each place is taken when S places are redrawn with replacement."""
    g = np.random.Generator(np.random.Philox(seed))
    pick = g.integers(0, S, size=(draws, S))
    return np.stack([(pick == k).sum(1) for k in range(S)], 1).astype(float)


def pair_vars(n, s, W):
    """variance over the draws of A(a)-A(b), for all pairs."""
    R = (W @ s) / (W @ n)[:, None]
    C = np.cov(R.T, bias=True)
    return np.array([C[i, i] + C[j, j] - 2 * C[i, j] for i, j in PAIRS])


def ranges(sums, sets, W):
    """sums: {h: (n, s)}. Returns A (sets x 8), Q, D, H, H28, df for the pairs."""
    k = len(sets)
    A = np.array([sums[h][1].sum(0) / sums[h][0].sum() for h in sets])
    Q = A.mean(0)
    S = np.array([len(sums[h][0]) for h in sets], float)
    V = np.array([pair_vars(*sums[h], W[h]) for h in sets]) / k ** 2
    U = V * (S / (S - 1))[:, None]
    tot = U.sum(0)
    df = tot ** 2 / (U ** 2 / (S - 1)[:, None]).sum(0)
    D = np.array([Q[i] - Q[j] for i, j in PAIRS])
    big = np.array([max(Q[i], Q[j]) for i, j in PAIRS])
    H = stats.t.ppf(0.975, df) * np.sqrt(tot)
    H28 = stats.t.ppf(1 - 0.025 / 28, df) * np.sqrt(tot)
    return dict(A=A, Q=Q, D=D, H=H, H28=H28, df=df, big=big, visible=100 * H / big, gap=100 * np.abs(D) / big,
                survives=np.abs(D) > H, survives28=np.abs(D) > H28)


# ---- part C. delta = ln k; the set's difference in A as a function of delta is piecewise linear with
# corners only at the values of e, so everything below is exact, not a grid search.
def diff(ea, eb, delta):
    delta = np.atleast_1d(np.asarray(delta, float))
    return np.abs(ea[None] - delta[:, None]).mean(1) - np.abs(eb[None] - delta[:, None]).mean(1)


def first_zero(ea, eb, D, k, direction):
    """smallest t in [0, ln 2] such that D of the average over k sets is 0 with delta = direction*t; or None."""
    x = np.concatenate([ea, eb]) * direction
    t = np.concatenate([[0.0], np.unique(x[(x > 0) & (x < LN2)]), [LN2]])
    f = np.sign(D) * (D + (diff(ea, eb, direction * t) - diff(ea, eb, 0.0)) / k)
    f[0] = abs(D)
    hit = np.where(f <= 0)[0]
    if D == 0:
        return 0.0
    if not len(hit):
        return None
    q = hit[0]
    return float(t[q - 1] + (t[q] - t[q - 1]) * f[q - 1] / (f[q - 1] - f[q]))


def worst_change(ea, eb, sign, tmax):
    """most negative change of sign*(A(a)-A(b)) for |delta| <= tmax."""
    x = np.concatenate([ea, eb])
    t = np.concatenate([[-tmax, 0.0, tmax], x[np.abs(x) < tmax]])
    f = sign * diff(ea, eb, t)
    return float(f.min() - f[1])


def part_c(data, sets, p, D, known):
    """known: {set: doubt}. Percent values."""
    k = len(sets)
    i, j = p
    E = {h: (data[h][0][:, i], data[h][0][:, j]) for h in sets}
    sg = np.sign(D)
    least, way = {}, {}
    for h in sets:
        c = {d: first_zero(*E[h], D, k, d) for d in (1, -1)}
        c = {d: v for d, v in c.items() if v is not None}
        if c:
            d = min(c, key=c.get)
            least[h], way[h] = 100 * np.expm1(c[d]), 'k>1' if d > 0 else 'k<1'
        else:
            least[h] = way[h] = None
    kn = [h for h in sets if h in known]
    un = [h for h in sets if h not in known]
    left = abs(D) + sum(worst_change(*E[h], sg, np.log1p(known[h])) for h in kn) / k
    together = bool(left <= 0)

    def m(t):
        return abs(D) + sum(worst_change(*E[h], sg, t) for h in un) / k
    x = None
    if un and m(LN2) <= 0:
        lo, hi = 0.0, LN2
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if m(mid) <= 0 else (mid, hi)
        x = 100 * float(np.expm1(hi))
    single = [h for h in kn if least[h] is not None and least[h] <= 100 * known[h] * (1 + 1e-12)]
    return dict(least_wrong_factor=least, direction=way, known_together=together, D_left_known_together=float(left),
                unknown_x=x, single_flips=single, flips=bool(together or single))


def verdict(r7, r3, fl7, fl3):
    """fl7, fl3: flips by pair index for the surviving pairs."""
    def hold1(r, fl):
        return int((r['visible'] < 5).sum()) >= 14 and bool(r['survives'].any()) and not any(fl.values())
    both28 = [q for q in range(28) if r7['survives28'][q] and r3['survives28'][q] and r7['D'][q] * r3['D'][q] > 0]
    both = [q for q in range(28) if r7['survives'][q] and r3['survives'][q] and r7['D'][q] * r3['D'][q] > 0]
    if hold1(r7, fl7) and hold1(r3, fl3) and both28:
        v = 'HOLD'
    elif (r7['visible'] < 10).sum() < 14 and (r3['visible'] < 10).sum() < 14:
        v = 'NOT SUPPORTED'
    else:
        v = 'IN BETWEEN'
    return v, both28, both


def ahead(q, D):
    return MODELS[PAIRS[q][0]] if D < 0 else MODELS[PAIRS[q][1]]


def whole(data, seed, draws=DRAWS):
    sums = {h: place_sums(*data[h]) for h in SEVEN}
    W = {h: draw_counts(len(sums[h][0]), [seed, n], draws) for n, h in enumerate(SEVEN)}
    out, R = {}, {}
    for name, sets in (('seven', SEVEN), ('three', THREE)):
        r = R[name] = ranges(sums, sets, W)
        out[name] = {}
        for q, p in enumerate(PAIRS):
            o = {k: float(r[k][q]) for k in ('D', 'H', 'H28', 'df', 'visible', 'gap')}
            o.update(survives=bool(r['survives'][q]), survives28=bool(r['survives28'][q]))
            if o['survives']:
                for dd in (0.04, 0.08):
                    known = {h: v for h, v in (('KITTI', .01), ('NYUv2', .035), ('DIODE', dd)) if h in sets}
                    o[str(dd)] = part_c(data, sets, p, r['D'][q], known)
            out[name][pname(p)] = o
    ver = {}
    for dd in ('0.04', '0.08'):
        fl = [{q: out[n][pname(PAIRS[q])][dd]['flips'] for q in range(28) if R[n]['survives'][q]} for n in ('seven', 'three')]
        v, b28, b = verdict(R['seven'], R['three'], *fl)
        ver[dd] = dict(verdict=v, both28=[[pname(PAIRS[q]), ahead(q, R['seven']['D'][q])] for q in b28],
                       both=[[pname(PAIRS[q]), ahead(q, R['seven']['D'][q])] for q in b],
                       flips={n: [pname(PAIRS[q]) for q in f if f[q]] for n, f in zip(('seven', 'three'), fl)})
    alone = {}
    for h in ('KITTI', 'NYUv2', 'DDAD', 'iBims-1'):
        r = ranges(sums, [h], W)
        alone[h] = {pname(p): {k: (bool if k.startswith('s') else float)(r[k][q]) for k in ('D', 'H', 'visible', 'gap', 'survives', 'survives28')} for q, p in enumerate(PAIRS)}
    return out, ver, R, sums, alone
