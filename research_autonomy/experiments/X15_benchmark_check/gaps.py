"""Are the gaps between models more than chance, and could wrong metres change the order? Parts B, C and D of RULES.md. Only stored size errors.
usage: python gaps.py run ERRORS.npz OUT.json DIODE_DOUBT      DIODE_DOUBT = 0.04 or 0.08 (set by part A)
       python gaps.py test [basic|luck7|luck3|hold|file ERRORS.npz]      parts can run side by side; `file` takes only the names from ERRORS.npz"""
import collections
import hashlib
import itertools
import json
import re

import numpy as np
from scipy import stats

MODELS = ('depth_pro', 'depthpro2', 'foundationgeo', 'metricanything_pointmap', 'moge2', 'moge3', 'unidepth_v2', 'unik3d')
SETS = ('KITTI', 'NYUv2', 'DDAD', 'iBims-1', 'ETH3D', 'HAMMER', 'DIODE'); THREE = SETS[:3]
LOCKED = ('delivery_area', 'pipes', 'terrace'); SHA = '3a4c1fb53e95c176'; SEED, DRAWS = 20261223, 10000
PLACES = {'KITTI': 28, 'NYUv2': 157, 'DDAD': 50, 'iBims-1': 100, 'ETH3D': 10, 'HAMMER': 7, 'DIODE': 6}


def place(s, f):
    p = f.split('/')
    if s in ('KITTI', 'ETH3D'): return p[0]
    if s == 'DIODE': return next(q for q in p if q.startswith('scene_'))
    if s == 'HAMMER': return re.match(r'scene\d+', p[0])[0]
    if s == 'NYUv2': return str(int(re.findall(r'\d+', f)[-1]) // 8)
    return str(int(p[1]) // 80) if s == 'DDAD' else f


def draws(pl, g, n=DRAWS):
    """photo weights per draw are place counts: returns (places, counts [n, S])"""
    S = sorted(set(pl)); return S, g.multinomial(len(S), np.full(len(S), 1 / len(S)), size=n)


def half(V, q=.975):
    """rule 5 of X12: D per set is averaged over the sets, V = [(variance of the set's part of D, places)]"""
    u = np.array([v * s / (s - 1) for v, s in V]); df = u.sum() ** 2 / sum(a * a / (s - 1) for a, (_, s) in zip(u, V)) if u.sum() > 0 else 1e9
    return float(stats.t.ppf(q, df) * np.sqrt(u.sum())), float(df)


def chance(E, ds, pl, sets, n=DRAWS):
    """E: photos x models, signed errors. Returns A[h][m], per pair D, H, df; and per set alone"""
    k = E.shape[1]; A, DR, S = {}, {}, {}
    for h in sets:
        i = ds == h; a = np.abs(E[i]); p = pl[i]; A[h] = a.mean(0); names, c = draws(p, np.random.default_rng([SEED, SETS.index(h)]), n); S[h] = len(names)
        t = np.array([a[p == q].sum(0) for q in names]); m = np.array([(p == q).sum() for q in names]); DR[h] = (c @ t) / (c @ m)[:, None]
    Q = np.mean([A[h] for h in sets], 0); out = {}
    for a, b in itertools.combinations(range(k), 2):
        V = [(float(np.var((DR[h][:, a] - DR[h][:, b]) / len(sets))), S[h]) for h in sets]; H, df = half(V); H28 = half(V, 1 - .025 / 28)[0]; top = max(Q[a], Q[b]); D = float(Q[a] - Q[b])
        plain = np.percentile(np.mean([DR[h][:, a] - DR[h][:, b] for h in sets], 0), [2.5, 97.5]).tolist()
        out[a, b] = dict(D=D, H=H, df=df, visible=100 * H / top, gap=100 * abs(D) / top, survives=bool(abs(D) > H), survives28=bool(abs(D) > H28), plain=plain)
    return A, Q, S, out


def tip(E, ds, sets, a, b, doubt):
    """how wrong must the metres be before D(a, b) reaches 0?"""
    P = {h: np.abs(E[ds == h][:, [a, b]]) for h in sets}; D0 = np.mean([P[h][:, 0].mean() - P[h][:, 1].mean() for h in sets]); sg = np.sign(D0); X = np.log(2)
    raw = {h: E[ds == h][:, [a, b]] for h in sets}; grid = np.arange(-7000, 7001) * 1e-4; grid = grid[np.abs(grid) <= X + 1e-9]

    def part(h, x):                                                               # the set's part of sg * D when its true metres are multiplied by exp(x)
        x = np.atleast_1d(x); r = raw[h]; return sg * np.array([np.abs(r[:, 0] - v).mean() - np.abs(r[:, 1] - v).mean() for v in x]) / len(sets)
    C = {h: part(h, grid) for h in sets}; at0 = {h: float(part(h, 0.)[0]) for h in sets}; tot = sum(at0.values()); out = dict(D=float(D0), one={}, known=None, unknown=None)

    def worst(h, d):                                                              # smallest part within a doubt of d, edges included
        L = np.log1p(d); return min(float(C[h][np.abs(grid) <= L].min()), *part(h, np.array([-L, L])))
    for h in sets:
        f = tot - at0[h] + C[h]; r = {}
        for nm, side in (('farther', 1), ('nearer', -1)):
            j = np.where((f <= 0) & (grid * side > 0))[0]
            if len(j):
                x = grid[j[np.argmin(np.abs(grid[j]))]]; lo, hi = x - side * 1e-4, x
                for _ in range(40):
                    mid = (lo + hi) / 2; lo, hi = (lo, mid) if tot - at0[h] + part(h, mid)[0] <= 0 else (mid, hi)
                r[nm] = float(np.exp(abs(hi)) - 1)
            else: r[nm] = None
        v = [q for q in r.values() if q is not None]; out['one'][h] = dict(r, least=min(v) if v else None, known=doubt.get(h), flips=bool(h in doubt and v and min(v) <= doubt[h]))
    k = [h for h in sets if h in doubt]; no = [h for h in sets if h not in doubt]
    out['known'] = bool(sum(worst(h, doubt[h]) if h in doubt else at0[h] for h in sets) <= 0)
    if no:
        g = lambda d: sum(worst(h, d) if h in no else at0[h] for h in sets)
        if g(1.) <= 0:
            lo, hi = 0., 1.
            for _ in range(40): mid = (lo + hi) / 2; lo, hi = (lo, mid) if g(mid) <= 0 else (mid, hi)
            out['unknown'] = hi
        else: out['unknown'] = 'none up to 2'
    out['flips'] = bool(out['known'] or any(out['one'][h]['flips'] for h in k)); return out


def verdict(P, T):
    n5, n10, sv = int(sum(p['visible'] < 5 for p in P.values())), int(sum(p['visible'] < 10 for p in P.values())), [k for k, p in P.items() if p['survives']]
    fl = [k for k in sv if T[k]['flips']]; return dict(under5=n5, under10=n10, survive=len(sv), flip=len(fl), hold_without_luck_check=bool(n5 >= 14 and sv and not fl), not_supported=bool(n10 < 14))


def analyse(E, ds, pl, doubt, names=MODELS, n=DRAWS):
    out = {}
    for tag, sets in (('seven', SETS), ('three', THREE)):
        A, Q, S, P = chance(E, ds, pl, sets, n); T = {k: tip(E, ds, sets, *k, doubt) for k, p in P.items() if p['survives']}
        out[tag] = dict(Q=dict(zip(names, map(float, Q))), sets={h: dict(zip(names, map(float, A[h]))) for h in sets}, places=S, pairs={f'{names[a]} - {names[b]}': dict(p, **({'tip': T[a, b]} if (a, b) in T else {})) for (a, b), p in P.items()}, verdict=verdict(P, T))
    out['alone'] = {}
    for h in ('KITTI', 'NYUv2', 'DDAD', 'iBims-1'):
        P = chance(E, ds, pl, (h,), n)[3]; out['alone'][h] = dict(under5=int(sum(p['visible'] < 5 for p in P.values())), under10=int(sum(p['visible'] < 10 for p in P.values())), survive=int(sum(p['survives'] for p in P.values())), median_visible=float(np.median([p['visible'] for p in P.values()])))
    v = [out[t]['verdict'] for t in ('seven', 'three')]; a, b = (out[t]['pairs'] for t in ('seven', 'three'))
    out['solid'] = [k for k in a if a[k]['survives28'] and b[k]['survives28'] and a[k]['D'] * b[k]['D'] > 0]                  # same pair, same model ahead, beyond 28 looks, in both runs
    out['verdict'] = 'HOLD, for known doubts only' if all(x['hold_without_luck_check'] for x in v) and out['solid'] else 'NOT SUPPORTED' if all(x['not_supported'] for x in v) else 'IN BETWEEN'
    return out


def run(src, outp, dd, made=False):
    assert dd in ('0.04', '0.08'), dd
    assert made or hashlib.sha256(open(src, 'rb').read()).hexdigest().startswith(SHA), 'other file'
    z = np.load(src, allow_pickle=False); ds, fn, runs = z['ds'], z['fn'], z['runs'].tolist(); assert not any(l in f for f in fn.tolist() for l in LOCKED), 'locked scene'
    E = z['E'][:, [runs.index(m) for m in MODELS]]; ok = np.isfinite(E).all(1); lost = [f'{a}/{b}' for a, b in zip(ds[~ok], fn[~ok])]
    pl = np.array([place(s, f) for s, f in zip(ds.tolist(), fn.tolist())]); got = {s: len(set(pl[ds == s].tolist())) for s in SETS}; assert got == PLACES and len(fn) == 4325, got
    E, ds, pl = E[ok], ds[ok], pl[ok]
    out = dict(analyse(E, ds, pl, {'KITTI': .01, 'NYUv2': .035, 'DIODE': float(dd)}), photos=dict(collections.Counter(ds.tolist())), left_out=lost, diode_doubt=float(dd))
    json.dump(out, open(outp, 'w'), indent=1); show(out); return 0


def show(o):
    print('photos', o.get('photos'), 'left out', len(o.get('left_out', [])))
    for t in ('seven', 'three'):
        print(f"\n== {t} sets ==  verdict parts {o[t]['verdict']}"); print({k: round(v, 4) for k, v in sorted(o[t]['Q'].items(), key=lambda q: q[1])})
        for k, p in sorted(o[t]['pairs'].items(), key=lambda q: -q[1]['gap']):
            x = p.get('tip'); w = '' if not x else ' | least wrong factor ' + ', '.join(f"{h} {'none' if v['least'] is None else format(100 * v['least'], '.1f') + '%'}{'!' if v['flips'] else ''}" for h, v in x['one'].items()) + f" | known doubts together flip: {x['known']} | sets without a figure: {x['unknown'] if not isinstance(x['unknown'], float) else format(100 * x['unknown'], '.1f') + '%'}"
            print(f"{k:48s} gap {p['gap']:5.1f}%  visible from {p['visible']:5.1f}%  {'SURVIVES 28' if p['survives28'] else 'SURVIVES' if p['survives'] else 'chance'} ahead: {k.split(' - ')[int(p['D'] > 0)]}{w}")
    a, b = o['seven']['pairs'], o['three']['pairs']; both = [k for k in a if a[k]['survives'] and b[k]['survives'] and a[k]['D'] * b[k]['D'] > 0]; print('\nsurvive in both runs, same model ahead:', len(both), both)
    print('alone', json.dumps(o['alone'])); print('pairs beyond 28 looks in both runs, same model ahead:', o['solid']); print('VERDICT:', o['verdict'], '| DDAD, iBims-1, ETH3D, HAMMER: metres cannot be judged')


# ---- made-up data ----
def frame():
    n = dict(zip(SETS, (652, 654, 1000, 100, 373, 775, 771))); ds = np.concatenate([[h] * n[h] for h in SETS]); pl = np.concatenate([[f'{i * PLACES[h] // n[h]:03d}' for i in range(n[h])] for h in SETS])
    assert {h: len(set(pl[ds == h])) for h in SETS} == PLACES; return ds, pl


def basic():
    g = np.random.default_rng(5); ds, pl = frame()
    # 1. tipping: model 0 errs by +.10, model 1 by +.20 on every photo of KITTI; both +.10 elsewhere. True metres farther by k: order flips when |.10-x| = |.20-x|, x = .15
    E = np.full((len(ds), 2), .10); E[ds == 'KITTI', 1] = .20; t = tip(E, ds, SETS, 0, 1, {'KITTI': .01, 'NYUv2': .035, 'DIODE': .08})
    assert abs(t['one']['KITTI']['farther'] - (np.exp(.15) - 1)) < 1e-6 and t['one']['KITTI']['nearer'] is None and t['one']['NYUv2']['least'] is None and not t['flips'], t
    t = tip(E, ds, SETS, 0, 1, {'KITTI': .17, 'NYUv2': .035, 'DIODE': .08}); assert t['flips'] and t['known'] and t['one']['KITTI']['flips']
    # 2. two sets needed together: A better by .01 on KITTI and worse on nothing; NYUv2 can give back .02 x within its doubt
    E = np.zeros((len(ds), 2)); E[ds == 'KITTI'] = (.50, .53); E[ds == 'NYUv2'] = (0., .0); E[ds == 'DDAD'] = (.02, -.02); t = tip(E, ds, THREE, 0, 1, {'KITTI': .001, 'NYUv2': .001}); x = t['unknown']
    assert abs(x - (np.exp(.015) - 1)) < 1e-6, x                                  # moving DDAD nearer by x changes D by +2x: .03 is given back at x = .015
    assert not t['flips']
    # 3. range against a second formula: one photo in each place, one set: t with S-1 degrees of freedom times the usual standard error
    h = 'iBims-1'; E = g.normal(0, .1, (100, 2)); P = chance(E, np.array([h] * 100), np.array([f'{i:03d}' for i in range(100)]), (h,), 40000)[3][0, 1]; d = np.abs(E[:, 0]) - np.abs(E[:, 1])
    w = stats.t.ppf(.975, 99) * d.std(ddof=1) / 10; assert abs(P['H'] / w - 1) < .02 and abs(P['df'] - 99) < 1e-6, (P, w)
    # 4. the whole chain runs on made-up models and the verdict words follow the counts
    P = {i: dict(visible=v, survives=s) for i, (v, s) in enumerate([(4, True)] * 14 + [(12, False)] * 14)}; T = {i: dict(flips=False) for i in P}; q = verdict(P, T); assert q['hold_without_luck_check'] and not q['not_supported']
    T[3]['flips'] = True; assert not verdict(P, T)['hold_without_luck_check']; P[0]['visible'] = 10.; assert verdict(P, T)['not_supported']
    print('basic tests passed'); return 0


def noise(g, ds, pl, sets, k, place_sd, photo_sd):
    z = np.zeros((len(ds), k)); com = g.normal(0, .12, len(ds))
    for h in sets:
        i = ds == h; u, j = np.unique(pl[i], return_inverse=True); z[i] = com[i][:, None] + g.normal(0, place_sd, (len(u), k))[j] + g.normal(0, photo_sd, (i.sum(), k))
    return z


def luck(sets, tag):
    """no true difference: how often does a gap survive?"""
    g = np.random.default_rng(6); ds, pl = frame(); i = np.isin(ds, sets); ds, pl = ds[i], pl[i]; hit = [p['survives'] for _ in range(2000) for p in chance(noise(g, ds, pl, sets, 3, .08, .08), ds, pl, sets, 400)[3].values()]
    print(f'no true difference, {tag} sets: a gap survives in {100 * np.mean(hit):.2f}% of {len(hit)} pairs (2 to 8 allowed)'); assert .02 <= np.mean(hit) <= .08; return 0


def hold():
    """eight models without any true difference, little noise: how often would the program say HOLD?"""
    g = np.random.default_rng(7); ds, pl = frame(); no = {'KITTI': .01, 'NYUv2': .035, 'DIODE': .08}; v = []; w = []
    for _ in range(150):
        z = noise(g, ds, pl, SETS, 8, .02, .02); P = [chance(z, ds, pl, s, 300)[3] for s in (SETS, THREE)]; w.append(np.median([p['visible'] for p in P[1].values()]))
        lucky = all(sum(p['visible'] < 5 for p in q.values()) >= 14 and any(p['survives'] for p in q.values()) for q in P); v.append((lucky, lucky and any(P[0][k]['survives28'] and P[1][k]['survives28'] and P[0][k]['D'] * P[1][k]['D'] > 0 for k in P[0])))
    v = np.mean(v, 0); print(f'no true difference, little noise (median visible gap {np.median(w):.1f}%): HOLD without the luck check in {100 * v[0]:.0f}%, with it in {100 * v[1]:.1f}% of 150 sets (5 allowed)'); assert v[1] <= .05; return 0


def file(src):
    """the whole program on a made-up file with the real names and one missing iBims-1 value; the real errors are not loaded"""
    import os, tempfile
    z = np.load(src, allow_pickle=False); ds, fn, runs = z['ds'], z['fn'], z['runs']; g = np.random.default_rng(8); pl = np.array([place(s, f) for s, f in zip(ds.tolist(), fn.tolist())])
    E = np.full((len(ds), len(runs)), np.nan); c = [runs.tolist().index(m) for m in MODELS]; E[:, c] = noise(g, ds, pl, SETS, 8, .02, .02) * np.linspace(1, 1.6, 8); E[np.where(ds == 'iBims-1')[0][3], c[2]] = np.nan
    with tempfile.TemporaryDirectory() as d:
        np.savez(d + '/m.npz', E=E, runs=runs, ds=ds, pl=ds, fn=fn); run(d + '/m.npz', d + '/o.json', '0.08', made=True); o = json.load(open(d + '/o.json'))
    assert len(o['left_out']) == 1 and o['seven']['places']['iBims-1'] == 99 and o['verdict'].startswith('HOLD') is False or o['solid']; print('whole program ran on the made-up file'); return 0


def test(part='basic', *a):
    return dict(basic=basic, luck7=lambda: luck(SETS, 'seven'), luck3=lambda: luck(THREE, 'three'), hold=hold, file=file)[part](*a)


def main(argc: int, *argv: str) -> int:
    return test(*argv[2:]) if argv[1] == 'test' else run(argv[2], argv[3], argv[4])


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
