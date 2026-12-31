"""X38 P2 readouts that judge.py does not print (Y2; rules: research_autonomy/experiments/X38_nextgen/P2_RULES.md v3). Records: evaluate.py / X22 format.
Counting is judge.py's, imported: photos equal in a place, places equal in a set, sets equal; 10,000 redraws of whole places within each set, every set
on its own fixed stream (judge.stream), so all columns of a readout are redrawn together. An arm given as s0+s1 is the per-photo average of its seeds
(judge.Table.col; 'seeds averaged': the interval holds place noise only) and each seed is also read alone. A set enters a readout only if every column
has a valid value on >= 99% of its photos (judge.py's rule).

--S=<arm> (P2(b)): gap closure of the student S between a reference R and L, E = size error mean |e| (camera --cam, frame W):
    f = (E_R - E_S) / (E_R - E_L).   raw: R = B.   residual (primary when --k is given): R = B+k, i.e. B's per-photo signed e + k (B's depth x e^k),
    k = the median log-scale offset of L's labels over B's labels on the training pool (p2_offset.py; never dev photos).
  Verdict: UNREADABLE when the interval of the denominator E_R - E_L does not lie above 0 (L is not clearly better than R; with R = B+k: L's advantage
  over B on this tier is a constant log-scale offset); else PASS if f >= .5 and f's lower end > 0; else FAIL. Point = the data, interval = 2.5 / 97.5
  percentiles of the redraws. Also: the gains of S and of L over R (judge's %), f per seed, f with each set left out, f per set, signed mean e per set.
--plant (design check, before any student exists): planted students that close exactly f of the R -> L gap on these photos, f = 0, .25, .5, .75, 1.
  With d_i = |e_L,i| - r_i (r = R's |e|) and j = photo i's partner in a fixed permutation within its set: S_i = | r_i + d_j - (1 - f) mean_set(d) |, then
  rescaled so that E_S = E_R - f (E_R - E_L) exactly: every planted student differs from R photo by photo as much as L does, but not on L's photos. Every
  redraw stands in for a new tier and is classified with the planted interval's half-widths around its own value (judge.detect's method).
  design_ok = P(PASS | f = 1) >= .8 and P(PASS | f = 0) <= .05. The denominator's interval (readable or not) is printed too.
--drift=<a>:<b> (P2(a)): per photo |e_a - e_b| (the log-scale shift) and |al_a - al_b| (aligned AbsRel: shape) on the photos both have, per set and over
  all photos: median, mean (places equal), p95, max, share exactly 0. Gate (P2(a)): the median |e_a - e_b| over the photos <= --tol (.001) on every camera.
--guard=<S>:<B> (P2(b) harm guards, P2_RULES.md v3.1): relative worsening w of S against B, w = 100 (S/B - 1) for lower-is-better marks and
  100 (1 - S/B) for d1, on camera-K size error, AbsRel (U), aligned AbsRel (U) and d1 (U). A guard FAILS only when harm is shown: w's point > --bound
  (2%) AND w's 95% interval excludes 0 (lower end > 0). A point > bound whose interval includes 0 reads 'harm not excluded' (reported, not gating).
  Non-inferiority (w's upper end <= bound) is reported on its own line. A guard that loses two or more of the sets where B has that camera (99% rule)
  is INVALID. Overall: FAIL if any guard fails, else INVALID if any is invalid, else PASS.
usage: python p2_closure.py <records: folders, .jsonl, .jsonl.gz> ... --B=<arm> --L=<arm> [--S=<arm>] [--k=<float or p2_offset json>] [--plant]
                            [--sets=a,b] [--cam=U] [--frame=W] [--level=top] [--out=<json>]
       python p2_closure.py <records> ... --drift=<a>:<b> [--sets=a,b] [--cams=U,K] [--tol=.001] [--out=<json>]
       python p2_closure.py <records> ... --guard=<S>:<B> [--sets=a,b] [--bound=2] [--out=<json>]"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge as JD  # noqa: E402

D = JD.D
PLANT = (0.0, .25, .5, .75, 1.0)
GUARDS = (('K', 'e'), ('U', 'rel'), ('U', 'al'), ('U', 'd1'))


def rule(f, lo, hi):
    return 'PASS' if f >= .5 and lo > 0 else 'FAIL'


def verdict(fq, dq):
    return 'UNREADABLE' if not dq[1] > 0 else rule(*fq)


def valid(T, cols, among=None):
    """Photos where every column is finite, in the sets (of `among`, default all) that keep >= 99% of their photos; share per set."""
    ok = np.logical_and.reduce([np.isfinite(c) for c in cols])
    among = T.sets if among is None else among
    share = {s: float(ok[T.ds == s].mean()) for s in among}
    sets = [s for s in among if share[s] >= .99]
    return ok & np.isin(T.ds, sets), sets, share


def place_means(T, cols, ok, sets):
    """JD.means of the columns on the valid photos: {set: (1 + draws) x columns}."""
    return JD.means(np.stack([c[ok] for c in cols], 1), T.ds[ok], T.pl[ok], sets)


def ref_col(T, B, k):
    return T.col(B, 'e') if k is None else np.abs(T.col(B, 'e', signed=True) + float(k))


def closure(T, B, L, S, k=None):
    st = JD.seeds(S)
    names = ['S', 'B', 'L'] + (['B+k'] if k is not None else []) + ([f'S:{x}' for x in st] if len(st) > 1 else [])
    cols = [T.col(S, 'e'), T.col(B, 'e'), T.col(L, 'e')] + ([ref_col(T, B, k)] if k is not None else []) + ([T.col(x, 'e') for x in st] if len(st) > 1 else [])
    ok, sets, share = valid(T, cols)
    if not sets:
        return dict(B=B, L=L, S=S, k=k, cam=T.cam, sets=[], share=share, verdict='INVALID', note='no set keeps 99% of its photos')
    M = place_means(T, cols, ok, sets)
    at = {n: i for i, n in enumerate(names)}

    def read(sub, ref, s='S'):
        m = D.mean(M, sub)
        den = m[:, at[ref]] - m[:, at['L']]
        with np.errstate(divide='ignore', invalid='ignore'):       # no gap: f is undefined and the verdict is UNREADABLE
            fq, dq = JD.ci((m[:, at[ref]] - m[:, at[s]]) / den), JD.ci(den)
        return dict(f=fq, denominator=dq, verdict=verdict(fq, dq))

    o = dict(B=B, L=L, S=S, k=k, cam=T.cam, seeds=st, sets=sets, photos=int(ok.sum()), places={s: int(len(np.unique(T.pl[ok & (T.ds == s)]))) for s in sets},
             left_out=[s for s in T.sets if s not in sets], share=share, primary='residual' if k is not None else 'raw')
    m = D.mean(M, sets)
    o['E'] = {n: float(m[0, i]) for n, i in at.items()}
    sg = {'B': T.col(B, 'e', signed=True), 'L': T.col(L, 'e', signed=True), 'S': T.col(S, 'e', signed=True)}
    o['signed_mean_e'] = {s: {n: float(place_means(T, [v], ok & (T.ds == s), [s])[s][0, 0]) for n, v in sg.items()} for s in sets}
    for name, ref in (('raw', 'B'), ('residual', 'B+k')):
        if ref not in at:
            continue
        r = read(sets, ref)
        r['gain_L_over_ref'] = JD.ci(100 * (1 - m[:, at['L']] / m[:, at[ref]]))
        r['gain_S_over_ref'] = JD.ci(100 * (1 - m[:, at['S']] / m[:, at[ref]]))
        r['word_L_over_ref'], r['word_S_over_ref'] = JD.word(r['gain_L_over_ref']), JD.word(r['gain_S_over_ref'])
        if len(st) > 1:
            r['by_seed'] = {x: read(sets, ref, f'S:{x}') for x in st}
        r['left_out'] = {s: read([z for z in sets if z != s], ref) for s in sets} if len(sets) > 1 else {}
        r['by_set'] = {s: read([s], ref) for s in sets}
        o[name] = r
    o['verdict'] = o[o['primary']]['verdict']
    return o


def plant(T, B, L, k=None):
    cols = [ref_col(T, B, k), T.col(L, 'e')]
    ok, sets, _ = valid(T, cols)
    b, l, ds, pl = cols[0][ok], cols[1][ok], T.ds[ok], T.pl[ok]
    perm = np.arange(len(ds))
    rng = np.random.default_rng([D.SEED, 77])
    for s in sets:
        i = np.flatnonzero(ds == s)
        perm[i] = rng.permutation(i)
    d = l - b
    dm = np.zeros_like(d)
    for s in sets:
        dm[ds == s] = d[ds == s].mean()

    def rows(X):
        return D.mean(JD.means(X, ds, pl, sets), sets)

    den = rows(np.stack([b, l], 1))
    den = den[:, 0] - den[:, 1]
    dq = JD.ci(den)
    out = {'reference': 'B' if k is None else 'B+k', 'k': k, 'denominator': dq, 'readable': bool(dq[1] > 0), 'sets': sets, 'photos': int(len(ds))}
    if not den[0] > 0:                                             # no gap on these photos: nothing to plant
        return out | {'noisy': {}, 'design_ok': False, 'note': 'E_ref - E_L <= 0 on the data'}
    res = {}
    for f in PLANT:
        y = np.abs(b + d[perm] - (1 - f) * dm)
        y0, b0, l0 = rows(np.stack([y, b, l], 1))[0]
        y = y * (b0 - f * (b0 - l0)) / y0
        m = rows(np.stack([y, b, l], 1))
        v = (m[:, 1] - m[:, 0]) / (m[:, 1] - m[:, 2])
        assert abs(v[0] - f) < 1e-9, (f, v[0])
        lo, hi = v[0] - np.percentile(v[1:], 2.5), np.percentile(v[1:], 97.5) - v[0]
        verdicts = [rule(x, x - lo, x + hi) for x in v[1:]]
        res[f] = {w: verdicts.count(w) / len(verdicts) for w in ('PASS', 'FAIL')} | dict(halfwidths=[float(lo), float(hi)])
    return out | {'noisy': res, 'design_ok': bool(res[1.0]['PASS'] >= .8 and res[0.0]['PASS'] <= .05)}


def drift(R, a, b, frame, level, cams, sets, tol=.001):
    out = {}
    for c in cams:
        T = JD.Table(R, frame, level, c, sets)
        for metric in ('e', 'al'):
            x, y = T.one(a, metric, signed=True), T.one(b, metric, signed=True)
            ok = np.isfinite(x) & np.isfinite(y)
            d = np.abs(x - y)[ok]
            ds, pl = T.ds[ok], T.pl[ok]
            per = {}
            for s in T.sets:
                i = ds == s
                if not i.any():
                    continue
                _, j = np.unique(pl[i], return_inverse=True)
                per[s] = dict(photos=int(i.sum()), median=float(np.median(d[i])), mean_places_equal=float(np.mean(np.bincount(j, d[i]) / np.bincount(j))),
                              p95=float(np.percentile(d[i], 95)), max=float(d[i].max()), zero_share=float(np.mean(d[i] == 0)))
            o = dict(by_set=per, median=float(np.median(d)) if d.size else None, max=float(d.max()) if d.size else None,
                     sets_equal_mean=float(np.mean([v['mean_places_equal'] for v in per.values()])) if per else None,
                     zero_share=float(np.mean(d == 0)) if d.size else None, photos=int(d.size), missing=int((~ok).sum()))
            if metric == 'e':
                o['gate'] = bool(d.size > 0 and o['median'] <= tol)
            out[f'{c}/{metric}'] = o
    out['tol'], out['gate'] = tol, all(v['gate'] for k, v in out.items() if k.endswith('/e'))
    return out


def guard(R, S, B, frame, level, sets, bound=2.0):
    out = {}
    for cam, metric in GUARDS:
        T = JD.Table(R, frame, level, cam, sets)
        kind = JD.METRICS[metric][1]
        st, bt = JD.seeds(S), JD.seeds(B)
        cb = T.col(B, 'e')
        has = [s for s in T.sets if np.isfinite(cb[T.ds == s]).any()]          # the sets where B has this camera
        cols = [T.col(S, metric), T.col(B, metric)] + [T.col(x, 'e') for x in st + bt] + ([T.col(x, metric) for x in st] if len(st) > 1 else [])
        ok, kept, share = valid(T, cols, has)
        dropped = [s for s in has if s not in kept]
        o = dict(cam=cam, metric=metric, sets=kept, dropped=dropped, share=share, photos=int(ok.sum()))
        if not kept:
            out[f'{cam}/{metric}'] = o | dict(verdict='INVALID')
            continue
        m = D.mean(place_means(T, cols, ok, kept), kept)

        def worse(j):
            return JD.ci(100 * (m[:, j] / m[:, 1] - 1) if kind == 'lower' else 100 * (1 - m[:, j] / m[:, 1]))
        q = worse(0)
        shown, over = q[0] > bound and q[1] > 0, q[0] > bound
        o |= dict(score=dict(S=float(m[0, 0]), B=float(m[0, 1])), worse_pct=q, bound=bound,
                  reading='harm shown' if shown else 'harm not excluded' if over else 'no harm above the bound at the point',
                  noninferior=bool(q[2] <= bound), verdict='INVALID' if len(dropped) >= 2 else 'FAIL' if shown else 'PASS')
        if len(st) > 1:
            o['by_seed'] = {x: worse(2 + len(st) + len(bt) + i) for i, x in enumerate(st)}
        out[f'{cam}/{metric}'] = o
    v = [o['verdict'] for o in out.values()]
    out['verdict'] = 'FAIL' if 'FAIL' in v else 'INVALID' if 'INVALID' in v else 'PASS'
    return out


def read_k(v):
    if v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return float(json.load(open(v))['k'])


def fmt(q): return f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'


def opt(argv, k, d=None): return next((a.split('=', 1)[1] for a in argv if a.startswith(f'--{k}=')), d)


def main(argc: int, *argv: str) -> int:
    src = [a for a in argv[1:] if not a.startswith('--')]
    if not src:
        print(__doc__)
        return 2
    R = JD.read(src)
    frame, level = opt(argv, 'frame', 'W'), opt(argv, 'level', 'top')
    sets = opt(argv, 'sets')
    sets = sets.split(',') if sets else None
    res = {}
    if opt(argv, 'drift'):
        a, b = opt(argv, 'drift').split(':')
        res['drift'] = o = drift(R, a, b, frame, level, opt(argv, 'cams', 'U,K').split(','), sets, float(opt(argv, 'tol', '.001')))
        for k, v in o.items():
            if isinstance(v, dict):
                print(f'drift {a} vs {b} {k}: photos {v["photos"]} (missing {v["missing"]}), median {v["median"]}, sets-equal mean {v["sets_equal_mean"]}, '
                      f'max {v["max"]}, exactly 0: {v["zero_share"]}' + (f', gate (median <= {o["tol"]}) {v["gate"]}' if 'gate' in v else ''))
        print(f'drift gate: {"PASS" if o["gate"] else "FAIL"}')
    elif opt(argv, 'guard'):
        s, b = opt(argv, 'guard').split(':')
        res['guard'] = o = guard(R, s, b, frame, level, sets, float(opt(argv, 'bound', '2')))
        for k, v in o.items():
            if isinstance(v, dict):
                if 'worse_pct' not in v:
                    print(f'guard {s} vs {b} {k}: no set ({v["dropped"]} dropped): {v["verdict"]}')
                    continue
                print(f'guard {s} vs {b} {k}: worse by {fmt(v["worse_pct"])} % ({len(v["sets"])} sets, dropped {v["dropped"]}): {v["reading"]}: {v["verdict"]}')
                print(f'  non-inferiority (upper end <= {v["bound"]}%, reported): {"shown" if v["noninferior"] else "not shown"}')
        print(f'harm guards: {o["verdict"]}')
    else:
        B, L, k = opt(argv, 'B'), opt(argv, 'L'), read_k(opt(argv, 'k'))
        assert B and L, '--B and --L are needed'
        T = JD.Table(R, frame, level, opt(argv, 'cam', 'U'), sets)
        if '--plant' in argv:
            res['plant'] = p = plant(T, B, L, k)
            print(f'design check, reference {p["reference"]} (k = {k}; {len(p["sets"])} sets, {p["photos"]} photos): design_ok = {p["design_ok"]}; '
                  f'E_ref - E_L = {fmt(p["denominator"])}: {"readable" if p["readable"] else "UNREADABLE"}')
            for f, v in p['noisy'].items():
                print(f'  f = {f:.2f}: P(PASS) {v["PASS"]:.3f}  P(FAIL) {v["FAIL"]:.3f}  interval half-widths {v["halfwidths"][0]:.3f} / {v["halfwidths"][1]:.3f}')
        if opt(argv, 'S'):
            res['closure'] = o = closure(T, B, L, opt(argv, 'S'), k)
            print(f'{o["S"]} (camera {o["cam"]}, {len(o["sets"])} sets, {o.get("photos")} photos, seeds averaged): {o["verdict"]} on the {o.get("primary")} closure')
            for name in ('raw', 'residual'):
                if name in o:
                    r = o[name]
                    print(f'  {name}: f = {fmt(r["f"])}, E_ref - E_L = {fmt(r["denominator"])}: {r["verdict"]}; gain of L over ref {fmt(r["gain_L_over_ref"])} % '
                          f'({r["word_L_over_ref"]}), of S {fmt(r["gain_S_over_ref"])} % ({r["word_S_over_ref"]})')
                    for x, v in r.get('by_seed', {}).items():
                        print(f'    seed {x}: f = {fmt(v["f"])} {v["verdict"]}')
                    print(f'    left out: {({s: v["verdict"] + " " + fmt(v["f"]) for s, v in r["left_out"].items()})}')
    if opt(argv, 'out'):
        json.dump(res, open(opt(argv, 'out'), 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
