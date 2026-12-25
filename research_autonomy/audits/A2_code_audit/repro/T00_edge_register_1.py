"""T00_edge_register item 1. S6 (PAPER_DRAFT.md:540) says 'Stays: the sign and the verdict of all else that we counted again'.
X16 (code/x16/same_photos.py, beside_constant.py) counted Table S6 / S8 numbers without DIODE too (same_photos.py:41, :48-50).
Part A: rebuild, with the ORIGINAL logic (191 keys, W from default_rng([20261224, i]), 10,000 draws, D.CONST), every printed S8 cell
(N545, N546, N550, N551, N561) with four sets and without DIODE; flag each cell whose sign or 'shown' status (95% interval excludes 0) differs.
Part B: for each flagged cell whose interval end is near 0, pool 100 further seeds (9000+j, same per-set index i) to get the many-draw limit.
Read-only; writes nothing."""
import json
import os
import sys

import numpy as np

RA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
sys.path.insert(0, RA+'/code/x16'); sys.path.insert(0, RA+'/code/x12')
import same_photos as P  # noqa: E402  (import only; its main is not run)


def main(argc: int, *argv: str) -> int:
    os.chdir(RA); E, ds, pl, own, _ = P.D.read_public(); z = np.load('results/dimed_errors/errors_44runs.npz'); fn = z['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}
    man = json.load(open(P.MAN))['domains']; src = {f'{d}_{x["index"]:03d}': (P.SET[d], x['source']) for d in man for x in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{P.E020}{m}.jsonl'))} for m in P.PAIR}; keys = [k for k in rec['moge2_vitl'] if k in at and all(k in rec[m] for m in P.PAIR)]
    s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]; e = {}
    for m, run in P.PAIR.items():
        for c, suf in (('U', ''), ('K', '_withK')): e[m, c, 1] = np.array([E[run+suf][at[k]] for k in keys]); e[m, c, 2] = np.array([rec[m][k]['full_'+c]['log_scale'] for k in keys])
    print(f'{len(keys)} photos; CONST {P.D.CONST}')
    S4 = P.S4; u = {q: np.unique(p[s == q]) for q in S4}
    pm = {}  # per-place mean |e| per set, cached per array id

    def W(seed, i, q): n = len(u[q]); return np.vstack([np.ones(n), np.random.default_rng([seed, i]).multinomial(n, np.full(n, 1/n), P.DRAWS)])
    Ws = {q: W(20261224, i, q) for i, q in enumerate(S4)}

    def mean(x, use, Wd):
        return sum(Wd[q] @ np.array([np.abs(x[(s == q) & (p == v)]).mean() for v in u[q]])/len(u[q]) for q in use)/len(use)
    avg3 = {(c, w): np.mean([e[m, c, w] for m in ('metricanything', 'foundationgeo', 'unidepthv2')], 0) for c in 'UK' for w in (1, 2)}
    cells = []  # (label, function of (use, Wd) -> gain array)
    for c in 'UK':
        for w in (1, 2):
            way = {1: 'cut', 2: 'uncut'}[w]; m2 = e['moge2_vitl', c, w]
            cells.append((f'{c} {way} constant over MoGe-2 (N545/N546)', lambda use, Wd, m2=m2: 100*(1-mean(m2+P.D.CONST, use, Wd)/mean(m2, use, Wd))))
            for m in ('metricanything', 'foundationgeo', 'unidepthv2'):
                cells.append((f'{c} {way} {m} over MoGe-2 (N545/N546)', lambda use, Wd, m2=m2, x=e[m, c, w]: 100*(1-mean(x, use, Wd)/mean(m2, use, Wd))))
                if c == 'U': cells.append((f'{c} {way} {m} over MoGe-2+C (N561)', lambda use, Wd, m2=m2, x=e[m, c, w]: 100*(1-mean(x, use, Wd)/mean(m2+P.D.CONST, use, Wd))))
            cells.append((f'{c} {way} average of three over MetricAnything (N550/N551)', lambda use, Wd, a=avg3[c, w], x=e['metricanything', c, w]: 100*(1-mean(a, use, Wd)/mean(x, use, Wd))))
    f = lambda g: f'{g[0]:6.1f} [{np.percentile(g[1:], 2.5):6.1f}, {np.percentile(g[1:], 97.5):6.1f}]'
    st = lambda g: 'shown' if np.percentile(g[1:], 2.5) > 0 or np.percentile(g[1:], 97.5) < 0 else 'open'
    print('\nPart A, stored seed: four sets (printed) | without DIODE | change')
    flagged = []
    for lab, fun in cells:
        a, b = fun(S4, Ws), fun(S4[:3], Ws)
        ch = [k for k, ok in (('SIGN', np.sign(a[0]) != np.sign(b[0])), ('VERDICT', st(a) != st(b))) if ok]
        print(f'  {lab:55s} {f(a)} {st(a):5s} | {f(b)} {st(b):5s} | {" ".join(ch)}')
        if 'VERDICT' in ch: flagged.append((lab, fun))
    print('\nPart B, many-draw limit for cells whose verdict changes (stored seed + 100 seeds, 1.01M draws per cell)')
    for lab, fun in flagged:
        for name, use in (('four sets', S4), ('without DIODE', S4[:3])):
            pool = [fun(use, Ws)[1:]]+[fun(use, {q: W(9000+j, i, q) for i, q in enumerate(S4)})[1:] for j in range(100)]; a = np.concatenate(pool)
            lo = [np.percentile(x, 2.5) for x in pool]; hi = [np.percentile(x, 97.5) for x in pool]; nz = sum((l > 0) or (h < 0) for l, h in zip(lo, hi))
            print(f'  {lab:55s} {name:14s} pooled [{np.percentile(a, 2.5):.2f}, {np.percentile(a, 97.5):.2f}]  share<=0 {np.mean(a <= 0)*100:.2f}%  seeds with interval excluding 0: {nz} of {len(pool)}')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
