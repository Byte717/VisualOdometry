"""L08 candidate 1: S8 'What this shows', 'on the uncut photos it is shown to do harm on NYUv2 (-30.5% [-69.9, -.3])' (N563, second value;
experiments/X16_benchmark_cutouts/beside_constant.out.txt, part (b), true camera, NYUv2, uncut).
(a) original logic: run code/x16/beside_constant.py as it is (seed [20261224, i], P.DRAWS = 10,000) and pick the printed line; then rebuild the
    same number from the same per-place means and the same W, to show that the pieces used below are the ones the program uses.
(b) corrected: the bootstrap that the paper describes ('95% intervals from redrawing whole places', section 4) with the Monte Carlo error made
    negligible: 2,000,000 draws of the NYUv2 places (40 places), and 20 other seeds of 10,000 draws, as a spread of the printed end.
Reads only stored files (errors_44runs.npz, ../research_reset E020 records, the cohort manifest), as beside_constant.py does.
usage: py.sh L08_intervals_seeds_1.py"""
import contextlib
import io
import json
import os
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x16')
import beside_constant as B  # noqa: E402
import same_photos as P  # noqa: E402


def main(argc: int, *argv: str) -> int:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): B.main(1, 'beside_constant.py')
    out = buf.getvalue().splitlines(); i = next(j for j, x in enumerate(out) if x.startswith('(b) true camera')); line = out[i+1]
    print(f'(a) beside_constant.py as it is, part (b) true camera: {line.strip()}')
    os.chdir(P.ROOT); E, ds, pl, own, _ = P.D.read_public(); fn = np.load('results/dimed_errors/errors_44runs.npz')['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}
    man = json.load(open(P.MAN))['domains']; src = {f'{d}_{x["index"]:03d}': (P.SET[d], x['source']) for d in man for x in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{P.E020}{m}.jsonl'))} for m in P.PAIR}; keys = [k for k in rec['moge2_vitl'] if k in at and all(k in rec[m] for m in P.PAIR)]
    s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]; e = np.array([rec['moge2_vitl'][k]['full_K']['log_scale'] for k in keys])
    q = 'NYUv2'; k = s == q; u = np.unique(p[k]); n = len(u); A = np.array([[np.abs(e[k & (p == v)]+P.D.CONST).mean(), np.abs(e[k & (p == v)]).mean()] for v in u])
    W = np.vstack([np.ones(n), np.random.default_rng([20261224, P.S4.index(q)]).multinomial(n, np.full(n, 1/n), P.DRAWS)])
    g = 100*(1-(W@A[:, 0])/(W@A[:, 1])); print(f'    rebuilt: {n} places, {int(k.sum())} photos; {g[0]:.2f} [{np.percentile(g[1:], 2.5):.2f}, {np.percentile(g[1:], 97.5):.2f}] -> printed {g[0]:.1f} [{np.percentile(g[1:], 2.5):.1f}, {np.percentile(g[1:], 97.5):.1f}]; share of these 10,000 draws >= 0: {100*np.mean(g[1:] >= 0):.2f}%')
    hi = []
    for sd in range(1, 21):
        W = np.random.default_rng([20261224+sd, P.S4.index(q)]).multinomial(n, np.full(n, 1/n), P.DRAWS); x = 100*(1-(W@A[:, 0])/(W@A[:, 1])); hi.append(np.percentile(x, 97.5))
    hi = np.array(hi); print(f'(b1) 20 other seeds of 10,000 draws: upper end {hi.min():.2f} to {hi.max():.2f}, middle {np.median(hi):.2f}, sd {hi.std(ddof=1):.2f}; below 0 in {int((hi < 0).sum())} of 20')
    rng = np.random.default_rng(424242); xs = []
    for _ in range(20):
        W = rng.multinomial(n, np.full(n, 1/n), 100000); xs.append(100*(1-(W@A[:, 0])/(W@A[:, 1])))
    x = np.concatenate(xs); f = np.mean(x >= 0); se = np.sqrt(f*(1-f)/len(x))
    print(f'(b2) {len(x):,} draws: {g[0]:.2f} [{np.percentile(x, 2.5):.2f}, {np.percentile(x, 97.5):.2f}] -> {g[0]:.1f} [{np.percentile(x, 2.5):.1f}, {np.percentile(x, 97.5):.1f}]; share of draws >= 0: {100*f:.3f}% (+- {100*se:.3f}, one s.e.), so the 97.5% end is {"above" if f > .025 else "below"} 0 by {abs(f-.025)/se:.1f} s.e.')
    print(f'verdict: printed "shown to do harm" (upper end < 0) with seed 20261224; the bootstrap itself, with negligible draw noise, gives an upper end {"> 0: not shown" if np.percentile(x, 97.5) > 0 else "< 0: shown"}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
