"""Skeptic check of B02 (Table 6 row 2, 'Both halves of ETH3D, ten scenes, reached it, a pass by the letter').
Own code, does not import gates.py or paper_numbers_2.py.
Registered bar (context/driver/R2_directive.md:68): Gate 2 fails if NEITHER L2 NOR L3 cuts |e| by >=15% against L1,
with a scene-bootstrap interval above 0, in at least one indoor and one outdoor family.
For each ETH3D half and each of L2, L3 (L4 = oracle, shown for reference):
  point gain, (i) 2,000 draws as registered (seed 0, rng.integers(0, S, (2000, S)), indoor drawn first),
  (ii) exact bootstrap over all S^S ordered draws (inverse-CDF quantiles), P(gain <= 0),
  (iii) 4,000,000 Monte Carlo draws with np.percentile (the many-draw limit of the registered procedure),
  (iv) 2,000-draw lower end over seeds 0..199.
usage: python -I check.py <labels.jsonl>"""
import collections
import itertools
import json
import sys

import numpy as np


def main(argc: int, *argv: str) -> int:
    path = argv[1]
    per = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    nfail = 0; nrec = 0
    for line in open(path):
        r = json.loads(line); nrec += 1
        if r.get('fail'):
            nfail += 1; continue
        per[r['family']][r['scene']][r['arm']].append(abs(r['e_med']))
    print('records', nrec, 'fail', nfail)
    fams = sorted(per)
    for f in fams:
        print(f, {s: len(per[f][s]['L1']) for s in per[f]})
    X = {f: {a: np.array([np.mean(per[f][s][a]) for s in per[f]]) for a in ('L1', 'L2', 'L3', 'L4')} for f in fams}
    # (i) registered procedure, both families in one rng stream, sorted family order
    rng = np.random.default_rng(0); idx = {f: rng.integers(0, len(X[f]['L1']), (2000, len(X[f]['L1']))) for f in fams}
    res = {}
    for f in fams:
        S = len(X[f]['L1']); b = X[f]['L1']
        allidx = np.array(list(itertools.product(range(S), repeat=S)))  # S^S equally likely ordered draws
        big = np.random.default_rng(12345).integers(0, S, (4_000_000, S))
        for a in ('L2', 'L3', 'L4'):
            x = X[f][a]
            pt = 100*(1-x.mean()/b.mean())
            g0 = 100*(1-x[idx[f]].mean(1)/b[idx[f]].mean(1)); lo0, hi0 = np.percentile(g0, [2.5, 97.5])
            ge = np.sort(100*(1-x[allidx].mean(1)/b[allidx].mean(1))); n = len(ge)
            qlo = ge[int(np.ceil(0.025*n))-1]; qhi = ge[int(np.ceil(0.975*n))-1]
            p0 = (ge <= 0).mean()
            gb = 100*(1-x[big].mean(1)/b[big].mean(1)); blo, bhi = np.percentile(gb, [2.5, 97.5])
            lows = []
            for s in range(200):
                rr = np.random.default_rng(s); ii = {ff: rr.integers(0, len(X[ff]['L1']), (2000, len(X[ff]['L1']))) for ff in fams}[f]
                lows.append(np.percentile(100*(1-x[ii].mean(1)/b[ii].mean(1)), 2.5))
            lows = np.array(lows)
            meets_exact = pt >= 15 and qlo > 0
            print(f'{f} {a}: point {pt:.2f} | seed0 2000 [{lo0:.2f}, {hi0:.2f}] | exact {S}^{S} [{qlo:.2f}, {qhi:.2f}] P(g<=0)={100*p0:.2f}%'
                  f' | 4e6 draws [{blo:.2f}, {bhi:.2f}] | seeds 0-199 lower {lows.min():.2f}..{lows.max():.2f}, <=0 in {(lows <= 0).sum()}/200'
                  f' | bar met (exact): {meets_exact}')
            res[(f, a)] = meets_exact
    for f in fams:
        print(f'{f}: registered bar met by L2 or L3 under EXACT bootstrap: {res[(f, "L2")] or res[(f, "L3")]}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
