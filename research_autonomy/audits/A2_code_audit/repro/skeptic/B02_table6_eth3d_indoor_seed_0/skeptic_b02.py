"""Skeptic check of B02 (Table 6, 'both halves of ETH3D reached it').

Independent code (does not import gates.py or the earlier repro). Reads the Gate 2 per-image labels
(ETH3D unlocked scenes only; delivery_area, pipes, terrace are absent and asserted absent) and computes,
per family and per arm L2, L3, L4 against L1:
  (a) the registered procedure: |e| = |e_med| averaged within scene, then over scenes; gain = 1 - |e|arm/|e|L1;
      scene bootstrap, 2,000 draws, default_rng(seed).integers per family in sorted family order, np.percentile 2.5/97.5;
  (b) the exact bootstrap: all 5**5 ordered draws of 5 scenes (equally likely), 2.5% and 97.5% quantiles of the
      discrete distribution (the limit of (a) as draws -> infinity), and the mass at or below 0;
  (c) the spread of (a)'s lower end over seeds 0..999.
Bar (R2_directive.md:68): Gate 2 fails if NEITHER L2 NOR L3 cuts |e| by >=15% against L1 with interval above 0,
in at least one indoor and one outdoor family.
usage: python -I skeptic_b02.py [labels.jsonl]"""
import collections
import itertools
import json
import sys

import numpy as np

LAB = '/private/tmp/claude-501/s/926784174036/scratchpad/pack/devpack/records/eth3d/labels.jsonl'
LOCKED = {'delivery_area', 'pipes', 'terrace'}


def per_scene(path):
    acc = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for line in open(path):
        r = json.loads(line)
        assert r['scene'] not in LOCKED
        if r.get('fail'):
            continue
        acc[r['family']][r['arm']][r['scene']].append(abs(r['e_med']))
    out = {}
    for fam, arms in acc.items():
        scenes = list(arms['L1'])  # insertion order, as gates.py (dict of scenes in file order)
        out[fam] = {a: np.array([np.mean(arms[a][s]) for s in scenes]) for a in arms}
        out[fam]['_scenes'] = scenes
    return out


def exact_quantiles(x, b, qs=(0.025, 0.975)):
    k = len(x)
    draws = np.array(list(itertools.product(range(k), repeat=k)))  # k**k equally likely ordered draws
    g = np.sort(1 - x[draws].mean(1) / b[draws].mean(1))
    n = len(g)
    res = []
    for q in qs:  # left-continuous inverse CDF: smallest v with F(v) >= q
        i = int(np.ceil(q * n)) - 1
        res.append(g[i])
    return res, float((g <= 0).mean()), g


def main(argc, *argv):
    path = argv[1] if argc > 1 else LAB
    S = per_scene(path)
    fams = sorted(S)
    print('families', fams, {f: S[f]['_scenes'] for f in fams})
    # (a) seed 0, registered procedure
    rng = np.random.default_rng(0)
    idx = {f: rng.integers(0, len(S[f]['L1']), (2000, len(S[f]['L1']))) for f in fams}
    res = {}
    for a in ('L2', 'L3', 'L4'):
        for f in fams:
            x, b = S[f][a], S[f]['L1']
            pt = 100 * (1 - x.mean() / b.mean())
            g = 1 - x[idx[f]].mean(1) / b[idx[f]].mean(1)
            lo, hi = 100 * np.percentile(g, [2.5, 97.5])
            (elo, ehi), m0, _ = exact_quantiles(x, b)
            res[(a, f)] = dict(point=pt, seed0=[lo, hi], exact=[100 * elo, 100 * ehi], mass_le0=m0)
            print(f'{a} {f:14s} point {pt:6.2f}  seed0 [{lo:6.2f}, {hi:6.2f}]  exact [{100*elo:6.2f}, {100*ehi:6.2f}]  P(g<=0) {100*m0:.2f}%')
    # (c) seeds 0..999 for the registered procedure, vectorised per seed (small)
    print('\nlower end over seeds 0..999 of the 2,000-draw procedure (family idx drawn in sorted order, as registered)')
    lows = collections.defaultdict(list)
    for sd in range(1000):
        rng = np.random.default_rng(sd)
        idx = {f: rng.integers(0, 5, (2000, 5)) for f in fams}
        for a in ('L2', 'L3'):
            for f in fams:
                x, b = S[f][a], S[f]['L1']
                g = 1 - x[idx[f]].mean(1) / b[idx[f]].mean(1)
                lows[(a, f)].append(100 * np.percentile(g, 2.5))
    for k, v in lows.items():
        v = np.array(v)
        print(f'{k[0]} {k[1]:14s} min {v.min():6.2f} median {np.median(v):6.2f} max {v.max():6.2f}  share <=0: {(v <= 0).mean()*100:5.1f}%  seed0 rank pct {(v < v[0]).mean()*100:.1f}')
    # verdict under the directive's rule
    def passes(a, f, which):
        r = res[(a, f)]
        return r['point'] >= 15 and r[which][0] > 0
    for which in ('seed0', 'exact'):
        ind = {a: passes(a, 'ETH3D-indoor', which) for a in ('L2', 'L3')}
        out = {a: passes(a, 'ETH3D-outdoor', which) for a in ('L2', 'L3')}
        print(f'\n[{which}] indoor reaches bar: L2 {ind["L2"]}, L3 {ind["L3"]};  outdoor: L2 {out["L2"]}, L3 {out["L3"]}')
        print(f'[{which}] both halves reached it (L2 or L3 per family): {any(ind.values()) and any(out.values())};'
              f' one arm both halves: L2 {ind["L2"] and out["L2"]}, L3 {ind["L3"] and out["L3"]}')
    json.dump({f'{a}|{f}': v for (a, f), v in res.items()}, open(__file__.replace('.py', '.out.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
