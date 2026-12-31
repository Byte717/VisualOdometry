"""X38a power projection on the Mac (RULES §7, review A F4). Not the pre-registered power: that is readout.py power on B's real errors (RUN_ORDER 4.0).
A made-up ranked tier with DEV_TIER.md's structure (places x photos per family). Its needed corrections n = -e_B copy C1's stored base errors
(MoGe-2 L, research_autonomy/results/r4_C1/runs/b0): per family the mean, SD and between-place share of n from a proxy set (DEV_TIER.md §4's proxies),
drawn as normal place and photo effects. The planted control then runs with frozen.json's calibration (sigma_cal, place_share).

usage: python project.py OUT.json [reps] [draws]"""
import collections
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(RA, 'code', 'nextgen', 'x38a'))
import readout  # noqa: E402
import x38a_common as xc  # noqa: E402

C1 = os.path.join(RA, 'results', 'r4_C1', 'runs', 'b0')
# family: (places, photos per place, (C1 record file, set name))
TIER = {'ZEDD': (46, 1, ('panel', 'ZEDD')), 'RELLIS-3D': (5, 40, ('panel', 'RELLIS-3D')), 'FIORD': (4, 23, ('panel', 'FIORD')),
        'Infinigen': (300, 2, ('gate', 'PanoInfinigen')), 'CARLA': (8, 60, ('gate', 'CARLA')), 'ORAD-3D': (9, 40, ('panel', 'RELLIS-3D')),
        'InSpaceType': (74, 17, ('panel', 'iBims-1'))}
SHARE_EST = {'CARLA': .5, 'InSpaceType': .69}      # not estimable from the proxy (C1 saw 2 CARLA towns; iBims-1 has one photo per place) [EST]


def proxy(kind, name):
    """(mean, SD, between-place share) of n = -e_old over the proxy's whole photos (places equal, photos equal within a place)"""
    path = f'{C1}/panel/{name}.jsonl' if kind == 'panel' else f'{C1}/gate.jsonl'; S = collections.defaultdict(list)
    for r in xc.read_jsonl(path):
        if r.get('v', 0) == 0 and (kind == 'panel' or r['family'] == name):
            S[r['scene'].rsplit('_b', 1)[0] if name == 'RELLIS-3D' else r['scene']].append(-r['e_old'])
    tot, between = readout.pvar([np.array(v) for v in S.values()]); m = float(np.mean([np.mean(v) for v in S.values()]))
    return m, math.sqrt(tot), between/tot


def tier(seed=7):
    g = np.random.default_rng(seed); D, spec = collections.OrderedDict(), {}
    for f, (P, k, (kind, name)) in TIER.items():
        m, sd, share = proxy(kind, name); share = SHARE_EST.get(f, share); spec[f] = dict(places=P, per_place=k, proxy=name, mean_n=m, sd_n=sd, n_place_share=share)
        D[f] = []
        for p in range(P):
            u = g.normal(0, sd*math.sqrt(share))
            for j in range(k):
                D[f].append(dict(set=f, id=f'{p}_{j}', site=f'{f}/{p}', e_B=-(m+u+g.normal(0, sd*math.sqrt(1-share)))))
    return D, spec


def main(argc: int, *argv: str) -> int:
    out = argv[1]; reps = int(argv[2]) if argc > 2 else 200; draws = int(argv[3]) if argc > 3 else 400
    F = xc.frozen(); D, spec = tier()
    o = readout.power(D, sigma_cal=F['sigma_cal'], place_share=F['place_share'], reps=reps, draws=draws)
    o.update(tier=spec, frozen={k: F[k] for k in ('sigma_cal', 'place_share')}, reps=reps, draws=draws, note='projection on a made-up tier; not the pre-registered power')
    xc.write_atomic(out, json.dumps(o, indent=1)); print(json.dumps({k: o[k] for k in ('positive_control_passes', 'kill_powered', 'design_can_pass', 'p_pass_at_cal', 'places', 'photos')}))
    for key, v in o['table'].items():
        print(key, {q: round(x, 3) for q, x in v.items()})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
