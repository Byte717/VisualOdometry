"""C07_c1_network candidate 1: 'the constant alone' 7.6% (section 5.4, Table S2) is on the project's own MoGe-2 run, 7.9% (abstract, Table 5) on the published run.
(a) reproduce verdict.json shift_alone and c1_sets.json per-set constant_alone with the ORIGINAL scorer (code/c1_score.py, same seed 0, N=10000 draws);
(b) the same scorer with e_old swapped for the published DIMED moge2 run (-ln metric_scale);
(c) print the paper's own statement of which run is used (Table 5 footnote), so the reader can judge whether the run is labelled.
usage: python C07_c1_network_1.py [published results dir, default scratchpad DIMED moge2]"""
import json
import os
import sys

import numpy as np

RA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PUB = '/private/tmp/claude-501/s/696709316433/scratchpad/dimed/results/main/moge2'


def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, f'{RA}/code')
    import c1_score as c
    pub = argv[1] if argc > 1 else PUB
    v = json.load(open(f'{RA}/results/r4_C1/verdict.json')); cs = json.load(open(f'{RA}/reports/figures/c1_sets.json')); k = v['shift']
    runs = [f'{RA}/results/r4_C1/runs/b{i}' for i in range(3)]
    B = {s: c.rows([f'{d}/panel/{s}.jsonl' for d in runs], lambda r: True)[s] for s in c.SETS}
    old, plus = (lambda r: r['old']), (lambda r: r['old']+k)
    own = c.compare(B, old, plus)['gain']; own_sets = {s: c.compare({s: B[s]}, old, plus)['gain'][0] for s in c.SETS}
    print('(a) own run (panel e_old), constant %.6f' % k)
    print('    all seven', np.round(own, 1).tolist(), '| verdict.json shift_alone', np.round(v['shift_alone']['gain'], 1).tolist(), '| equal:', np.allclose(own, v['shift_alone']['gain']))
    print('    per set', {s: round(x, 1) for s, x in own_sets.items()}, '| c1_sets.json equal:', all(abs(own_sets[s]-cs['sets'][s]['constant_alone'][0]) < 1e-9 for s in c.SETS))
    P = {s: {r['filename']: -np.log(r['metric_scale']) for r in map(json.loads, open(f'{pub}/{s}.jsonl')) if r['metric_scale'] and r['metric_scale'] > 0} for s in c.SETS}
    assert all(r['id'] in P[s] for s in c.SETS for r in B[s]), 'published run lacks a panel photo'
    Bp = {s: [dict(r, old=P[s][r['id']]) for r in R] for s, R in B.items()}
    d = {s: np.array([r['old']-P[s][r['id']] for r in B[s]]) for s in c.SETS}
    print('    own minus published e per photo: mean / max|d|', {s: (round(float(x.mean()), 4), round(float(np.abs(x).max()), 3)) for s, x in d.items()})
    pubg = c.compare(Bp, old, plus)['gain']
    print('(b) published run, same scorer: all seven', np.round(pubg, 1).tolist(), 'per set', {s: round(c.compare({s: Bp[s]}, old, plus)['gain'][0], 1) for s in c.SETS})
    print('    abstract / Table 5 print 7.9 [5.4, 10.7] from another scorer (N372, X6_claim1/CLAIM2_RULING.md); point 7.9 agrees')
    t = open(f'{RA}/reports/PAPER_DRAFT.md').read().splitlines()
    print('(c) paper labels:')
    for i, l in enumerate(t):
        for q in ('Section 5.4 uses our own run of MoGe-2 unless it says otherwise', 'on the published run of MoGe-2, where .0407 brings', 'and our own runs where we trained a model'):
            if q in l:
                print(f'    PAPER_DRAFT.md:{i+1}: "...{q}..."')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
