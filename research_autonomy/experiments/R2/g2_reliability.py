"""POST HOC (after Gate 2 was scored): does a truth-free reliability test explain where multi-view labels fail?
Accept a scene if SfM registered at least half its frames and at least 10, in one consistent focal within T of the ensemble's own focal. Rejected scenes keep L1.
usage: python g2_reliability.py <g2 dir> <out.json>"""
import collections
import json
import sys

import numpy as np


def main(argc, *argv):
    root, res = argv[1], {}; rng = np.random.default_rng(0)
    for d in ('eth3d', 'arkv', 'av2'):
        I = {i['scene']: i for i in json.load(open(f'{root}/{d}/info.json'))}; X = collections.defaultdict(lambda: collections.defaultdict(list)); fam = {}
        for r in map(json.loads, open(f'{root}/{d}/labels.jsonl')):
            X[r['scene']][r['arm']].append(r['e_med']); fam[r['scene']] = r['family']
        for T in (.05, .1, .2):
            ok = {s: bool(i.get('f') and i['registered'] >= max(10, i['frames']/2) and abs(i['f']/i['f0']-1) < T) for s, i in I.items()}
            for F in sorted(set(fam.values())):
                S = [s for s in X if fam[s] == F]; a = np.array([[np.abs(X[s]['L1']).mean(), np.abs(X[s]['L2' if ok[s] else 'L1']).mean(), np.abs(X[s]['L3' if ok[s] else 'L1']).mean()] for s in S]); b = a[rng.integers(0, len(S), (2000, len(S)))].mean(1)
                q = {n: [100*(1-a[:, k].mean()/a[:, 0].mean()), *(100*np.percentile(1-b[:, k]/b[:, 0], [2.5, 97.5]))] for n, k in (('L2', 1), ('L3', 2))}; acc = np.array([ok[s] for s in S])
                w = a[acc]; res[f'{F}/T={T}'] = dict(scenes=len(S), accepted=int(acc.sum()), gain=q, accepted_only=None if not len(w) else dict(L1=float(w[:, 0].mean()), L3=float(w[:, 2].mean()), worst_ratio=float((w[:, 2]/w[:, 0]).max())))
                print(f'{F:18s} T={T} accepted {acc.sum()}/{len(S)}', {n: '%.1f [%.1f, %.1f]' % tuple(v) for n, v in q.items()}, res[f'{F}/T={T}']['accepted_only'])
        bias = {F: float(np.mean([np.mean(X[s]['L1']) for s in X if fam[s] == F])) for F in set(fam.values())}; sd_s = {F: float(np.std([np.mean(X[s]['L1']) for s in X if fam[s] == F])) for F in bias}; sd_w = {F: float(np.sqrt(np.mean([np.var(X[s]['L1']) for s in X if fam[s] == F]))) for F in bias}
        res[d] = dict(bias=bias, sd_between=sd_s, sd_within=sd_w); print('   L1 bias', bias, 'between-scene sd', sd_s, 'within-scene sd', sd_w)
    json.dump(res, open(argv[2], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
