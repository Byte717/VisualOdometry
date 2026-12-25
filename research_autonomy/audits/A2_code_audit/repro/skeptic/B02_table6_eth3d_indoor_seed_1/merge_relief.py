"""Robustness: ETH3D-indoor with relief and relief_2 merged into one place (4 places), exact bootstrap over 4^4 draws.
usage: python -I merge_relief.py <labels.jsonl>"""
import collections
import itertools
import json

import numpy as np


def main(argc: int, *argv: str) -> int:
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in open(argv[1]):
        r = json.loads(line)
        if r.get('fail') or r['family'] != 'ETH3D-indoor':
            continue
        per[r['scene']][r['arm']].append(abs(r['e_med']))
    for mode in ('mean of scene means', 'pooled images'):
        places = {}
        for s in per:
            k = 'relief*' if s.startswith('relief') else s
            places.setdefault(k, []).append(s)
        X = {}
        for a in ('L1', 'L2', 'L3'):
            if mode == 'mean of scene means':
                X[a] = np.array([np.mean([np.mean(per[s][a]) for s in ss]) for ss in places.values()])
            else:
                X[a] = np.array([np.mean(sum((per[s][a] for s in ss), [])) for ss in places.values()])
        S = len(X['L1']); allidx = np.array(list(itertools.product(range(S), repeat=S)))
        for a in ('L2', 'L3'):
            pt = 100*(1-X[a].mean()/X['L1'].mean()); ge = np.sort(100*(1-X[a][allidx].mean(1)/X['L1'][allidx].mean(1))); n = len(ge)
            print(f'{mode}: {a} {S} places point {pt:.2f} exact [{ge[int(np.ceil(.025*n))-1]:.2f}, {ge[int(np.ceil(.975*n))-1]:.2f}] P(g<=0)={100*(ge <= 0).mean():.2f}%')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
