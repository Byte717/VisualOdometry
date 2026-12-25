import json, sys, numpy as np
C = ['0', 'small', 'mid', '+s15', '+d15', '+a15', '+s25', '+d25', '+a25', 'other']; S = {'old': ['old'], 'old + shift x near': ['old', 'shift x near'], 'old + shift x both': ['old', 'shift x (5 cm x .25)'], 'old + turn x near': ['old', 'turn x near'], 'all': ['old', 'shift x near', 'shift x (5 cm x .25)', 'turn x near'], 'old + shift x near + turn x near': ['old', 'shift x near', 'turn x near']}
for w in sys.argv[1:]:
    R = [json.loads(l) for l in open(f'd_{w}.jsonl')]; print(w, 'scenes', len({q['seed'] for q in R})); print(' '*34, *[f'{c:>6}' for c in C])
    for k, L in S.items(): print(f'{k:34s}', *[f"{np.mean([q['near'] >= max(q[l] for l in L) and q['near'] >= 1.3*q['m old'] for q in R if q['cond'] == c]):6.2f}" for c in C])
