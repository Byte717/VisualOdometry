"""Summarise diag_e6a_head.jsonl and cross-check its 'all' scope against the lead's E6a records."""
import json, os
from collections import defaultdict
import numpy as np

V = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(V))


def ci(d, n_boot=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] {(d > 0).sum()}/{len(d)}"


R = [json.loads(l) for l in open(os.path.join(V, 'results', 'diag_e6a_head.jsonl'))]
A = [json.loads(l) for l in open(os.path.join(BASE, 'results', 'e6_lead_a.jsonl'))]
orig = {(r['rho'], r['arm'], r['seed']): r['test'] for r in A if r.get('kind') == 'compressed' and r['task'] == 'digits10'}
acc = defaultdict(dict); fr = {}
for r in R:
    acc[(r['rho'], r['scope'], r['arm'])][r['seed']] = r['test']; fr[(r['rho'], r['scope'])] = r['stored_frac']
same = [acc[(rho, 'all', a)][s] == orig[(rho, a, s)] for rho in [0.05, 0.1, 0.2, 0.3] for a in ['lr-W', 'seed+lr-dW', 'prune-W', 'seed+prune-dW'] for s in range(10)]
print('scope=all reproduces E6a digits10 exactly:', all(same), len(same))
for rho in [0.05, 0.1, 0.2, 0.3]:
    for scope in ['all', 'head', 'onlyout']:
        m = {a: np.mean(list(acc[(rho, scope, a)].values())) for a in ['lr-W', 'seed+lr-dW', 'prune-W', 'seed+prune-dW']}
        d = ci([100 * (acc[(rho, scope, 'seed+lr-dW')][s] - acc[(rho, scope, 'lr-W')][s]) for s in range(10)])
        d2 = ci([100 * (acc[(rho, scope, 'seed+prune-dW')][s] - acc[(rho, scope, 'prune-W')][s]) for s in range(10)])
        print(f"rho {rho} scope {scope:8s} stored {fr[(rho, scope)]:.3f} | " + ' '.join(f"{a}={m[a]:.3f}" for a in m) + f" | seed+lr-dW minus lr-W {d} | prune {d2}")
