"""From cells to numbers. shift(e): how far a photo's median error moves if the model's own cell errors scatter by .10 (the plan's number): solves mean Phi((m+e)/.1) = .5 and returns m, i.e. minus the pull of the truth error. raw = plain median of the truth error, as (b) and (c) are read."""
import glob, sys, numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
KIND = dict(foot=(('room', 'street', 'square'), 8, (.5, 1, 2, 4, 8, 16, 30)), road=(('road',), 24, (2, 5, 10, 20, 40, 80)))
def shift(e, sd=.1):
    e = e[np.isfinite(e)]
    if len(e) < 20: return np.nan
    e = np.clip(e, -3, 3); return -brentq(lambda m: norm.cdf((m-e)/sd).mean()-.5, -4, 4)      # error = pred/true, so minus
def raw(e):
    e = e[np.isfinite(e)]; return float(np.median(e)) if len(e) >= 20 else np.nan
def load(where, name):
    ks, n, b = KIND[where]; O = []
    for k in ks:
        for s in range(n):
            try: O.append({**np.load(f'cells/{k}_{s}_{name}.npz'), 'kind': k})
            except FileNotFoundError: pass
    return O
def inb(d, lo, hi): return (d >= lo) & (d < hi)
rms = lambda x: float(np.sqrt(np.nanmean(np.square(x)))) if np.isfinite(x).any() else np.nan
NAMES = ['right']+[f'{a} {c}' for a in ('down', 'ahead', 'side', 'mixed') for c in (10, 25, 50)]+['turn 1', 'turn 3']
if __name__ == '__main__':
    for w in KIND:
        lo, hi = KIND[w][2][0], KIND[w][2][-1]
        for n in NAMES:
            L = load(w, n)
            if not L: continue
            x = np.array([[shift(o['true']), raw(o['true']), raw(o['b']), raw(o['c']) if 'c' in o else np.nan, o['yes'] >= 1.1, o['at_limit'] > 2.9] for o in L], float); print(f"{w} {n:9s} n {len(L):2d} | score moves by m {np.nanmean(x[:,0]):+.3f} s {np.nanstd(x[:,0]):.3f} rms {rms(x[:,0]):.3f} | plain median of truth error rms {rms(x[:,1]):.3f} | (b) rms {rms(x[:,2]):.3f} (none {int(np.isnan(x[:,2]).sum())}) (c) {rms(x[:,3]):.4f} | check yes {int(x[:,4].sum())} at limit {int(x[:,5].sum())}")
