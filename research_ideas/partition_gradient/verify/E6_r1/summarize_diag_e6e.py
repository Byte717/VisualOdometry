"""Summarise diag_e6e.jsonl against the lead's E6b / E6e records (planted)."""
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
    mk = 'WORKS' if d.mean() >= 0.5 and lo > 0 else ('FAILS' if hi < 0.5 else 'UNCLEAR')
    return f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] {(d > 0).sum()}/{len(d)} -> {mk}"


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


R = load(os.path.join(V, 'results', 'diag_e6e.jsonl'))
Bv = {(r['arm'], r['seed']): r for r in load(os.path.join(BASE, 'results', 'e6_lead_b.jsonl')) if r.get('kind') == 'final' and r['task'] == 'planted'}
Ev = {(r['arm'], r['seed']): r for r in load(os.path.join(BASE, 'results', 'e6e_restart_b.jsonl')) if r.get('kind') == 'final' and r['task'] == 'planted'}
d = defaultdict(dict)
for r in R:
    d[r['arm']][r['seed']] = r
S = range(10)
single = {s: Bv[('single16', s)]['test'] for s in S}
e6b = {s: Bv[('experts4x4', s)]['test'] for s in S}
e6e = {s: Ev[('experts4x4', s)]['test'] for s in S}
A = {s: d['A_4x4_lr0.03_norestart'][s]['test'] for s in S}
B = {s: d['B_4x4_lr0.01_restart'][s]['test'] for s in S}
print('seeds 0-9 planted, test accuracy (mean):')
print(f"  single16 {np.mean(list(single.values())):.4f} | E6b 4x4 lr.01 no-restart {np.mean(list(e6b.values())):.4f} | A 4x4 lr.03 no-restart {np.mean(list(A.values())):.4f}"
      f" | B 4x4 lr.01 restart {np.mean(list(B.values())):.4f} | E6e 4x4 lr.03 restart {np.mean(list(e6e.values())):.4f}")
print('  per seed E6b :', [round(e6b[s], 3) for s in S])
print('  per seed A   :', [round(A[s], 3) for s in S])
print('  per seed B   :', [round(B[s], 3) for s in S], 'restarts', [d['B_4x4_lr0.01_restart'][s]['restarts'] for s in S])
print('  per seed E6e :', [round(e6e[s], 3) for s in S], 'restarts', [Ev[('experts4x4', s)]['restarts'] for s in S])
print('  B equals E6b on seeds without a restart:', all(B[s] == e6b[s] for s in S if all(a == 0 for a in d['B_4x4_lr0.01_restart'][s]['restarts'])))
print('  A (lr.03, no restart) minus single :', ci([100 * (A[s] - single[s]) for s in S]))
print('  B (lr.01, restart)    minus single :', ci([100 * (B[s] - single[s]) for s in S]))
print('  E6e minus A (restart effect at lr.03):', ci([100 * (e6e[s] - A[s]) for s in S]))
print('  B minus E6b (restart effect at lr.01):', ci([100 * (B[s] - e6b[s]) for s in S]))
F = range(10, 20)
fs = {s: d['C_single16_lr0.01_restart'][s]['test'] for s in F}
fe = {s: d['C_4x4_lr0.03_restart'][s]['test'] for s in F}
print('fresh seeds 10-19, E6e recipe (val-picked on tuning seeds):')
print(f"  single16 {np.mean(list(fs.values())):.4f} 4x4 {np.mean(list(fe.values())):.4f} | 4x4 minus single {ci([100 * (fe[s] - fs[s]) for s in F])}")
print('  restarts 4x4:', [d['C_4x4_lr0.03_restart'][s]['restarts'] for s in F], 'single:', [d['C_single16_lr0.01_restart'][s]['restarts'] for s in F])
print('  router agreement:', round(float(np.mean([d['C_4x4_lr0.03_restart'][s]['agree'] for s in F])), 3))
