"""A second look at the same scores: add the score curves of many photos and see where the common best place lies, along one axis at a time (steps of 2.5 cm). python pool.py <photos per draw>"""
import sys; sys.dont_write_bytecode = True
import glob, os, numpy as np; from proto_path import *
LINE = np.arange(-.15, .151, .025)*100; N = int(sys.argv[1]) if len(sys.argv) > 1 else 26; g = np.random.default_rng(0); C = {}
for f in sorted(glob.glob('out/*_0.npz')):
    k = os.path.basename(f).split('_')[0]; st = 'trucks' if k in ('city', 'rural', 'depot') else 'foot'; Z = np.load(f); w = {'day': .7, 'blur': .15, 'night': .15}[os.path.basename(f).split('_')[2]]
    for n in Z.files:
        c, i = n.split('|')
        if c in ('right', '2cm', '4cm', 'low', 'filed', 'late14', 'late28', 'down10', 'ahead10', 'ahead15', 'side10', 'down25', 'ahead25', 'low+late28') and i == '0' and not np.isnan(Z[n][3]): C.setdefault((st, c), []).append((w, Z[n][3+7813:][:39].reshape(3, 13)))
for (st, c), L in C.items():
    w = np.array([x[0] for x in L]); w /= w.sum(); S = np.stack([x[1] for x in L]); B = np.array([LINE[S[g.choice(len(S), N, p=w)].mean(0).argmax(1)] for _ in range(1000)]); q = lambda k: f"{np.median(B[:, k]):+5.1f} [{np.quantile(B[:, k], .025):+.1f}, {np.quantile(B[:, k], .975):+.1f}]"; print(f'{st:6s} {c:11s} scenes {len(S):3d} | best common move, cm: side {q(0)} down {q(1)} ahead {q(2)} | more than 2.5 cm from 0 on side or down: {(abs(B[:, :2]) > 2.6).any(1).mean():.2f}, ahead over 5: {(abs(B[:, 2]) > 5.1).mean():.2f}')
