"""C10 candidate 2: the last row of Table S6 ('MoGe-2, mean signed error on KITTI': -.182 | -.097 | -.001 | -.080) comes from
code/x16/same_photos.py:27, a plain mean over the 40 photos (photos equal). The paper (section 3.1, line 79) counts photos equally within
a place and places equally within a set, 'exceptions are named'; Table S6 names none, and section S8 beside it (X17) counts drives equally.
(a) Original logic: same_photos.py lines 20-27 replayed with its own module (same keys, same runs, same records), and the printed line
    compared with the stored experiments/X16_benchmark_cutouts/same_photos.out.txt.
(b) The same numbers with photos equal within a drive and drives (the 28 places of read_public) equal.
Cross-check: X17's own rerun (experiments/X17_feeding_steps/judge.out.txt), which counts drives equally.
Reads only stored files; writes nothing. usage: py.sh C10_x16_x17_2.py"""
import json
import os
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x16')
import same_photos as P  # noqa: E402

D = P.D


def main(argc: int, *argv: str) -> int:
    os.chdir(P.ROOT); E, ds, pl, own, _ = D.read_public(); z = np.load('results/dimed_errors/errors_44runs.npz'); fn = z['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}; assert (z['ds'].astype(str) == ds).all()
    man = json.load(open(P.MAN))['domains']; src = {f'{d}_{e["index"]:03d}': (P.SET[d], e['source']) for d in man for e in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{P.E020}{m}.jsonl'))} for m in P.PAIR}; keys = [k for k in rec['moge2_vitl'] if k in at and all(k in rec[m] for m in P.PAIR)]
    s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]; e = {}
    for m, run in P.PAIR.items():
        for c, suf in (('U', ''), ('K', '_withK')): e[m, c, 1] = np.array([E[run+suf][at[k]] for k in keys]); e[m, c, 2] = np.array([rec[m][k]['full_'+c]['log_scale'] for k in keys])
    stored = open(f'{RA}/experiments/X16_benchmark_cutouts/same_photos.out.txt').read()
    print(f'{len(keys)} photos (stored output: "191 photos in both")')
    print('\n(a) original logic, same_photos.py:27 (photos equal):')
    for c in 'UK':
        line = {'U': 'camera unknown', 'K': 'true camera'}[c]+': '+'; '.join(f'{q} ({(s == q).sum()} photos, {len(set(p[s == q]))} places) {e["moge2_vitl", c, 1][s == q].mean():+.3f} | {e["moge2_vitl", c, 2][s == q].mean():+.3f} | {np.median((e["moge2_vitl", c, 2]-e["moge2_vitl", c, 1])[s == q]):+.3f}' for q in P.S4)
        print('   '+line); print(f'   identical to the stored line: {line in stored}')
    print('\n(b) KITTI, photos equal within a drive, drives equal (the paper\'s stated counting):')
    q = 'KITTI'; k = s == q; u = np.unique(p[k]); print(f'   {k.sum()} photos, {len(u)} drives; photos per drive: {sorted(np.bincount(np.searchsorted(u, p[k])).tolist(), reverse=True)}')
    row_a, row_b = [], []
    for c in 'UK':
        for w in (1, 2):
            x = e['moge2_vitl', c, w]; a = x[k].mean(); b = np.mean([x[k & (p == v)].mean() for v in u]); row_a.append(a); row_b.append(b)
            print(f'   {dict(U="camera unknown", K="true camera")[c]}, {"cut (published)" if w == 1 else "uncut (ours)"}: photos equal {a:+.4f} -> {a:+.3f} | drives equal {b:+.4f} -> {b:+.3f}')
    f = lambda v: f'{v:+.3f}'.replace('+0', '+').replace('-0', '\u2212')
    print('\n   Table S6 last row as printed : ' + ' | '.join(f(v) for v in row_a))
    print('   with drives equal            : ' + ' | '.join(f(v) for v in row_b))
    print(f'   gap cut minus uncut, photos equal: U {row_a[0]-row_a[1]:+.3f}, K {row_a[2]-row_a[3]:+.3f};  drives equal: U {row_b[0]-row_b[1]:+.3f}, K {row_b[2]-row_b[3]:+.3f}  (S8 text, X17: -.082 and +.083, drives equal)')
    print('\nCross-check, X17 rerun with drives equal (judge.out.txt):')
    for ln in open(f'{RA}/experiments/X17_feeding_steps/judge.out.txt'):
        if 'mean signed error, old feeding' in ln: print('   '+ln.strip())
    print('\nOther sets of the same print (not in the paper), photos equal -> places equal, cut | uncut:')
    for c in 'UK':
        for q in ('NYUv2', 'ETH3D', 'DIODE'):
            k = s == q; u = np.unique(p[k]); v = [(e['moge2_vitl', c, w][k].mean(), np.mean([e['moge2_vitl', c, w][k & (p == t)].mean() for t in u])) for w in (1, 2)]
            print(f'   {c} {q}: {v[0][0]:+.3f} -> {v[0][1]:+.3f} | {v[1][0]:+.3f} -> {v[1][1]:+.3f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
