"""Diagnosis of M687.4 and M687.14 (paper line 687; N939, N944): how many of the 17 verdicts change their word from the
most tokens to about 1,200, seed by seed. Uses code/x25/judge.py itself (imported, not changed) and the same stored
records (results/x25, results/x22, results/dimed_errors); rebuilds Z, the place means and the 20 other seeds exactly as
judge.py does (D.SEED + 1000 q, q = 1..20), then counts the changed words in the main seed and in each other seed, for
the three countings and both frames. Writes nothing but stdout.
usage: cd research_autonomy && OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B <this file>"""
import glob
import importlib.util
import os
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
spec = importlib.util.spec_from_file_location('x25judge', f'{RA}/code/x25/judge.py'); X = importlib.util.module_from_spec(spec); spec.loader.exec_module(X)
D, J = X.D, X.J


def main(argc: int, *argv: str) -> int:
    import contextlib, io
    P, ds, pl, _, gone = D.read_public(); fn = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); SETS = list(D.SEVEN); ids = {s: fn[ds == s].tolist() for s in SETS}
    at = {(s, i): j for j, (s, i) in enumerate(zip(ds.tolist(), fn.tolist()))}; R = X.read(sorted(glob.glob(f'{RA}/results/x25/*.jsonl')+glob.glob(f'{RA}/results/x25/*.jsonl.gz'))); pub = {(m, c): P[m+J.KEY[c]] for m in X.FIVE for c in 'UK'}
    old22 = {k: r for k, r in X.read([f'{RA}/results/x22/records.jsonl.gz']).items() if k[3] == 'W' and k[5] in 'UK'}; R = {k: r for k, r in R.items() if k[1] in ids}
    with contextlib.redirect_stdout(io.StringIO()): ok, lost = X.controls(R, old22, pub, ids, at, False)
    assert ok
    all_ = {(a, b) for a in ids for b in ids[a]}; k = np.array([(s, i) in all_ and (s, i) not in lost for s, i in zip(ds.tolist(), fn.tolist())]); d, p, f = ds[k], pl[k], fn[k]; T = list(zip(d.tolist(), f.tolist())); E = {}
    for m in X.FIVE:
        for c in 'UK':
            x = pub[m, c][k]; E['L', 'top', m, c] = x; E['W', 'top', m, c] = np.array([x[j] if t[0] == 'DIODE' else old22[m, *t, 'W', 'top', c]['e'] for j, t in enumerate(T)], float)
            for w in X.FRAMES: E[w, 'low', m, c] = np.array([R[m, *t, 'W' if t[0] == 'DIODE' else w, 'low', c]['e'] for t in T], float)
    keys = list(E); Z = [np.abs(E[q]) for q in keys]
    for w in X.FRAMES:
        for l in ('top', 'low'):
            for c in 'UK': keys.append((w, l, 'const', c)); Z.append(np.abs(E[w, l, 'moge2', c]+J.CONST))
    six = np.array(['/'.join(q.split('/')[:2]) if s == 'DIODE' else q for s, q in zip(d, p)]); Z = np.stack(Z, 1)
    n = {q: i for i, q in enumerate(keys)}; ci = lambda g: (float(g[0]), *np.percentile(g[1:], [2.5, 97.5])); G = lambda mm, w, l, c, m, o: 100*(1-mm[:, n[w, l, m, c]]/mm[:, n[w, l, o, c]])
    groups = [('seven sets, DIODE by scans', SETS, p), ('seven sets, DIODE by its 6 scenes', SETS, six), ('six sets (without DIODE)', J.SIX, p)]
    keep = D.SEED
    for name, sets, pl_ in groups:
        res = {}
        for q in range(0, 21):
            D.SEED = keep+1000*q; mm = D.mean(D.means(Z, d, pl_, sets=sets), sets)
            for w in X.FRAMES:
                ch = [X.label(*v) if hasattr(X, 'label') else f'{v[0]}{"+" if v[2] == "const" else " "} {v[1]}' for v in X.VERDICTS if X.side(ci(G(mm, w, 'top', *v))) != X.side(ci(G(mm, w, 'low', *v)))]
                res.setdefault(w, []).append(ch)
        D.SEED = keep
        for w in X.FRAMES:
            cnt = [len(c) for c in res[w]]; other = np.array(cnt[1:]); names = {}
            for c in res[w][1:]:
                for x in c: names[x] = names.get(x, 0)+1
            print(f'{name}, {X.FRAMES[w]}: main seed {cnt[0]} changed ({"; ".join(res[w][0])}); 20 other seeds: counts {sorted(other.tolist())}, '
                  f'median {np.median(other):.0f}; each verdict changes in how many of the 20: ' + '; '.join(f'{x} {v}' for x, v in sorted(names.items(), key=lambda z: -z[1])))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
