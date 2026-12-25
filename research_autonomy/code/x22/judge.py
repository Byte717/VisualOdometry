"""X22: verdicts by experiments/X22_table5_uncut/SPEC.md. Counting as in Table 5: functions of code/x12/e28_without_diode.py, places equal, sets equal, its redraws.
usage: python code/x22/judge.py <folder with *.jsonl> <x17 records.jsonl>       python code/x22/judge.py --controls <the same two>      (after the first stage)
       python code/x22/judge.py --table5      (published errors only: must give Table 5 back)
       python code/x22/judge.py --list <out.json>       (the photos to run)"""
import glob
import json
import os
import sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, f'{ROOT}/code/x12')
import e28_without_diode as D
CONST = .0407; FOUR = ('metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2'); FIVE = ('moge2',)+FOUR; KEY = dict(U='', K='_withK'); SIX = [s for s in D.SEVEN if s != 'DIODE']
SHOWN = {('U', 'const'): 7.9, ('K', 'const'): -15.3, ('U', 'metricanything_pointmap'): 20.6, ('U', 'unik3d'): 11.9, ('U', 'foundationgeo'): 11.3, ('U', 'unidepth_v2'): -11.9, ('K', 'metricanything_pointmap'): -12.0, ('K', 'unik3d'): -2.4, ('K', 'foundationgeo'): -15.0, ('K', 'unidepth_v2'): -33.9, ('U+', 'metricanything_pointmap'): 13.8, ('U+', 'unik3d'): 4.3, ('U+', 'foundationgeo'): 3.7, ('U+', 'unidepth_v2'): -21.5}


def table(E, ds, pl, sets):
    """{(column, row): (gain, low, high)}; E: {(model, cam): signed errors}. Columns U and K over MoGe-2, U+ and K+ over MoGe-2 plus the constant."""
    names = [(m, c) for c in 'UK' for m in FIVE]; X = np.stack([np.abs(E[k]) for k in names]+[np.abs(E['moge2', c]+CONST) for c in 'UK'], 1); M = D.means(X, ds, pl, sets=sets); at = {k: i for i, k in enumerate(names)} | {('const', 'U'): 10, ('const', 'K'): 11}; out = {}
    for c in 'UK':
        for m in FOUR+('const',): out[c, m] = D.gain(M, at[m, c], at['moge2', c], sets)
        for m in FOUR: out[c+'+', m] = D.gain(M, at[m, c], at['const', c], sets)
    return out, M


def side(q, above, below, none='not shown'): return above if q[1] > 0 else below if q[2] < 0 else none


def value(r): return r['e'] if r and r['e'] is not None and r['n'] >= .99*r['n_truth'] else None        # a map that covers less than 99% of the measured points counts as lost


def load(folder, ds, fn):
    R = {}
    for p in sorted(glob.glob(f'{folder}/*.jsonl')):
        for r in map(json.loads, open(p)): k = (r['model'], r['set'], r['id'], r['frame'], r['cam']); assert k not in R, k; R[k] = r
    known = set(zip(ds.tolist(), fn.tolist())); assert all((k[1], k[2]) in known for k in R), 'a photo that is not in Table 5'; return R


def controls(R, ds, fn, old, x17, stage1):
    """C1 to C4 of the rules; stage1: only the photos of the first stage are asked for."""
    ok = True; ids = {s: fn[ds == s].tolist() for s in SIX}; tick = {(s, i) for s in SIX for i in ids[s][::20]}; at = {(s, i): j for j, (s, i) in enumerate(zip(ds.tolist(), fn.tolist()))}; e = lambda m, s, i, f, c: value(R.get((m, s, i, f, c)))
    def say(name, good, text): nonlocal ok; ok &= bool(good); print(f'{name} {text}: {"holds" if good else "FAILS"}')
    for m in FIVE:
        for c in 'UK':
            v = {t: e(m, *t, 'L', c) for t in tick}; v = {t: abs(x-old[m, c][at[t]]) for t, x in v.items() if x is not None}; by = {s: float(np.median([x for (z, _), x in v.items() if z == s] or [9])) for s in SIX}
            say(f'C1 {m} {c}', len(v) >= 170 and max(by.values()) <= .005 and np.median(list(v.values())) <= .002, f'cut photos against the published errors, {len(v)} of {len(tick)} photos, middle difference {np.median(list(v.values()) or [9]):.4f}, by set '+', '.join(f'{s} {x:.4f}' for s, x in by.items()))
        v = [(e(m, *t, 'W', 'X'), e(m, *t, 'W', 'K')) for t in tick]; v = np.array([a-b for a, b in v if a is not None and b is not None]); say(f'C3 {m}', len(v) >= 170 and (.005 if m in ('unik3d', 'unidepth_v2') else .02) <= np.median(v) <= .13, f'focal length times 1.10, {len(v)} photos, middle change {np.median(v) if len(v) else 9:+.4f}')
    x = {(r['id'], r['cam']): r['new'] for r in map(json.loads, open(x17)) if r['setting'] == 'W36' and r['cam'] in 'UK'}; v = np.array([9 if e('moge2_normal', 'KITTI', i, 'W', c) is None else abs(e('moge2_normal', 'KITTI', i, 'W', c)-y) for (i, c), y in x.items()]); say('C2', len(v) == 80 and np.median(v) <= .001, f'MoGe-2 with normals on the 40 photos of X17, middle difference {np.median(v):.5f}, largest {v.max():.4f}')
    want = [t for t in at if t[0] != 'DIODE' and (not stage1 or t[0] == 'KITTI' or t in tick)]; lost = {t for t in want if any(e(m, *t, 'W', c) is None for m in FIVE for c in 'UK')}; share = {s: sum(t[0] == s for t in lost)/len(ids[s]) for s in SIX}; none = sum((m, *t, 'W', c) not in R for t in want for m in FIVE for c in 'UK'); say('C4 all photos run', none == 0, f'{none} lines missing'); say('C4', max(share.values()) <= .01, f'photos lost {len(lost)} of {len(want)}, largest share in a set {max(share.values()):.4f}')
    print('smallest share of the measured points with a prediction:', ', '.join(f'{m} {min([r["n"]/r["n_truth"] for k, r in R.items() if k[0] == m] or [0]):.4f}' for m in FIVE)); tok = {(k[0], r['tokens']) for k, r in R.items()}; print('image tokens:', sorted(tok, key=str)); return ok, lost


def main(argc: int, *argv: str) -> int:
    P, ds, pl, scene, lost = D.read_public(); fn = np.load(f'{ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); assert lost == 0 and len(fn) == len(ds)
    if argv[1] == '--list':
        L = {s: [[i, q] for i, q in zip(fn[ds == s].tolist(), pl[ds == s].tolist())] for s in SIX}; assert not any(x in i for x in D.LOCKED for i, _ in L['ETH3D']); json.dump(L, open(argv[2], 'w')); print({s: len(v) for s, v in L.items()}, sum(map(len, L.values()))); return 0
    old = {(m, c): P[m+KEY[c]] for m in FIVE for c in 'UK'}; A, _ = table(old, ds, pl, D.SEVEN); bad = [k for k, v in SHOWN.items() if round(A[k][0], 1) != v]; print('Table 5 from the published errors:', 'all 14 values given back' if not bad else f'NOT given back: {bad}'); assert not bad
    if argv[1] == '--table5': return 0
    first = argv[1] == '--controls'; folder, x17 = argv[2:4] if first else argv[1:3]; R = load(folder, ds, fn); print('\nCONTROLS', '(first stage)' if first else ''); ok, lost = controls(R, ds, fn, old, x17, first)
    if not ok: print('\nA CONTROL FAILS: no verdict, no second stage'); return 1
    if first: print('\nall controls hold: the second stage may run'); return 0
    k = np.array([(s, i) not in lost for s, i in zip(ds.tolist(), fn.tolist())]); d, p, f = ds[k], pl[k], fn[k]; was = {q: v[k] for q, v in old.items()}; pick = lambda m, c, what, frame='W': np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, frame, c][what] for j, (s, i) in enumerate(zip(d.tolist(), f.tolist()))], float)
    new = {q: pick(*q, 'e') for q in was}; part = {q: pick(*q, 'e_in') for q in was}; far = ('DDAD', 'iBims-1'); NEAR = [s for s in D.SEVEN if s not in far]; B = {}
    print('\ntruth used for the whole photos: the stored depth of the benchmark on the stored photo; measured points per photo, smallest | middle | largest')
    for s in SIX: n = [r['n_truth'] for q, r in R.items() if q[0] == 'moge2' and q[1] == s and q[3:] == ('W', 'U')]; print(f'  {s}: {min(n)} | {int(np.median(n))} | {max(n)}')
    for name, sets in [('seven sets', D.SEVEN), ('without DDAD and iBims-1 (axis far from the middle)', NEAR), ('without DIODE', SIX), ('without KITTI', [s for s in D.SEVEN if s != 'KITTI'])]+[(s, [s]) for s in SIX]:
        a, b, z = (table(x, d, p, sets)[0] for x in (was, new, part)); B[name] = b; print(f'\n{name}: gain in %, cut photos (published) | whole photos | whole photos, scored in the part that the cut keeps')
        for q in a: print(f'  {q[0]} {q[1]}: {D.t(a[q])} | {D.t(b[q])} | {D.t(z[q])}')
    keys = [(w, *q) for w in 'cw' for q in was]; X = [np.abs((was if w == 'c' else new)[m, c]) for w, m, c in keys]+[np.abs(z['moge2', c]+CONST) for z in (was, new) for c in 'UK']; keys += [(w, 'const', c) for w in 'cw' for c in 'UK']; mm = D.mean(D.means(np.stack(X, 1), d, p), D.SEVEN); at = {q: i for i, q in enumerate(keys)}; G = lambda w, m, c, o='moge2': 100*(1-mm[:, at[w, m, c]]/mm[:, at[w, o, c]])
    print('\nchange of the gain over MoGe-2, whole minus cut, points, seven sets')
    for c in 'UK':
        for m in FOUR+('const',): v = G('w', m, c)-G('c', m, c); print(f'  {c} {m}: {D.t((v[0], *np.percentile(v[1:], [2.5, 97.5])))}')
    print('\nown constants from the other six sets, no camera (as the third column of Table 5): gain over MoGe-2 with its own, cut | whole')
    for m in FOUR:
        g = []
        for z in (was, new):
            y = {q: z[q, 'U'].copy() for q in (m, 'moge2')}
            for q in y:
                for s in D.SEVEN: y[q][d == s] += D.best_const(z[q, 'U'], d, p, [x for x in D.SEVEN if x != s])
            M = D.means(np.stack([np.abs(y[m]), np.abs(y['moge2'])], 1), d, p); g.append(D.t(D.gain(M, 0, 1, D.SEVEN)))
        print(f'  {m}: {g[0]} | {g[1]}')
    print('  best constant of MoGe-2 over seven sets, cut | whole: '+'; '.join(f'{c} {D.best_const(was["moge2", c], d, p, D.SEVEN):+.4f} | {D.best_const(new["moge2", c], d, p, D.SEVEN):+.4f}' for c in 'UK'))
    print('\nmean signed error, places equal, cut | whole')
    for s in D.SEVEN: w = lambda e: np.mean([e[(d == s) & (p == q)].mean() for q in np.unique(p[d == s])]); print(f'  {s}: '+'; '.join(f'{m} {c} {w(was[m, c]):+.3f} | {w(new[m, c]):+.3f}' for m in FIVE for c in 'UK'))
    print('\nKITTI, Uni models, whole photo made smaller to the pixel count of the cut one: middle size of the change of the error against the whole photo; against the cut one')
    for m in ('unik3d', 'unidepth_v2'):
        for c in 'UK': j = np.flatnonzero(d == 'KITTI'); r = np.array([R[m, 'KITTI', f[i], 'R', c]['e'] for i in j], float); print(f'  {m} {c}: {np.median(np.abs(r-new[m, c][j])):.4f}; {np.median(np.abs(r-was[m, c][j])):.4f}')
    S, N, O = B['seven sets'], B['without DDAD and iBims-1 (axis far from the middle)'], B['without DIODE']; CH = lambda c, m, o='moge2': (lambda v: D.t((v[0], *np.percentile(v[1:], [2.5, 97.5]))))(G('w', m, c, o)-G('c', m, c, o))
    def word(q, above, below): a = [side(x[q], above, below) for x in (S, O, N)]; return a[0]+' '+D.t(S[q]), f'six sets really run: {a[1]} {D.t(O[q])}'+('' if a[1] == a[0] else ' -> rests on DIODE, which was not run again'), f'without DDAD and iBims-1: {a[2]} {D.t(N[q])}'+('' if a[2] == a[0] else ' -> hangs on DDAD and iBims-1')
    print('\nVERDICTS, on average over the seven sets')
    x = word(('K', 'const'), 'turns to help', 'harm holds'); print(' 1. constant with the true camera: '+'; '.join(x)); y = {s: B[s]['K', 'const'] for s in SIX}; print('    single sets: '+'; '.join(f'{s} {side(q, "HELPS", "hurts", "open")} {D.t(q)}' for s, q in y.items())); print(f'    change from cut to whole: {CH("K", "const")} points')
    for m in FOUR:
        for c, o in (('U', 'MoGe-2'), ('U+', 'MoGe-2 plus the constant')): x = word((c, m), 'ahead', 'behind'); print(f' 2. {m}, no camera, over {o}: '+'; '.join(x[:2]))
        print(f'    change from cut to whole, over MoGe-2: {CH("U", m)} points; over MoGe-2 plus the constant: {CH("U", m, "const")} points')
    a = [', '.join(m for m in FOUR if x['K', m][1] > 0) or 'none' for x in (S, O, N)]; print(f' 3. shown ahead of MoGe-2 with the true camera: {a[0]}; six sets really run: {a[1]}; without DDAD and iBims-1: {a[2]}')
    for m in FOUR: print(f'    {m}: {D.t(S["K", m])}, change from cut to whole {CH("K", m)} points')
    return 0

if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
