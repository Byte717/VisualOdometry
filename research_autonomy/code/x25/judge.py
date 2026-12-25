"""X25: verdicts of Table 5 at few image tokens beside the most, by experiments/X25_tokens/SPEC.md. Counting as in Table 5 and X22 (code/x12/e28_without_diode.py): places equal, sets equal, the same 10,000 redraws for every column.
usage: python code/x25/judge.py <folder with *.jsonl> [--first: T1 to T3 only, while the run goes on] [--controls] [--no-diode]       python code/x25/judge.py --list <out.json> [--no-diode]"""
import glob
import gzip
import json
import os
import sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [f'{ROOT}/code/x12', f'{ROOT}/code/x22']
import e28_without_diode as D
import judge as J                      # the frozen judge of X22: FIVE, FOUR, CONST, KEY, value
FIVE, FOUR = J.FIVE, J.FOUR; ONCE = ('moge2', 'metricanything_pointmap', 'foundationgeo'); TOKENS = dict(low=1200, mid=1800); LEVEL = dict(low=0, mid=3, top=9); FRAMES = dict(W='whole photos', L='cut photos')
VERDICTS = [('K', 'const', 'moge2')]+[(c, m, o) for o in ('moge2', 'const') for c in 'UK' for m in FOUR]; EXTRA = [('U', 'const', 'moge2')]      # 17 verdicts per frame; the constant without the camera is description


def side(q): return 'ahead' if q[1] > 0 else 'behind' if q[2] < 0 else 'not shown'


def read(paths):
    R = {}
    for p in paths:
        for r in map(json.loads, (gzip.open if p.endswith('.gz') else open)(p, 'rt')): k = (r['model'], r['set'], r['id'], r['frame'], r.get('level', 'top'), r['cam']); assert k not in R, k; R[k] = r
    return R


def controls(R, old22, pub, ids, at, first=False):
    """T1 to T4 of the rules. Returns ok, lost photos."""
    ok = True; tick = {(s, i) for s in ids for i in ids[s][::20]}; e = lambda m, t, f, l, c: J.value(R.get((m, *t, f, l, c)))
    def say(name, good, text): nonlocal ok; ok &= bool(good); print(f'{name} {text}: {"holds" if good else "FAILS"}')
    def near(m, c, f, other, total, each, text):
        v = {t: e(m, t, f if t[0] != 'DIODE' else 'W', 'top', c) for t in tick if f == 'L' or t[0] != 'DIODE'}; n = len(v); v = {t: abs(x-other(t)) for t, x in v.items() if x is not None and other(t) is not None}; by = {s: float(np.median([x for t, x in v.items() if t[0] == s] or [9])) for s in ids if f == 'L' or s != 'DIODE'}
        say(text+f' {m} {c}', len(v) >= (.4 if first else .95)*n and np.median(list(v.values()) or [9]) <= total and max(by.values()) <= each, f'{len(v)} of {n} photos, middle difference {np.median(list(v.values()) or [9]):.5f}, by set '+', '.join(f'{s} {x:.4f}' for s, x in by.items()))
    for m in [m for m in FIVE if not first or any(k[0] == m for k in R)]:
        for c in 'UK': near(m, c, 'L', lambda t: pub[m, c][at[t]], .001, .005, 'T1 most tokens, cut photos, against the published errors:'); near(m, c, 'W', lambda t: J.value(old22.get((m, *t, 'W', 'top', c))), .001, .005, 'T2 most tokens, whole photos, against X22:')
        rows = [r for k, r in R.items() if k[0] == m]; bad = [r for r in rows if r['level'] != 'top' and r['tokens'] != (TOKENS if m in ONCE else LEVEL)[r['level']]]; v = [abs(a-b) for t in tick for f in 'W' for a, b in [(e(m, t, f, 'low', 'U'), e(m, t, f, 'top', 'U'))] if a is not None and b is not None]
        say(f'T3 {m}', not bad and len(v) and np.median(v) > .001, f'tokens as asked in {len(rows)-len(bad)} of {len(rows)} lines, few against most tokens move the error by {np.median(v or [0]):.4f} (middle photo)')
    if first: return ok, set()
    want = [(s, i) for s in ids for i in ids[s]]; need = lambda t: 'W' if t[0] == 'DIODE' else 'WL'; none = sum((m, *t, f, 'low', c) not in R for t in want for m in FIVE for f in need(t) for c in 'UK'); lost = {t for t in want if any(e(m, t, f, 'low', c) is None for m in FIVE for f in need(t) for c in 'UK')}
    less = sum((m, *t, f, l, c) not in R for t in tick for m in FIVE for f in need(t) for l in ('mid', 'top') for c in 'UK')+sum((m, *t, 'W', 'low', 'J') not in R for t in want if t[0] == 'DIODE' for m in FIVE)
    say('T4 all photos run', none == 0 and less == 0, f'{none} lines missing at few tokens, {less} at the other levels and with the other lens'); share = {s: sum(t[0] == s for t in lost)/len(ids[s]) for s in ids}; say('T4', max(share.values()) <= .01, f'photos lost {len(lost)} of {len(want)}, largest share in a set {max(share.values()):.4f}'); return ok, lost


def main(argc: int, *argv: str) -> int:
    P, ds, pl, _, gone = D.read_public(); fn = np.load(f'{ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); assert gone == 0; SETS = [s for s in D.SEVEN if s != 'DIODE' or '--no-diode' not in argv]; ids = {s: fn[ds == s].tolist() for s in SETS}
    if argv[1] == '--list':
        L = {s: [[i, q] for i, q in zip(fn[ds == s].tolist(), pl[ds == s].tolist())] for s in SETS}; assert not any(x in i for x in D.LOCKED for i, _ in L['ETH3D']); json.dump(L, open(argv[2], 'w')); print({s: len(v) for s, v in L.items()}, sum(map(len, L.values()))); return 0
    at = {(s, i): j for j, (s, i) in enumerate(zip(ds.tolist(), fn.tolist()))}; R = read(sorted(glob.glob(f'{argv[1]}/*.jsonl')+glob.glob(f'{argv[1]}/*.jsonl.gz'))); assert all((k[1], k[2]) in at for k in R), 'a photo that is not in Table 5'; pub = {(m, c): P[m+J.KEY[c]] for m in FIVE for c in 'UK'}
    old22 = {k: r for k, r in read([f'{ROOT}/results/x22/records.jsonl.gz']).items() if k[3] == 'W' and k[5] in 'UK'}; R = {k: r for k, r in R.items() if k[1] in ids}; first = '--first' in argv; print('CONTROLS'+' without DIODE'*('DIODE' not in ids)); ok, lost = controls(R, old22, pub, ids, at, first)
    if not ok and 'DIODE' in ids: print('\nA CONTROL FAILS WITH DIODE. By the rules the same controls are read again without it; if they hold, DIODE is left out for all.\n'); return main(argc+1, *argv, '--no-diode')
    if not ok: print('\nA CONTROL FAILS: no verdict'); return 1
    if first: print('\nT1 to T3 hold on what is there'); return 0
    if '--controls' in argv: print('\nall controls hold'); return 0
    all_ = {(a, b) for a in ids for b in ids[a]}; k = np.array([(s, i) in all_ and (s, i) not in lost for s, i in zip(ds.tolist(), fn.tolist())]); d, p, f = ds[k], pl[k], fn[k]; T = list(zip(d.tolist(), f.tolist())); E = {}
    for m in FIVE:
        for c in 'UK':
            x = pub[m, c][k]; E['L', 'top', m, c] = x; E['W', 'top', m, c] = np.array([x[j] if t[0] == 'DIODE' else old22[m, *t, 'W', 'top', c]['e'] for j, t in enumerate(T)], float)
            for w in FRAMES: E[w, 'low', m, c] = np.array([R[m, *t, 'W' if t[0] == 'DIODE' else w, 'low', c]['e'] for t in T], float)
    keys = list(E); Z = [np.abs(E[q]) for q in keys]
    for w in FRAMES:
        for l in ('top', 'low'):
            for c in 'UK': keys.append((w, l, 'const', c)); Z.append(np.abs(E[w, l, 'moge2', c]+J.CONST))
    six = np.array(['/'.join(q.split('/')[:2]) if s == 'DIODE' else q for s, q in zip(d, p)]); Z = np.stack(Z, 1); M, M6, MX = D.means(Z, d, p, sets=SETS), D.means(Z, d, six, sets=SETS), D.means(Z, d, p, sets=J.SIX)      # the six sets drawn as in X22
    def others(pl, sets):
        """The same means with 20 other seeds."""
        keep, out = D.SEED, []
        for q in range(1, 21): D.SEED = keep+1000*q; out.append(D.mean(D.means(Z, d, pl, sets=sets), sets))
        D.SEED = keep; return out

    n = {q: i for i, q in enumerate(keys)}; ci = lambda g: (float(g[0]), *np.percentile(g[1:], [2.5, 97.5])); G = lambda mm, w, l, c, m, o: 100*(1-mm[:, n[w, l, m, c]]/mm[:, n[w, l, o, c]])
    label = lambda c, m, o: f'{c}{"+" if o == "const" else " "} {m}'; groups = [('all sets run, places as in Table 5: '+', '.join(SETS), SETS, M, p)]+([(f'all sets run, DIODE by its {len(set(six[d == "DIODE"]))} scenes', SETS, M6, six), ('six sets of X22 (without DIODE)', J.SIX, MX, p)] if 'DIODE' in SETS else []); total = {}
    for name, sets, B, pl_ in groups:
        mm = D.mean(B, sets); more = others(pl_, sets); print(f'\n=== {name}: gain in size error, %; most tokens | few tokens | few minus most, points | class with most -> few')
        for w in FRAMES:
            print(f' {FRAMES[w]}'); ch = []
            for v in VERDICTS+EXTRA:
                a, b = G(mm, w, 'top', *v), G(mm, w, 'low', *v); x, y, z = ci(a), ci(b), ci(b-a); moved = side(x) != side(y); shown = z[1] > 0 or z[2] < 0; hold = [sum(side(ci(G(u, w, l, *v))) == side(q) for u in more) for l, q in (('top', x), ('low', y))]; steady = min(hold) >= 19
                print(f'  {label(*v)}: {D.t(x)} | {D.t(y)} | {D.t(z)} | {side(x)} -> {side(y)} | same words with other seeds {hold[0]}, {hold[1]} of 20'+(' CHANGES, '+('and the change is shown' if shown else 'but no change of the gain is shown')+(', words steady' if steady else ', a word ON THE BORDER of the seeds') if moved else '')+(' (description)' if v in EXTRA else ''))
                if v not in EXTRA and moved: ch.append((label(*v), side(x), side(y), bool(shown), steady))
            total[name, w] = ch; print(f'  -> {len(ch)} of {len(VERDICTS)} verdicts change their class, {sum(x[3] for x in ch)} of them with a shown change of the gain; turned round (ahead to behind or back): {sum({x[1], x[2]} == {"ahead", "behind"} for x in ch)}')
    if True:
        two = groups[:2] if len(groups) > 1 else groups*2; print('\n=== firm: the word changes '+('in both countings of DIODE and ends at the same word' if len(groups) > 1 else 'over the six sets')+', the change of the gain is shown, both words the same in at least 19 of 20 other seeds')
        for w in FRAMES: a, b = ({x[0]: x for x in total[g[0], w]} for g in two); both = [(q, a[q][1]+(f' ({b[q][1]} by scenes)' if a[q][1] != b[q][1] else ''), a[q][2], a[q][3] and b[q][3] and a[q][4] and b[q][4]) for q in a if q in b and a[q][2] == b[q][2]]; print(f' {FRAMES[w]}: changes in both, same end {len(both)} (of {len(a)} and {len(b)}): '+('; '.join(f'{x[0]} {x[1]} -> {x[2]}' for x in both) or 'none')+f'. Firm {sum(x[3] for x in both)}: '+('; '.join(x[0] for x in both if x[3]) or 'none')+'. Sentence: '+('the tokens change verdicts' if any(x[3] for x in both) else 'no verdict changes' if not a and not b else 'words change on the border'))
    print('\n=== set by set: gain of each verdict, most | few tokens'); 
    for s in SETS:
        for w in (FRAMES if s != 'DIODE' else 'W'):
            print(f' {s}, {FRAMES[w]}: '+'; '.join(f'{label(*v)} {D.t(ci(G(M[s], w, "top", *v)))} | {D.t(ci(G(M[s], w, "low", *v)))}' for v in VERDICTS+EXTRA))
    w_ = lambda e, s: np.mean([e[(d == s) & (p == q)].mean() for q in np.unique(p[d == s])]); print('\n=== mean signed error, places equal: most | few tokens (positive: too far)')
    for s in SETS:
        for w in (FRAMES if s != 'DIODE' else 'W'): print(f' {s}, {FRAMES[w]}: '+'; '.join(f'{m} {c} {w_(E[w, "top", m, c], s):+.3f} | {w_(E[w, "low", m, c], s):+.3f}' for m in FIVE for c in 'UK'))
    print('\n=== mean size error |e|, all sets run: most | few tokens'); mm = D.mean(M, SETS)
    for w in FRAMES: print(f' {FRAMES[w]}: '+'; '.join(f'{m} {c} {mm[0, n[w, "top", m, c]]:.3f} | {mm[0, n[w, "low", m, c]]:.3f}' for m in FIVE for c in 'UK'))
    print('best constant of MoGe-2 over the sets run, most | few tokens: '+'; '.join(f'{FRAMES[w]} {c} {D.best_const(E[w, "top", "moge2", c], d, p, SETS):+.4f} | {D.best_const(E[w, "low", "moge2", c], d, p, SETS):+.4f}' for w in FRAMES for c in 'UK'))
    print('\n=== description: 1,800 tokens on the photos where they were run: mean signed change of the error against 1,200 and against the most tokens, places equal, sets equal')
    for m in FIVE:
        for w in FRAMES:
            for c in 'UK':
                j = [i for i, t in enumerate(T) if (m, *t, 'W' if t[0] == 'DIODE' else w, 'mid', c) in R and J.value(R[m, *t, 'W' if t[0] == 'DIODE' else w, 'mid', c]) is not None]
                if j: z = np.array([R[m, *T[i], 'W' if T[i][0] == 'DIODE' else w, 'mid', c]['e'] for i in j], float); q = np.array(j); o = [np.mean([np.mean([(z-E[w, l, m, c][q])[(d[q] == s) & (p[q] == g)].mean() for g in np.unique(p[q][d[q] == s])]) for s in SETS if (d[q] == s).any()]) for l in ('low', 'top')]; print(f' {m}, {FRAMES[w]}, {c}: {len(j)} photos, {o[0]:+.4f} | {o[1]:+.4f}')
    j = [i for i, t in enumerate(T) if t[0] == 'DIODE' and all(J.value(R.get((m, *t, 'W', 'low', 'J'))) is not None for m in FIVE)]
    if j: print('\n=== description: DIODE with the lens that its photos show (1,336 by 1,321) instead of the one of the benchmark (1,321), few tokens: middle change of the error; gain over MoGe-2 with the benchmark lens | with the other, DIODE alone, scans as places'); X = {(m, c): np.array([R[m, *T[i], 'W', 'low', c]['e'] for i in j], float) for m in FIVE for c in 'KJ'}; q = np.array(j); A = [D.means(np.stack([np.abs(X[m, c]) for m in FIVE], 1), d[q], p[q], sets=['DIODE']) for c in 'KJ']; print('; '.join(f'{m} {np.median(X[m, "J"]-X[m, "K"]):+.4f}'+('' if m == 'moge2' else f', gain {D.t(D.gain(A[0], x, 0, ["DIODE"]))} | {D.t(D.gain(A[1], x, 0, ["DIODE"]))}') for x, m in enumerate(FIVE)))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
