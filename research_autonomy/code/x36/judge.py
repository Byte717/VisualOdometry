"""X36: controls and verdicts by experiments/X36_depthpro2_giant/RULES.md. Counting as in X22 and X29: score of a set = mean |e|, photos equal in a place, places equal in the set; sets equal; 10,000 redraws of places, draws of set j from default_rng([seed, j]).
usage: python code/x36/judge.py --selfcheck                    before the run: whole = cut for the giant must give X29's "no move" numbers back
       python code/x36/judge.py --controls <folder>            after stage 1
       python code/x36/judge.py <folder>                       controls, then the verdicts"""
import glob
import gzip
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, f'{ROOT}/code/x12')
import e28_without_diode as D
SEVEN = D.SEVEN; SIX = [s for s in SEVEN if s != 'DIODE']; SEED, SEEDS, CONST, G = 20261223, range(1000, 1020), .0407, 'depthpro2_h'; FOUR = ('metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2'); FIVE = (G,)+FOUR; KEY = dict(U='', K='_withK')
SHOW = {G: 'Depth Pro 2 H+ (largest)', 'metricanything_pointmap': 'MetricAnything', 'unik3d': 'UniK3D-L', 'foundationgeo': 'FoundationGeo-1.1', 'unidepth_v2': 'UniDepthV2-L'}; SHA_REC = 'ea51f211'
NOTE = ' [DESCRIPTION ONLY, no class: control C1 failed without the camera]'
ASK = [('K', 'over MoGe-2, true camera'), ('U', 'over MoGe-2, no camera'), ('U+', 'over MoGe-2 plus the constant, no camera')]


class Count:
    def __init__(self, ds, pl):
        self.at = {}
        for j, s in enumerate(SEVEN): k = np.flatnonzero(ds == s); _, q = np.unique(pl[k], return_inverse=True); self.at[s] = (j, k, q, np.bincount(q).astype(float))
        self.w = {}

    def weights(self, s, seed):
        if (s, seed) not in self.w: j, _, _, c = self.at[s]; n = len(c); self.w[s, seed] = np.vstack([np.ones(n), np.random.default_rng([seed, j]).multinomial(n, np.full(n, 1/n), 10000)])/n
        return self.w[s, seed]

    def place(self, x, s): _, k, q, c = self.at[s]; return np.bincount(q, x[k], len(c))/c

    def score(self, x, sets=SEVEN, seed=SEED): return np.mean([self.weights(s, seed)@self.place(x, s) for s in sets], 0)

    def gain(self, new, old, sets=SEVEN, seed=SEED): return 100*(1-self.score(np.abs(new), sets, seed)/self.score(np.abs(old), sets, seed))


def q3(v): return float(v[0]), *map(float, np.percentile(v[1:], [2.5, 97.5]))
def cls(q): return 'ahead' if q[1] > 0 else 'behind' if q[2] < 0 else 'not shown'
def value(r): return r['e'] if r and r['e'] is not None and np.isfinite(r['e']) and r['n'] >= .99*r['n_truth'] else None


def read():
    P, ds, pl, _, lost = D.read_public(); fn = np.load(f'{ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); assert lost == 0 and len(fn) == len(ds) == 4325
    p = f'{ROOT}/results/x22/records.jsonl.gz'; assert hashlib.sha256(open(p, 'rb').read()).hexdigest().startswith(SHA_REC), 'another file of X22'; R = {}
    for r in map(json.loads, gzip.open(p, 'rt')): k = (r['model'], r['set'], r['id'], r['frame'], r['cam']); assert k not in R; R[k] = r
    return P, ds, pl, fn, R


def add(R, folder, ds, fn):
    known = set(zip(ds.tolist(), fn.tolist()))
    for p in sorted(glob.glob(f'{folder}/{G}_[12].jsonl')):
        for r in map(json.loads, open(p)): k = (r['model'], r['set'], r['id'], r['frame'], r['cam']); assert r['model'] == G and k not in R and (r['set'], r['id']) in known and r['set'] != 'DIODE', k; R[k] = r


def controls(R, P, ds, fn, stage1):
    ok, u_ok = True, True; at = {(s, i): j for j, (s, i) in enumerate(zip(ds.tolist(), fn.tolist()))}; ids = {s: fn[ds == s].tolist() for s in SIX}; tick = [(s, i) for s in SIX for i in ids[s][::20]]; e = lambda t, f, c, m=G: value(R.get((m, *t, f, c)))
    def say(name, good, text):
        nonlocal ok, u_ok
        if name == 'C1 U': u_ok = bool(good)            # Amendment 1: C1 without the camera guards only the rows without the camera
        else: ok &= bool(good)
        print(f'{name} {text}: {"holds" if good else "FAILS"}')
    for c in 'UK':
        v = {t: abs(e(t, 'L', c)-P[G+KEY[c]][at[t]]) for t in tick if e(t, 'L', c) is not None}; by = {s: float(np.median([x for t, x in v.items() if t[0] == s] or [9])) for s in SIX}; mid = float(np.median(list(v.values()) or [9]))
        say(f'C1 {c}', len(v) >= 170 and max(by.values()) <= .005 and mid <= .002, f'our cut photos against the published errors, {len(v)} of {len(tick)}, middle difference {mid:.4f}, largest {max(v.values() or [9]):.4f}, by set '+', '.join(f'{s} {x:.4f}' for s, x in by.items())); print('   signed (ours minus published), middle by set: '+', '.join(f'{s} {np.median([e(t, "L", c)-P[G+KEY[c]][at[t]] for t in v if t[0] == s] or [9]):+.4f}' for s in SIX))
    v = np.array([e(t, 'W', 'X')-e(t, 'W', 'K') for t in tick if e(t, 'W', 'X') is not None and e(t, 'W', 'K') is not None]); say('C2', len(v) >= 170 and abs(np.median(v)-np.log(1.1)) <= .001, f'focal length times 1.10 moves the depth by {np.median(v) if len(v) else 9:+.4f} (ln 1.1 = {np.log(1.1):+.4f}), {len(v)} photos')
    want = [t for t in at if t[0] != 'DIODE' and (not stage1 or t[0] == 'KITTI' or t in set(tick))]; none = sum((G, *t, 'W', c) not in R for t in want for c in 'UK'); say('C3 all photos run', none == 0, f'{none} lines missing of {2*len(want)}')
    lost = [t for t in want if any(e(t, 'W', c) is None for c in 'UK')]; share = {s: sum(t[0] == s for t in lost)/len(ids[s]) for s in SIX}; say('C3', max(share.values()) <= .01, f'photos lost {len(lost)}, largest share in a set {max(share.values()):.4f}')
    same = [t for t in want if (R.get((G, *t, 'W', 'U')) or {}).get('n_truth') != R['moge2', *t, 'W', 'U']['n_truth']]; say('C4', not same, f'photos whose number of measured points differs from X22: {len(same)}')
    size = [t for t in want for c in 'UK' if (lambda r, x: r is None or r.get('fed') != x['fed'] or abs((r.get('fov_true') or 0)-x['fov_true']) > 1e-6)(R.get((G, *t, 'W', c)), R['moge2', *t, 'W', c])]; say('C4', not size, f'photos whose fed size or true angle of view differs from X22: {len(size)}'); return ok, set(lost), u_ok


def report(E, ds, pl, u_ok):
    """E[(feeding, model, camera)]: signed errors. Prints everything, returns the classes of the giant."""
    T = Count(ds, pl); old = lambda f, c: E[f, 'moge2', c[0]]+(CONST if c.endswith('+') else 0); g = lambda f, m, c, sets=SEVEN, seed=SEED: T.gain(E[f, m, c[0]], old(f, c), sets, seed); out = {}
    print('\nGain in %, seven sets, [E] | cut photos (published) | whole photos | change in points | 20 other seeds with the same class on whole photos')
    for c, text in ASK:
        print(text)
        for m in FIVE:
            a, b = g('cut', m, c), g('whole', m, c); k = cls(q3(b)); n = sum(cls(q3(g('whole', m, c, seed=s))) == k for s in SEEDS); out[m, c] = (k, n); print(f'  {SHOW[m]}{NOTE if m == G and c != "K" and not u_ok else ""}: {D.t(q3(a))} | {D.t(q3(b))} {k}{"" if n >= 19 else ", ON THE EDGE"} | {D.t(q3(b-a))} | {n} of 20')
    print(f'the constant over MoGe-2, whole: true camera {D.t(q3(T.gain(E["whole", "moge2", "K"]+CONST, E["whole", "moge2", "K"])))}, no camera {D.t(q3(T.gain(E["whole", "moge2", "U"]+CONST, E["whole", "moge2", "U"])))}')
    print('\nTHE GIANT, one set left out (whole | cut), and single sets (whole)')
    for c, text in ASK:
        print(text+(NOTE if c != 'K' and not u_ok else '')); base = out[G, c][0]; hang = []
        for s in SEVEN: r = [x for x in SEVEN if x != s]; b = q3(g('whole', G, c, r)); hang += [s]*(cls(b) != base); print(f'  without {s}: {D.t(b)} {cls(b)} | {D.t(q3(g("cut", G, c, r)))}')
        print('  hangs on: '+(', '.join(hang) or 'no single set')); print('  single sets: '+'; '.join(f'{s} {D.t(q3(g("whole", G, c, [s])))}' for s in SEVEN))
    print('\nsize error (mean |e|) cut | whole, seven sets: '+'; '.join(f'{m} {c} {T.score(np.abs(E["cut", m, c]))[0]:.3f} | {T.score(np.abs(E["whole", m, c]))[0]:.3f}' for c in 'UK' for m in ('moge2',)+FIVE))
    print('\nsigned move of the giant and of MoGe-2, whole minus cut, by set')
    for c in 'UK': print(f'  {c}: '+'; '.join(f'{s} {T.place(E["whole", G, c]-E["cut", G, c], s).mean():+.3f} | {T.place(E["whole", "moge2", c]-E["cut", "moge2", c], s).mean():+.3f}' for s in SIX))
    print('\nX29 D3, set before this run: the giant\'s cut errors over whole MoGe-2 ("no move") | measured')
    for c, text in ASK: a, b = q3(T.gain(E['cut', G, c[0]], old('whole', c))), q3(g('whole', G, c)); print(f'  {text}: {D.t(a)} {cls(a)} | {D.t(b)} {cls(b)}')
    return out


def verdicts(out, u_ok):
    k, n = out[G, 'K']; print('\nVERDICT (R4): on whole photos with the true camera, does "none shown ahead of MoGe-2" become "one"?'); print('  '+('YES, one: the largest Depth Pro 2 is shown ahead' if k == 'ahead' and n >= 19 else f'ON THE EDGE: ahead, but only {n} of 20 other seeds agree' if k == 'ahead' else f'NO, still none: the largest Depth Pro 2 is {k}'+('' if n >= 19 else f' (on the edge: {n} of 20 other seeds agree)')))
    for c, text in ASK: print(f'  shown ahead among the five re-run models, {text}: '+(', '.join(SHOW[m]+('' if out[m, c][1] >= 19 else ' (on the edge)') for m in FIVE if out[m, c][0] == 'ahead' and (m != G or c == 'K' or u_ok)) or 'none')+'; on the edge without being shown ahead: '+(', '.join(SHOW[m] for m in FIVE if out[m, c][0] != 'ahead' and out[m, c][1] < 19 and (m != G or c == 'K' or u_ok)) or 'none')+('' if c == 'K' or u_ok else '; no verdict on the largest Depth Pro 2 (Amendment 1)'))


def errors(P, ds, fn, R, giant):
    E = {('cut', m, c): P[m+KEY[c]] for m in ('moge2',)+FIVE for c in 'UK'}
    for (_, m, c), old in list(E.items()): E['whole', m, c] = old if m == G and not giant else np.array([old[j] if s == 'DIODE' else value(R[m, s, i, 'W', c]) for j, (s, i) in enumerate(zip(ds.tolist(), fn.tolist()))], float)
    return E


def main(argc: int, *argv: str) -> int:
    P, ds, pl, fn, R = read()
    if argv[1] == '--selfcheck':
        E = errors(P, ds, fn, R, False); T = Count(ds, pl); f = lambda a, b: tuple(round(x, 1) for x in q3(T.gain(a, b))); M = lambda w, c: E[w, 'moge2', c]
        for name, got, want in [('no move, K', f(E['cut', G, 'K'], M('whole', 'K')), (14.4, 2.0, 25.2)), ('no move, U', f(E['cut', G, 'U'], M('whole', 'U')), (18.4, 11.1, 24.8)), ('no move, U over the constant', f(E['cut', G, 'U'], M('whole', 'U')+CONST), (11.5, 1.9, 19.9)), ('cut, K', f(E['cut', G, 'K'], M('cut', 'K')), (8.8, -5.9, 21.2)),
                                ('UniK3D-L whole, U', f(E['whole', 'unik3d', 'U'], M('whole', 'U')), (9.5, -.0, 18.1)), ('MetricAnything whole, U', f(E['whole', 'metricanything_pointmap', 'U'], M('whole', 'U')), (14.9, 9.5, 20.2)), ('the constant whole, K', f(M('whole', 'K')+CONST, M('whole', 'K')), (-6.7, -9.7, -4.0))]:
            print(name, got, 'wanted', want); assert np.allclose(got, want, atol=.051), name
        print('selfcheck ok'); return 0
    first = argv[1] == '--controls'; add(R, argv[2] if first else argv[1], ds, fn); print('CONTROLS', '(stage 1)' if first else ''); ok, lost, u_ok = controls(R, P, ds, fn, first)
    if not ok: print('\nA CONTROL FAILS: no verdict'); return 1
    if first: print('all controls hold: stage 2 may run'); return 0
    k = np.array([t not in lost for t in zip(ds.tolist(), fn.tolist())]); E = errors({q: v[k] for q, v in P.items()}, ds[k], fn[k], R, True); assert all(np.isfinite(v).all() for v in E.values()); verdicts(report(E, ds[k], pl[k], u_ok), u_ok); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
