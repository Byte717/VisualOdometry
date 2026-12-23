"""Second-agent check of capacity/test.py (shared-bias-1, error-model-1, other-fields-3). Own implementation of the main number, then upper bounds and variants.
usage: python check.py [extra]   (extra: only part 8, no logged judge calls)"""
import collections
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import lib

SETS = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
THREE = [('moge2', 'moge2_vits', 'moge2_vitb'), ('unidepth_v2', 'unidepth_v2_vits', 'unidepth_v2_vitb'), ('unik3d', 'unik3d_vits', 'unik3d_vitb')]
G = np.round(np.arange(-.5, 2.001, .01), 2)


class Table:
    """Rows of one weight matrix: score = sum over images of weight*|e|, weight = 1/(images in scene * scenes in set)."""
    def __init__(self, suf=''):
        P = {}
        self.get = lambda r: P[r] if r in P else P.setdefault(r, lib.published(r+suf))
        self.keys = sorted(self.get('moge2')); H = lib.half_map()
        self.half = np.array([H[k[:2]] for k in self.keys]); self.set = np.array([k[0] for k in self.keys])
        for r in lib.ENS+[x for t in THREE for x in t]+['depthpro2', 'depthpro2_h', 'depthpro2_s']:
            assert set(self.get(r)) == set(self.keys), (r, suf, len(self.get(r)), len(self.keys))

    def e(self, r):
        return np.array([self.get(r)[k] for k in self.keys])

    def w(self, half):
        n, s = collections.Counter(), collections.defaultdict(set); m = np.ones(len(self.keys), bool) if half == 'all' else self.half == half
        for k, ok in zip(self.keys, m):
            if ok:
                n[k[:2]] += 1; s[k[0]].add(k[1])
        return np.array([1/(n[k[:2]]*len(s[k[0]])) if ok else 0. for k, ok in zip(self.keys, m)])

    def curve(self, b, d, half):
        """[grid, set] table of mean |b+k*d|."""
        w = self.w(half); return np.array([[np.sum((w*np.abs(b+g*d))[self.set == s]) for s in SETS] for g in G])

    def lofo(self, b, d, fit_half='dev'):
        T = self.curve(b, d, fit_half); return {s: float(G[np.argmin(np.delete(T, i, 1).mean(1))]) for i, s in enumerate(SETS)}

    def take(self, v, half, skip=()):
        return {k: float(x) for k, x, h, s in zip(self.keys, v, self.half, self.set) if h == half and s not in skip}


def show(name, r):
    m = r['macro']; print(f"  {name:52s} {m['base']:.4f} -> {m['new']:.4f}  {m['gain_pct']:6.2f} [{m['ci'][0]:.1f}, {m['ci'][1]:.1f}] ", ' '.join(f"{s}:{r['families'][s]['gain_pct']:.1f}" for s in SETS if s in r['families']))


def main(argc: int, *argv: str) -> int:
    t = Table(); ens = np.mean([t.e(m) for m in lib.ENS], 0); l3 = np.mean([t.e(a) for a, _, _ in THREE], 0)
    dS = np.mean([t.e(a)-t.e(b) for a, b, _ in THREE], 0); dB = np.mean([t.e(a)-t.e(c) for a, _, c in THREE], 0)
    dBS = np.mean([t.e(c)-t.e(b) for _, b, c in THREE], 0); at = lambda b, d, k: b+np.array([k[s] for s in t.set])*d
    look = lambda idea, b, n, note, skip=(): lib.judge(idea, t.take(b, 'judge', skip), t.take(n, 'judge', skip), 'check: '+note)
    dev = lambda b, n: lib.compare(t.take(b, 'dev'), t.take(n, 'dev'))

    if argc > 1 and argv[1] == 'extra':
        print('8. slope of mean |e| at k=0 (negative favours extrapolation) and the camera/size parts of Delta')
        for h in ('dev', 'judge', 'all'):
            c = t.curve(ens, dS, h); v = (c[51]-c[49])/.02; print(f'  slope {h:5s}', ' '.join(f'{s}:{x:+.3f}' for s, x in zip(SETS, v)), f'| negative in {int((v < 0).sum())} of 7')
        tk = Table('_withK'); assert tk.keys == t.keys; size = np.mean([tk.e(a)-tk.e(b) for a, b, _ in THREE], 0)
        for n, d in [('size part (true-K Delta)', size), ('camera part (Delta minus size part)', dS-size)]:
            k = t.lofo(ens, d); show(n+' dev', dev(ens, at(ens, d, k))); m = t.curve(ens, d, 'all').mean(1); print('     k', list(k.values()), f'| best single k on all scenes {G[np.argmin(m)]:.2f}, gain {100*(1-m.min()/m[50]):.1f}%')
        return 0

    print('1. rerun of test.py arms on dev, against result_dev.json')
    sp = importlib.util.spec_from_file_location('captest', HERE/'test.py'); T = importlib.util.module_from_spec(sp); sp.loader.exec_module(T)
    D = T.Data(); A = T.arms(D); old = json.load(open(HERE/'result_dev.json'))['arms']
    diff = {n: abs(lib.compare(T.as_dict(D, b, 'dev'), T.as_dict(D, v, 'dev'))['macro']['gain_pct']-old[n]['macro']['gain_pct']) for n, (b, v, _) in A.items()}
    print('  arms', len(diff), 'largest difference in gain, points', max(diff.values()))

    print('2. own implementation, k fitted on dev half of the other six')
    for idea, b, nm in [('shared-bias-1', ens, 'ensemble'), ('other-fields-3', l3, 'three large')]:
        k = t.lofo(b, dS); print('  k', nm, k); show(nm+' dev', dev(b, at(b, dS, k))); show(nm+' judge', look(idea, b, at(b, dS, k), nm+' reproduction'))
        show(nm+' judge without ETH3D', look(idea, b, at(b, dS, k), nm+' without ETH3D', ('ETH3D',)))
        ka = t.lofo(b, dS, 'all'); print('  k fitted on all scenes of the other six', ka); show(nm+' judge, all-scene fit', look(idea, b, at(b, dS, ka), nm+' k from all scenes of other six'))

    print('3. upper bounds: one k chosen on the scored data itself (not a method)')
    for nm, b in [('ensemble', ens), ('three large', l3)]:
        for dn, d in [('L-S', dS), ('L-B', dB), ('B-S', dBS)]:
            out = []
            for h in ('dev', 'judge', 'all'):
                c = t.curve(b, d, h); m = c.mean(1); i = int(np.argmin(m)); z = int(np.argmin(np.abs(G))); out.append(f'{h}: k {G[i]:.2f} gain {100*(1-m[i]/m[z]):.1f}% | k per set gain {100*(1-c.min(0).mean()/m[z]):.1f}%')
            print(f'  {nm:12s}{dn}', ' ; '.join(out))
    c = t.curve(ens, dS, 'judge').mean(1); show('ensemble judge, k best on judge', look('shared-bias-1', ens, ens+G[np.argmin(c)]*dS, 'upper bound, k chosen on judge'))

    print('4. variants, k from dev half of other six, scored on dev; own-lineage upper bound on all scenes')
    sc = collections.defaultdict(list)
    for i, k in enumerate(t.keys):
        sc[k[:2]].append(i)
    def pooled(d):
        o = d.copy()
        for i in sc.values():
            o[i] = np.median(d[i])
        return o
    var = {'L-B': dB, 'L-(S+B)/2': (dS+dB)/2, 'without MoGe-2 (L-S)': np.mean([t.e(a)-t.e(b) for a, b, _ in THREE[1:]], 0), 'Delta = scene median': pooled(dS), 'median over lineages': np.median([t.e(a)-t.e(b) for a, b, _ in THREE], 0),
           'clipped to +-.2': np.clip(dS, -.2, .2), 'four lineages incl. Depth Pro 2 H-S': np.mean([t.e(a)-t.e(b) for a, b, _ in THREE]+[t.e('depthpro2_h')-t.e('depthpro2_s')], 0)}
    for n, d in var.items():
        k = t.lofo(ens, d); show(n, dev(ens, at(ens, d, k))); m = t.curve(ens, d, 'all').mean(1); print('     k', list(k.values()), f'| best single k on all scenes {G[np.argmin(m)]:.2f}, gain {100*(1-m.min()/m[50]):.1f}%')
    for a, b in [x[:2] for x in THREE]+[('depthpro2', 'depthpro2_s'), ('depthpro2_h', 'depthpro2_s')]:
        m = t.curve(t.e(a), t.e(a)-t.e(b), 'all').mean(1); print(f'  {a} alone: best k on all scenes {G[np.argmin(m)]:.2f}, gain {100*(1-m.min()/m[50]):.1f}%')
    r = t.w('all'); X = np.stack([t.e(a)-t.e(b) for a, b, _ in THREE], 1)
    from scipy.optimize import minimize
    f = lambda k: float(np.sum(r*np.abs(ens+X@k))/7); o = min((minimize(f, x0, method='Nelder-Mead') for x0 in ([0, 0, 0], [.1, .1, .1], [.3, 0, 0], [0, .3, 0], [0, 0, .3])), key=lambda q: q.fun)
    print(f'  one k per lineage, chosen on all scenes: {np.round(o.x, 2)} gain {100*(1-o.fun/f(np.zeros(3))):.1f}%')

    print('5. mechanism: set mean e (all scenes) of large and small, average over the three lineages')
    w = t.w('all')
    for s in SETS:
        q = t.set == s; a, b, e = (float(np.sum((w*v)[q])) for v in (l3, l3-dS, ens)); print(f'  {s:8s} large {a:+.3f} small {b:+.3f} ensemble {e:+.3f}  Delta {a-b:+.3f}  helps {"yes" if (a-b)*e < 0 else "no"}')

    print('6. true intrinsics, dev'); tk = Table('_withK'); ek = np.mean([tk.e(m) for m in lib.ENS], 0); dk = np.mean([tk.e(a)-tk.e(b) for a, b, _ in THREE], 0); k = tk.lofo(ek, dk)
    show('ensemble', lib.compare(tk.take(ek, 'dev'), tk.take(at(ek, dk, k), 'dev')))

    print('7. is the mean of per-image e a fair stand-in for e of the log-averaged map? (pack, dev half, every 20th image)')
    g = []
    for d in lib.VIDEO:
        for row in lib.pack(d, 'dev')[::20]:
            z = row.load()
            if all(f'{m}_U' in z for m in lib.ENS):
                g.append((lib.err(lib.ensemble(z), z['truth_uvz']), np.mean([lib.err(np.log(z[f'{m}_U'].astype(np.float32)), z['truth_uvz']) for m in lib.ENS])))
    g = np.array(g); print(f'  {len(g)} images, mean |e| map {np.abs(g[:, 0]).mean():.4f}, averaged e {np.abs(g[:, 1]).mean():.4f}, median abs gap {np.median(np.abs(g[:, 0]-g[:, 1])):.4f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
