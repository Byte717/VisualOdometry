"""TUM-Ref (exposed, 215 photos): our own stored runs on the photos as they are (results/tumref) and on the cut-outs of the loader (results/tumref_eval). Runs on the cluster, reads stored records only. After the fact, no marks (D144).
For the three MoGe-type models the output mask was turned off together with the cut, so their change is not that of the cut alone; UniDepthV2-L and UniK3D-L have no such mask.
Counting: photos equal; interval: scenes (first part of the id or the record's scene) redrawn 10,000 times; with one scene there is none.
usage: python tumref_two_ways.py <vo folder>"""
import json
import os
import sys

import numpy as np

FOUR = ('metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d')


def main(argc: int, *argv: str) -> int:
    os.chdir(argv[1]); A = {}
    for w in ('tumref', 'tumref_eval'):
        for f in sorted(os.listdir(f'results/{w}')):
            if f.endswith('.jsonl'):
                for r in map(json.loads, open(f'results/{w}/{f}')): A.setdefault((w, f[:-6], r['reg']), {})[r['id']] = (r['e_med'], r['scene'])
    print('files:', sorted({k[1] for k in A if k[0] == 'tumref'}), sorted({k[1] for k in A if k[0] == 'tumref_eval'}))
    M = sorted({k[1] for k in A if k[0] == 'tumref'} & {k[1] for k in A if k[0] == 'tumref_eval'})
    for reg, name in (('U', 'camera unknown'), ('K', 'true camera')):
        e = {}
        for w in ('tumref', 'tumref_eval'):
            ids = sorted(set.intersection(*(set(A[v, m, reg]) for v in ('tumref', 'tumref_eval') for m in M if (v, m, reg) in A)))
            for m in M:
                if (w, m, reg) in A: e[w, m] = np.array([A[w, m, reg][i][0] for i in ids])
        s = np.array([A['tumref', M[0], reg][i][1] for i in ids]); u = np.unique(s); W = np.vstack([np.ones(len(u)), np.random.default_rng(20261224).multinomial(len(u), np.full(len(u), 1/len(u)), 10000)])
        mean = lambda x: (W @ np.array([np.abs(x[s == v]).sum() for v in u]))/(W @ np.array([(s == v).sum() for v in u])); t = lambda g: f'{g[0]:.1f}'+(f' [{np.percentile(g[1:], 2.5):.1f}, {np.percentile(g[1:], 97.5):.1f}]' if len(u) > 1 else '')
        print(f'{name}: {len(ids)} photos, {len(u)} scenes; mean signed error uncut | cut; middle size of the change')
        for m in M:
            if ('tumref', m) in e: print(f'   {m}: {e["tumref", m].mean():+.3f} | {e["tumref_eval", m].mean():+.3f}; {np.median(np.abs(e["tumref", m]-e["tumref_eval", m])):.4f}')
        for a, b, what in (('AVG', 'metricanything_pointmap', 'average of four over MetricAnything'), ('C', 'moge2', 'constant .0407 over MoGe-2'), ('metricanything_pointmap', 'moge2', 'MetricAnything over MoGe-2')):
            g = []
            for w in ('tumref', 'tumref_eval'):
                x = np.mean([e[w, m] for m in FOUR], 0) if a == 'AVG' else e[w, 'moge2']+.0407 if a == 'C' else e[w, a]; g.append(100*(1-mean(x)/mean(e[w, b])))
            print(f'   {what}, gain in %, uncut | cut | cut minus uncut: {t(g[0])} | {t(g[1])} | {t(g[1]-g[0])}')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
