"""Keeps the per-photo size errors of the 44 public DIMED runs in one small file and writes them back in the public layout.
usage: python dimed_store.py pack <pickle {run: {set: {file: ln error}}}> <out.npz>
       python dimed_store.py unpack <errors_44runs.npz> <new folder>      gives <new folder>/<run>/<set>.jsonl with filename and metric_scale (and "stored": true, because some programs expect a third field)
The three locked ETH3D scenes are dropped by name and refused when writing."""
import collections
import json
import os
import pickle
import re
import numpy as np
LOCKED = ('delivery_area', 'pipes', 'terrace'); SETS = ('NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER')


def place(ds, f):
    p = f.split('/')
    return p[0] if ds in ('KITTI', 'ETH3D') else '/'.join(p[1:4]) if ds == 'DIODE' else re.match(r'scene\d+', p[0])[0] if ds == 'HAMMER' else f


def pack(src, out):
    d = pickle.load(open(src, 'rb')); runs = sorted(d); keys = [(s, f) for s in SETS for f in sorted(set().union(*[d[r].get(s, {}) for r in runs])) if not (s == 'ETH3D' and f.split('/')[0] in LOCKED)]
    E = np.array([[d[r].get(s, {}).get(f, np.nan) for r in runs] for s, f in keys]); np.savez_compressed(out, E=E, runs=np.array(runs), ds=np.array([k[0] for k in keys]), pl=np.array([place(*k) for k in keys]), fn=np.array([k[1] for k in keys]))
    print(E.shape, 'missing', int(np.isnan(E).sum()), dict(collections.Counter(k[0] for k in keys)))


def unpack(src, out):
    z = np.load(src); ds, fn, E = z['ds'], z['fn'], z['E']; os.makedirs(out)
    assert not any(f.split('/')[0] in LOCKED for f in fn[ds == 'ETH3D']), 'locked scene in the file'
    for j, r in enumerate(z['runs']):
        os.makedirs(f'{out}/{r}')
        for s in SETS:
            with open(f'{out}/{r}/{s}.jsonl', 'w') as o: o.writelines(json.dumps(dict(filename=str(f), metric_scale=float(np.exp(-e)), stored=True)) + '\n' for f, e in zip(fn[ds == s], E[ds == s, j]) if np.isfinite(e))
    print(len(z['runs']), 'runs,', len(fn), 'photos')


def main(argc: int, *argv: str) -> int:
    dict(pack=pack, unpack=unpack)[argv[1]](argv[2], argv[3])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
