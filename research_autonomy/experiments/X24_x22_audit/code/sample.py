"""X24 sample: stratified draw from the published photo list (RULES.md, 'Sample'), and the 40 gate photos drawn from X22's 179 cut photos.
usage: python sample.py <errors_44runs.npz> <X22 records.jsonl.gz> <out sample.json>
Only the identity fields (set, id, place, frame) of X22's records are read."""
import gzip
import hashlib
import json
import os

import numpy as np

SEED = 20261225
PER_PLACE = {'HAMMER': 10, 'KITTI': 2}          # photos per place
PER_SET = {'NYUv2': 8, 'iBims-1': 8, 'DDAD': 8}  # drawn from the set as a whole (Table 5 groups NYUv2 by id//8, DDAD by scene//80)
ETH3D_SCENES, ETH3D_PER = 6, 1
GATE = {'HAMMER': ('per_place', 2), 'KITTI': ('every_second_place', 1), 'NYUv2': ('set', 3), 'ETH3D': ('set', 3), 'iBims-1': ('set', 3), 'DDAD': ('set', 3)}
GATE_SEED = [SEED, 1]                            # its own stream, so the main sample does not depend on it


def draw(ds, pl, fn):
    rng = np.random.default_rng(SEED)
    out = []                                     # (set, place, file, order within place or set)
    for s in ['HAMMER', 'KITTI', 'NYUv2', 'ETH3D', 'iBims-1', 'DDAD']:   # fixed order: the rng sequence depends on it
        m = ds == s
        places = sorted(set(pl[m].tolist()))
        if s in PER_PLACE:
            for p in places:
                files = sorted(fn[m & (pl == p)].tolist())
                pick = rng.choice(len(files), PER_PLACE[s], replace=False)
                out += [(s, p, files[i], k) for k, i in enumerate(pick)]
        elif s == 'ETH3D':
            scenes = [places[i] for i in sorted(rng.choice(len(places), ETH3D_SCENES, replace=False))]
            for k, p in enumerate(scenes):
                files = sorted(fn[m & (pl == p)].tolist())
                out += [(s, p, files[i], k) for i in rng.choice(len(files), ETH3D_PER, replace=False)]
        else:
            files = sorted(fn[m].tolist())
            pick = rng.choice(len(files), PER_SET[s], replace=False)
            out += [(s, pl[m][np.flatnonzero(fn[m] == files[i])[0]], files[i], k) for k, i in enumerate(pick)]
    return out


def x22_cut_photos(path):
    """(set, id, place) of the photos X22 ran on the cut frame L (identity fields only)."""
    out = set()
    with gzip.open(path, 'rt') as f:
        for line in f:
            r = json.loads(line)
            if r.get('frame') == 'L':
                out.add((r['set'], r['id'], str(r['place'])))
    return sorted(out)


def gate(cut):
    rng = np.random.default_rng(GATE_SEED)
    g = []
    for s, (how, n) in GATE.items():                 # fixed order: the rng sequence depends on it
        r = [x for x in cut if x[0] == s]
        if how == 'per_place':
            for p in sorted(set(x[2] for x in r)):
                q = [x for x in r if x[2] == p]
                g += [q[i] for i in rng.choice(len(q), n, replace=False)]
        elif how == 'every_second_place':
            for p in sorted(set(x[2] for x in r))[::2]:
                q = [x for x in r if x[2] == p]
                g += [q[i] for i in rng.choice(len(q), n, replace=False)]
        else:
            g += [r[i] for i in rng.choice(len(r), n, replace=False)]
    return g


def main(argc: int, *argv: str) -> int:
    if argc != 4:
        print(__doc__); return 2
    z = np.load(argv[1], allow_pickle=True)
    ds, pl, fn = (np.asarray(z[k]).astype(str) for k in ('ds', 'pl', 'fn'))
    rows = draw(ds, pl, fn)
    g = gate(x22_cut_photos(argv[2]))
    photos = [dict(set=s, place=str(p), id=f) for s, p, f, _ in rows]
    gates = [dict(set=s, place=p, id=f) for s, f, p in g]
    published = set(zip(ds.tolist(), fn.tolist()))
    assert len(photos) == 156 and len(gates) == 40, (len(photos), len(gates))
    assert len({(p['set'], p['id']) for p in photos}) == len(photos) and len({(p['set'], p['id']) for p in gates}) == 40
    assert all((p['set'], p['id']) in published for p in gates), 'a gate photo is not in the published list'
    src = {}
    for a in argv[1:3]:
        with open(a, 'rb') as f:
            src[os.path.basename(a)] = hashlib.sha256(f.read()).hexdigest()
    json.dump(dict(seed=SEED, gate_seed=GATE_SEED, sources=src, photos=photos, gate=gates), open(argv[3], 'w'), indent=1)
    from collections import Counter
    print('photos', len(photos), dict(Counter(p['set'] for p in photos)), 'gate', dict(Counter(p['set'] for p in gates)),
          'gate also in the main sample', sum((p['set'], p['id']) in {(q['set'], q['id']) for q in photos} for p in gates))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
