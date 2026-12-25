"""Draws the fixed random sample. Reads index files only (names of photos), never a photo or a depth map.
usage: python sample.py <data dir> <out dir>      writes <out dir>/key.json (which photo has which planted fault; not for the readers) and prints counts
       python sample.py names <data dir> <set>    prints ids that the sample leaves out, for building and testing
Rule: places as the paper counts them (place() of code/paper_numbers.py). Places and photos are put in the order of sha256(SEED:set:name). The first REAL[set] places give one photo each, drawn as it is.
The next four places give one photo each with a planted fault; where a set has no places left, the next photo of its first places. Locked ETH3D scenes are left out by name before a file is opened."""
import hashlib
import json
import os
import re
import sys

SEED = 'old-truth:1'; LOCKED = 'delivery_area', 'pipes', 'terrace'
DIRS = {'NYUv2': 'mb/NYUv2', 'KITTI': 'mb/KITTI', 'ETH3D': 'mb/ETH3D', 'iBims-1': 'mb/iBims-1', 'DDAD': 'mb/DDAD', 'DIODE': 'mb/DIODE', 'HAMMER': 'mb/HAMMER', 'ZEDD': 'g1/zedd', 'RELLIS-3D': 'g1/rellis', 'FIORD': 'g1/fiord'}
REAL = {s: 5 for s in DIRS} | {'KITTI': 13, 'DDAD': 13, 'RELLIS-3D': 13, 'ETH3D': 10, 'HAMMER': 7, 'FIORD': 4}; PLANTS = 4          # 13 on the road sets, where a small misfit counts; ETH3D, HAMMER, FIORD: all places
MADE = [('room', None), ('street', None)]*4+[('room', dict(kind='turn', times=1)), ('street', dict(kind='turn', times=1))]          # made-up pictures: 8 with exact truth, 2 with a fault


def h(*a):
    return hashlib.sha256(':'.join(map(str, (SEED,)+a)).encode()).hexdigest()


def place(s, r):
    """The same as place() in code/paper_numbers.py; for the three later sets the scene of the index."""
    p = r['id'].split('/'); return p[0] if s in ('KITTI', 'ETH3D') else '/'.join(p[1:4]) if s == 'DIODE' else re.match(r'scene\d+', p[0])[0] if s == 'HAMMER' else str(int(re.findall(r'\d+', r['id'])[-1])//8) if s == 'NYUv2' else str(int(p[1])//80) if s == 'DDAD' else r['scene']


def index(data, s):
    R = [json.loads(x) for x in open(f'{data}/{DIRS[s]}/index.jsonl')]; return [r for r in R if s != 'ETH3D' or r['id'].split('/')[0] not in LOCKED]


def choose(R, s):
    """-> list of (row, place, role); role 'real' or 'plant'."""
    P = {}; [P.setdefault(place(s, r), []).append(r) for r in R]; O = sorted(P, key=lambda p: h(s, 'place', p)); [P[p].sort(key=lambda r: h(s, 'photo', r['id'])) for p in O]; n = min(REAL[s], len(O))
    real = [(P[p][0], p, 'real') for p in O[:n]]; rest = [(P[p][0], p, 'plant') for p in O[n:n+PLANTS]]; k = 1
    while len(rest) < PLANTS:
        rest += [(P[p][k], p, 'plant') for p in O if len(P[p]) > k][:PLANTS-len(rest)]; k += 1
    return real+rest


def left_out(data, s, one_per_place=False):
    """Rows that the sample does not touch. one_per_place: the first of each place, places in hash order."""
    R = index(data, s); used = {r['id'] for r, _, _ in choose(R, s)}; Q = sorted((r for r in R if r['id'] not in used), key=lambda r: h(s, 'free', r['id']))
    if one_per_place:
        seen = set(); Q = [r for r in Q if not (place(s, r) in seen or seen.add(place(s, r)))]
    return Q


def faults(s):
    """Four planted faults of a set in random order: kind (turn = all points move alike; shift = near points move more), size (1 or 2 times the size of point 1), direction (degrees, 90 = down, 270 = up: the hard direction for laser rings, and the one that moves the truth). Each kind and each size goes once up and once down, so a misfit of the set's own cannot help or hide all four."""
    F = [('turn', 1), ('turn', 2), ('shift', 1), ('shift', 2)]; F.sort(key=lambda f: h(s, 'fault', *f)); a = int(h(s, 'direction'), 16) % 2; return [dict(kind=k, times=t, direction=(90, 270)[(a+(k == 'shift')+(t == 2)) % 2]) for k, t in F]


def make(data):
    K = []
    for s in DIRS:
        F = iter(faults(s))
        for r, p, role in choose(index(data, s), s):
            K.append(dict(set=s, id=r['id'], npz=f"{DIRS[s]}/{r['npz']}", place=p, role=role, fault=next(F) if role == 'plant' else None))
    for i, (k, f) in enumerate(MADE):
        K.append(dict(set='made-up', id=f'{k}_{i}', npz=None, place=f'{k}_{i}', role='plant' if f else 'real', fault=f and dict(f, direction=(90, 270)[int(h('made', i), 16) % 2])))
    for q in (1, 2):                                              # every reader has a random order and numbers of their own
        for n, k in enumerate(sorted(K, key=lambda k: h('reader', q, k['set'], k['id'])), 1):
            k[f'r{q}'] = f'{n:03d}'
    return K


def main(argc, *argv):
    if argv[1] == 'names':
        [print(r['id']) for r in left_out(argv[2], argv[3], True)[:20]]; return 0
    K = make(argv[1]); assert len({(k['set'], k['id']) for k in K}) == len(K) and not any(x in k['id'] for k in K for x in LOCKED if k['set'] == 'ETH3D')
    os.makedirs(argv[2], exist_ok=True); json.dump(K, open(f'{argv[2]}/key.json', 'w'), indent=1); print({s: (sum(k['set'] == s and k['role'] == 'real' for k in K), sum(k['set'] == s and k['role'] == 'plant' for k in K)) for s in [*DIRS, 'made-up']}, 'drawings per reader', len(K), 'sha256', hashlib.sha256(open(f'{argv[2]}/key.json', 'rb').read()).hexdigest())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
