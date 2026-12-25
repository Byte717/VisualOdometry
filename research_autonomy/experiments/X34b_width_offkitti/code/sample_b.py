"""X34b photos, fixed before any number (RULES.md section 2).
Test: the six exposed sets other than KITTI, whole photos as in X22 (code/x22/list.json; DIODE from the shared photo list, which X22 did
not run), at most 200 photos per set spread over places as evenly as possible, after reserving a few places for the mixed dev pool.
Mixed dev pool (description arm only): 16 of X34's 64 KITTI calibration photos + 16 NYUv2 (16 reserved places, 1 each) + 16 DIODE
(2 indoor + 2 outdoor reserved places, 4 each) + 16 DDAD (8 reserved places, 2 each). Reserved places are not in the test.
usage: python sample_b.py <x22 list.json> <errors_44runs.npz> <X34 sample.json> <out sample_b.json>"""
import hashlib
import json

import numpy as np

SEED, K_MAX = 20261226, 200
RESERVE = dict(NYUv2=(16, 1), DDAD=(8, 2))           # (places, photos per place)


def spread(rng, by_place, k):
    """k photos over the places as evenly as possible (round-robin over places in seeded order; seeded photo order inside a place)."""
    places = sorted(by_place); order = [places[i] for i in rng.permutation(len(places))]
    pools = {p: [by_place[p][i] for i in rng.permutation(len(by_place[p]))] for p in places}
    out, r = [], 0
    while len(out) < k and any(len(pools[p]) > r for p in order):
        for p in order:
            if len(out) < k and len(pools[p]) > r:
                out.append((pools[p][r], p))
        r += 1
    return sorted(out)


def main(argc: int, *argv: str) -> int:
    lst, npz, x34s, dst = argv[1:5]
    L = json.load(open(lst)); z = np.load(npz, allow_pickle=True); m = z['ds'] == 'DIODE'
    sets = {s: [tuple(v) for v in L[s]] for s in ('NYUv2', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER')}
    sets['DIODE'] = sorted(zip(z['fn'][m].tolist(), z['pl'][m].tolist()))
    rng = np.random.default_rng(SEED); test, dev = {}, []
    for s in ('NYUv2', 'ETH3D', 'iBims-1', 'DDAD', 'HAMMER', 'DIODE'):       # one stream, in this order
        by = {}
        for f, p in sets[s]:
            by.setdefault(p, []).append(f)
        reserved = []
        if s in RESERVE:
            n, per = RESERVE[s]; cand = sorted(p for p in by if len(by[p]) >= per); reserved = sorted(rng.choice(cand, n, replace=False).tolist())
        elif s == 'DIODE':
            for kind in ('indoors', 'outdoor'):
                cand = sorted(p for p in by if p.startswith(kind) and len(by[p]) >= 4); reserved += sorted(rng.choice(cand, 2, replace=False).tolist())
        for p in reserved:
            per = 4 if s == 'DIODE' else RESERVE[s][1]
            dev += [dict(set=s, place=p, id=by[p][i]) for i in sorted(rng.choice(len(by[p]), per, replace=False).tolist())]
        rest = {p: v for p, v in by.items() if p not in reserved}
        test[s] = [dict(set=s, id=f, place=p) for f, p in spread(rng, rest, K_MAX)]
    cal = json.load(open(x34s))['calibration']
    dev = [dict(c, set='KITTI') for c in [cal[i] for i in sorted(rng.choice(len(cal), 16, replace=False).tolist())]] + dev
    assert len(dev) == 64 and not ({(d['set'], d['place']) for d in dev} & {(t['set'], t['place']) for v in test.values() for t in v})
    out = dict(seed=SEED, k_max=K_MAX, sources=dict(x22_list=hashlib.sha256(open(lst, 'rb').read()).hexdigest(),
               shared_list=hashlib.sha256(open(npz, 'rb').read()).hexdigest(), x34_sample=hashlib.sha256(open(x34s, 'rb').read()).hexdigest()),
               test=test, dev_pool=dev)
    with open(dst, 'w') as f:
        json.dump(out, f, indent=1)
    for s, v in test.items():
        print(s, len(v), 'photos', len({t['place'] for t in v}), 'places')
    print('dev pool', len(dev), {s: sum(d['set'] == s for d in dev) for s in ('KITTI', 'NYUv2', 'DIODE', 'DDAD')})
    print('sha256', hashlib.sha256(open(dst, 'rb').read()).hexdigest())
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
