"""X33 indoor photos, fixed before any number (RULES.md section 4).
64 NYUv2 photos, one from each of 64 places drawn at random from the 157 places of the project's convention
(place = NYUv2 photo number // 8, as in X18's RULES and Table 5). NYUv2 is exposed: this is a development use.
Only the identity fields (set, place, file) of the shared photo list are read; its error columns are not.
usage: python sample_nyu.py <errors_44runs.npz> <out sample_nyu.json>"""
import hashlib
import json

import numpy as np

SEED = 20261225
N = 64


def main(argc: int, *argv: str) -> int:
    src, dst = argv[1], argv[2]
    z = np.load(src, allow_pickle=True)
    ds, fn = z['ds'], z['fn']
    ids = sorted(fn[ds == 'NYUv2'].tolist())
    assert len(ids) == 654 and all(len(i) == 5 and i.isdigit() for i in ids)
    groups = {}
    for i in ids:
        groups.setdefault(int(i)//8, []).append(i)
    keys = sorted(groups)
    assert len(keys) == 157, len(keys)
    rng = np.random.default_rng([SEED, 33])
    pick = sorted(rng.choice(len(keys), N, replace=False).tolist())
    out = []
    for k in pick:
        g = groups[keys[k]]
        out.append(dict(set='NYUv2', place=str(keys[k]), id=g[int(rng.integers(len(g)))]))
    assert len({p['place'] for p in out}) == N and len({p['id'] for p in out}) == N
    res = dict(seed=[SEED, 33], rule='place = NYUv2 photo number // 8 (X18); 64 places drawn without replacement, one photo each',
               source=dict(file='research_autonomy/results/dimed_errors/errors_44runs.npz',
                           sha256=hashlib.sha256(open(src, 'rb').read()).hexdigest(), fields_read=['ds', 'fn']),
               n_places_total=len(keys), indoor=out)
    with open(dst, 'w') as f:
        json.dump(res, f, indent=1)
    print(f'indoor {len(out)} photos / {len(out)} places of {len(keys)}')
    print('sha256', hashlib.sha256(open(dst, 'rb').read()).hexdigest())
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
