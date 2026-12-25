"""My own marks (same rules as recount.py) on copies of X22's W records with RULES' eight plants.
Checks that the recount's mark logic gives the marks RULES expects. No GPU, no compare.py."""
import copy
import gzip
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
X24 = os.path.dirname(HERE)
RA = os.path.abspath(os.path.join(X24, '..', '..'))
MODELS = ['moge2', 'metricanything_pointmap', 'foundationgeo', 'unik3d', 'unidepth_v2']
MOGE_LIKE = {'moge2', 'metricanything_pointmap', 'foundationgeo'}
SETS = ['HAMMER', 'KITTI', 'NYUv2', 'ETH3D', 'iBims-1', 'DDAD']
GROUPS = {'HAMMER': ['HAMMER'], 'KITTI': ['KITTI'], 'other4': ['NYUv2', 'ETH3D', 'iBims-1', 'DDAD']}


def marks(photos, mine, x22):
    st = {}
    for s in SETS:
        for m in MODELS:
            for c in 'UK':
                ad, eq = [], True
                for p in photos:
                    if p['set'] != s:
                        continue
                    k = (s, p['id'], m, c)
                    a, b = mine[k], x22[k]
                    ad.append(abs(a['e'] - b['e']))
                    eq &= a['n_truth'] == b['n_truth'] and list(a['fed']) == list(b['fed'])
                    if m in MOGE_LIKE:
                        eq &= a['tokens'] == b['tokens']
                ad = np.array(ad)
                mid, over = float(np.median(ad)), int((ad > 0.02).sum())
                if mid <= 0.002 and ad.max() <= 0.02 and eq:
                    st[(s, m, c)] = 'same'
                elif mid > 0.01 or over >= 2 or not eq:
                    st[(s, m, c)] = 'differs'
                else:
                    st[(s, m, c)] = 'close'
    out = {}
    for g, sets in GROUPS.items():
        v = [x for k, x in st.items() if k[0] in sets]
        out[g] = 'NOT' if 'differs' in v else ('REPRODUCED' if all(x == 'same' for x in v) else 'CLOSE')
    return out


def main(argc: int, *argv: str) -> int:
    photos = json.load(open(os.path.join(X24, 'sample.json')))['photos']
    want = {(p['set'], p['id']) for p in photos}
    x22 = {}
    with gzip.open(os.path.join(RA, 'results', 'x22', 'records.jsonl.gz'), 'rt') as f:
        for line in f:
            r = json.loads(line)
            if r['frame'] == 'W' and r['cam'] in 'UK' and (r['set'], r['id']) in want:
                x22[(r['set'], r['id'], r['model'], r['cam'])] = r

    def plant(fn):
        mine = copy.deepcopy(x22)
        fn(mine)
        return marks(photos, mine, x22)

    def add(sel, dv):
        def f(mine):
            for k, r in mine.items():
                if sel(k):
                    r['e'] += dv
        return f

    def kitti_shift(mine):
        ids = [p['id'] for p in photos if p['set'] == 'KITTI']
        for m in MODELS:
            for c in 'UK':
                es = [x22[('KITTI', i, m, c)]['e'] for i in ids]
                for j, i in enumerate(ids):
                    mine[('KITTI', i, m, c)]['e'] = es[(j + 1) % len(ids)]

    def swap_uni(mine):
        for (s, i, m, c), r in list(mine.items()):
            if m in ('unik3d', 'unidepth_v2') and c == 'U':
                u, k = x22[(s, i, m, 'U')]['e'], x22[(s, i, m, 'K')]['e']
                mine[(s, i, m, 'U')]['e'], mine[(s, i, m, 'K')]['e'] = k, u

    place_of = {(p['set'], p['id']): p['place'] for p in photos}
    tests = [
        ('no plant', lambda m: None, lambda o: all(v == 'REPRODUCED' for v in o.values())),
        ('+.05 HAMMER moge2 K', add(lambda k: k[0] == 'HAMMER' and k[2] == 'moge2' and k[3] == 'K', .05),
         lambda o: o['HAMMER'] == 'NOT' and o['KITTI'] == o['other4'] == 'REPRODUCED'),
        ('+.005 KITTI unik3d U', add(lambda k: k[0] == 'KITTI' and k[2] == 'unik3d' and k[3] == 'U', .005),
         lambda o: o['KITTI'] == 'CLOSE' and o['HAMMER'] == o['other4'] == 'REPRODUCED'),
        ('+.05 DDAD unidepth_v2 K', add(lambda k: k[0] == 'DDAD' and k[2] == 'unidepth_v2' and k[3] == 'K', .05),
         lambda o: o['other4'] == 'NOT' and o['HAMMER'] == o['KITTI'] == 'REPRODUCED'),
        ('+.05 HAMMER scene10 all', add(lambda k: k[0] == 'HAMMER' and place_of[(k[0], k[1])] == 'scene10', .05),
         lambda o: o['HAMMER'] == 'NOT'),
        ('+.005 DDAD unidepth_v2 K', add(lambda k: k[0] == 'DDAD' and k[2] == 'unidepth_v2' and k[3] == 'K', .005),
         lambda o: o['other4'] == 'CLOSE'),
        ('KITTI joined to next photo', kitti_shift, lambda o: o['KITTI'] != 'REPRODUCED' and o['HAMMER'] == o['other4'] == 'REPRODUCED'),
        ('U/K swapped for Uni', swap_uni, lambda o: o['HAMMER'] != 'REPRODUCED' and o['KITTI'] != 'REPRODUCED'),
    ]
    allok = True
    for name, fn, expect in tests:
        o = plant(fn)
        ok = expect(o)
        allok &= ok
        print('%-30s %s %s' % (name, o, 'PASS' if ok else 'FAIL'))
    print('my G3', 'PASS' if allok else 'FAIL')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
