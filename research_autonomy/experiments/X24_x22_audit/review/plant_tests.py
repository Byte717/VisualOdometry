"""Reviewer's planted tests of compare.judge on copies of X22's records (frame W, sampled photos). Prints statuses and marks only,
never an error value. usage: PYTHONDONTWRITEBYTECODE=1 python plant_tests.py <sample.json> <records.jsonl.gz>"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import compare  # noqa: E402


def run(name, x22, photos, change):
    mine = {k: dict(v) for k, v in x22.items()}
    change(mine)
    cells, marks, _ = compare.judge(mine, x22, photos)
    bad = {f'{k[0]}/{k[1]}/{k[2]}': v['status'] for k, v in cells.items() if v['status'] != 'same'}
    print(f'{name}\n   marks {marks}\n   cells not same {bad}')
    return cells, marks


def main(argc, *argv):
    photos = json.load(open(argv[1]))['photos']
    x22 = compare.load_x22(argv[2], photos)
    rng = np.random.default_rng(0)

    def add(pred, x):
        def f(mine):
            for k, r in mine.items():
                if pred(k):
                    r['e'] = float(r['e']) + x
        return f
    hammer_place = sorted({p['place'] for p in photos if p['set'] == 'HAMMER'})[0]
    in_place = {(p['set'], p['id']) for p in photos if p['set'] == 'HAMMER' and p['place'] == hammer_place}
    # 1. a fault on one set of the four 'other' sets (DDAD, 8 of 30 photos): Uni model with the true camera
    run('1. +.05 on DDAD only, unidepth_v2 K (RULES: a cell is one set -> DDAD cell should differ)', x22, photos,
        add(lambda k: k[0] == 'DDAD' and k[3] == 'unidepth_v2' and k[4] == 'K', .05))
    # 2. a fault on one HAMMER place of seven (10 of 70 photos), all models and cameras
    run(f'2. +.05 on one HAMMER place ({hammer_place}, 10 of 70 photos), every model and camera', x22, photos,
        add(lambda k: (k[0], k[1]) in in_place, .05))
    # 3. a fault on 40% of KITTI photos (drives in the first 40% of sorted order)
    kd = sorted({p['place'] for p in photos if p['set'] == 'KITTI'}); kd = set(kd[:11])
    kk = {(p['set'], p['id']) for p in photos if p['set'] == 'KITTI' and p['place'] in kd}
    run(f'3. +.10 on {len(kk)} of 56 KITTI photos (11 of 28 drives), every model and camera', x22, photos, add(lambda k: (k[0], k[1]) in kk, .10))
    # 4. a wrong join: X22's errors shuffled among photos within each set/model/camera ("mine" = true values, X22 = shuffled)
    def shuffle(mine):
        groups = {}
        for k in mine:
            groups.setdefault((k[0], k[3], k[4]), []).append(k)
        vals = {k: mine[k]['e'] for k in mine}
        for g, ks in groups.items():
            perm = rng.permutation(len(ks))
            for k, j in zip(ks, perm):
                mine[k]['e'] = vals[ks[j]]
    run('4. errors shuffled among photos inside each set/model/camera (a wrong photo join)', x22, photos, shuffle)
    # 5. U and K swapped for the Uni models (a wrong camera join)
    def swap(mine):
        for k in list(mine):
            if k[4] == 'U' and k[3] in ('unik3d', 'unidepth_v2'):
                kK = k[:4] + ('K',)
                mine[k]['e'], mine[kK]['e'] = mine[kK]['e'], mine[k]['e']
    run('5. U and K labels swapped for the Uni models', x22, photos, swap)
    # 6. one photo off by .021 (a single noisy photo)
    k0 = next(k for k in x22 if k[0] == 'HAMMER' and k[3] == 'moge2' and k[4] == 'U')
    run('6. one HAMMER photo, moge2 U, +.021', x22, photos, add(lambda k: k == k0, .021))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
