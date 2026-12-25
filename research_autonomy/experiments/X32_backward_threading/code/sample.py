"""X32 photos, fixed before any number (RULES.md section 2).
Calibration: 64 photos from the 7 KITTI drives not recorded on 2011-09-26 (the development split).
Held-out: 200 photos from the 21 drives recorded on 2011-09-26 (other drives and another day).
Only the identity fields (set, place, file) of the shared photo list are read; its error columns are not.
usage: python sample.py <errors_44runs.npz> <out sample.json>"""
import hashlib
import json

import numpy as np

SEED = 20261225
N_CAL, N_HELD = 64, 200


def per_place(rng, places, files_of, total):
    """total photos spread over places: floor(total/len) each, one more for a seeded choice of places; files drawn without replacement."""
    base, extra = divmod(total, len(places))
    plus = set(rng.choice(len(places), extra, replace=False).tolist()) if extra else set()
    out = []
    for k, p in enumerate(places):
        fs = files_of(p)
        n = base + (k in plus)
        assert len(fs) >= n, (p, len(fs), n)
        out += [dict(set='KITTI', place=p, id=fs[i]) for i in sorted(rng.choice(len(fs), n, replace=False).tolist())]
    return out


def main(argc: int, *argv: str) -> int:
    src, dst = argv[1], argv[2]
    z = np.load(src, allow_pickle=True)
    ds, pl, fn = z['ds'], z['pl'], z['fn']
    m = ds == 'KITTI'
    places = sorted(set(pl[m].tolist()))
    held_pl = [p for p in places if p.startswith('2011_09_26_')]
    cal_pl = [p for p in places if not p.startswith('2011_09_26_')]
    files_of = lambda p: sorted(fn[m & (pl == p)].tolist())
    rng = np.random.default_rng(SEED)              # one stream, calibration first: the order is fixed
    cal = per_place(rng, cal_pl, files_of, N_CAL)
    held = per_place(rng, held_pl, files_of, N_HELD)
    assert not {p['place'] for p in cal} & {p['place'] for p in held}
    assert len(cal) == N_CAL and len(held) == N_HELD and len({p['id'] for p in cal + held}) == N_CAL + N_HELD
    out = dict(seed=SEED, source=dict(file='research_autonomy/results/dimed_errors/errors_44runs.npz',
               sha256=hashlib.sha256(open(src, 'rb').read()).hexdigest(), fields_read=['ds', 'pl', 'fn']),
               calibration_places=cal_pl, held_out_places=held_pl, calibration=cal, held_out=held)
    with open(dst, 'w') as f:
        json.dump(out, f, indent=1)
    print(f'calibration {len(cal)} photos / {len(cal_pl)} drives; held-out {len(held)} photos / {len(held_pl)} drives')
    print('sha256', hashlib.sha256(open(dst, 'rb').read()).hexdigest())
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
