"""Independent projection arithmetic and endpoint consistency checks for the audit trail."""
from __future__ import annotations

from collections import Counter
import csv
import json
import math
import subprocess

import numpy as np

from .assets import HERE
from .cohort import RAW, readers
from .cache import CACHE, read, rows
from research_reset.data.interface import K_from_vector
from research_reset.training.adapters import lidar_to_depth


def projection():
    # Avoid BLAS GEMM: some arm64 NumPy builds emit false floating-point warnings.
    import pandas as pd
    ds = readers()['Argoverse2']
    n = mismatch = 0
    worst = 0.
    for i, r in enumerate(rows()):
        if r['dataset'] != ds.name:
            continue
        sc, info = r['scene'], r['info']
        intr, ego, poses = ds._calib(sc)
        c = intr.loc[info['cam']]
        k = K_from_vector([c.fx_px, c.fy_px, c.cx_px, c.cy_px])
        sweep = pd.read_feather(RAW/'av2'/sc/'lidar'/f"{info['lidar_ts']}.feather")
        xyz = sweep[['x', 'y', 'z']].values.astype(np.float64)
        a, b = poses(info['lidar_ts']), poses(info['cam_ts'])
        transform = np.linalg.solve(np.einsum('ij,jk->ik', b, ego[info['cam']]), a)
        pc = np.einsum('ij,nj->ni', transform[:3, :3], xyz)+transform[:3, 3]
        if not np.isfinite(pc).all():
            raise ValueError(i)
        h, w = int(c.height_px), int(c.width_px)
        raw, valid = lidar_to_depth(pc, k, (h, w))
        cached = read(CACHE/'label'/str(i))[0].numpy()
        nh, nw = cached.shape
        y, x = np.where(valid)
        z = np.full_like(cached, np.inf)
        np.minimum.at(z, (((y+.5)*nh/h).astype(int), ((x+.5)*nw/w).astype(int)), raw[y, x])
        mismatch += int((np.isfinite(cached) != np.isfinite(z)).sum())
        m = np.isfinite(z) & np.isfinite(cached)
        worst = max(worst, float(np.abs(z[m]-cached[m]).max()))
        n += 1
    print(json.dumps(dict(images=n, mask_mismatches=mismatch, max_z_difference_m=worst)))
    assert n == 144 and not mismatch and worst < 1e-4


def check(path):
    data = list(csv.DictReader((path/'per_image.csv').open()))
    final = json.loads((path/'endpoints.json').read_text())
    manifest = rows()
    dev = {i for i, r in enumerate(manifest) if r['subset'] == 'dev'}
    mask = {}
    for r in data:
        i = int(r['index'])
        assert i in dev and manifest[i]['scene'] == r['scene']
        assert 50 <= int(r['valid']) <= int(r['native_valid']) <= int(r['gt'])
        assert mask.setdefault(i, r['valid']) == r['valid']
        assert all(math.isfinite(float(r[k])) for k in ('raw', 'aligned', 'scale', 'coverage', 'native_raw'))
    for key in final:
        arm, seed, step = key.split(':')
        subset = [r for r in data if (r['arm'], r['seed'], r['step']) == (arm, seed, step)]
        assert len(subset) == len(dev) and {int(r['index']) for r in subset} == dev
    print(json.dumps(dict(n_rows=len(data), arms=len(final), dev=len(dev), counts=Counter(r['dataset'] for r in data))))


def main(argc: int, *argv: str) -> int:
    print(subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
    if argv[1] == 'projection':
        projection()
    else:
        check(HERE/argv[1])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
