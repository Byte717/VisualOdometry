"""Per-image rhoA of the measured lens on DIODE val indoor, scored only on valid pixels as UniK3D's
eval_3d does. Needs the official DIODE val split (val.tar.gz, MIT licence). Usage:
    python mask_check.py --unik3d /path/to/UniK3D --diode-val /path/to/extracted \
        --out-csv ../results/mask_check_per_image.csv --out-json ../results/mask_check_summary.json
where /path/to/extracted contains val/indoors/... ."""
import argparse
import csv
import glob
import json

import numpy as np
import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--unik3d', required=True)
    ap.add_argument('--diode-val', required=True)
    ap.add_argument('--out-csv', required=True)
    ap.add_argument('--out-json', required=True)
    a = ap.parse_args(list(argv[1:]))
    rho, _, _ = c.load_unik3d_rho(a.unik3d)
    gt_cam, _ = c.load_diode_indoor_camera(a.unik3d)
    gt_rays = c.rays(*gt_cam)
    lenses = {'measured': c.rays(*c.MEASURED_LENS, 512.0, 384.0), 'moge': c.rays(*c.MOGE_LENS, 512.0, 384.0)}
    files = sorted(glob.glob(a.diode_val.rstrip('/') + '/val/indoors/**/*_depth_mask.npy', recursive=True))
    # central ellipse covering 55% of the frame (description of spatial spread)
    u, v = np.meshgrid(np.arange(c.W) + 0.5, np.arange(c.H) + 0.5)
    rr = np.hypot((u - 512) / 512, (v - 384) / 384)
    ellipse = rr <= np.quantile(rr, 0.55)
    rows = []
    for f in files:
        mask_off = np.load(f, allow_pickle=False)
        depth = np.load(f.replace('_depth_mask.npy', '_depth.npy'), allow_pickle=False)
        depth = depth[..., 0] if depth.ndim == 3 else depth
        assert mask_off.shape == (c.H, c.W) and depth.shape == (c.H, c.W)
        gt_points = gt_rays * torch.from_numpy(depth.astype(np.float32))[None, None]  # Pinhole.reconstruct
        sets = {'S1': (mask_off > 0) & (depth > 0) & (depth < 25),   # official mask and UniK3D's 0-25 m range
                'S2': (depth > 0) & (depth < 25)}                    # UniK3D's range only
        row = {'image': f.split('/val/')[-1].replace('_depth_mask.npy', '')}
        for k, s in sets.items():
            row[f'{k}_valid_fraction'] = round(float(s.mean()), 5)
            row[f'{k}_share_in_central55'] = round(float((s & ellipse).sum() / max(1, s.sum())), 5)
            for name, pred in lenses.items():
                r = c.rho_eval3d(rho, gt_points, pred, s)
                row[f'{k}_rhoA_{name}'] = '' if r is None else round(r, 3)
        rows.append(row)
    with open(a.out_csv, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summ = {'images': len(rows), 'gt_camera': gt_cam}
    for k in ('S1', 'S2'):
        for name in lenses:
            vals = np.array([r[f'{k}_rhoA_{name}'] for r in rows if r[f'{k}_rhoA_{name}'] != ''], float)
            summ[f'{k}_{name}'] = {'mean': round(float(vals.mean()), 2), 'median': round(float(np.median(vals)), 2),
                                   'min': round(float(vals.min()), 2), 'max': round(float(vals.max()), 2),
                                   'n': int(vals.size), 'n_at_or_above_70.2': int((vals >= 70.2).sum())}
        summ[f'{k}_valid_fraction_mean'] = round(float(np.mean([r[f'{k}_valid_fraction'] for r in rows])), 4)
        summ[f'{k}_valid_fraction_min'] = round(float(np.min([r[f'{k}_valid_fraction'] for r in rows])), 4)
        summ[f'{k}_share_in_central55_mean'] = round(float(np.mean([r[f'{k}_share_in_central55'] for r in rows])), 4)
    json.dump(summ, open(a.out_json, 'w'), indent=1)
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
