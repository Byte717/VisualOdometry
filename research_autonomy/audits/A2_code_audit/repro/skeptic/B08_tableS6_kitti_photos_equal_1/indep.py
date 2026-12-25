"""Skeptic, B08: independent recount of Table S6's last row (MoGe-2 with normals, mean signed error on the 40 KITTI photos),
photos equal vs drives equal, without importing same_photos.py or e28_without_diode.py. Reads the npz directly; drive = first path part of fn.
Read-only. usage: python indep.py"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RA = os.path.abspath(os.path.join(HERE, '../../../../..'))
REPO = os.path.dirname(RA)


def main(argc: int, *argv: str) -> int:
    z = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz')
    ds, fn, runs = z['ds'].astype(str), z['fn'].astype(str), z['runs'].astype(str)
    col = {r: j for j, r in enumerate(runs)}
    row = {(d, f): i for i, (d, f) in enumerate(zip(ds, fn))}
    man = json.load(open(f'{REPO}/DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'))['domains']['kitti']['entries']
    src = {f'kitti_{e["index"]:03d}': e['source'] for e in man}
    recs = [r for r in map(json.loads, open(f'{REPO}/research_reset/experiments/E020_camera_consistency/records_moge2_vitl.jsonl')) if r['domain'] == 'kitti']
    print(f'E020 KITTI records: {len(recs)}; in published file: {sum(("KITTI", src[r["sample_id"]]) in row for r in recs)}')
    f = [src[r['sample_id']] for r in recs]; drv = np.array([x.split('/')[0] for x in f])
    assert all(r['scene'] == d for r, d in zip(recs, drv))
    u, cnt = np.unique(drv, return_counts=True); print(f'drives {len(u)}; photos per drive, sorted: {sorted(cnt.tolist(), reverse=True)}')
    out = {}
    for c, suf in (('U', ''), ('K', '_withK')):
        e1 = np.array([z['E'][row['KITTI', x], col['moge2_vitl_normal'+suf]] for x in f])
        e2 = np.array([r['full_'+c]['log_scale'] for r in recs])
        dm = lambda x: np.mean([x[drv == v].mean() for v in u])
        out[c] = dict(cut_ph=e1.mean(), unc_ph=e2.mean(), cut_dr=dm(e1), unc_dr=dm(e2), med=np.median(e2-e1)); print(c, "6 digits drives equal cut", f"{dm(e1):+.10f}", "uncut", f"{dm(e2):+.6f}")
        o = out[c]
        print(f'{c}: photos equal  cut {o["cut_ph"]:+.4f} uncut {o["unc_ph"]:+.4f}  gap cut-uncut {o["cut_ph"]-o["unc_ph"]:+.4f}')
        print(f'{c}: drives equal  cut {o["cut_dr"]:+.4f} uncut {o["unc_dr"]:+.4f}  gap cut-uncut {o["cut_dr"]-o["unc_dr"]:+.4f}   median(uncut-cut) {o["med"]:+.4f}')
    print('\nTable S6 row printed:            -.182 | -.097 | -.001 | -.080')
    print(f'photos equal, 3 decimals:        {out["U"]["cut_ph"]:+.3f} | {out["U"]["unc_ph"]:+.3f} | {out["K"]["cut_ph"]:+.3f} | {out["K"]["unc_ph"]:+.3f}')
    print(f'drives equal, 3 decimals:        {out["U"]["cut_dr"]:+.3f} | {out["U"]["unc_dr"]:+.3f} | {out["K"]["cut_dr"]:+.3f} | {out["K"]["unc_dr"]:+.3f}')
    j = open(f'{RA}/experiments/X17_feeding_steps/judge.out.txt').read()
    for m in re.finditer(r'(camera unknown|true camera): mean signed error, old feeding ([+-][\d.]+), published feeding ([+-][\d.]+); gap ([+-][\d.]+)', j): print('X17 judge.out.txt:', m[0])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
