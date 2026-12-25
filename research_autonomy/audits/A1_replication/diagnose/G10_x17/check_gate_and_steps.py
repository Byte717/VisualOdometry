"""Diagnosis A1/G10_x17: L609.2 (G2 gate source) and L611.11-14 (tokens, turn). Reads stored files only.
usage: python check_gate_and_steps.py <repo root>"""
import csv
import json
import sys

import numpy as np


def main(argc: int, *argv: str) -> int:
    R = argv[1]; RA = f'{R}/research_autonomy'
    rows = [json.loads(x) for x in open(f'{RA}/results/x17/records.jsonl')]
    ids = sorted({r['id'] for r in rows}); sc = {r['id']: r['scene'] for r in rows}
    v = {}
    for r in rows:
        for k in ('new', 'old', 'window'):
            if k in r: v[(r['cam'], r['setting'], k, r['id'])] = r[k]
    src = {f'kitti_{e["index"]:03d}': e['source'] for e in json.load(open(f'{R}/DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'))['domains']['kitti']['entries']}
    e020 = {}
    for r in map(json.loads, open(f'{R}/research_reset/experiments/E020_camera_consistency/records_moge2_vitl.jsonl')):
        if r['sample_id'] in src: e020 |= {(src[r['sample_id']], c): r['full_'+c]['log_scale'] for c in 'UK'}
    d001 = {}
    for r in csv.DictReader(open(f'{R}/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/D001_main/per_image.csv')):
        if r['domain'] == 'kitti' and r['model'] == 'A.vitl' and r['tokens'] == '1800':
            c = dict(unknown='U', known='K')[r['cam']]; k = src.get(f'kitti_{int(r["index"]):03d}')
            if k: d001[(k, c)] = float(r['log_ratio_median_of_medians'])
    print('L609.2: X17 A0 old score against stored old runs, |difference| over 40 photos')
    for name, st in (('E020 records_moge2_vitl.jsonl full_<cam>.log_scale (judge.py source; Table S6 uncut source)', e020), ('D001_main per_image.csv log_ratio_median_of_medians (replicator source)', d001)):
        for c in 'UK':
            a = np.array([abs(v[c, 'A0', 'old', i]-st[i, c]) for i in ids]); print(f'  {name}, cam {c}: n={len(a)} median {np.median(a):.6f} max {a.max():.6f} mean {a.mean():.6f}')
    for c in 'UK':
        a = np.array([abs(e020[i, c]-d001[i, c]) for i in ids]); print(f'  E020 vs D001_main, cam {c}: median {np.median(a):.6f} max {a.max():.6f}')
    # drives-equal means (point values) of single and four-way comparisons
    u = sorted(set(sc.values())); A = np.array([[sc[i] == d for i in ids] for d in u], float); A /= A.sum(1, keepdims=True)
    m = lambda x: float((A @ np.asarray(x)).mean())
    d = lambda c, a, b: np.array([v[c, b, 'new', i]-v[c, a, 'new', i] for i in ids])
    print('\nL611.11-14: drives equal, new score, point values')
    for c in 'UK':
        tok = [('W18', 'W36'), ('T18', 'T36'), ('C18', 'C36'), ('L18', 'L36')]; trn = [('W18', 'T18'), ('W36', 'T36'), ('C18', 'L18'), ('C36', 'L36')]
        print(f'  cam {c}: tokens single: ' + '; '.join(f'{b}-{a} {m(d(c, a, b)):+.4f}' for a, b in tok) + f'; mean of four {np.mean([m(d(c, a, b)) for a, b in tok]):+.4f}')
        print(f'  cam {c}: turn single: ' + '; '.join(f'{b}-{a} {m(d(c, a, b)):+.4f}' for a, b in trn) + f'; mean of four {np.mean([m(d(c, a, b)) for a, b in trn]):+.4f}')
        print(f'  cam {c}: chain sum check: A0 old->L36 new gap {m(np.array([v[c, "L36", "new", i]-v[c, "A0", "old", i] for i in ids])):+.4f}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
