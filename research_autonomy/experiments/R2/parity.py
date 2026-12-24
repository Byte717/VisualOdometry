"""Our per-image e against DIMED's -ln(metric_scale) on TUM-Ref. usage: python parity.py <dimed dir> <our results dir> <out.json>"""
import glob
import json
import sys
from pathlib import Path

import numpy as np


def main(argc, *argv):
    ref, ours, out = Path(argv[1])/'results/tum_ref', Path(argv[2]), {}
    for p in sorted(ours.glob('*.jsonl')):
        rows = [json.loads(x) for x in open(p)]; run = {'moge2_normal': 'moge2_vitl_normal'}.get(p.stem, p.stem)
        for reg in ('U', 'K'):
            q = glob.glob(str(ref/(run+('_withK' if reg == 'K' else ''))/'*.jsonl'))
            if not q:
                continue
            t = {r['filename']: r for r in map(json.loads, open(q[0]))}; m = [r for r in rows if r['reg'] == reg and r['id'] in t and 'e_med' in r]
            a = np.array([r['e_med'] for r in m]); b = np.array([-np.log(t[r['id']]['metric_scale']) for r in m]); d = np.abs(a-b)
            rel = np.array([r['rel'] for r in m]); rb = np.array([t[r['id']]['depth_metric']['rel'] for r in m])
            out[f'{p.stem}/{reg}'] = dict(n=len(m), n_ref=len(t), med_abs_diff=float(np.median(d)), p95=float(np.percentile(d, 95)), mean_diff=float((a-b).mean()), corr=float(np.corrcoef(a, b)[0, 1]), mae_ours=float(np.abs(a).mean()), mae_ref=float(np.abs(b).mean()), rel_ours=float(rel.mean()), rel_ref=float(rb.mean()), passed=bool(np.median(d) <= .01 and np.corrcoef(a, b)[0, 1] >= .99))
            print(f'{p.stem}/{reg:3s}', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[f'{p.stem}/{reg}'].items()})
    json.dump(out, open(argv[3], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
