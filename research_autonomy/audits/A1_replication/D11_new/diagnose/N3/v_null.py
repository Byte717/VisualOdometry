"""M370.5 (7.7%): the false-alarm share of single 95% intervals under the swap null, with the source's own function (X29e swap_pass, X29c swap_mask,
X29 draws; imported read-only), on the source's families 0-399 and on fresh families, to see the Monte Carlo spread of a 400-family estimate.
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B v_null.py   -> v_null.out.json"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.abspath(os.path.join(HERE, '../../../../..'))
sys.path.insert(0, f'{RA}/experiments/X29e_calibration/code')
import x29e_calib as XE  # noqa: E402  read-only

XE.CPU_LIMIT = 30*60


def main(argc: int, *argv: str) -> int:
    L29 = XE.L29; e, ds, blk, fn = L29.read_cut(); ctx = L29.Ctx(ds, blk); one = {s: 1. for s in XE.SEVEN}; out = {}; t0 = time.process_time()
    for start in (0, 400, 800, 1200):
        rates, _, per, _ = XE.swap_pass(ctx, e, blk, ds, 'U', 400, {'usual': one}, start=start)
        out[f'families_{start}_{start+399}'] = dict(rate_pct=round(100*rates['usual'], 3), decided_of_7200=int(round(rates['usual']*7200)))
        print(start, out[f'families_{start}_{start+399}'], round(time.process_time()-t0, 1), 's', flush=True)
    v = [x['rate_pct'] for x in out.values()]; out['mean_of_blocks'] = round(float(np.mean(v)), 3); out['sd_of_blocks'] = round(float(np.std(v, ddof=1)), 3)
    out['pooled_1600_families'] = round(float(np.mean(v)), 3); out['cpu_s'] = round(time.process_time()-t0, 1)
    print(json.dumps(out, indent=1)); json.dump(out, open(f'{HERE}/v_null.out.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
