"""M370.5, third part: the source's swap null (X29c masks, one coin per place shared by the 18 runs) but with a fresh set of 10,000 place draws in
every family (the replicator's draw rule), and the replicator's own sim.run (recompute/N3_54_56_S3_S5_6/sim.py, imported read-only) once more.
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B v_null_fresh.py   -> v_null_fresh.out.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.abspath(os.path.join(HERE, '../../../../..'))
sys.path.insert(0, f'{RA}/experiments/X29e_calibration/code')
import x29e_calib as XE  # noqa: E402  read-only


def main(argc: int, *argv: str) -> int:
    L29 = XE.L29; e, ds, blk, fn = L29.read_cut(); ctx = L29.Ctx(ds, blk); out = {}
    for start in (0, 400):
        dec = 0
        for i in range(start, start+400):
            flip = XE.XC.swap_mask(i, blk, ds); X = []
            for m in XE.OTHER:
                a, b = e['cut', m, 'U'], e['cut', XE.M2, 'U']; X += [np.abs(np.where(flip, b, a)), np.abs(np.where(flip, a, b))]
            X = np.stack(X, 1); S = 0
            for q, s in enumerate(XE.SEVEN):
                P = ctx.P[s]; W = np.random.default_rng([4242, i, q]).multinomial(P, np.full(P, 1/P), 10000).astype(float)
                Z = np.zeros((P, X.shape[1])); np.add.at(Z, ctx.j[s], X[ctx.idx[s]]); S = S+W@(Z/ctx.n[s][:, None])/P
            G = 100*(1-S[:, 0::2]/S[:, 1::2]).T; lo, hi = np.percentile(G, 2.5, axis=1), np.percentile(G, 97.5, axis=1); dec += int(((lo > 0) | (hi < 0)).sum())
        out[f'source_masks_fresh_draws_families_{start}'] = round(100*dec/7200, 3); print(start, out[f'source_masks_fresh_draws_families_{start}'], flush=True)
    print(json.dumps(out, indent=1)); json.dump(out, open(f'{HERE}/v_null_fresh.out.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
