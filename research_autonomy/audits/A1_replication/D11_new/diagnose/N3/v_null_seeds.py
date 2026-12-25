"""M370.5, second part: the same source swap_pass with other sets of 10,000 place draws (X29's draw seed replaced; description only), and with an
independent coin per run and place (the replicator's reading) on the source's draws. Shows whether 7.72% vs ~8.5% is draw-set noise or the coin rule.
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B v_null_seeds.py   -> v_null_seeds.out.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.abspath(os.path.join(HERE, '../../../../..'))
sys.path.insert(0, f'{RA}/experiments/X29e_calibration/code')
import x29e_calib as XE  # noqa: E402  read-only

XE.CPU_LIMIT = 30*60


def main(argc: int, *argv: str) -> int:
    L29 = XE.L29; e, ds, blk, fn = L29.read_cut(); ctx = L29.Ctx(ds, blk); one = {s: 1. for s in XE.SEVEN}; out = {'source_draw_seed': XE.SEED}; S0 = XE.SEED
    for sd in (1, 2, 3, 4, 5, 6):
        XE.SEED = 7000+sd; r = []
        for start in (0, 400):
            rates, *_ = XE.swap_pass(ctx, e, blk, ds, 'U', 400, {'usual': one}, start=start); r.append(round(100*rates['usual'], 3))
        out[f'draw_seed_{7000+sd}'] = r; print(sd, r, flush=True)
    XE.SEED = S0
    v = [x for k, val in out.items() if k.startswith('draw_seed_') for x in val]; out['other_draw_sets_mean'] = round(float(np.mean(v)), 3); out['other_draw_sets_sd'] = round(float(np.std(v, ddof=1)), 3)
    # independent coin per run and place (replicator's reading), source draws, families 0-399 and 400-799
    mask0 = XE.XC.swap_mask
    for start in (0, 400):
        k = [0]

        def indep(i, blk_, ds_):
            g = np.random.default_rng([99, i, k[0]]); k[0] += 1; flip = np.zeros(len(ds_), bool)
            for s in XE.SEVEN: j = np.unique(blk_[ds_ == s], return_inverse=True)[1]; flip[ds_ == s] = (g.random(j.max()+1) < .5)[j]
            return flip
        # swap_pass calls swap_mask once per family; to give each run its own coin, call the original loop by hand
        dec = 0
        for i in range(start, start+400):
            X = []
            for m in XE.OTHER:
                f = indep(i, blk, ds); a, b = e['cut', m, 'U'], e['cut', XE.M2, 'U']; X += [np.abs(np.where(f, b, a)), np.abs(np.where(f, a, b))]
            M = ctx.setmeans(np.stack(X, 1), XE.SEED, False); S = np.mean([M[s] for s in XE.SEVEN], 0); G = 100*(1-S[:, 0::2]/S[:, 1::2]).T
            lo, hi = np.percentile(G[:, 1:], 2.5, axis=1), np.percentile(G[:, 1:], 97.5, axis=1); dec += int(((lo > 0) | (hi < 0)).sum())
        out[f'independent_coins_source_draws_{start}'] = round(100*dec/7200, 3); print('indep', start, out[f'independent_coins_source_draws_{start}'], flush=True)
    XE.XC.swap_mask = mask0
    print(json.dumps(out, indent=1)); json.dump(out, open(f'{HERE}/v_null_seeds.out.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
