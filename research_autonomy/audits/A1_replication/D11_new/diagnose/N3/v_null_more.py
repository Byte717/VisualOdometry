"""M370.5, fifth part: precision of both designs. (a) source swap_pass (shared coin per place, X29's fixed 10,000 draws) on 10 more blocks of 400 fresh
families (i = 2000 ... 5999); (b) the replicator's design (independent coin per run and place, fresh draws per case, B = 10,000) on 4 more seeds.
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B v_null_more.py   -> v_null_more.out.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.abspath(os.path.join(HERE, '../../../../..'))
sys.path.insert(0, f'{RA}/experiments/X29e_calibration/code')
sys.path.insert(0, HERE)
import x29e_calib as XE  # noqa: E402  read-only
import v_null_rep as VR  # noqa: E402  (run() copied from the replicator's sim.py)

XE.CPU_LIMIT = 60*60


def main(argc: int, *argv: str) -> int:
    L29 = XE.L29; e, ds, blk, fn = L29.read_cut(); ctx = L29.Ctx(ds, blk); one = {s: 1. for s in XE.SEVEN}; out = dict(source_blocks={}, replicator_seeds={})
    for start in range(2000, 6000, 400):
        rates, *_ = XE.swap_pass(ctx, e, blk, ds, 'U', 400, {'usual': one}, start=start); out['source_blocks'][start] = round(100*rates['usual'], 3); print('src', start, out['source_blocks'][start], flush=True)
    v = list(out['source_blocks'].values()); out['source_blocks_mean'] = round(float(np.mean(v)), 3); out['source_blocks_sd'] = round(float(np.std(v, ddof=1)), 3)

    def pm(x, s): Z = np.zeros(ctx.P[s]); np.add.at(Z, ctx.j[s], x[ctx.idx[s]]); return Z/ctx.n[s]
    A = {s: np.stack([pm(np.abs(e['cut', r, 'U']), s) for r in VR.RUNS18], 1) for s in XE.SEVEN}; M = {s: pm(np.abs(e['cut', 'moge2', 'U']), s)[:, None]*np.ones((1, 18)) for s in XE.SEVEN}
    for sd in (2101, 2102, 2103, 2104):
        out['replicator_seeds'][sd] = round(100*VR.run(A, M, ctx.P, 400, 10000, sd), 3); print('rep', sd, out['replicator_seeds'][sd], flush=True)
        json.dump(out, open(f'{HERE}/v_null_more.out.json', 'w'), indent=1)
    v = list(out['replicator_seeds'].values()); out['replicator_seeds_mean'] = round(float(np.mean(v)), 3); out['replicator_seeds_sd'] = round(float(np.std(v, ddof=1)), 3)
    print(json.dumps(out, indent=1)); json.dump(out, open(f'{HERE}/v_null_more.out.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
