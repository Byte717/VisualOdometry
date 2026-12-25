"""M370.5, fourth part: the replicator's null (sim.py run(), copied line for line; its lib.py imported read-only) once more at B = 10,000, and the same
run with the source's place means (X29 read_cut + Ctx, Table 5 places) in place of lib.py's, to see whether data/places or the design differ.
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B v_null_rep.py   -> v_null_rep.out.json"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.abspath(os.path.join(HERE, '../../../../..'))
sys.path.insert(0, f'{HERE}/../../recompute/N3_54_56_S3_S5_6')
import lib  # noqa: E402  read-only
sys.path.insert(0, f'{RA}/experiments/X29_verdict_ledger/code')
import x29_ledger as L29  # noqa: E402  read-only

RUNS18 = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'unidepth_v2', 'moge2_vitl_normal', 'moge3', 'moge3_vitg', 'depth_pro',
          'depthpro2_b', 'depthpro2_s', 'moge2_vitb', 'moge2_vits', 'unidepth_v2_vitb', 'unidepth_v2_vits', 'unik3d_vitb', 'unik3d_vits']
SEVEN = lib.SEVEN


def run(A, M, P, cases, B, seed):
    rng = np.random.default_rng(seed); alarms = 0
    for k in range(cases):
        W = {s: rng.multinomial(P[s], np.full(P[s], 1/P[s]), size=B).astype(float) for s in SEVEN}; Mx = 0; Mr = 0
        for s in SEVEN:
            flip = rng.random(A[s].shape) < 0.5; Ax = np.where(flip, M[s], A[s]); Ar = np.where(flip, A[s], M[s]); Mx = Mx+(W[s]@Ax)/P[s]; Mr = Mr+(W[s]@Ar)/P[s]
        g = 100*(1-Mx/Mr); lo, hi = np.percentile(g, 2.5, axis=0), np.percentile(g, 97.5, axis=0); alarms += int(((lo > 0) | (hi < 0)).sum())
    return alarms/(cases*18)


def main(argc: int, *argv: str) -> int:
    b, z = lib.load_npz()
    A1 = {s: np.stack([b.sets[s].place_mean(np.abs(b.err[r][s])) for r in RUNS18], 1) for s in SEVEN}; M1 = {s: b.sets[s].place_mean(np.abs(b.err['moge2'][s]))[:, None]*np.ones((1, 18)) for s in SEVEN}
    P1 = {s: b.sets[s].P for s in SEVEN}
    e, ds, blk, fn = L29.read_cut(); ctx = L29.Ctx(ds, blk)

    def pm(x, s): Z = np.zeros(ctx.P[s]); np.add.at(Z, ctx.j[s], x[ctx.idx[s]]); return Z/ctx.n[s]
    A2 = {s: np.stack([pm(np.abs(e['cut', r, 'U']), s) for r in RUNS18], 1) for s in SEVEN}; M2 = {s: pm(np.abs(e['cut', 'moge2', 'U']), s)[:, None]*np.ones((1, 18)) for s in SEVEN}
    diff = {s: float(np.abs(np.sort(A1[s], 0)-np.sort(A2[s], 0)).max()) for s in SEVEN}
    out = dict(max_abs_diff_sorted_place_means=diff, set_means_lib={s: round(float(M1[s][:, 0].mean()), 5) for s in SEVEN}, set_means_src={s: round(float(M2[s][:, 0].mean()), 5) for s in SEVEN})
    out['replicator_lib_B10000_seed1300'] = 100*run(A1, M1, P1, 400, 10000, 1300); print(out, flush=True)
    out['source_places_B10000_seed1300'] = 100*run(A2, M2, ctx.P, 400, 10000, 1300); print(out, flush=True)
    print(json.dumps(out, indent=1)); json.dump(out, open(f'{HERE}/v_null_rep.out.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
