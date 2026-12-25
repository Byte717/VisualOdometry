"""M309.2/.4/.5/.6/.7/.w3 and M315.4/.5 with the source's own functions (X29b x29b_sets.py, X29 x29_ledger.py, imported read-only; cut photos only).
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B v_sets.py   -> v_sets.out.json"""
import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.abspath(os.path.join(HERE, '../../../../..'))
sys.path.insert(0, f'{RA}/experiments/X29b_sets_as_unit/code')
import x29b_sets as X  # noqa: E402  read-only

L29, D = X.L29, X.D
T6 = X.T6


def g3(o): return [round(v, 2) for v in X.gain_q(o['ci'])]           # gain %, ln interval -> gain interval (point, lo, hi)


def arith(a, b):
    """The replicator's primary reading: mean of the seven per-set gains 100(1 - a_s/b_s), t interval, 6 df."""
    g = np.array([100*(1-a[s]/b[s]) for s in X.SEVEN]); m, sd = g.mean(), g.std(ddof=1); h = T6*sd/math.sqrt(7); return [round(float(m), 2), round(float(m-h), 2), round(float(m+h), 2)]


def main(argc: int, *argv: str) -> int:
    e, ds, blk, fn = L29.read_cut(); ctx = L29.Ctx(ds, blk); dt = X.Data(ctx, e, ds, blk); out = {}
    ps = lambda spec: dt.per_set(spec, 'cut')
    M2U, M2K = ps(('abs', X.M2, 'U')), ps(('abs', X.M2, 'K'))
    rows = {'M309.2 largest Depth Pro 2 over MoGe-2, U': (ps(('abs', X.DPH, 'U')), M2U), 'MetricAnything over MoGe-2, U': (ps(('abs', X.MA, 'U')), M2U),
            'M309.4 MoGe-2 + .0407 over MoGe-2, U': (ps(('const', 'U')), M2U), 'M309.5 MoGe-2 + .0407 over MoGe-2, K': (ps(('const', 'K')), M2K)}
    out['over_sets'] = {k: dict(source_log_ratio=g3(X.over_sets(a, b, X.SEVEN, T6)), arithmetic_mean_of_gains=arith(a, b)) for k, (a, b) in rows.items()}
    sp = X.size_pairs(dt, X.SIZE13, 'U'); dp = X.size_pairs(dt, X.DPH3, 'U')
    out['size_pairs_SIZE13_U'] = dict(decided=sum(x[2] == 'ahead' for x in sp), n=len(sp), pairs={f'{a}/{b}': [x[2], [round(v, 1) for v in x[5]]] for a, b, *_ in sp for x in [next(y for y in sp if y[0] == a and y[1] == b)]})
    out['size_pairs_DPH3_U'] = dict(decided=sum(x[2] == 'ahead' for x in dp), n=len(dp), pairs={f'{x[0]}/{x[1]}': [x[2], [round(v, 1) for v in x[5]]] for x in dp})
    out['size_pairs_all16_U_decided'] = out['size_pairs_SIZE13_U']['decided']+out['size_pairs_DPH3_U']['decided']

    def decided(pool, cam='U'):
        n = 0; which = []
        for a, b in itertools.combinations(pool, 2):
            o = X.over_sets(ps(('abs', a, cam)), ps(('abs', b, cam)), X.SEVEN, T6)
            if o['ci'][2] < 0 or o['ci'][1] > 0: n += 1; which.append(f'{a}/{b}')
        return dict(decided=n, pairs=len(list(itertools.combinations(pool, 2))), which=which)
    seven_newer = [m for m in X.FIXED8 if m != 'depth_pro']
    out['FIXED8'] = X.FIXED8; out['seven_newer_source'] = dict(models=seven_newer, U=decided(seven_newer), K=decided(seven_newer, 'K'))
    rep = ['depthpro2_h', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'unidepth_v2', 'moge3_vitg']
    out['seven_replicator_primary_log_reading'] = dict(models=rep, U=decided(rep))
    out['FIXED8_28_pairs_U'] = decided(X.FIXED8)

    # M315.4/.5: HAMMER signed error per published run with the true camera, places (scenes) equal, Table 5 places
    z = np.load(L29.NPZ); E = z['E']; runs = [str(r) for r in z['runs']]; h = ds == 'HAMMER'; P = np.unique(blk[h])
    had = {'metric3d_v2', 'metricanything_depthmap'}            # code/x4_constant.py HAD_CAMERA
    K = [r for r in runs if r.endswith('_withK')]+sorted(had)
    sig = {r: float(np.mean([E[h & (blk == p), runs.index(r)].mean() for p in P])) for r in K}
    out['HAMMER'] = dict(places=len(P), runs_withK_suffix=sum(r.endswith('_withK') for r in K), runs_true_camera=len(K), too_far=sum(v > 0 for v in sig.values()),
                         too_far_suffix_only=sum(v > 0 for r, v in sig.items() if r.endswith('_withK')), too_near={r: round(v, 3) for r, v in sig.items() if v <= 0},
                         middle=round(float(np.median(list(sig.values()))), 3), signed={r: round(v, 3) for r, v in sorted(sig.items())})
    print(json.dumps(out, indent=1)); json.dump(out, open(f'{HERE}/v_sets.out.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
