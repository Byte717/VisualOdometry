"""Verifier V2 (SMALL): W-route distortion recomputed independently (own merge code, exact E018 masks where they
exist). Read-only inputs, CPU, no GT."""
import csv, json, math
import numpy as np

EXP = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'
SCR = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/'
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/small_verify/'
FULL, UNIT, M, FLOOR = 304_368_640, 2049, 4096, 512
UNTIED = [0, 19, 20, 21, 22, 23]


def rows(p, **f):
    return [r for r in csv.DictReader(open(p)) if all(r[k] == v for k, v in f.items())]


def unpack(bits, m=M):
    return np.unpackbits(bits, axis=-1)[..., :m].astype(bool)


def merge(score, E, n, blocks):
    """own implementation: per block sort finite increments ascending (path-order proxy); global pick the n smallest
    inc/E_k, respecting the floor (paths have m - floor entries)."""
    cand = []
    for k in blocks:
        s = score[k]
        f = np.isfinite(s)
        inc = np.sort(s[f])
        cand.append(np.stack([inc / E[k], np.full(len(inc), k), inc], 1))
    c = np.concatenate(cand)
    idx = np.argsort(c[:, 0], kind='stable')[:n]
    sel = c[idx]
    nk = np.zeros(24, int)
    J = np.zeros(24)
    for k in blocks:
        mk = sel[:, 1] == k
        nk[k] = mk.sum()
        J[k] = sel[mk, 2].sum()
    return nk, J


def main(argc, *argv):
    out = {}
    z = np.load(SCR + 'harness/VOD-E018_wridge_plan/neuron_stats.npz')
    score = z['score_obs']
    E = np.array([float(r['energy']) for r in rows(EXP + 'VOD-E018_wridge_plan/obs_blocks.csv')])
    plan = np.load(EXP + 'VOD-E018_wridge_plan/plan.npz')
    names = [str(x) for x in plan['names']]
    keep = unpack(plan['mlp_keep_bits'][names.index('Wobs-global+ridge')])
    print('E018 Wobs-global keeps', keep.sum(1).tolist(), 'pruned total', int((~keep).sum()))
    J_exact = np.array([score[k][~keep[k]].sum() for k in range(24)])
    assert np.isfinite(J_exact).all()
    D_obs_exact = float((J_exact / E).sum())
    nk, J = merge(score, E, 40680, range(24))
    D_obs_approx = float((J / E).sum())
    print('D_obs at 221: exact-mask %.4f  sorted-merge %.4f  max keep diff %d' % (
        D_obs_exact, D_obs_approx, int(np.abs((M - nk) - keep.sum(1)).max())))
    rb = {}
    for p in ('Wobs-global+ridge', 'Wflap-uniform+ridge', 'Wobs-uniform+ridge', 'Wflap-global+ridge'):
        rr = rows(EXP + 'VOD-E018_wridge_plan/ridge_blocks.csv', plan=p)
        def g(key, rr=rr):
            a = np.zeros(24)
            for r in rr:
                a[int(r['block'])] = float(r[key])
            return a
        rb[p] = {k: float((g(k) / E).sum()) for k in ('insample_err', 'insample_ref', 'val_err', 'val_ref')}
        print(p, {k: round(v, 4) for k, v in rb[p].items()})
    out['D'] = rb
    og = rows(EXP + 'VOD-E018_wridge_plan/ridge_blocks.csv', plan='Wobs-global+ridge')
    ins = np.array([float(r['insample_err']) for r in sorted(og, key=lambda r: int(r['block']))])
    kr = rb['Wobs-global+ridge']['insample_err'] / D_obs_exact
    kr_approx = rb['Wobs-global+ridge']['insample_err'] / D_obs_approx
    print('ridge/OBS ratio: exact-mask %.4f ; with SMALL approx D_obs %.4f' % (kr, kr_approx))
    share_obs = (J_exact / E)[UNTIED].sum() / D_obs_exact
    share_ridge = (ins / E)[UNTIED].sum() / rb['Wobs-global+ridge']['insample_err']
    print('untied share of D at 221: OBS %.3f ridge-in-sample %.3f ; untied ridge D %.4f' % (
        share_obs, share_ridge, (ins / E)[UNTIED].sum()))
    print('per-block ridge/OBS untied:', {k: round(ins[k] / J_exact[k], 3) for k in UNTIED})
    out['kr'] = kr
    # six-plan tap / D (check 3)
    pl18 = {r['name']: r for r in csv.DictReader(open(EXP + 'VOD-E018_wridge_plan/plans.csv'))}
    pl14 = {r['name']: r for r in csv.DictReader(open(EXP + 'VOD-E014_harness_plan/plans.csv'))}
    rat = []
    for p in ('Wobs-global+ridge', 'Wobs-uniform+ridge', 'Wflap-uniform+ridge', 'Wflap-global+ridge'):
        rat.append(float(pl18[p]['rel_mean']) / rb[p]['insample_err'])
    for p14, p18 in (('Wflap-uniform+bc', 'Wflap-uniform+ridge'), ('Wflap-global+bc', 'Wflap-global+ridge')):
        rat.append(float(pl14[p14]['rel_mean']) / rb[p18]['insample_ref'])
    rat = np.array(rat)
    print('tap rel_mean / D (6 plans):', np.round(rat, 4), 'mean %.4f CV %.3f' % (rat.mean(), rat.std(ddof=1) / rat.mean()))
    # also check with held-out D
    ratv = []
    for p in ('Wobs-global+ridge', 'Wobs-uniform+ridge', 'Wflap-uniform+ridge', 'Wflap-global+ridge'):
        ratv.append(float(pl18[p]['rel_mean']) / rb[p]['val_err'])
    for p14, p18 in (('Wflap-uniform+bc', 'Wflap-uniform+ridge'), ('Wflap-global+bc', 'Wflap-global+ridge')):
        ratv.append(float(pl14[p14]['rel_mean']) / rb[p18]['val_ref'])
    ratv = np.array(ratv)
    print('tap rel_mean / D_val (6 plans):', np.round(ratv, 4), 'CV %.3f' % (ratv.std(ddof=1) / ratv.mean()))
    # curve
    curve = []
    for P in (221_015_320, 210_000_000, 200_000_000, 190_000_000, 180_000_000, 170_000_000, 160_000_000,
              150_000_000, 140_000_000):
        N = math.ceil((FULL - P) / UNIT)
        nk, J = merge(score, E, N, range(24))
        Dr = kr * (J / E).sum()
        kp = M - nk
        curve.append(dict(P=P, N=N, trunk=FULL - N * UNIT, D_ridge=Dr, keep_mean=float(kp.mean()), keep_min=int(kp.min()),
                          n_floor=int((kp == FLOOR).sum())))
        print('P %.1fM N %d D_ridge %.4f keep mean %.0f min %d floor %d' % (P / 1e6, N, Dr, kp.mean(), kp.min(),
                                                                           (kp == FLOOR).sum()))
    out['curve'] = curve
    # crossing with D_bc (in-sample) and held-out
    Dbc, Dbcv = rb['Wflap-uniform+ridge']['insample_ref'], rb['Wflap-uniform+ridge']['val_ref']
    hv = rb['Wobs-global+ridge']['val_err'] / D_obs_exact
    for lab, target, fac in (('in-sample', Dbc, kr), ('held-out', Dbcv, hv)):
        lo, hi = 40680, 86016
        while hi - lo > 1:
            mid = (lo + hi) // 2
            nk, J = merge(score, E, mid, range(24))
            if fac * (J / E).sum() < target:
                lo = mid
            else:
                hi = mid
        print('%s: D reaches D_bc %.4f at N %d, trunk %d (val factor %.4f)' % (lab, target, hi, FULL - hi * UNIT, fac))
    # untied-only points
    for lab, Nu, blocks in (('B0 floor', 3584, [0]), ('H200 W part', 12416, UNTIED), ('H180 W part', 18176, UNTIED),
                            ('Wu5', 12416, [0, 19, 20, 21, 22]), ('Nu 4000', 4000, UNTIED), ('Nu 8000', 8000, UNTIED),
                            ('Nu 16000', 16000, UNTIED), ('Nu 20000', 20000, UNTIED), ('all floor', 21504, UNTIED)):
        nk, J = merge(score, E, Nu, blocks)
        Du = kr * (J / E).sum()
        Du_blockratio = sum(J[k] / E[k] * (ins[k] / J_exact[k]) for k in blocks)
        print('%-12s Nu %5d params %10d D_u %.4f (per-block ridge/OBS ratios: %.4f) keeps %s' % (
            lab, Nu, Nu * UNIT, Du, Du_blockratio, (M - nk)[blocks].tolist()))
    # marginal dD_u/dP at 12,416
    a = kr * (merge(score, E, 12416 - 256, UNTIED)[1] / E).sum()
    b = kr * (merge(score, E, 12416 + 256, UNTIED)[1] / E).sum()
    print('dD_u/dP at Nu 12,416: %.5f per M' % ((b - a) / (512 * UNIT / 1e6)))
    a = kr * (merge(score, E, 50937 - 256, range(24))[1] / E).sum()
    b = kr * (merge(score, E, 50937 + 256, range(24))[1] / E).sum()
    print('dD/dP at W200: %.5f per M' % ((b - a) / (512 * UNIT / 1e6)))
    json.dump(out, open(OUT + 'v2_w_route.json', 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
