"""SMALL line: W-route distortion curves (read-only inputs; CPU; no GT)."""
import csv, json, math
import numpy as np

EXP = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'
SCR = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/'
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/small/'
FULL = 304_368_640
UNIT = 2049
M = 4096
MINKEEP = 512


def rows(path, **flt):
    return [r for r in csv.DictReader(open(path)) if all(r[k] == v for k, v in flt.items())]


def obs_global(score, E, n_total, eligible=range(24)):
    """global merge of per-block paths; path order approximated by ascending increment within block."""
    keys = []
    for k in eligible:
        s = score[k]
        fin = np.isfinite(s)
        idx = np.where(fin)[0]
        order = idx[np.argsort(s[idx], kind='stable')]
        keys.append((k, order, s[order]))
    # merge by increment / E_k
    allv = np.concatenate([inc / E[k] for k, order, inc in keys])
    allk = np.concatenate([np.full(len(order), k) for k, order, inc in keys])
    allpos = np.concatenate([np.arange(len(order)) for k, order, inc in keys])
    o = np.lexsort((allpos, allk, allv))[:n_total]
    n_k = np.bincount(allk[o], minlength=24)
    J = np.zeros(24)
    for k, order, inc in keys:
        J[k] = inc[:n_k[k]].sum()
    return n_k, J


def main(argc, *argv):
    z = np.load(SCR + 'harness/VOD-E018_wridge_plan/neuron_stats.npz')
    score = z['score_obs']; flap = z['score_flap']
    ob = rows(EXP + 'VOD-E018_wridge_plan/obs_blocks.csv')
    E = np.array([float(r['energy']) for r in ob])
    print('block energy E_k', np.round(E, 2))
    print('monotone-in-path check: fraction finite', np.isfinite(score).mean())
    keep_true = np.array([int(r['mlp_keep']) for r in rows(EXP + 'VOD-E018_wridge_plan/block_keep.csv', name='Wobs-global+ridge')])
    n_k, Jobs = obs_global(score, E, 40680)
    print('reconstructed keeps', M - n_k)
    print('true keeps         ', keep_true, 'max abs diff', np.abs(M - n_k - keep_true).max())
    rb = {}
    for plan in ('Wobs-global+ridge', 'Wflap-uniform+ridge', 'Wobs-uniform+ridge', 'Wflap-global+ridge'):
        rr = rows(EXP + 'VOD-E018_wridge_plan/ridge_blocks.csv', plan=plan)
        ins = np.zeros(24); ref = np.zeros(24); val = np.zeros(24); vref = np.zeros(24)
        for r in rr:
            k = int(r['block']); ins[k] = float(r['insample_err']); ref[k] = float(r['insample_ref'])
            val[k] = float(r['val_err']); vref[k] = float(r['val_ref'])
        rb[plan] = dict(ins=ins, ref=ref, val=val, vref=vref)
        print(plan, 'D_ridge_in=%.4f D_bc_in=%.4f D_ridge_val=%.4f D_bc_val=%.4f  sum(E-normalised)' % (
            (ins / E).sum(), (ref / E).sum(), (val / E).sum(), (vref / E).sum()))
        print('   unnormalised: ridge_in %.3f bc_in %.3f' % (ins.sum(), ref.sum()))
    og = rb['Wobs-global+ridge']
    ratio = og['ins'] / np.maximum(Jobs, 1e-30)
    print('ridge_in / J_obs per block', np.round(ratio, 3), 'sum-ratio', og['ins'].sum() / Jobs.sum(),
          'E-norm ratio', (og['ins'] / E).sum() / (Jobs / E).sum())
    D_obs_221 = (Jobs / E).sum()
    D_ridge_221 = (og['ins'] / E).sum()
    D_ridge_val_221 = (og['val'] / E).sum()
    D_bc_221 = (rb['Wflap-uniform+ridge']['ref'] / E).sum()
    # flap diag approx on MoGe at 2401 uniform
    D_flapdiag = 0.0
    for k in range(24):
        s = np.sort(flap[k])
        D_flapdiag += s[:M - 2401].sum() / s.sum()
    print('MoGe flap diag-relative D (uniform 2401) = %.4f ; exact bc D = %.4f' % (D_flapdiag, D_bc_221))
    out = dict(E=E.tolist(), D_obs_221=D_obs_221, D_ridge_221=D_ridge_221, D_ridge_val_221=D_ridge_val_221,
               D_bc_221=D_bc_221, curve=[])
    # W-ridge curve at targets
    for P in (221_015_320, 210_000_000, 200_000_000, 190_000_000, 180_000_000, 170_000_000, 160_000_000,
              150_000_000, 140_000_000):
        N = math.ceil((FULL - P) / UNIT)
        if N > 24 * (M - MINKEEP):
            print(P, 'infeasible'); continue
        n_k, J = obs_global(score, E, N)
        D = (J / E).sum()
        Dr = D * D_ridge_221 / D_obs_221
        keeps = M - n_k
        out['curve'].append(dict(trunk=FULL - N * UNIT, N=N, D_obs=D, D_ridge_est=Dr, keep_mean=float(keeps.mean()),
                                 keep_min=int(keeps.min()), keep_max=int(keeps.max()), n_floor=int((keeps == MINKEEP).sum()),
                                 keeps=keeps.tolist(), untied_share=float(((J / E)[[0, 19, 20, 21, 22, 23]]).sum() / D)))
        print('trunk %d N %d D_obs %.4f D_ridge~ %.4f keep mean %.0f min %d max %d floor %d' % (
            FULL - N * UNIT, N, D, Dr, keeps.mean(), keeps.min(), keeps.max(), (keeps == MINKEEP).sum()))
    # untied-blocks-only W (hybrid): prune only blocks 0,19..23 with obs global restricted
    out['untied_curve'] = []
    for Nu in (0, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000, 21504):
        if Nu == 0:
            out['untied_curve'].append(dict(N=0, params=0, D=0.0)); continue
        n_k, J = obs_global(score, E, Nu, eligible=[0, 19, 20, 21, 22, 23])
        D = (J / E).sum()
        out['untied_curve'].append(dict(N=Nu, params=Nu * UNIT, D_obs=D, D_ridge_est=D * D_ridge_221 / D_obs_221,
                                        keeps=(M - n_k)[[0, 19, 20, 21, 22, 23]].tolist()))
        print('untied-only N %d params %.2fM D_obs %.4f keeps %s' % (Nu, Nu * UNIT / 1e6, D, (M - n_k)[[0, 19, 20, 21, 22, 23]]))
    # all-24 share of D at 221 from untied blocks
    print('share of D_obs(221) in untied blocks 0,19-23: %.3f' % ((Jobs / E)[[0, 19, 20, 21, 22, 23]].sum() / D_obs_221))
    json.dump(out, open(OUT + 'w_route.json', 'w'), indent=1)
    # DINOv2-L flap+bc ladder: local D vs tap rel
    lad = []
    tap = {2401: ('VOD-E010_width_plan', 0.16035), 2048: ('VOD-E015_plan_k2048', None), 1536: ('VOD-E015_plan_k1536', None),
           1024: ('VOD-E015_plan_k1024', None)}
    for keep, (d, _) in tap.items():
        r = rows(EXP + d + '/plans.csv', name='Wflap-uniform+bc')[0]
        st = 'widthprune/VOD-E010_width_plan' if keep == 2401 else 'widthprune/VOD-E015_plan_k%d' % keep
        fz = np.load(SCR + st + '/neuron_stats.npz')['score_flap']
        D = sum(np.sort(fz[k])[:M - keep].sum() / fz[k].sum() for k in range(24))
        lad.append((keep, D, float(r['rel_mean']), float(r['rel4']), float(r['cls4'])))
        print('DINOv2-L flap-uniform+bc keep %d: D_flapdiag %.4f tap rel_mean %.4f rel4 %.4f cls4 %.4f' % lad[-1])
    x = np.log([l[1] for l in lad]); y = np.log([l[2] for l in lad])
    g = np.polyfit(x, y, 1)
    print('log tap rel_mean = %.3f log D + %.3f' % tuple(g))
    json.dump(dict(ladder=lad, fit=g.tolist()), open(OUT + 'w_ladder.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
