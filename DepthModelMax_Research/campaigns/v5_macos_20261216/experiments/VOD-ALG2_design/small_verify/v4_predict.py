"""Verifier V4 (SMALL): independent re-implementation of the links, the hybrid optimiser and the prediction table,
plus link-shape sensitivity toward SMALL distortion (W beta in {0.5, 1, 1.141, 1.55}; T exponent below the ps+wf
anchor in {0.5, 1, 1.182, 1.883, 3.211}). PREDICTED quantities only; inputs are on-disk statistics (no GT).
CPU, read-only inputs."""
import json, math, sys
import numpy as np

sys.path.insert(0, '/Users/Shared/Code/Projects/VisualOdometry')
sys.path.insert(0, '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/small_verify')
from research_reset.vodepth import alloc as A  # noqa: E402
import v1_t_route as V1  # noqa: E402
import v2_w_route as V2  # noqa: E402

OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/small_verify/'
RANK0, FULL, UNIT = 191_122_432, 304_368_640, 2049
UNTIED = [0, 19, 20, 21, 22, 23]
# MEASURED anchors (E018 report): U raw AbsRel lp vs L
LP_PSWF, LP_PS, LP_MEANC, LP_WR, LP_WBC = 6.18, 17.96, 37.79, 13.79, 70.19
LAM_PSWF, LAM_PS, LAM_MEANC = 0.59468, 0.82908, 1.55582      # DERIVED (V1)
D_WR, D_WBC, D_WR_V, D_WBC_V = 0.4560, 1.8978, 0.6267, 1.7902  # DERIVED (V2)


def lpT(lam, low_exp, form):
    """form 'curve': piecewise log-log through the 3 rows, low_exp below the ps+wf anchor, b13 above meanC;
    form 'p118' / 'p188': single power through the ps+wf anchor (low_exp used below the anchor)."""
    b12 = math.log(LP_PS / LP_PSWF) / math.log(LAM_PS / LAM_PSWF)
    b23 = math.log(LP_MEANC / LP_PS) / math.log(LAM_MEANC / LAM_PS)
    b13 = math.log(LP_MEANC / LP_PSWF) / math.log(LAM_MEANC / LAM_PSWF)
    if lam <= LAM_PSWF:
        e = low_exp if low_exp is not None else (b13 if form != 'p118' else b23)
        return LP_PSWF * (lam / LAM_PSWF) ** e
    if form == 'p118':
        return LP_PSWF * (lam / LAM_PSWF) ** b23
    if form == 'p188':
        return LP_PSWF * (lam / LAM_PSWF) ** b13
    if lam <= LAM_PS:
        return LP_PSWF * (lam / LAM_PSWF) ** b12
    if lam <= LAM_MEANC:
        return LP_PS * (lam / LAM_PS) ** b23
    return LP_MEANC * (lam / LAM_MEANC) ** b13


def lpW(D_in, beta, held_out_factor):
    """beta in-sample: anchor (D_WR, 13.79); 'ho': held-out D (D_val = held_out_factor * D_obs-scaled)."""
    if beta == 'ho':
        b = math.log(LP_WBC / LP_WR) / math.log(D_WBC_V / D_WR_V)
        return LP_WR * (D_in * held_out_factor / D_WR_V) ** b
    return LP_WR * (D_in / D_WR) ** beta


def comb(a, b, mode):
    if mode == 'add':
        return a + b
    return (a ** (1 / mode) + b ** (1 / mode)) ** mode


def main(argc, *argv):
    ps = V1.load('VOD-E020_wf_ps')
    costs = [[o['cost'] for o in it['opts']] for it in ps]
    gains = [[o['gain'] for o in it['opts']] for it in ps]
    Bg = np.arange(0, 60_000_001, 2048 * 125)
    Lg = []
    for B in Bg:
        r = A.solve_mckp(costs, gains, int(B))
        Lg.append(sum(it['opts'][c]['rho'] for it, c in zip(ps, r['choice'])))
    Lg = np.array(Lg)
    np.savetxt(OUT + 'v4_lambda_grid.csv', np.stack([Bg, Lg], 1), delimiter=',', header='B,Lambda', comments='')
    lam = lambda B: float(np.interp(B, Bg, Lg))
    # W
    z = np.load(V2.SCR + 'harness/VOD-E018_wridge_plan/neuron_stats.npz')
    score = z['score_obs']
    E = np.array([float(r['energy']) for r in V2.rows(V2.EXP + 'VOD-E018_wridge_plan/obs_blocks.csv')])
    plan = np.load(V2.EXP + 'VOD-E018_wridge_plan/plan.npz')
    names = [str(x) for x in plan['names']]
    keep = V2.unpack(plan['mlp_keep_bits'][names.index('Wobs-global+ridge')])
    Jx = np.array([score[k][~keep[k]].sum() for k in range(24)])
    Dobs = (Jx / E).sum()
    kr = D_WR / Dobs
    hv = D_WR_V / Dobs / kr          # D_val = hv * D_ridge_in (constant-ratio assumption, as SMALL)
    Nus = np.arange(0, 21505, 64)
    Du = np.array([0.0] + [kr * (V2.merge(score, E, int(n), UNTIED)[1] / E).sum() for n in Nus[1:]])
    du = lambda n: float(np.interp(n, Nus, Du))
    res = {}

    def hybrid(P, wbeta, tlow, tform, mode):
        best = None
        for n in Nus:
            BT = P - RANK0 + UNIT * int(n)
            if BT < 0 or BT > Bg[-1]:
                continue
            lt = lpT(lam(BT), tlow, tform)
            lw = lpW(du(n), wbeta, hv) if n > 0 else 0.0
            v = comb(lt, lw, mode)
            if best is None or v < best[0]:
                best = (v, int(n), int(BT), lam(BT), lt, lw, du(n))
        return best

    # 1) reproduce SMALL's table (its link set: W beta 1.141 only; T forms curve/p188/p118 with their own low exps)
    for P in (221_021_839, 200_000_000, 180_000_000, 160_000_000):
        tab = {}
        for mode in ('add', 1.14, 1.5, 1.88):
            for tform in ('curve', 'p188', 'p118'):
                tab[f'{mode}|{tform}'] = hybrid(P, 1.141, None, tform, mode)
        cen = math.sqrt(tab['1.5|curve'][0] * tab['1.5|p118'][0])
        vals = [v[0] for v in tab.values() if v]
        res[f'SMALLset_{P}'] = dict(central=cen, lo=min(vals), hi=max(vals), opt_1p5_curve=tab['1.5|curve'])
        print('SMALL link set  P %.2fM: H central %.2f range %.2f-%.2f ; 1.5|curve opt Nu %d B_T %.2fM Lam %.3f lpT %.2f '
              'lpW %.2f D_u %.4f' % (P / 1e6, cen, min(vals), max(vals), *tab['1.5|curve'][1:2],
                                     tab['1.5|curve'][2] / 1e6, *tab['1.5|curve'][3:]))
    # 2) widened link set toward small distortion
    for P in (221_021_839, 200_000_000, 180_000_000):
        allv = {}
        for wbeta in (0.5, 1.0, 1.141, 'ho'):
            for tlow in (0.5, 1.0, 1.182, 1.883, 3.211):
                for tform in ('curve', 'p118'):
                    for mode in ('add', 1.5, 1.88):
                        allv[(wbeta, tlow, tform, mode)] = hybrid(P, wbeta, tlow, tform, mode)
        vals = np.array([v[0] for v in allv.values()])
        print('WIDE link set   P %.2fM: H min %.2f median %.2f max %.2f' % (P / 1e6, vals.min(), np.median(vals),
                                                                             vals.max()))
        for wbeta in (0.5, 1.0, 1.141, 'ho'):
            sub = [v[0] for k, v in allv.items() if k[0] == wbeta]
            print('      W beta %-5s: H %.2f-%.2f' % (wbeta, min(sub), max(sub)))
        for tlow in (0.5, 1.0, 1.182, 1.883, 3.211):
            sub = [v[0] for k, v in allv.items() if k[1] == tlow]
            print('      T low-exp %-5s: H %.2f-%.2f' % (tlow, min(sub), max(sub)))
        res[f'WIDE_{P}'] = dict(min=float(vals.min()), median=float(np.median(vals)), max=float(vals.max()))
    # 3) premise rows (E-S1) under the wider W set
    for lab, Dv in (('Wu6', du(12416)), ('Wu5', kr * (V2.merge(score, E, 12416, [0, 19, 20, 21, 22])[1] / E).sum())):
        print('%s D_u %.4f : lp beta0.5 %.2f beta1 %.2f beta1.141 %.2f held-out %.2f' % (
            lab, Dv, lpW(Dv, 0.5, hv), lpW(Dv, 1.0, hv), lpW(Dv, 1.141, hv), lpW(Dv, 'ho', hv)))
    # 4) single-route checks
    for P, D in ((200_000_000, None), (180_000_000, None), (160_000_000, None), (140_000_000, None)):
        N = math.ceil((FULL - P) / UNIT)
        Dg = kr * (V2.merge(score, E, N, range(24))[1] / E).sum()
        print('W-only P %.0fM D %.4f lp beta1.141 %.1f lin(ridge) %.1f lin(bc) %.1f held-out %.1f' % (
            P / 1e6, Dg, lpW(Dg, 1.141, hv), lpW(Dg, 1.0, hv), LP_WBC * Dg / D_WBC, lpW(Dg, 'ho', hv)))
    L200 = lam(200_000_000 - RANK0)
    a, c = lpT(L200, None, 'curve'), lpT(L200, None, 'p118')
    print('T200 Lambda %.4f curve %.2f p188 %.2f p118 %.2f central(geo a,c) %.2f' % (
        L200, a, lpT(L200, None, 'p188'), c, math.sqrt(a * c)))
    json.dump(res, open(OUT + 'v4_predict.json', 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
