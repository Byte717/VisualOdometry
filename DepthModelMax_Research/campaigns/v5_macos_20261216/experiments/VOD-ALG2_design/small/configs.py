"""Exact parameter accounting + configurations for the proposed SMALL rows (DERIVED from on-disk statistics)."""
import json, math, sys
import numpy as np
sys.path.insert(0, '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/small')
import t_route as TR
import w_route as WR
import predict as PR

MOGE_L = 330_901_544
NONTRUNK = 27_154_319
CAP = 248_176_158


def pct(trunk):
    tot = trunk + NONTRUNK
    return tot, 100.0 * (tot / MOGE_L - 1)


def main(argc, *argv):
    items = TR.load('ps')
    z = np.load(WR.SCR + 'harness/VOD-E018_wridge_plan/neuron_stats.npz'); score = z['score_obs']
    E = np.array([float(r['energy']) for r in WR.rows(WR.EXP + 'VOD-E018_wridge_plan/obs_blocks.csv')])
    wj = json.load(open(PR.OUT + 'w_route.json')); kr = wj['D_ridge_221'] / wj['D_obs_221']
    out = {}

    def T(B):
        lam, ch, cost = TR.dp_simple(items, B - B % TR.G)
        ranks = {}
        for i, o in enumerate(ch):
            ranks.setdefault(items[i]['pair'], {})[items[i]['matrix']] = items[i]['opts'][o][2]
        unt = sum(1 for p in ranks.values() for v in p.values() if v == 'untie')
        return lam, cost, ranks, unt

    def Wu(N, eligible):
        n_k, J = WR.obs_global(score, E, N, eligible=eligible)
        return (J / E).sum() * kr, (4096 - n_k)

    # H200
    Nu = 12416
    Bmax = 200_000_000 - PR.RANK0 + PR.UNIT * Nu
    lam, cost, ranks, unt = T(Bmax)
    D, keeps = Wu(Nu, PR.UNTIED)
    trunk = PR.RANK0 + cost - PR.UNIT * Nu
    out['H200'] = dict(B_T=cost, Lambda=lam, untie=unt, ranks=ranks, N_u=Nu, W_params=PR.UNIT * Nu, D_u=D,
                       keeps={k: int(keeps[k]) for k in PR.UNTIED}, trunk=trunk, total_pct=pct(trunk))
    # H200 without B23 in the W set
    D2, keeps2 = Wu(Nu, [0, 19, 20, 21, 22])
    out['H200_noB23'] = dict(N_u=Nu, D_u=D2, keeps={k: int(keeps2[k]) for k in [0, 19, 20, 21, 22]})
    # H180
    Nu = 18176
    Bmax = 180_000_000 - PR.RANK0 + PR.UNIT * Nu
    lam, cost, ranks, unt = T(Bmax)
    D, keeps = Wu(Nu, PR.UNTIED)
    trunk = PR.RANK0 + cost - PR.UNIT * Nu
    out['H180'] = dict(B_T=cost, Lambda=lam, untie=unt, N_u=Nu, D_u=D, keeps={k: int(keeps[k]) for k in PR.UNTIED},
                       trunk=trunk, total_pct=pct(trunk))
    # T200 (F9 ps+wf)
    lam, cost, ranks, unt = T(200_000_000 - PR.RANK0)
    out['T200'] = dict(B_T=cost, Lambda=lam, untie=unt, ranks=ranks, trunk=PR.RANK0 + cost, total_pct=pct(PR.RANK0 + cost))
    # W200 global keep 1973
    N = 24 * (4096 - 1973)
    n_k, J = WR.obs_global(score, E, N)
    out['W200'] = dict(N=N, D=(J / E).sum() * kr, keeps=(4096 - n_k).tolist(), trunk=PR.FULL - PR.UNIT * N,
                       total_pct=pct(PR.FULL - PR.UNIT * N))
    # premise row: W on untied blocks only, teacher otherwise intact
    D, keeps = Wu(12416, PR.UNTIED)
    out['Wu_premise'] = dict(N_u=12416, D_u=D, keeps={k: int(keeps[k]) for k in PR.UNTIED},
                             trunk=PR.FULL - PR.UNIT * 12416)
    # predicted lp for premise row under the W links
    beta = math.log(70.19 / 13.79) / math.log(wj['D_bc_221'] / wj['D_ridge_221'])
    Dv = D * wj['D_ridge_val_221'] / wj['D_ridge_221']
    out['Wu_premise']['lp_beta_in'] = 13.79 * (D / wj['D_ridge_221']) ** beta
    out['Wu_premise']['lp_beta_val'] = 13.79 * (Dv / wj['D_ridge_val_221']) ** 1.551
    out['Wu_premise']['lp_linear'] = 13.79 * D / wj['D_ridge_221']
    # worked example item: pair 17-18 fc1
    it = [x for x in items if x['pair'] == '17-18' and x['matrix'] == 'fc1'][0]
    out['example'] = dict(N=it['N'], rho0=it['rho0'], rho_r101=it['opts'][101][1], rho_r206=it['opts'][206][1],
                          cost_r101=it['opts'][101][0], cost_r206=it['opts'][206][0])
    json.dump(out, open(PR.OUT + 'configs.json', 'w'), indent=1, default=float)
    for k, v in out.items():
        print(k, {kk: vv for kk, vv in v.items() if kk not in ('ranks', 'keeps')}, v.get('keeps', '') if k != 'W200' else
              'keeps min %d max %d mean %.0f' % (min(v['keeps']), max(v['keeps']), np.mean(v['keeps'])))
    for k in ('H200', 'T200'):
        print(k, 'ranks', json.dumps(out[k]['ranks']))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
