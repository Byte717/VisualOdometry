"""SMALL line: rate-distortion predictions (T, W, hybrid, drop) from on-disk curves. CPU, no GT, read-only inputs."""
import csv, json, math, sys
import numpy as np
sys.path.insert(0, '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/small')
import t_route as TR
import w_route as WR

OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/small/'
EXP = TR.EXP
SCR = WR.SCR
RANK0 = 191_122_432          # F9 rank-0 trunk (tying.spec_trunk_params; summary trunk_rank0)
FULL = 304_368_640
UNIT = 2049
BLK = 12_598_272
TIED_SAVE = 12_582_912
UNTIED = [0, 19, 20, 21, 22, 23]

# ---------------- measured anchors (U raw AbsRel log-points vs L; E018 / E014) ----------------
T_PTS = [(0.5947, 6.18), (0.8291, 17.96), (1.5558, 37.79)]   # (Lambda_DINO, lp): ps+wf, ps, meanC
W_PTS = [(None, 13.79), (None, 70.19)]                        # filled with D_ridge, D_bc


def lam_curve(items, Bs):
    out = {}
    for B in Bs:
        B -= B % TR.G
        lam, ch, cost = TR.dp_simple(items, B)
        out[B] = lam
    return out


def lpT_models(lam):
    """three T links: (a) single curve through the 3 measured rows (log-log piecewise, power beyond the ends),
    (b) power through the ps+wf anchor with beta 1.88 (meanC<->ps+wf endpoints), (c) power beta 1.18 (meanC<->ps
    slope) through ps+wf (allocation bonus persists multiplicatively)."""
    (l1, y1), (l2, y2), (l3, y3) = T_PTS
    b12 = math.log(y2 / y1) / math.log(l2 / l1)
    b23 = math.log(y3 / y2) / math.log(l3 / l2)
    b13 = math.log(y3 / y1) / math.log(l3 / l1)
    if lam <= l1:
        a = y1 * (lam / l1) ** b13
    elif lam <= l2:
        a = y1 * (lam / l1) ** b12
    elif lam <= l3:
        a = y2 * (lam / l2) ** b23
    else:
        a = y3 * (lam / l3) ** b13
    b = y1 * (lam / l1) ** b13
    c = y1 * (lam / l1) ** b23
    return dict(curve=a, pow188=b, pow118=c, b12=b12, b23=b23, b13=b13)


def lpW(D, Dr, Dbc, beta=None):
    if beta is None:
        beta = math.log(70.19 / 13.79) / math.log(Dbc / Dr)
    return 13.79 * (D / Dr) ** beta, beta


def combine(lt, lw, mode):
    if mode == 'add':
        return lt + lw
    b = mode
    return (lt ** (1 / b) + lw ** (1 / b)) ** b


def main(argc, *argv):
    items = TR.load('ps')
    # Lambda(B) on a fine grid, including B above T2's bytes (hybrid can buy more LoRA)
    Bmax = 60_000_000
    Bs = list(range(0, Bmax + 1, 2048 * 250))
    lam = lam_curve(items, Bs)
    Bk = np.array(sorted(lam)); Lk = np.array([lam[b] for b in Bk])
    with open(OUT + 't_curve_fine.csv', 'w') as f:
        w = csv.writer(f); w.writerow(['B_lora', 'trunk_F9', 'Lambda_ps_wf_DINO'])
        for b, l in zip(Bk, Lk):
            w.writerow([int(b), int(RANK0 + b), round(float(l), 6)])

    def LamT(B):
        return float(np.interp(B, Bk, Lk))

    # W: untied-only and global curves from score_obs
    z = np.load(SCR + 'harness/VOD-E018_wridge_plan/neuron_stats.npz')
    score = z['score_obs']
    E = np.array([float(r['energy']) for r in WR.rows(EXP + 'VOD-E018_wridge_plan/obs_blocks.csv')])
    wj = json.load(open(OUT + 'w_route.json'))
    Dr, Dbc, Dobs221 = wj['D_ridge_221'], wj['D_bc_221'], wj['D_obs_221']
    kr = Dr / Dobs221
    Nus = np.arange(0, 21505, 64)
    Du = np.array([0.0] + [(WR.obs_global(score, E, int(n), eligible=UNTIED)[1] / E).sum() * kr for n in Nus[1:]])

    def DU(N):
        return float(np.interp(N, Nus, Du))

    def DG(N):
        n_k, J = WR.obs_global(score, E, int(N))
        return (J / E).sum() * kr

    beta_W = math.log(70.19 / 13.79) / math.log(Dbc / Dr)
    print('beta_W = %.3f ; D_ridge %.4f D_bc %.4f ; k_ridge/obs %.4f' % (beta_W, Dr, Dbc, kr))
    tl = lpT_models(0.6)
    print('T link exponents: b12 (ps+wf->ps) %.3f  b23 (ps->meanC) %.3f  b13 (ps+wf->meanC) %.3f' % (
        tl['b12'], tl['b23'], tl['b13']))

    targets = [221_021_839, 210_000_000, 200_000_000, 190_000_000, 180_000_000, 170_000_000, 160_000_000,
               150_000_000, 140_000_000]
    table = []
    for P in targets:
        row = dict(trunk=P)
        # ---- W-ridge only (global obs allocation over 24 blocks)
        N = math.ceil((FULL - P) / UNIT)
        if N <= 24 * (4096 - 512):
            D = DG(N)
            row['W_D'] = D
            row['W_lp'] = lpW(D, Dr, Dbc)[0]
            row['W_lp_b1'] = 13.79 * D / Dr          # linear link through the ridge anchor
            row['W_lp_b1bc'] = 70.19 * D / Dbc       # linear link through the bc anchor
            row['W_interp'] = 'interp' if D <= Dbc else ('mild-extrap' if D <= 1.25 * Dbc else 'UNSAFE')
        # ---- T-only, F9 layout (needs P >= RANK0)
        if P >= RANK0:
            B = P - RANK0
            L = LamT(B)
            m = lpT_models(L)
            row.update(T_B=B, T_Lambda=L, T_curve=m['curve'], T_pow188=m['pow188'], T_pow118=m['pow118'],
                       T_interp='interp' if L <= T_PTS[2][0] else 'UNSAFE')
        # ---- hybrid H = F9 ps+wf (B_T) + W-ridge on untied blocks (N_u); P = RANK0 + B_T - UNIT N_u
        best = {}
        for mode in ('add', 1.14, 1.5, 1.88):
            for tlink in ('curve', 'pow188', 'pow118'):
                bestv = None
                for Nu in range(0, 21505, 64):
                    B_T = P - RANK0 + UNIT * Nu
                    if B_T < 0 or B_T > Bmax:
                        continue
                    L = LamT(B_T)
                    lt = lpT_models(L)[tlink]
                    lw = lpW(DU(Nu), Dr, Dbc)[0] if Nu > 0 else 0.0
                    v = combine(lt, lw, mode)
                    if bestv is None or v < bestv[0]:
                        bestv = (v, Nu, B_T, L, lt, lw, DU(Nu))
                best[f'{mode}|{tlink}'] = bestv
        row['H'] = best
        table.append(row)
        h = best['1.5|curve']
        print('P %.1fM | W: D %.3f lp %.1f (lin %.1f/%.1f) %s | T: %s | H(1.5,curve): %s' % (
            P / 1e6, row.get('W_D', float('nan')), row.get('W_lp', float('nan')), row.get('W_lp_b1', float('nan')),
            row.get('W_lp_b1bc', float('nan')), row.get('W_interp', '-'),
            ('Lam %.3f curve %.1f p188 %.1f p118 %.1f %s' % (row['T_Lambda'], row['T_curve'], row['T_pow188'],
                                                              row['T_pow118'], row['T_interp'])) if 'T_Lambda' in row else 'infeasible (<F9 rank0)',
            ('lp %.1f Nu %d (%.1fM) B_T %.1fM Lam %.3f lpT %.1f lpW %.1f Du %.3f' % (h[0], h[1], h[1] * UNIT / 1e6, h[2] / 1e6, h[3], h[4], h[5], h[6])) if h else 'infeasible'))
        for k, v in best.items():
            if v:
                print('      H[%s] lp %.1f  Nu %d  B_T %.2fM  Lam %.3f  lpT %.1f lpW %.1f' % (k, v[0], v[1], v[2] / 1e6, v[3], v[4], v[5]))
    json.dump(table, open(OUT + 'predictions.json', 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
