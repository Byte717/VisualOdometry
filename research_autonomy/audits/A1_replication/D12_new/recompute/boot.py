"""D12 blind recompute, step 3: point values, place-redraw intervals, over-sets t intervals, draw counts.

Method (paper section 3.1): size error of a run on a set A = mean over places of (mean over the place's photos of |e|);
over several sets the sets count equally. gain % = 100 (1 - A_X / A_ref). MoGe-2 plus the constant: e + .0407 per photo.
Harm = -gain (ends swapped). Intervals: redraw whole places with replacement within every set, sets fixed, one draw shared
by every config (paired), percentile 2.5/97.5 (numpy linear); N_SEEDS seeds x B draws; report mean and sd over seeds.
Over sets: per set r_s = ln(A_X,s / A_ref,s); mean and t interval over the 7 values (6 df); gain = 100 (1 - exp(.)).
Draw counts (Table S8 'Draws'): 20 seeds of B draws; count seeds that give the printed word.
"""
import os
import json
import numpy as np
from math import sqrt

HERE = os.path.dirname(os.path.abspath(__file__))
S7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
C = 0.0407
T6 = 2.4469118511449692  # t_{.975, 6}
MA, UK, FG, UD, DP = 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'unidepth_v2', 'depthpro2_h'


def wo(*drop):
    return [s for s in S7 if s not in drop]


def load():
    d = np.load(HERE + '/data.npz', allow_pickle=False)
    return d


def get_e(d, cfg, s):
    add = 0.0
    if cfg.endswith('+c'):
        cfg, add = cfg[:-2], C
    kind, rest = cfg.split('|', 1)
    if kind == 'pub':
        e = d[f'E_pub|{rest}_{s}']
    elif kind == 'W':
        e = d[f'E_W|{rest}_{s}']
    elif kind == 'lowW':
        e = d[f'E_lowW|{rest}_{s}']
    elif kind == 'lowL':
        e = d[f'E_lowW|{rest}_DIODE'] if s == 'DIODE' else d[f'E_lowL|{rest}_{s}']
    else:
        raise KeyError(cfg)
    assert not np.isnan(e).any(), (cfg, s)
    return e + add


# ---- quantities: (id, type, args) ; type in gain, harm, diff, rel, size
def G(x, r, sets=S7):
    return ('gain', x, r, sets)


def H(x, r, sets=S7):
    return ('harm', x, r, sets)


def D(x1, r1, x2, r2, sets=S7):  # gain(x1,r1) - gain(x2,r2), points
    return ('diff', (x1, r1, x2, r2), None, sets)


def REL(x1, x2, sets=S7):  # 100 (A_x1/A_x2 - 1)
    return ('rel', x1, x2, sets)


Q = {
    'P16.1': G('pub|moge2+c', 'pub|moge2'),
    'P16.3': H('W|moge2|K+c', 'W|moge2|K'),
    'P16.8': G(f'W|{DP}|K', 'W|moge2|K'),
    'P310.3': G(f'pub|{DP}_withK', 'pub|moge2_withK'),
    'P310.4': G(f'pub|{DP}_withK', 'pub|moge2_withK', wo('KITTI')),
    'P310.5': G(f'pub|{DP}_withK', 'pub|moge2_withK', wo('HAMMER')),
    'P310.6': G(f'pub|{DP}_withK', 'pub|moge2_withK', wo('HAMMER', 'DIODE')),
    'P318.1': G(f'W|{MA}|U', 'W|moge2|U'),
    'P318.2': G(f'W|{MA}|U', 'W|moge2|U+c'),
    'P318.3': G(f'W|{MA}|U', 'W|moge2|U+c', wo('DDAD')),
    'P318.4': G(f'W|{MA}|U', 'W|moge2|U+c', wo('DDAD', 'KITTI')),
    'P318.5': G(f'W|{FG}|U', 'W|moge2|U'),
    'P318.6': D(f'W|{FG}|U', 'W|moge2|U', f'pub|{FG}', 'pub|moge2'),
    'P318.7': G(f'W|{UK}|U', 'W|moge2|U'),
    'P318.11': D(f'W|{UK}|U', 'W|moge2|U', f'pub|{UK}', 'pub|moge2'),
    'P319.2': D(f'W|{DP}|K', 'W|moge2|K', f'pub|{DP}_withK', 'pub|moge2_withK'),
    'P319.3': G(f'W|{DP}|K', 'W|moge2|K', wo('KITTI')),
    'P319.4': G(f'W|{DP}|K', 'W|moge2|K', wo('KITTI', 'HAMMER')),
    'P319.5': G(f'W|{DP}|K', 'W|moge2|K', ['NYUv2']),
    'P319.7': G(f'W|{UK}|K', 'W|moge2|K', wo('HAMMER')),
    'P320.5': ('size', 'W|moge2|K', None, ['KITTI']),
    'P320.6': ('size', f'pub|{DP}_withK', None, ['KITTI']),
    'P320.7': ('size', f'W|{DP}|K', None, ['KITTI']),
    'P320.8': ('relneg', f'W|{DP}|K', f'pub|{DP}_withK', S7),   # 100 (1 - W/C)
    'P320.9': REL('W|moge2|K', 'pub|moge2_withK'),
    'P320.10': D('W|moge2|K+c', 'W|moge2|K', 'pub|moge2_withK+c', 'pub|moge2_withK', wo('KITTI')),
    'P320.12': D(f'W|{UD}|U', 'W|moge2|U', f'pub|{UD}', 'pub|moge2', wo('KITTI')),
    'P658.1': G(f'pub|{DP}_withK', 'W|moge2|K'),
    'P669.1': G(f'pub|{DP}_withK', 'pub|moge2_withK'),
    'P669.2': G(f'W|{DP}|K', 'W|moge2|K'),
    'P669.3': G(f'W|{DP}|K', 'W|moge2|K', wo('DIODE')),
    'P669.4': D(f'W|{DP}|K', 'W|moge2|K', f'pub|{DP}_withK', 'pub|moge2_withK'),
    'P675.1': G(f'pub|{DP}', 'pub|moge2'),
    'P675.2': G(f'W|{DP}|U', 'W|moge2|U'),
    'P675.3': G(f'W|{DP}|U', 'W|moge2|U', wo('DIODE')),
    'P675.4': D(f'W|{DP}|U', 'W|moge2|U', f'pub|{DP}', 'pub|moge2'),
    'P680.1': G(f'pub|{DP}', 'pub|moge2+c'),
    'P680.2': G(f'W|{DP}|U', 'W|moge2|U+c'),
    'P680.3': G(f'W|{DP}|U', 'W|moge2|U+c', wo('DIODE')),
    'P680.4': D(f'W|{DP}|U', 'W|moge2|U+c', f'pub|{DP}', 'pub|moge2+c'),
    'P683.1': H('W|moge2|K+c', 'W|moge2|K', wo('DDAD', 'iBims-1')),
    'P695.9': G(f'lowW|{MA}|U', 'lowW|moge2|U+c'),
    'P695.10': G(f'pub|{UK}', 'pub|moge2'),
    'P695.11': G(f'lowL|{UK}|U', 'lowL|moge2|U'),
    'P695.12': G(f'pub|{FG}_withK', 'pub|moge2_withK'),
    'P695.13': G(f'lowL|{FG}|K', 'lowL|moge2|K'),
    'P697.1': G(f'lowW|{MA}|U', 'lowW|moge2|U'),
    'P697.2': G(f'lowL|{MA}|U', 'lowL|moge2|U'),
    'P697.3': H('lowW|moge2|K+c', 'lowW|moge2|K'),
    'P697.4': H('lowL|moge2|K+c', 'lowL|moge2|K'),
    'P722.3': G('pub|moge2_vitl_normal_withK', 'pub|moge2_withK', wo('HAMMER')),
    # ---- side quantities for the over-claim check (not list rows)
    'X_wholeK_harm_noHAMMER': H('W|moge2|K+c', 'W|moge2|K', wo('HAMMER')),
    'X_cutK_harm': H('pub|moge2_withK+c', 'pub|moge2_withK'),
    'X_lowW_MA_U_noDIODE': G(f'lowW|{MA}|U', 'lowW|moge2|U', wo('DIODE')),
    'X_lowW_MA_U_noKITTI': G(f'lowW|{MA}|U', 'lowW|moge2|U', wo('KITTI')),
    'X_lowW_MA_U_noDDAD': G(f'lowW|{MA}|U', 'lowW|moge2|U', wo('DDAD')),
    'X_W_UK_U_S6': G(f'W|{UK}|U', 'W|moge2|U', wo('DIODE')),
    'X_W_UD_U_S6': G(f'W|{UD}|U', 'W|moge2|U', wo('DIODE')),
}
RUNS18 = ['depth_pro', 'depthpro2', 'depthpro2_b', 'depthpro2_h', 'depthpro2_s', 'foundationgeo', 'metricanything_pointmap',
          'moge2_vitb', 'moge2_vitl_normal', 'moge2_vits', 'moge3', 'moge3_vitg', 'unidepth_v2', 'unidepth_v2_vitb',
          'unidepth_v2_vits', 'unik3d', 'unik3d_vitb', 'unik3d_vits']
for r in RUNS18:
    Q[f'X_cutK_{r}'] = G(f'pub|{r}_withK', 'pub|moge2_withK')
    Q[f'X_cutU_{r}'] = G(f'pub|{r}', 'pub|moge2')
    Q[f'X_cf_{r}'] = G(f'pub|{r}_withK', 'W|moge2|K')   # counterfactual: cut errors vs MoGe-2 on whole photos
for m in (MA, UK, FG, UD):
    Q[f'X_WK_{m}'] = G(f'W|{m}|K', 'W|moge2|K')
    Q[f'X_WK_noDDADiBims_{m}'] = G(f'W|{m}|K', 'W|moge2|K', wo('DDAD', 'iBims-1'))
    Q[f'X_lowWK_{m}'] = G(f'lowW|{m}|K', 'lowW|moge2|K')
    Q[f'X_lowLK_{m}'] = G(f'lowL|{m}|K', 'lowL|moge2|K')
Q['X_dp2h_K_diff_noKITTI'] = D(f'W|{DP}|K', 'W|moge2|K', f'pub|{DP}_withK', 'pub|moge2_withK', wo('KITTI'))
Q['X_WK_noDDADiBims_dp2h'] = G(f'W|{DP}|K', 'W|moge2|K', wo('DDAD', 'iBims-1'))

OVERSETS = {  # id: (x, ref, kind) kind 'gain' or 'harm'
    'P16.2': ('pub|moge2_withK+c', 'pub|moge2_withK', 'harm'),
    'P38.4': ('W|moge2|K+c', 'W|moge2|K', 'harm'),
    'P319.6': (f'W|{DP}|K', 'W|moge2|K', 'gain'),
    'P723.6': (f'pub|{DP}_withK', 'pub|moge2_withK', 'gain'),
}
for r in RUNS18:
    OVERSETS[f'X_os_cutU_{r}'] = (f'pub|{r}', 'pub|moge2', 'gain')
    OVERSETS[f'X_os_cutK_{r}'] = (f'pub|{r}_withK', 'pub|moge2_withK', 'gain')


def cfgs_of(q):
    t, a, b, sets = q
    if t == 'diff':
        return list(a)
    return [a] + ([b] if b else [])


def evaluate(q, A):
    """A: dict cfg -> array (..., 7) of set means. Returns array (...)."""
    t, a, b, sets = q
    ix = [S7.index(s) for s in sets]

    def m(c):
        return A[c][..., ix].mean(axis=-1)
    if t == 'gain':
        return 100 * (1 - m(a) / m(b))
    if t == 'harm':
        return -100 * (1 - m(a) / m(b))
    if t == 'diff':
        x1, r1, x2, r2 = a
        return 100 * (1 - m(x1) / m(r1)) - 100 * (1 - m(x2) / m(r2))
    if t == 'rel':
        return 100 * (m(a) / m(b) - 1)
    if t == 'relneg':
        return 100 * (1 - m(a) / m(b))
    if t == 'size':
        return m(a)
    raise KeyError(t)


def main(argc: int, *argv: str) -> int:
    d = load()
    cfgs = sorted({c for q in Q.values() for c in cfgs_of(q)} | {c for v in OVERSETS.values() for c in v[:2]})
    ci = {c: k for k, c in enumerate(cfgs)}
    PM, NP = {}, {}
    for s in S7:
        up, inv = np.unique(d['pl_' + s], return_inverse=True)
        cnt = np.bincount(inv, minlength=len(up))
        PM[s] = np.stack([np.bincount(inv, weights=np.abs(get_e(d, c, s)), minlength=len(up)) / cnt for c in cfgs], axis=1)
        NP[s] = len(up)
    pointA = {c: np.array([PM[s][:, ci[c]].mean() for s in S7]) for c in cfgs}
    res = {}
    for k, q in Q.items():
        res[k] = {'point': float(evaluate(q, pointA))}

    # over sets (t interval on ln ratios)
    for k, (x, r, kind) in OVERSETS.items():
        lr = np.log(pointA[x] / pointA[r])
        mu, se = lr.mean(), lr.std(ddof=1) / sqrt(len(lr))
        lo_l, hi_l = mu - T6 * se, mu + T6 * se
        if kind == 'gain':
            p, lo, hi = 100 * (1 - np.exp(mu)), 100 * (1 - np.exp(hi_l)), 100 * (1 - np.exp(lo_l))
        else:
            p, lo, hi = 100 * (np.exp(mu) - 1), 100 * (np.exp(lo_l) - 1), 100 * (np.exp(hi_l) - 1)
        # alternative reading: plain mean of per-set gains with t interval
        g = 100 * (1 - pointA[x] / pointA[r]) * (1 if kind == 'gain' else -1)
        gm, gse = g.mean(), g.std(ddof=1) / sqrt(7)
        res[k] = {'point': float(p), 'lo': float(lo), 'hi': float(hi), 'exact_interval': True,
                  'per_set': dict(zip(S7, (100 * (1 - pointA[x] / pointA[r])).round(2).tolist())),
                  'alt_mean_of_set_gains': [float(gm), float(gm - T6 * gse), float(gm + T6 * gse)]}

    def boot(B, seeds, base):
        out = {k: [] for k in Q}
        for sd in seeds:
            rng = np.random.default_rng(base + sd)
            Ab = {}
            setm = []
            for s in S7:
                P = NP[s]
                idx = rng.integers(0, P, size=(B, P))
                cnt = np.bincount((np.arange(B)[:, None] * P + idx).ravel(), minlength=B * P).reshape(B, P)
                setm.append(cnt @ PM[s] / P)  # B x K
            setm = np.stack(setm, axis=-1)  # B x K x 7
            for c in cfgs:
                Ab[c] = setm[:, ci[c], :]
            for k, q in Q.items():
                v = evaluate(q, Ab)
                lo, hi = np.percentile(v, [2.5, 97.5])
                out[k].append((float(lo), float(hi)))
        return out

    seeds = list(range(20))
    b1 = boot(1000, seeds, 7000)
    for k in Q:
        a = np.array(b1[k])
        res[k].update({'lo': float(a[:, 0].mean()), 'hi': float(a[:, 1].mean()), 'lo_sd': float(a[:, 0].std(ddof=1)),
                       'hi_sd': float(a[:, 1].std(ddof=1)), 'n_seeds': 20, 'B': 1000,
                       'seeds_lo_above0': int((a[:, 0] > 0).sum()), 'seeds_hi_below0': int((a[:, 1] < 0).sum())})
    b10 = boot(10000, seeds, 9000)
    for k in Q:
        a = np.array(b10[k])
        res[k].update({'B10k_lo': float(a[:, 0].mean()), 'B10k_hi': float(a[:, 1].mean()),
                       'B10k_seeds_lo_above0': int((a[:, 0] > 0).sum()), 'B10k_seeds_hi_below0': int((a[:, 1] < 0).sum())})
    # draws for Table S8 row 10: seeds in which none of the 18 runs has lo > 0 (true camera, cut)
    for tag, bb in (('B1000', b1), ('B10000', b10)):
        none = sum(all(bb[f'X_cutK_{r}'][j][0] <= 0 for r in RUNS18) for j in range(20))
        res.setdefault('draws_row10', {})[tag] = int(none)
    res['place_counts'] = NP
    res['sizes'] = {c: dict(zip(S7, pointA[c].round(4).tolist())) for c in cfgs}
    with open(HERE + '/boot_out.json', 'w') as f:
        json.dump(res, f, indent=1)
    for k, v in res.items():
        if isinstance(v, dict) and 'point' in v:
            print(k, round(v['point'], 4), [round(v.get('lo', np.nan), 2), round(v.get('hi', np.nan), 2)],
                  'sd', round(v.get('lo_sd', np.nan), 2), round(v.get('hi_sd', np.nan), 2),
                  'up', v.get('seeds_lo_above0'), v.get('B10k_seeds_lo_above0'), 'dn', v.get('B10k_seeds_hi_below0'))
    print('draws row 10', res['draws_row10'])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
