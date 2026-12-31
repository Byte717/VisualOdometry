"""SMALL line: T-route rate-distortion curve from E020 spectra (read-only inputs; CPU; no GT)."""
import json, sys, math, csv
import numpy as np

EXP = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/small/'
G = 2048


def load(metric):
    s = json.load(open(EXP + f'VOD-E020_wf_{metric}/spectra.json'))
    items = []
    for it in s['items']:
        sig = np.asarray(it['sigma2'], np.float64)
        tail = np.concatenate([np.cumsum(sig[::-1])[::-1], [0.0]])  # tail[c] = sum_{i>c} (0-based: i>=c)
        out, inp = it['out'], it['inp']
        k = min(out, inp)
        rstar = (out * inp) // (2 * (out + inp))
        opts = []  # (cost, rho, label)
        for r in range(0, rstar + 1):
            c = min(2 * r, k)
            opts.append((c * (out + inp), tail[c] / it['N'], r))
        opts.append((out * inp, 0.0, 'untie'))
        items.append(dict(pair=it['pair'], matrix=it['matrix'], out=out, inp=inp, N=it['N'], opts=opts,
                          rho0=tail[0] / it['N']))
    return items


def dp(items, budget_units):
    """exact MCKP: maximise sum gain = rho0 - rho, cost in units of G; returns best[b] for every b <= budget_units
    and choice back-pointers."""
    NEG = -1e18
    best = np.zeros(budget_units + 1)  # value with item set so far, capacity exactly <= b (monotone)
    choices = []
    for it in items:
        new = np.full(budget_units + 1, NEG)
        arg = np.full(budget_units + 1, -1, np.int32)
        for oi, (cost, rho, lab) in enumerate(it['opts']):
            assert cost % G == 0
            cu = cost // G
            if cu > budget_units:
                continue
            gain = it['rho0'] - rho
            cand = np.full(budget_units + 1, NEG)
            cand[cu:] = best[:budget_units + 1 - cu] + gain
            m = cand > new + 1e-15
            new[m] = cand[m]
            arg[m] = oi
        best = np.maximum.accumulate(new)  # monotone in capacity
        # note: argmax for monotone fix
        fix = np.maximum.accumulate(np.where(new >= best - 1e-15, np.arange(budget_units + 1), 0))
        choices.append((arg, fix))
        best = new.copy()
        # make capacity-monotone by carrying forward
        for b in range(1, budget_units + 1):
            pass
    return best, choices


def dp_simple(items, B):
    """returns (Lambda_opt, choice list) at budget B parameters via exact DP over units, with backtracking."""
    U = B // G
    NEG = -1e18
    prev = np.zeros(U + 1)
    back = []
    for it in items:
        new = np.full(U + 1, NEG)
        arg = np.full(U + 1, -1, np.int32)
        for oi, (cost, rho, lab) in enumerate(it['opts']):
            cu = cost // G
            if cu > U:
                continue
            gain = it['rho0'] - rho
            cand = np.full(U + 1, NEG)
            cand[cu:] = prev[:U + 1 - cu] + gain
            m = cand > new
            new[m] = cand[m]
            arg[m] = oi
        back.append(arg)
        prev = new
    b = int(np.argmax(prev))
    val = prev[b]
    ch = []
    for i in range(len(items) - 1, -1, -1):
        oi = int(back[i][b])
        ch.append(oi)
        b -= items[i]['opts'][oi][0] // G
    ch = ch[::-1]
    lam0 = sum(it['rho0'] for it in items)
    cost = sum(items[i]['opts'][o][0] for i, o in enumerate(ch))
    return lam0 - val, ch, cost


def uniform(items, r):
    tot, cost = 0.0, 0
    for it in items:
        o = it['opts'][min(r, len(it['opts']) - 2)]
        tot += o[1]
        cost += o[0]
    return tot, cost


def main(argc, *argv):
    res = {}
    RANK0 = 191_122_432
    for metric in ('ps', 'meanC'):
        items = load(metric)
        lam0 = sum(it['rho0'] for it in items)
        u101, c101 = uniform(items, 101)
        res[metric] = dict(rank0=lam0, uniform101=u101, cost101=c101)
        print(metric, 'Lambda(rank0)=%.4f  uniform r101=%.4f cost %d' % (lam0, u101, c101))
        for r in (16, 32, 64, 101, 128, 160):
            u, c = uniform(items, r)
            print('   uniform r%d: Lambda %.4f cost %d trunk %d' % (r, u, c, RANK0 + c))
            res[metric][f'uniform{r}'] = (u, c)
    # water-filled ps at a grid of budgets (exact DP)
    items = load('ps')
    rows = []
    for trunk in (191_122_432, 195_000_000, 200_000_000, 205_000_000, 210_000_000, 215_000_000, 220_908_544,
                  221_021_839):
        B = trunk - RANK0
        B -= B % G
        lam, ch, cost = dp_simple(items, B)
        unt = sum(1 for i, o in enumerate(ch) if items[i]['opts'][o][2] == 'untie')
        ranks = [items[i]['opts'][o][2] for i, o in enumerate(ch)]
        # per-pair Lambda share
        share = {}
        for i, o in enumerate(ch):
            share.setdefault(items[i]['pair'], 0.0)
            share[items[i]['pair']] += items[i]['opts'][o][1]
        rows.append(dict(trunk=RANK0 + cost, B=cost, Lambda=lam, n_untie=unt, ranks=ranks, share=share))
        print('wf ps trunk %d B %d Lambda %.4f untie %d' % (RANK0 + cost, cost, lam, unt))
        print('    ranks', ranks)
        print('    pair shares', {k: round(v, 3) for k, v in share.items()})
    # marginal slope dLambda/dB (per million params) by finite difference on a fine grid
    fine = []
    for trunk in np.linspace(191_122_432, 221_021_839, 31):
        B = int(trunk) - RANK0
        B -= B % G
        lam, ch, cost = dp_simple(items, B)
        fine.append((RANK0 + cost, cost, lam))
    with open(OUT + 't_curve.csv', 'w') as f:
        w = csv.writer(f)
        w.writerow(['trunk', 'B', 'Lambda_ps_wf'])
        for r in fine:
            w.writerow(r)
    json.dump(dict(res=res, rows=[{k: v for k, v in r.items()} for r in rows]), open(OUT + 't_route.json', 'w'),
              indent=1, default=str)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
