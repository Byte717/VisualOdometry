"""S5c: water-filling with cross-pair shared LoRA bases (S5b) vs low-rank only (E020), same 29,786,112 budget.
Per matrix type m one (side, k_s): basis cost o k_s (left) or i k_s (right), paid once; pair p then uses a prefix
k' <= k_s (coefficient cost i k' or o k') plus private PS-split components k (cost k (o + i)), or unties."""
import itertools
import numpy as np
from common import *  # noqa: F401,F403
from research_reset.vodepth import alloc as A  # noqa: E402

B0 = 29786112
PAIRS = ['1-2', '3-4', '5-6', '7-8', '9-10', '11-12', '13-14', '15-16', '17-18']


def item_opts(rec, m, side, ks, nbar):
    o, i = SHAPES[m]
    cap = (o * i) // (2 * (o + i))           # pair break-even rank r*; components up to 2 r*
    opts = [dict(cost=o * i, rho=0.0, choice='untie')]
    coef = i if side == 'left' else o
    for kp in [k for k in rec['kp_list'] if k <= ks]:
        ev = np.asarray(rec[side][str(kp)])
        t = np.concatenate([np.cumsum(ev[::-1])[::-1], [0.0]])
        for c in range(0, 2 * cap + 1, 2):
            cost = kp * coef + c * (o + i)
            if cost >= o * i:
                break
            opts.append(dict(cost=cost, rho=float(t[min(c, len(ev))]) / nbar, choice=f'{side}{kp}+c{c}'))
    return opts


def main(argc, *argv):
    data = {}
    sp = json.load(open(SPECTRA))
    import os
    for m in MATS:
        if not os.path.exists(f'{OUT}/s5b_{m}.json'):       # no shared-basis curves: plain PS low-rank (E020 spectra)
            recs = {x['pair']: x for x in sp['items'] if x['matrix'] == m}
            data[m] = dict(kp=[0], Nbar={p: recs[p]['N'] for p in PAIRS},
                           pairs={p: dict(kp_list=[0], left={'0': recs[p]['sigma2']}, right={'0': recs[p]['sigma2']})
                                  for p in PAIRS})
            print(f'{m}: no s5b curves, low-rank only')
            continue
        r = json.load(open(f'{OUT}/s5b_{m}.json'))
        for p in PAIRS:
            r['pairs'][p]['kp_list'] = r['kp']
        data[m] = r
    # sanity: k'=0 left curve equals the E020 spectrum tail
    chk = max(abs(sum(data[x['matrix']]['pairs'][x['pair']]['left']['0']) - sum(x['sigma2'])) / sum(x['sigma2'])
              for x in sp['items'])
    print('k=0 check (rel diff of totals)', chk)
    configs = {m: [('left', 0)] + [(s, k) for s in ('left', 'right') for k in data[m]['kp'] if k > 0] for m in MATS}
    results = []
    lam_grid = [0.01e-6, 0.015e-6, 0.0223e-6, 0.03e-6]
    best_cfg = {}
    for lam in lam_grid:
        cfg = {}
        for m in MATS:
            o, i = SHAPES[m]
            best = None
            for side, ks in configs[m]:
                tot = (o * ks if side == 'left' else i * ks) * lam
                for p in PAIRS:
                    nb = data[m]['Nbar'][p]
                    tot += min(x['rho'] + lam * x['cost'] for x in item_opts(data[m]['pairs'][p], m, side, ks, nb))
                if best is None or tot < best[0]:
                    best = (tot, side, ks)
            cfg[m] = best[1:]
        best_cfg[lam] = cfg
        print('lambda', lam, cfg, flush=True)
    out = dict(check=chk, lagrangian_configs={str(k): v for k, v in best_cfg.items()}, exact={})
    for cfg in [dict((m, ('left', 0)) for m in MATS)] + list({json.dumps(v): v for v in best_cfg.values()}.values()):
        items, opts = [], []
        basis = 0
        for m in MATS:
            o, i = SHAPES[m]
            side, ks = cfg[m]
            basis += o * ks if side == 'left' else i * ks
            for p in PAIRS:
                items.append((p, m))
                opts.append(item_opts(data[m]['pairs'][p], m, side, ks, data[m]['Nbar'][p]))
        costs = [[x['cost'] for x in os_] for os_ in opts]
        r0 = [max(x['rho'] for x in os_) for os_ in opts]
        gains = [[a - x['rho'] for x in os_] for os_, a in zip(opts, r0)]
        dp = A.solve_mckp(costs, gains, B0 - basis, 1024, 10**6)
        obj = sum(r0) - dp['value']
        picks = {f'{p}:{m}': opts[j][o]['choice'] for j, ((p, m), o) in enumerate(zip(items, dp['choice']))}
        key = json.dumps(cfg)
        out['exact'][key] = dict(objective=obj, basis_params=basis, cost=dp['cost'] + basis, picks=picks)
        print('exact', key, f'basis {basis:,} objective {obj:.5f}', flush=True)
    dump(f'{OUT}/s5c_basis.json', out)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
