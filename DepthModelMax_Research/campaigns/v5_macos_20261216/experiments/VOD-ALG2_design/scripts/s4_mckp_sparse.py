"""S4: water-filling with coordinate-sparse + low-rank options (S2 curves) vs low-rank only, same 29,786,112 budget."""
import glob
import numpy as np
from common import *  # noqa: F401,F403
from research_reset.vodepth import alloc as A  # noqa: E402

B0 = 29786112


def main(argc, *argv):
    items, opts_lr, opts_all = [], [], []
    for p in ['1-2', '3-4', '5-6', '7-8', '9-10', '11-12', '13-14', '15-16', '17-18']:
        r = json.load(open(f'{OUT}/s2_curves_{p}.json'))
        for m in MATS:
            it = r['items'][m]
            o, i, N = it['out'], it['inp'], it['N']
            s2 = np.array(it['sigma2'])
            base = A.item_options(o, i, s2, N)
            lr = [dict(kind='lr', q=0, k=x['components'], cost=x['cost'], rho=x['rho'], choice=x['choice']) for x in base]
            rho0 = base[0]['rho']
            ext = list(lr)
            ks = it['ks']
            for fam, unit in (('rows', i + 1), ('cols', o + 1)):
                for q, errs in it.get(fam, {}).items():
                    for k, e in zip(ks, errs):
                        cost = k * (o + i) + int(q) * unit
                        if cost < o * i:
                            ext.append(dict(kind=fam, q=int(q), k=k, cost=cost, rho=e / N, choice=f'{fam}{q}+k{k}'))
            items.append((p, m)); opts_lr.append(lr); opts_all.append(ext)
    out = {}
    for name, opts in (('lowrank', opts_lr), ('sparse+lowrank', opts_all)):
        costs = [[x['cost'] for x in os_] for os_ in opts]
        rho0 = [os_[0]['rho'] for os_ in opts]
        gains = [[r0 - x['rho'] for x in os_] for os_, r0 in zip(opts, rho0)]
        for budget in (B0, B0 // 2, 2 * B0):
            dp = A.solve_mckp(costs, gains, budget, 1024, 10**6)
            obj = sum(rho0) - dp['value']
            picks = [opts[j][o] for j, o in enumerate(dp['choice'])]
            kinds = {}
            for (p, m), x in zip(items, picks):
                kinds.setdefault(x['kind'], []).append(f'{p}:{m}:{x["choice"]}')
            out[f'{name}@{budget}'] = dict(objective=obj, cost=dp['cost'], exact=dp['exact'],
                                           n_by_kind={k: len(v) for k, v in kinds.items()},
                                           non_lowrank=[v for k, vs in kinds.items() if k not in ('lr',) for v in vs])
            print(name, budget, f'obj {obj:.5f}', out[f'{name}@{budget}']['n_by_kind'],
                  out[f'{name}@{budget}']['non_lowrank'][:12], flush=True)
    # per-item best rho at a fixed byte cost for a few examples: rows/cols vs low-rank (exchange rate)
    ex = []
    for (p, m), os_ in zip(items, opts_all):
        o, i = SHAPES[m]
        for target in (65536, 262144, 1048576):
            best = {}
            for x in os_:
                if x['cost'] <= target:
                    kk = x['kind'] if x['kind'] == 'lr' or x['k'] > 0 else x['kind'] + '_only'
                    if x['kind'] != 'lr' and x['k'] > 0:
                        kk = x['kind'] + '+lr'
                    best[kk] = min(best.get(kk, 9e9), x['rho'])
            ex.append(dict(pair=p, matrix=m, budget=target, **best))
    out['exchange'] = ex
    dump(f'{OUT}/s4_mckp_sparse.json', out)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
