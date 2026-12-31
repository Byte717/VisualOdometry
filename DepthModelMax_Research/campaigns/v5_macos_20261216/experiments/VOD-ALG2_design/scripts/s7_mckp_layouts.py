"""S7: water-filling over alternative sharing layouts on the same trunk bytes (in48 local objective).
Objective = sum over applications u and matrices m of J_u,m / Nbar_pair(u),m with Nbar from the F9 pair of u (VOD-E020
spectra), i.e. exactly the E020 objective for F9 pairs. Loop groups use S3 curves (fixed W_s: achievable upper bounds),
pairs use exact PS spectra (E020 or S6). Budget = 29,786,112 + 12,582,912 x (F9 shared block-sets freed)."""
import numpy as np
from common import *  # noqa: F401,F403
from research_reset.vodepth import alloc as A  # noqa: E402

B0 = 29786112
SET = 12582912
F9 = ['1-2', '3-4', '5-6', '7-8', '9-10', '11-12', '13-14', '15-16', '17-18']


def pair_items(spec_by, pairs):
    items, opts = [], []
    for p in pairs:
        for m in MATS:
            r = spec_by[(p, m)]
            o, i = SHAPES[m]
            os_ = A.item_options(o, i, np.asarray(r['sigma2']), r['N'])
            items.append((p, m, 'pair'))
            opts.append([dict(cost=x['cost'], rho=x['rho'], choice=x['choice']) for x in os_])
    return items, opts


def group_items(path):
    r = json.load(open(path))
    items, opts = [], []
    for m in MATS:
        it = r['items'][m]
        o, i = it['out'], it['inp']
        cap = (o * i) // (o + i)
        for k, ev in it['ev'].items():
            ev = np.asarray(ev)
            nb = it['Nbar'][k]
            tails = np.concatenate([np.cumsum(ev[::-1])[::-1], [0.0]])
            os_ = [dict(cost=rr * (o + i), rho=float(tails[min(rr, len(ev))]) / nb, choice=rr) for rr in range(cap + 1)]
            os_.append(dict(cost=o * i, rho=0.0, choice='untie'))
            items.append((f'g{r["group"]}', m, f'app{k}'))
            opts.append(os_)
    return items, opts


def solve(items, opts, budget):
    costs = [[x['cost'] for x in os_] for os_ in opts]
    rho0 = [os_[0]['rho'] for os_ in opts]
    gains = [[r0 - x['rho'] for x in os_] for os_, r0 in zip(opts, rho0)]
    dp = A.solve_mckp(costs, gains, budget, 1024, 10**6)
    picks = [(it, opts[j][o]) for j, (it, o) in enumerate(zip(items, dp['choice']))]
    return sum(rho0) - dp['value'], dp, picks


def main(argc, *argv):
    sp = json.load(open(SPECTRA))
    spec_by = {(r['pair'], r['matrix']): r for r in sp['items']}
    import glob, os
    for f in glob.glob(f'{OUT}/s6_spec_*.json'):
        r = json.load(open(f))
        for m, it in r['items'].items():
            spec_by[(r['pair'], m)] = it
    scen = {
        'F9 (baseline)': ([], F9, 0),
        'L4a: loop(1-4) + pairs': (['s3_L4a_r32_split.json'], F9[2:], 1),
        'L4aR: loop(1-4, W_s refit at plan ranks) + pairs': (['s3_L4aR_rplan_split.json'], F9[2:], 1),
        'L6R: loop(1-6, W_s refit at plan ranks) + pairs': (['s3_L6R_rplan_split.json'], F9[3:], 2),
        'L6: loop(1-6) + pairs': (['s3_L6_r48_split.json'], F9[3:], 2),
        'T3: loops(1-3),(4-6) + pairs': (['s3_T3a_r32_split.json', 's3_T3b_r32_split.json'], F9[3:], 1),
        'L4ab: loops(1-4),(5-8) + pairs': (['s3_L4a_r32_split.json', 's3_L4b_r48_split.json'], F9[4:], 2),
        'P3e: period-3 pairs (1,4)(2,5)(3,6) + F9 rest': ([], ['1-4', '2-5', '3-6'] + F9[3:], 0),
        'P3l: F9 + period-3 pairs (13,16)(14,17)(15,18)': ([], F9[:6] + ['13-16', '14-17', '15-18'], 0),
    }
    out = {}
    for name, (groups, pairs, freed) in scen.items():
        if any(not os.path.exists(f'{OUT}/{g}') for g in groups) or any((p, 'qkv') not in spec_by for p in pairs):
            print(name, 'missing inputs; skipped')
            continue
        items, opts = pair_items(spec_by, pairs)
        for g in groups:
            gi, go = group_items(f'{OUT}/{g}')
            items += gi
            opts += go
        res = {}
        for extra in (0, 1, 2):          # budget at the byte-matched point, and with 1 or 2 more freed sets (scaling)
            budget = B0 + SET * freed + (extra - 0) * 0
            if extra:
                continue
            obj, dp, picks = solve(items, opts, budget)
            grp = {}
            for (it, x) in picks:
                grp.setdefault(it[0], {}).setdefault(it[1], []).append(x['choice'])
            per_unit = {}
            for (it, x) in picks:
                per_unit[it[0]] = per_unit.get(it[0], 0.0) + x['rho']
            res = dict(budget=budget, objective=obj, cost=dp['cost'], exact=dp['exact'], choices=grp,
                       rho_by_unit=per_unit)
        out[name] = res
        print(f'{name}: budget {res["budget"]:,} objective {res["objective"]:.5f}', flush=True)
        for u, v in res['rho_by_unit'].items():
            print(f'    {u}: rho {v:.5f}  ranks {res["choices"][u]}')
    dump(f'{OUT}/s7_layouts.json', out)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
