"""HYB: exact parameter accounting of hybrid trunks (tie ranks x MLP widths x heads x untie/drop), checked against the
repository's own counters, plus a Lagrangian + exact-DP MCKP demo on the measured pair-MLP frontiers. CPU, tiny."""
import csv
import json
import math
import sys
from pathlib import Path

REPO = Path('/Users/Shared/Code/Projects/VisualOdometry')
sys.path.insert(0, str(REPO))
EXP = REPO / 'DepthModelMax_Research/campaigns/v5_macos_20261216/experiments'
OUT = Path(__file__).resolve().parent / 'out'
d, m, H, h = 1024, 4096, 16, 64
EMBED = 3 * 14 * 14 * d + d + 1370 * d + d + d + 2 * d          # patch embed + cls + pos + mask + final norm
UNTIE = 'untie'


def untied_block(kappa=m, heads=H):
    """8d (norms, LayerScales, proj bias) + H' h (4d + 3) (qkv rows+biases, proj cols) + kappa (2d + 1) (MLP)."""
    return 8 * d + heads * h * (4 * d + 3) + kappa * (2 * d + 1)


def tied_pair(kappa=m, heads=H, r=None):
    """Two applications sharing every matrix not marked 'untie'; 2r split (r_a = r_b = r when 2r <= min(out, in)).
    r: {qkv, proj, fc1, fc2: rank | 'untie'}."""
    r = r or {}
    shapes = {'qkv': (3 * heads * h, d), 'proj': (d, heads * h), 'fc1': (kappa, d), 'fc2': (d, kappa)}
    total = 2 * (8 * d + 3 * heads * h + kappa)          # private: norms 4d, ls 2d, proj bias d, fc2 bias d, qkv bias, fc1 bias
    for x, (o, i) in shapes.items():
        rx = r.get(x, 0)
        if rx == UNTIE:
            total += 2 * o * i
        else:
            ra = min(rx, min(o, i))
            rb = min(2 * rx, min(o, i)) - ra
            total += o * i + (ra + rb) * (o + i)
    return total


def trunk(untied, pairs):
    return EMBED + sum(untied_block(**u) for u in untied) + sum(tied_pair(**p) for p in pairs)


def main(argc: int, *argv: str) -> int:
    from research_reset.vodepth import tying as T
    from research_reset.vodepth import alloc as A
    res = {}
    res['L'] = trunk([{} for _ in range(24)], [])
    assert res['L'] == 304_368_640, res['L']
    # T-ps+wf (VOD-E020_wf_ps rank map)
    wf = {}
    for row in csv.DictReader(open(EXP / 'VOD-E020_wf_ps/waterfill.csv')):
        wf.setdefault(row['pair'], {})[row['matrix']] = UNTIE if row['choice'] == 'untie' else int(row['choice'])
    pairs = [dict(r=wf[f'{a}-{a + 1}']) for a in range(1, 19, 2)]
    res['T-ps+wf'] = trunk([{} for _ in range(6)], pairs)
    doc = json.load(open(EXP / 'VOD-E020_wf_ps/rank_map.json'))
    _, canon = T.parse_rank_map(doc)
    spec = A._with_rank(T.variant('F9', 24), 101, canon)
    res['T-ps+wf (tying.spec_trunk_params)'] = T.spec_trunk_params(spec, d, m)
    assert res['T-ps+wf'] == res['T-ps+wf (tying.spec_trunk_params)'] == 220_908_544, res
    res['F9 rank 0'] = trunk([{} for _ in range(6)], [dict(r={}) for _ in range(9)])
    keep = {int(r['block']): int(r['mlp_keep']) for r in csv.DictReader(open(EXP / 'VOD-E018_wridge_plan/block_keep.csv'))
            if r['name'] == 'Wobs-global+ridge'}
    res['W-ridge'] = trunk([dict(kappa=keep[k]) for k in range(24)], [])
    assert res['W-ridge'] == 221_015_320, res['W-ridge']
    # HYB-dom (DERIVED): T-ps+wf with the measured pairs' MLP replaced by the best composed option at <= bytes
    fr = json.load(open(OUT / 'hyb_frontier.json'))
    hyb_pairs = []
    swapped = {}
    for a in range(1, 19, 2):
        key = f'{a}-{a + 1}'
        r = dict(wf[key])
        kappa = m
        if key in fr:
            b = fr[key]['best']
            kappa = int(b['k'])
            r['fc1'] = b['r1'] if b['r1'] == UNTIE else int(b['r1'])
            r['fc2'] = b['r2'] if b['r2'] == UNTIE else int(b['r2'])
            swapped[key] = dict(kappa=kappa, fc1=r['fc1'], fc2=r['fc2'])
        hyb_pairs.append(dict(kappa=kappa, r=r))
    res['HYB-dom (measured pairs swapped)'] = trunk([{} for _ in range(6)], hyb_pairs)
    res['HYB-dom swaps'] = swapped
    res['cap'] = 221_021_839
    for k, v in res.items():
        print(k, f'{v:,}' if isinstance(v, int) else v)
    # Lagrangian + exact DP demo over the measured pair-MLP groups (frontier options; costs in params)
    groups = sorted(fr)
    B = sum(fr[g]['wf']['cost'] for g in groups)
    demo = {}
    for label, sens in (('s=1 (absolute output units)', {g: 1.0 for g in groups}),
                        ('s=1/E_mlp (relative to the pair MLP output energy)',
                         {g: 1.0 / fr[g]['energy_ho'] for g in groups})):
        opts = {g: [(int(o['cost']), sens[g] * float(o['e']), (o['k'], o['r1'], o['r2'])) for o in fr[g]['frontier']]
                for g in groups}

        def pick(lam):
            return {g: min(opts[g], key=lambda o: o[1] + lam * o[0]) for g in groups}
        lo, hi = 0.0, 1.0
        while sum(o[0] for o in pick(hi).values()) > B:
            hi *= 2
        for _ in range(200):
            mid = (lo + hi) / 2
            if sum(o[0] for o in pick(mid).values()) > B:
                lo = mid
            else:
                hi = mid
        p = pick(hi)
        primal = sum(o[1] for o in p.values())
        dual = sum(min(o[1] + hi * o[0] for o in opts[g]) for g in groups) - hi * B
        base = {g: min(o[0] for o in opts[g]) for g in groups}
        gran = 1024
        costs = [[o[0] - base[g] for o in opts[g]] for g in groups]
        costs_r = [[-(-c // gran) * gran for c in cs] for cs in costs]
        gains = [[-o[1] for o in opts[g]] for g in groups]
        dp = A.solve_mckp(costs_r, gains, B - sum(base.values()), granularity=gran)
        exact = {g: opts[g][dp['choice'][j]] for j, g in enumerate(groups)}
        wf_val = sum(sens[g] * fr[g]['wf']['e'] for g in groups)
        demo[label] = dict(budget=B, lambda_=hi, lagrangian_pick={g: p[g][2] for g in groups},
                           lagrangian_value=primal, dual_bound=dual,
                           dp_pick={g: exact[g][2] for g in groups},
                           dp_value=sum(o[1] for o in exact.values()),
                           dp_cost=sum(o[0] for o in exact.values()), wf_value=wf_val)
        print(label, json.dumps(demo[label], default=str))
    json.dump(dict(accounting=res, demo=demo), open(OUT / 'hyb_account.json', 'w'), indent=1, default=str)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
