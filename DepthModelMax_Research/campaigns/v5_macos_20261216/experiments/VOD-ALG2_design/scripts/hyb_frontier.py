"""HYB: per-pair MLP option frontier (width k x fc1 rank x fc2 rank x untie) in MLP-output units (held-out ho48), exact
parameter costs, the wf operating point, and the best composed option at <= the wf pair-MLP bytes. Post-hoc on the
hyb_pair / hyb_pair_q outputs (no model, no stats). DERIVED numbers from MEASURED local statistics."""
import json
import math
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'out'
D = 1024
WF = {'17-18': (206, 101), '11-12': (189, 86), '5-6': (88, 15)}      # VOD-E020_wf_ps rank map (fc1, fc2)
UNTIE = 'untie'


def rstar(o, i):
    return (o * i) // (2 * (o + i))


def cost_fc1(k, r):
    return 2 * (k * D + k) if r == UNTIE else k * D + 2 * k + 2 * r * (k + D)


def cost_fc2(k, r):
    return 2 * (D * k + D) if r == UNTIE else D * k + 2 * D + 2 * r * (D + k)


def interp(tab, r):
    """log-linear interpolation of a {rank: error} table at rank r."""
    if r in tab:
        return tab[r]
    ks = sorted(x for x in tab if x != UNTIE)
    lo = max(x for x in ks if x <= r)
    hi = min(x for x in ks if x >= r)
    t = (r - lo) / (hi - lo)
    return math.exp((1 - t) * math.log(tab[lo]) + t * math.log(tab[hi]))


def main(argc: int, *argv: str) -> int:
    pairs = argv[1:] or ['17-18', '11-12', '5-6']
    summary = {}
    for p in pairs:
        a, b = p.split('-')
        f2 = json.load(open(OUT / f'pair_{a}_{b}.json'))
        f1 = json.load(open(OUT / f'pairq_{a}_{b}.json'))
        E2 = {}
        for x in f2['rows']:
            if x['ridge_eps'] != 0.1:
                continue
            E2.setdefault(x['k'], {})[x['r']] = x['tot_ho_a'] + x['tot_ho_b']
            E2[x['k']][UNTIE] = x['sch_ho_a'] + x['sch_ho_b']
        E2in = {}
        for x in f2['rows']:
            if x['ridge_eps'] != 0.1:
                continue
            E2in.setdefault(x['k'], {})[x['r']] = x['tot_in_a'] + x['tot_in_b']
        E1 = {}
        for x in f1['rows']:
            E1.setdefault(x['k'], {})[x['r1']] = x['out_ho_a'] + x['out_ho_b']
        for k in E1:
            E1[k][UNTIE] = 0.0
        r1w, r2w = WF[p]
        k0 = 4096
        e_wf2, e_wf1 = interp(E2[k0], r2w), interp(E1[k0], r1w)
        c_wf = cost_fc1(k0, r1w) + cost_fc2(k0, r2w)
        opts = []
        for k in sorted(E2):
            for r1 in list(E1[k]):
                if r1 != UNTIE and r1 > rstar(k, D):
                    continue
                for r2 in list(E2[k]):
                    if r2 != UNTIE and r2 > rstar(D, k):
                        continue
                    c = cost_fc1(k, r1) + cost_fc2(k, r2)
                    opts.append(dict(k=k, r1=r1, r2=r2, cost=c, e2=E2[k][r2], e1=E1[k][r1], e=E2[k][r2] + E1[k][r1]))
        best = min((o for o in opts if o['cost'] <= c_wf), key=lambda o: o['e'])
        best_tied = min((o for o in opts if o['cost'] <= c_wf and o['r1'] != UNTIE and o['r2'] != UNTIE),
                        key=lambda o: o['e'])
        best_full = min((o for o in opts if o['cost'] <= c_wf and o['k'] == 4096), key=lambda o: o['e'])
        opts.sort(key=lambda o: o['cost'])
        front, run = [], math.inf
        for o in opts:
            if o['e'] < run - 1e-12:
                front.append(o)
                run = o['e']
        # exchange rates at the wf point (error per parameter, MLP-output units, held-out)
        dr2 = 49 if r2w + 49 <= 300 else 0
        x_fc2 = (e_wf2 - interp(E2[k0], r2w + 49)) / (cost_fc2(k0, r2w + 49) - cost_fc2(k0, r2w))
        x_fc1 = (e_wf1 - interp(E1[k0], min(r1w + 44, 409))) / (cost_fc1(k0, min(r1w + 44, 409)) - cost_fc1(k0, r1w))
        e_w = interp(E2[3584], r2w) + interp(E1[3584], r1w)
        x_w = (e_w - (e_wf1 + e_wf2)) / (c_wf - cost_fc1(3584, r1w) - cost_fc2(3584, r2w))
        rec = dict(pair=p, wf=dict(r1=r1w, r2=r2w, cost=c_wf, e2=e_wf2, e1=e_wf1, e=e_wf1 + e_wf2),
                   best=best, best_tied=best_tied, best_full_width=best_full,
                   gain_best=best['e'] / (e_wf1 + e_wf2) - 1, gain_tied=best_tied['e'] / (e_wf1 + e_wf2) - 1,
                   rate_fc2_rank=x_fc2, rate_fc1_rank=x_fc1, rate_width_512=x_w,
                   energy_ho=sum(f2['energy_ho'].values()), frontier=front,
                   gelu_check=f1['gelu_check'],
                   E2_untie={k: E2[k][UNTIE] for k in E2}, E2_r0={k: E2[k][0] for k in E2},
                   E1_r0={k: E1[k][0] for k in E1},
                   insample_ratio_k4096_r101=E2[4096][101] / E2in[4096][101])
        summary[p] = rec
        print(f'== pair {p}: MLP output energy (ho, a+b) {rec["energy_ho"]:.3f}')
        print(f'   wf (k 4096, r1 {r1w}, r2 {r2w}): cost {c_wf:,} params; err fc2 {e_wf2:.4f} + fc1 {e_wf1:.4f} = '
              f'{e_wf1 + e_wf2:.4f}')
        for nm, o in (('best', best), ('best tied', best_tied), ('best full width', best_full)):
            print(f'   {nm}: k {o["k"]} r1 {o["r1"]} r2 {o["r2"]} cost {o["cost"]:,} err fc2 {o["e2"]:.4f} + fc1 '
                  f'{o["e1"]:.4f} = {o["e"]:.4f} ({o["e"] / (e_wf1 + e_wf2) - 1:+.1%})')
        print(f'   rates at wf (err/param): fc2 rank {x_fc2:.3e}, fc1 rank {x_fc1:.3e}, width (4096->3584 at wf ranks) '
              f'cost {x_w:.3e} per param saved')
        print(f'   untie-fc2 Schur by k: { {k: round(v, 3) for k, v in rec["E2_untie"].items()} }')
        print(f'   fc1 r0 out-units by k: { {k: round(v, 3) for k, v in rec["E1_r0"].items()} }; '
              f'fc2 ho/in at k4096 r101 {rec["insample_ratio_k4096_r101"]:.3f}')
        print('   frontier:', [(o['k'], o['r1'], o['r2'], round(o['cost'] / 1e6, 3), round(o['e'], 3)) for o in front])
    json.dump(summary, open(OUT / 'hyb_frontier.json', 'w'), indent=1, default=str)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
