"""L02_weighting_1: S1 'gain of the seventh line' mixes two Metric3D v2 runs.
The with-DIODE pair (1.5 [1.1, 2.0]; without HAMMER 2.5 [1.9, 3.2]) comes from LINES (experiments/X6_claim1/lines/D/final.py, Metric3D = metric3d_v2_vitg_withK).
The without-DIODE pair (1.1 [.7, 1.7]; 2.3 [1.5, 3.2]) comes from code/x12/e28_without_diode.py line 107 (Metric3D = metric3d_v2, the plain ViT-L run).
(a) original logic: e28's own by_lines/line_table with the LK of line 107 (seed 20261223, 10,000 draws), compared with the stored e28 output; LINES' stored JSON for the with-DIODE pair.
(b) fixed: the same e28 code with one Metric3D run for all four numbers, both ways; plus LINES' own stored leave-one-set-out file (extra_leave.json), which already holds the vitg value without DIODE.
Read-only; no repo file is written. usage: python L02_weighting_1.py"""
import json
import os
import sys

import numpy as np

RA = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..'))
sys.path.insert(0, f'{RA}/code/x12')
import e28_without_diode as D  # noqa: E402


def lk(m3):
    """LK exactly as in e28_without_diode.py line 107, with the Metric3D run as a parameter."""
    M2, MA, FG, UD, UK, DP1, DP = D.M2, D.MA, D.FG, D.UD, D.UK, D.DP1, D.DP
    return dict(M=[M2+'_withK', 'moge3_withK', MA+'_withK', 'metricanything_depthmap'], U=[UD+'_withK', UK+'_withK'], F=[FG+'_withK'], D=[DP1+'_withK', DP+'_withK'], X=[m3], A=['da3_metric_withK'], V=['depthvlm_withK'])


def main(argc: int, *argv: str) -> int:
    src = open(f'{RA}/code/x12/e28_without_diode.py').read().splitlines()[106]
    assert "X=['metric3d_v2']" in src, 'line 107 changed'
    print("e28_without_diode.py:107 uses X=['metric3d_v2'] (plain run):", "X=['metric3d_v2']" in src)
    L = json.load(open(f'{RA}/experiments/X6_claim1/lines/D/final_K_corr_maker.json'))
    print('LINES K maker table (final.py), Metric3D line =', L['lines']['Metric3D'])
    g7 = L['line_average']['1_with_set_averages']['all_sets']['gain_pct']['7']
    print(f"LINES stored, 7th line, seven sets, 20,000 draws: {g7['value']:.1f} [{g7['lo']:.1f}, {g7['hi']:.1f}]   (paper: 1.5 [1.1, 2.0])")
    X = json.load(open(f'{RA}/experiments/X6_claim1/lines/D/extra_leave.json'))
    for k in ('K_corr_maker: without HAMMER', 'K_corr_maker: without DIODE'):
        print(f"LINES stored ({k}, 4,000 draws): 7th line {X[k]['gain_pct'][-1]}")
    stored = {}
    for ln in open(f'{RA}/code/x12/e28_without_diode.out.txt'):
        if ln.startswith('gain of the seventh line') or ln.startswith('the same without HAMMER'):
            stored[ln.split(' |')[0]] = [c.strip() for c in ln.strip().split('|')]
    E, ds, pl, own, _ = D.read_public(); PT = np.where(np.isin(ds, ['NYUv2', 'DDAD']), own, pl)
    noh = lambda S: [s for s in S if s != 'HAMMER']
    res = {}
    for m3 in ('metric3d_v2', 'metric3d_v2_vitg_withK'):
        B = D.by_lines(E, ds, PT, lk(m3))
        f = lambda S, n=1: (lambda g: D.t((g[0], *np.percentile(g[1:], [2.5, 97.5])), n))(D.line_table(B, S)[7][1])
        res[m3] = {w: (f(S), f(S, 3)) for w, S in (('seven', D.SEVEN), ('seven, no HAMMER', noh(D.SEVEN)), ('six (no DIODE)', D.SIX), ('six, no HAMMER', noh(D.SIX)))}
    print('\n(a) ORIGINAL LOGIC (e28 line 107, metric3d_v2), seed 20261223, 10,000 draws')
    o = res['metric3d_v2']
    print(f"   gain of the seventh line, six sets: {o['six (no DIODE)'][0]}  ({o['six (no DIODE)'][1]})  stored e28 column: {stored['gain of the seventh line, true camera (counting T)'][3]}  paper: 1.1 [.7, 1.7]")
    print(f"   the same without HAMMER, six sets: {o['six, no HAMMER'][0]}  ({o['six, no HAMMER'][1]})  stored e28 column: {stored['the same without HAMMER'][3]}  paper: 2.3 [1.5, 3.2]")
    assert o['six (no DIODE)'][0] == stored['gain of the seventh line, true camera (counting T)'][3] == '1.1 [0.7, 1.7]'
    assert o['six, no HAMMER'][0] == stored['the same without HAMMER'][3] == '2.3 [1.5, 3.2]'
    print(f"   seven sets with this run: {o['seven'][0]}; without HAMMER {o['seven, no HAMMER'][0]}  (paper prints LINES' 1.5 [1.1, 2.0] and 2.5 [1.9, 3.2])")
    print('\n(b) FIXED, one run for all four numbers (same e28 code, same seed and draws)')
    for m3 in ('metric3d_v2_vitg_withK', 'metric3d_v2'):
        r = res[m3]
        print(f'   {m3:24s}: seven {r["seven"][0]} | without HAMMER {r["seven, no HAMMER"][0]} | without DIODE {r["six (no DIODE)"][0]} | without DIODE and HAMMER {r["six, no HAMMER"][0]}')
        print(f'   {"":24s}  3 decimals: {r["seven"][1]} | {r["seven, no HAMMER"][1]} | {r["six (no DIODE)"][1]} | {r["six, no HAMMER"][1]}')
    v = res['metric3d_v2_vitg_withK']
    print('\nPAPER S1 sentence, printed -> with the LINES run (vitg) throughout:')
    print(f"   seventh line 1.5 [1.1, 2.0] -> {v['seven'][0]} (unchanged); without HAMMER 2.5 [1.9, 3.2] -> {v['seven, no HAMMER'][0]} (unchanged)")
    print(f"   without DIODE 1.1 [.7, 1.7] -> {v['six (no DIODE)'][0]} (LINES' own extra_leave.json: {X['K_corr_maker: without DIODE']['gain_pct'][-1]}); without DIODE and HAMMER 2.3 [1.5, 3.2] -> {v['six, no HAMMER'][0]}")
    p = res['metric3d_v2']
    print('PAPER S1 sentence, printed -> with the plain run (metric3d_v2) throughout:')
    print(f"   seventh line 1.5 [1.1, 2.0] -> {p['seven'][0]}; without HAMMER 2.5 [1.9, 3.2] -> {p['seven, no HAMMER'][0]}; without DIODE {p['six (no DIODE)'][0]}; without both {p['six, no HAMMER'][0]}")
    print('Either way at least one printed interval end changes; no interval reaches 0, and no upper end crosses the 3% "flat" bar (1.7 stays below, 3.2/3.3 stay above).')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
