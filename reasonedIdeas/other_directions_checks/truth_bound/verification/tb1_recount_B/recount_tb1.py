"""Blind recount of TB1 (reasonedIdeas/other_directions_checks/truth_bound/PREREG.md), written from the prereg alone.

Bootstrap seed 777 (not the prereg's 20261224), on purpose: interval ends should then differ from the
official run only by redraw noise.
usage: ~/.venvs/orin/bin/python -I recount_tb1.py <repository root> <output folder>
"""
import gzip
import json
import math
import os
from collections import defaultdict

import numpy as np

T4_FILE = 'research_autonomy/experiments/X6_claim1/odds_exposed_errors.json.gz'
DIMED_FILE = 'research_autonomy/results/dimed_errors/errors_44runs.npz'
GATE1 = {'ZEDD': 'research_autonomy/experiments/R2/gate1_records/zedd.jsonl.gz',
         'RELLIS-3D': 'research_autonomy/experiments/R2/gate1_records/rellis.jsonl.gz',
         'FIORD': 'research_autonomy/experiments/R2/gate1_records/fiord.jsonl.gz'}
GATE1_OTHER = {'RELLIS-3D': ['research_autonomy/experiments/R2/gate1_records/rellis_nocomp.jsonl.gz']}
# places, c, c_place as printed in Table 4 (copied from research_autonomy/code/paper_numbers_3.py)
TABLE4 = {'iBims-1': (100, .69, .73), 'DDAD': (50, .61, .49), 'HAMMER': (7, .60, .77), 'FIORD': (4, .60, .41),
          'ZEDD': (46, .55, .71), 'NYUv2': (157, .40, .77), 'DIODE': (20, .30, .14), 'ETH3D': (10, .09, .20),
          'RELLIS-3D': (20, -.24, .35), 'KITTI': (28, -.32, .69)}
HEADLINE = ['DDAD', 'KITTI', 'NYUv2', 'iBims-1', 'HAMMER', 'ZEDD']
FIVE = ['moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d', 'foundationgeo']
TRUE_CAMERA_NO_SUFFIX = {'metric3d_v2', 'metricanything_depthmap'}
COMBOS = {'MoGe line': ('moge2', 'metricanything_pointmap'), 'Uni line': ('unidepth_v2', 'unik3d'),
          'four-model average': ('moge2', 'metricanything_pointmap', 'unidepth_v2', 'unik3d')}
SEED, NBOOT, NPLANT, NBOOT_PLANT, ALPHA = 777, 20000, 200, 2000, .05


def two(x, n=2):
    s = f'{x:.{n}f}'
    return s.replace('0.', '.', 1) if s.startswith(('0.', '-0.')) else s


def family(run):
    """Which of the five read models a single run belongs to, or None (DIMED names and gate1 arm names)."""
    r = run.split('/')[0]
    if r.startswith('moge2'):
        return 'MoGe-2'
    if r.startswith('metricanything'):
        return 'MetricAnything'
    if r.startswith('foundationgeo'):
        return 'FoundationGeo'
    if r.startswith('unidepth_v2'):
        return 'UniDepthV2'
    if r.startswith('unik3d'):
        return 'UniK3D'
    return None


def true_camera(run):
    if '/' in run:
        return run.endswith('/K')
    return run.endswith('_withK') or run in TRUE_CAMERA_NO_SUFFIX


def excluded(s, run):
    """Eligibility table of the prereg: True if the predictor is dropped on set s."""
    r = run.split('/')[0]
    if s == 'DDAD':
        return (r.startswith('depthvlm') or r.startswith('metric3d_v2') or r.startswith('da3_metric')
                or r.startswith('metricanything') or run in ('MoGe line', 'four-model average'))
    if s == 'KITTI':
        return r.startswith('metricanything') or run in ('MoGe line', 'four-model average')
    if s == 'ETH3D':
        return r.startswith('unidepth_v2') or run in ('Uni line', 'four-model average')
    return False


def place_index(p):
    """Photo indices of each place, places in sorted label order (explicit loop)."""
    lab = sorted(set(p))
    idx = {j: [] for j in lab}
    for i, j in enumerate(p):
        idx[j].append(i)
    return lab, [idx[j] for j in lab]


def place_means(e, groups):
    """Mean of e over each place's photos, with a plain loop: photos equal within a place."""
    out = []
    for g in groups:
        tot = 0.0
        for i in g:
            tot += float(e[i])
        out.append(tot / len(g))
    return np.array(out)


def pop_sd(x):
    """Population SD (ddof 0), own loop."""
    k = len(x)
    m = 0.0
    for v in x:
        m += float(v)
    m /= k
    ss = 0.0
    for v in x:
        ss += (float(v) - m) ** 2
    return math.sqrt(ss / k)


def boot_sd(X, idx):
    """SD (ddof 0) of each row of X (predictors x places) on each redraw of places idx (B x k): returns R x B."""
    M = X[:, idx]                                   # R x B x k
    k = idx.shape[1]
    mu = M.sum(axis=2, keepdims=True) / k
    return np.sqrt(((M - mu) ** 2).sum(axis=2) / k)


def bound(names, X, idx):
    """B (smallest SD), second smallest, and U = min over runs of the (1 - alpha/R) quantile of the redrawn SD."""
    sd = {n: pop_sd(x) for n, x in zip(names, X)}
    order = sorted(names, key=lambda n: sd[n])
    R = len(names)
    q = 1 - ALPHA / R
    Q = np.quantile(boot_sd(X, idx), q, axis=1)     # numpy default ('linear') quantile
    per = dict(zip(names, Q))
    u_run = min(per, key=per.get)
    return dict(R=R, q=q, B=sd[order[0]], B_run=order[0], second=sd[order[1]] if R > 1 else float('nan'),
                second_run=order[1] if R > 1 else '', U=float(per[u_run]), U_run=u_run, sd=sd, quant=per)


def main(argc: int, *argv: str) -> int:
    root = argv[1] if argc > 1 else os.getcwd()
    out = argv[2] if argc > 2 else os.path.dirname(os.path.abspath(__file__))
    T = json.load(gzip.open(os.path.join(root, T4_FILE), 'rt'))
    assert T['models'] == FIVE, T['models']
    D = np.load(os.path.join(root, DIMED_FILE), allow_pickle=False)
    runs, E, ds = [str(r) for r in D['runs']], D['E'], np.array([str(x) for x in D['ds']])
    assert len(runs) == 44

    sets = {}
    for s, (n_pl, c_pr, cp_pr) in TABLE4.items():
        e5 = np.array(T['sets'][s]['e'], dtype=float)
        p = list(T['sets'][s]['place'])
        n = e5.shape[1]
        lab, groups = place_index(p)
        singles = {}
        if s in GATE1:                              # gate1 arms, matched by moge2/U
            recs = defaultdict(dict)
            for line in gzip.open(os.path.join(root, GATE1[s]), 'rt'):
                r = json.loads(line)
                recs[r['arm']][r['id']] = float(r['e_med'])
            ids = sorted(recs['moge2/U'])
            mv = np.array([recs['moge2/U'][i] for i in ids])
            match = []
            for k in range(n):
                d = np.abs(mv - e5[0, k])
                o = np.argsort(d)
                if d[o[0]] > 1e-6 or d[o[1]] <= 1e-6:
                    raise SystemExit(f'{s}: row {k} has no unique moge2/U match')
                match.append(ids[o[0]])
            if len(set(match)) != n or len(ids) != n:
                raise SystemExit(f'{s}: match is not one to one')
            for m_i, m in enumerate(FIVE):
                for form in ('U', 'K'):
                    arm = f'{m}/{form}'
                    if sorted(recs[arm]) != ids:
                        raise SystemExit(f'{s}: arm {arm} lacks photos')
                    singles[arm] = np.array([recs[arm][i] for i in match])
                w = np.abs(singles[f'{m}/U'] - e5[m_i]).max()
                if w > 1e-6:
                    raise SystemExit(f'{s}: {m}/U differs from Table 4 by {w}')
            for alt in GATE1_OTHER.get(s, []):      # the other RELLIS file must not match
                alt_m = defaultdict(dict)
                for line in gzip.open(os.path.join(root, alt), 'rt'):
                    r = json.loads(line)
                    alt_m[r['arm']][r['id']] = float(r['e_med'])
                print(f'{s}: {os.path.basename(alt)} not used; its moge2/U, set by id order of the used match, differs by up to '
                      f'{max(abs(alt_m["moge2/U"][match[k]] - e5[0, k]) for k in range(n)):.4f}')
            match_note = f'gate1 match by moge2/U: {n} rows, one to one, all five /U arms within 1e-6 of Table 4'
        else:                                       # DIMED, rows in Table 4 order
            rows = np.where(ds == s)[0]
            if len(rows) != n or np.any(np.diff(rows) != 1):
                raise SystemExit(f'{s}: DIMED rows do not line up')
            for j, r in enumerate(runs):
                singles[r] = E[rows, j]
            w = max(np.abs(E[rows, runs.index(m)] - e5[m_i]).max() for m_i, m in enumerate(FIVE))
            if w > 1e-6:
                raise SystemExit(f'{s}: DIMED differs from Table 4 by {w}')
            match_note = f'DIMED rows {rows[0]}..{rows[-1]}, five models within {w:.1e} of Table 4'
        combos = {c: np.mean([e5[FIVE.index(m)] for m in ms], axis=0) for c, ms in COMBOS.items()}
        # S, V and c_place as in truth()
        a, b = place_means(combos['MoGe line'], groups), place_means(combos['Uni line'], groups)
        k = len(lab)
        am, bm = a.sum() / k, b.sum() / k
        cov = float(((a - am) * (b - bm)).sum() / k)
        V = float((((a - am) ** 2).sum() / k + ((b - bm) ** 2).sum() / k) / 2)
        cp = cov / V
        S = math.sqrt(max(cov, 0.0))
        if k != n_pl or two(cp) != two(cp_pr):
            raise SystemExit(f'{s}: places {k} or c_place {cp} not as printed ({n_pl}, {cp_pr})')
        preds = {}                                   # name -> (per-photo errors, group tags)
        for r, v in singles.items():
            tags = {'true camera'} if true_camera(r) else {'camera unknown'}
            if family(r) is not None:
                tags.add('verified five, true camera' if true_camera(r) else 'verified five, camera unknown')
            preds[r] = (v, tags)
        for c, v in combos.items():
            preds[c] = (v, {'camera unknown', 'verified five, camera unknown'})
        sets[s] = dict(lab=lab, groups=groups, k=k, S=S, V=V, cp=cp, cov=cov, preds=preds, note=match_note,
                       PM={r: place_means(v, groups) for r, (v, _) in preds.items()})
        print(f'{s}: {n} photos, {k} places, S {S:.4f}, V {V:.5f}, c_place {cp:.4f} (printed {two(cp_pr)}); {match_note}')

    GROUPS = ['camera unknown', 'true camera', 'verified five, camera unknown', 'verified five, true camera']   # the last is extra
    rng = np.random.default_rng(SEED)
    res = {}
    for s in TABLE4:
        Z = sets[s]
        idx = rng.integers(0, Z['k'], size=(NBOOT, Z['k']))     # one set of place redraws per set, shared by all runs
        for g in GROUPS:
            names = [r for r, (_, tags) in Z['preds'].items() if g in tags and not excluded(s, r)]
            X = np.array([Z['PM'][r] for r in names])
            res[s, g] = bound(names, X, idx)
            res[s, g]['names'] = names

    # positive control (camera unknown, the headline group), then null control
    ctrl = {}
    for s in HEADLINE:
        Z = sets[s]
        names = res[s, 'camera unknown']['names']
        place_of = np.empty(sum(len(g) for g in Z['groups']), dtype=int)
        for j, g in enumerate(Z['groups']):
            place_of[g] = j
        covered, gaps = 0, []
        for _ in range(NPLANT):
            delta = rng.normal(0.0, Z['S'], size=Z['k'])
            X = np.array([place_means(Z['preds'][r][0] - delta[place_of], Z['groups']) for r in names])
            idx = rng.integers(0, Z['k'], size=(NBOOT_PLANT, Z['k']))
            U = bound(names, X, idx)['U']
            sdd = pop_sd(delta)
            covered += U >= sdd
            gaps.append(U - sdd)
        X0 = np.array([place_means(Z['preds'][r][0] - np.zeros(len(place_of))[place_of], Z['groups']) for r in names])
        B0 = min(pop_sd(x) for x in X0)
        if B0 != res[s, 'camera unknown']['B']:
            raise SystemExit(f'{s}: null control fails, {B0} != {res[s, "camera unknown"]["B"]}')
        ctrl[s] = dict(covered=int(covered), passes=covered >= 190, median_gap=float(np.median(gaps)))
        print(f'control {s}: U >= realised SD of the plant in {covered} of {NPLANT} (median U - SD {np.median(gaps):.4f}); null control reproduces B exactly')

    print('\nset | group | places | S | V | c_place | R | B (run) | second (run) | U (run) | B^2/V | U^2/V | min(U^2/V, c_place) | mark')
    rows = []
    for s in TABLE4:
        Z = sets[s]
        for g in GROUPS:
            r = res[s, g]
            if Z['k'] < 10:
                mark = 'too few places to read'
                if g == 'camera unknown' and s in ctrl and not ctrl[s]['passes']:
                    mark += '; bound not reliable'
            else:
                mark = 'PASS' if r['U'] < Z['S'] else 'no pass (U >= S)'
                if g == 'camera unknown' and s in ctrl and not ctrl[s]['passes']:
                    mark += '; bound not reliable'
                if g == 'camera unknown' and s not in ctrl:
                    mark += '; no positive control (not a headline set)'
            share = min(r['U'] ** 2 / Z['V'], Z['cp'])
            rows.append(dict(set=s, group=g, places=Z['k'], S=Z['S'], V=Z['V'], c_place=Z['cp'], n_eligible=r['R'],
                             quantile=r['q'], smallest_sd=r['B'], smallest_run=r['B_run'], second_sd=r['second'],
                             second_run=r['second_run'], upper_U=r['U'], upper_U_run=r['U_run'],
                             B2_over_V=r['B'] ** 2 / Z['V'], U2_over_V=r['U'] ** 2 / Z['V'], max_share_upper=share,
                             mark=mark, eligible=r['names']))
            print(f"{s} | {g} | {Z['k']} | {Z['S']:.4f} | {Z['V']:.5f} | {Z['cp']:.3f} | {r['R']} | {r['B']:.4f} ({r['B_run']}) | "
                  f"{r['second']:.4f} ({r['second_run']}) | {r['U']:.4f} ({r['U_run']}) | {r['B'] ** 2 / Z['V']:.3f} | "
                  f"{r['U'] ** 2 / Z['V']:.3f} | {share:.3f} | {mark}")
            if g == 'camera unknown' and mark.startswith('PASS'):
                print(f"    a truth error unrelated to the runs can give at most {two(r['U'] ** 2 / Z['V'])} of c_place {two(Z['cp'])}")
    kill = all(res[s, 'camera unknown']['U'] >= sets[s]['S'] for s in ('DDAD', 'NYUv2'))
    print(f"\nKILL (U >= S on both DDAD and NYUv2, camera unknown): {'fires' if kill else 'does not fire'}; "
          f"DDAD U {res['DDAD', 'camera unknown']['U']:.4f} vs S {sets['DDAD']['S']:.4f}, "
          f"NYUv2 U {res['NYUv2', 'camera unknown']['U']:.4f} vs S {sets['NYUv2']['S']:.4f}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'recount_results.json'), 'w') as f:
        json.dump(dict(seed=SEED, nboot=NBOOT, rows=rows, control=ctrl, kill=kill,
                       per_run={f'{s}|{g}': {n: [res[s, g]['sd'][n], float(res[s, g]['quant'][n])] for n in res[s, g]['names']}
                                for (s, g) in res}), f, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
