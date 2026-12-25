"""Blind recount of X32c (own code; reads only records.jsonl and plan.json)."""
import json
import math
import os

import numpy as np

VERDICT = ['C', 'A', 'D', 'E0', 'E1', 'E2']
ES = ['E0', 'E1', 'E2']
N_PHOTOS = 200


def main(argc: int, *argv: str) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    run = os.path.join(here, '..', 'results', 'run1')
    plan = json.load(open(os.path.join(run, 'plan.json')))
    recs = [json.loads(l) for l in open(os.path.join(run, 'records.jsonl')) if l.strip()]
    arms = plan['arms']

    # 1. gate reading
    tau = plan['tau_full']
    print(f'tau_full (plan) = {tau}  (RULES: F gate threshold not restated numerically; '
          f'consistent with (iii) passing at 0.00077 and (ii) at 0.000021)')
    gate_ok = True
    fp = arms['F']['train']['probe']
    f_gate = fp['50'] <= tau
    print(f"F: probe0={fp['0']:.6g} probe50={fp['50']:.6g} <= tau -> {f_gate}; stored gate={arms['F']['train']['gate']}"
          f" match={f_gate == arms['F']['train']['gate']}")
    gate_ok &= f_gate
    for a in VERDICT:
        t = arms[a]['train']
        g = t['probe']['50'] <= t['probe']['0']
        gate_ok &= g
        print(f"{a}: probe0={t['probe']['0']:.6g} probe50={t['probe']['50']:.6g} gate={g} stored={t['gate']} match={g == t['gate']}")
    a3_ran = 'A_iii' in arms or 'A_iii' in plan.get('arms_done', []) or any(r['arm'] == 'A_iii' for r in recs)
    print(f"A_iii: in plan.plan={'A_iii' in plan['plan']}, in plan.arms={'A_iii' in arms}, "
          f"in arms_done={'A_iii' in plan.get('arms_done', [])}, records={sum(r['arm']=='A_iii' for r in recs)} -> ran={a3_ran}")
    if not gate_ok:
        print('MARK: NOT READ: RECIPE HARMS')
        return 0

    # 2. completeness
    def stage(arm, st):
        d = {}
        for r in recs:
            if r['arm'] == arm and r['stage'] == st:
                d[r['id']] = r
        return d

    full = stage('full', 'ref')
    after = {a: stage(a, 'after') for a in VERDICT}
    decided = True
    print(f'full ref photos: {len(full)}')
    decided &= len(full) == N_PHOTOS
    ids = sorted(full)
    for a in VERDICT:
        t = arms[a]['train']
        frac = (t['skipped'] + t['nonfinite']) / max(t['steps_run'], 1)
        ok = len(after[a]) == N_PHOTOS and set(after[a]) == set(ids) and t['steps_run'] == t['steps'] and frac <= 0.02
        print(f"{a}: after photos={len(after[a])} same ids={set(after[a]) == set(ids)} steps_run={t['steps_run']}/{t['steps']} "
              f"skipped={t['skipped']} nonfinite={t['nonfinite']} frac={frac:.4f} ok={ok}")
        decided &= ok
    if not decided:
        print('MARK: NOT DECIDED')
        return 0

    # matrices: photo x arm
    place = [full[i]['place'] for i in ids]
    for a in VERDICT:
        assert all(after[a][i]['place'] == full[i]['place'] for i in ids)
    X = {'full': np.array([full[i]['K_absrel'] for i in ids], float)}
    for a in VERDICT:
        X[a] = np.array([after[a][i]['K_absrel'] for i in ids], float)
    assert all(np.all(np.isfinite(v)) for v in X.values())
    X['Em'] = (X['E0'] + X['E1'] + X['E2']) / 3.0
    mean = {k: float(v.mean()) for k, v in X.items()}

    # 3. floor
    full_m = mean['full']
    ratios = {a: mean[a] / full_m for a in VERDICT}
    kbad = sum(after['C'][i]['K_bad'] for i in ids)
    kn = sum(after['C'][i]['K_n'] for i in ids)
    cbad = kbad / kn
    print(f'full AbsRel_K mean = {full_m:.6f}')
    for a in VERDICT + ['Em']:
        print(f'{a}: AbsRel_K mean = {mean[a]:.6f}  ratio to full = {mean[a] / full_m:.4f}')
    print(f'C bad K pixel fraction = {kbad}/{kn} = {cbad:.6%}')
    floor = ratios['C'] >= 3 or cbad > 0.01 or (ratios['A'] >= 3 and all(ratios[e] >= 3 for e in ES))
    print(f'floor (UNINFORMATIVE) = {floor}')

    # 4. bootstrap
    places = sorted(set(place))
    pidx = {p: j for j, p in enumerate(places)}
    g = np.array([pidx[p] for p in place])
    G = len(places)
    cnt = np.bincount(g, minlength=G).astype(float)
    S = {k: np.bincount(g, weights=v, minlength=G) for k, v in X.items()}
    rng = np.random.default_rng(20261225)
    B = 10000
    draws = rng.integers(0, G, size=(B, G))
    W = np.zeros((B, G))
    for b in range(B):
        W[b] = np.bincount(draws[b], minlength=G)
    n = W @ cnt
    M = {k: (W @ s) / n for k, s in S.items()}
    print(f'drives (clusters) = {G}; photos = {len(ids)}; B = {B}')

    def ci(v):
        lo, hi = np.percentile(v, [2.5, 97.5])
        return float(lo), float(hi)

    c1_pt = 1 - mean['A'] / mean['C']
    c1_lo, c1_hi = ci(1 - M['A'] / M['C'])
    cond1 = c1_pt >= 0.10 and c1_lo > 0
    c2_pt = mean['D'] - mean['C']
    c2_lo, c2_hi = ci(M['D'] - M['C'])
    cond2 = c2_lo > 0
    c3_pt = mean['A'] - mean['Em']
    c3_lo, c3_hi = ci(M['A'] - M['Em'])
    a_below_all = all(mean['A'] < mean[e] for e in ES)
    cond3 = a_below_all and c3_hi < 0
    print(f'cond1: 1-A/C = {c1_pt:.4f} CI [{c1_lo:.4f}, {c1_hi:.4f}] -> {cond1}')
    print(f'cond2: D-C = {c2_pt:.5f} CI [{c2_lo:.5f}, {c2_hi:.5f}] -> {cond2}')
    print(f'cond3: A below every E = {a_below_all}; A-mean(E) = {c3_pt:.5f} CI [{c3_lo:.5f}, {c3_hi:.5f}] -> {cond3}')
    kill = c3_hi >= 0
    print(f'KILL criterion (A-mean(E) interval includes 0 or above) = {kill}')
    if floor:
        mark = 'UNINFORMATIVE'
    elif cond1 and cond2 and cond3:
        mark = 'PASS'
    elif kill:
        mark = 'KILL'
    else:
        mark = 'NEITHER'
    print(f'MARK: {mark}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
