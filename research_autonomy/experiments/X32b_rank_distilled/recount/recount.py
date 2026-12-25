"""Blind recount of X32b from results/run1/records.jsonl and plan.json only.

Follows RULES.md section 5 in its stated order: the do-no-harm gate first
(DISTILL_RECIPE_v3.md: arms pass if probe(50) <= probe(0); F passes if
probe(50) <= tau = 1e-3), then completeness, then floor/conditions/mark only
if the rules say they are read.
"""
import collections
import json
import math
import os

TAU_RULES = 1e-3  # DISTILL_RECIPE_v3.md, do-no-harm gate, F
ARMS = ['C', 'A', 'D', 'E0', 'E1', 'E2']
NUMERIC = ['U_absrel', 'U_e', 'U_n', 'U_bad', 'K_absrel', 'K_e', 'K_n', 'K_bad']


def gate(name: str, probe: dict, tau: float) -> bool:
    p0, p50 = probe.get('0'), probe.get('50')
    if p0 is None or p50 is None:
        return False
    p0, p50 = float(p0), float(p50)
    if not math.isfinite(p50) or (name != 'F' and not math.isfinite(p0)):
        return False  # NaN fails (recipe)
    return p50 <= tau if name == 'F' else p50 <= p0


def main(argc: int, *argv: str) -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    run = os.path.join(here, '..', 'results', 'run1')
    plan = json.load(open(os.path.join(run, 'plan.json')))
    recs = [json.loads(l) for l in open(os.path.join(run, 'records.jsonl')) if l.strip()]

    tau = float(plan['tau_full'])
    print(f'tau: plan.json {tau!r}, rules {TAU_RULES!r}, agree={tau == TAU_RULES}')
    print(f'gate_step in plan: {plan["gate_step"]} (rules: 50)')

    # 1. gate reading
    fails, agree_all = [], True
    for name in ['F'] + ARMS:
        tr = plan['arms'][name]['train']
        pr = tr['probe']
        ok = gate(name, pr, tau)
        stored = tr.get('gate')
        agree = (stored == ok)
        agree_all &= agree
        rule = f'p50<=tau={tau:g}' if name == 'F' else 'p50<=p0'
        print(f'gate {name}: p0={float(pr["0"]):.6g} p50={float(pr["50"]):.6g} '
              f'rule {rule} -> {"PASS" if ok else "FAIL"}; stored={stored} agree={agree}; '
              f'steps_run={tr.get("steps_run")} skipped={tr.get("skipped")} nonfinite={tr.get("nonfinite")}')
        if not ok:
            fails.append(name)
    print(f'stored gate booleans all agree: {agree_all}')

    # data inventory
    pairs = collections.Counter((r['arm'], r['stage']) for r in recs)
    print(f'records: {len(recs)}; photos (distinct id): {len({r["id"] for r in recs})}; '
          f'places: {len({r["place"] for r in recs})}')
    print('(arm, stage) counts: ' + ', '.join(f'({a},{s})={n}' for (a, s), n in sorted(pairs.items())))
    after = {k: n for k, n in pairs.items() if k[1] != 'ref' and k[0] != 'full'}
    print(f'non-full records present: {after if after else "none"}')

    nonfinite = [(i, r['arm'], r['stage'], r['id'], k) for i, r in enumerate(recs)
                 for k in NUMERIC if k in r and not math.isfinite(float(r[k]))]
    print(f'records with non-finite values: {len(nonfinite)} {nonfinite[:10]}')
    bad = sum(r.get('K_bad', 0) for r in recs), sum(r.get('U_bad', 0) for r in recs)
    print(f'bad-pixel totals (K, U): {bad}')

    full = [r for r in recs if r['arm'] == 'full']
    mk = sum(r['K_absrel'] for r in full) / len(full)
    mu = sum(r['U_absrel'] for r in full) / len(full)
    print(f'full model (n={len(full)}): mean AbsRel_K={mk:.6f}, mean AbsRel_U={mu:.6f} (description)')

    # 2-3. family reading and mark, in the rules' order
    if fails:
        print(f'gate failures: {fails} -> family NOT READ (RULES section 5, "The gate comes first").')
        print('Not computed: completeness (NOT DECIDED), informative floor, conditions 1-3, '
              'A - mean(E) interval: the rules give no mark once a gate fails'
              + (' and F failing means nothing is evaluated after training (section 4).' if 'F' in fails else '.'))
        print('MARK: NOT READ: RECIPE HARMS')
        return 0
    print('All gates pass; floor/conditions would follow, but this recount stops here '
          '(not reached in this data).')
    return 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
