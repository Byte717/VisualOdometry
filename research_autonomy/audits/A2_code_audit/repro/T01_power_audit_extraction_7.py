"""T01 #7: R3.sweep.1 (shared-bias-3). The kill clause that fired is a conjunction: gain < 3% AND no family moved >= .03 toward zero.
The extraction stores its two halves as two conditions and classify.unit_class ORs them, so the gain half alone makes the unit informative,
though RULES.md:57 grants that only to a condition that 'alone settles the kill'. The frozen PLAN decides on the ensemble.
Original: two independent conditions. Fixed: the clause classed as a conjunction (its weaker half)."""
import json
import os

from _t01_common import RA, load, tally, line, cond_class, unit_class

RANK = {'informative': 0, 'borderline': 1, 'unreadable': 2}


def main(argc: int, *argv: str) -> int:
    ext, ids, gate = load()
    base = {i: ext[i] for i in ids}
    print('ORIGINAL (halves ORed):\n  ' + tally(base))
    print('Evidence:')
    ideas = json.load(open(os.path.join(RA, 'experiments/R3_explore/ideas_agents.json')))
    ideas = ideas if isinstance(ideas, list) else ideas.get('ideas', [])
    print('    ideas_agents shared-bias-3 kill_threshold:', repr([x for x in ideas if x.get('id') == 'shared-bias-3'][0]['kill_threshold']))
    line('research_autonomy/experiments/R3_explore/gpu-sweep/PLAN.md', 7, None, 200)
    ens = json.load(open(os.path.join(RA, 'experiments/R3_explore/gpu-sweep/result.json')))['shared-bias-3']['ENSEMBLE']
    print(f"    result.json ENSEMBLE: median_sd {ens['median_sd']:.4f} (clause 1 needs < .03: not fired); best_move {ens['best_move']}; gain {[round(g, 1) for g in ens['average']['gain']]}")
    line('research_autonomy/experiments/R3_explore/gpu-sweep/CHECK_B.md', 15, 16, 200)
    line('reasonedIdeas/other_directions_checks/power_audit/RULES.md', 57)
    halves = base['R3.sweep.1']['conditions']
    cls = [cond_class(c) for c in halves]
    print(f'  halves: {[(c["name"][:40], c["bar"], c["ci_low"], c["ci_high"]) for c in halves]} -> {cls}')
    conj = max(cls, key=RANK.get)
    print(f"  unit class: original {unit_class(base['R3.sweep.1'])}; clause as a conjunction {conj}")
    fixed = dict(base)
    fixed['R3.sweep.1'] = dict(base['R3.sweep.1'], conditions=[halves[1]])  # weaker half carries the clause's class
    assert unit_class(fixed['R3.sweep.1']) == conj
    print('FIXED (AND clause classed by its weaker half):\n  ' + tally(fixed))
    b = json.loads(json.dumps(fixed))
    b['R3.sweep.1']['conditions'] = [dict(halves[1], ci_low=-.025, ci_high=.066)]
    print("ALSO (move half given the checker's all-scene interval .035 [-.025, .066], CHECK_B.md:16):\n  " + tally(b))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
