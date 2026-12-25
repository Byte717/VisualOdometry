"""T01 #1: PA1 merges shared-bias-1 and error-model-1 into one kill unit (R3.sb1-em1).
RULES.md item 1 counts each test of a bundling ledger row as a unit, naming the R3 exploration (26 ideas) as the example.
Original: units.json as committed. Fixed: the unit split into its two ideas, each with its own extracted conditions."""
import json
import os

from _t01_common import RA, load, tally, line, unit_class


def main(argc: int, *argv: str) -> int:
    ext, ids, gate = load()
    base = {i: ext[i] for i in ids}
    print('ORIGINAL (units.json as committed):\n  ' + tally(base))
    print('Evidence:')
    line('reasonedIdeas/other_directions_checks/power_audit/RULES.md', 15, 16)
    led = [json.loads(r) for r in open(os.path.join(RA, 'EXPERIMENT_LEDGER.jsonl')) if r.strip()]
    print('    ledger R3.explore status:', [r['status'] for r in led if r['id'] == 'R3.explore'])
    line('research_autonomy/experiments/R3_explore/RESULTS.md', 1)
    line('research_autonomy/experiments/R3_explore/capacity/RESULT.md', 40, 41, 120)
    ideas = json.load(open(os.path.join(RA, 'experiments/R3_explore/ideas_agents.json')))
    ideas = ideas if isinstance(ideas, list) else ideas.get('ideas', [])
    for x in ideas:
        if x.get('id') in ('shared-bias-1', 'error-model-1'):
            print(f"    ideas_agents {x['id']} kill_threshold: {x['kill_threshold'][:110]!r}")
    r3 = [i for i in ids if i.startswith('R3.')]
    print(f'  R3 units in units.json: {len(r3)} (Table 6 / N115 count 26 R3 ideas rejected)')
    u = base.pop('R3.sb1-em1')
    c = u['conditions']
    assert all(x['name'].startswith('shared-bias-1') for x in c[:2]) and all(x['name'].startswith('error-model-1') for x in c[2:])
    base['R3.sb1'] = dict(u, conditions=c[:2])
    base['R3.em1'] = dict(u, conditions=c[2:])
    print(f"  split classes: R3.sb1 {unit_class(base['R3.sb1'])}, R3.em1 {unit_class(base['R3.em1'])}; flags {u.get('proxy_flags')}")
    print('FIXED (one unit per idea, RULES item 1):\n  ' + tally(base))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
