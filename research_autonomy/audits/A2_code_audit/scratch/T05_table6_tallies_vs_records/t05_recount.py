"""T05 (A2 round 2): Table 6 tallies against each test's own record. Read-only.
usage: py.sh t05_recount.py"""
import collections
import json
import re
import sys

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'


def main(argc: int, *argv: str) -> int:
    # 1. Row 9, as code/paper_numbers_3.py:67-70 classifies the ledger
    kind = {'rejected': ('killed', 'KILL'), 'gate': ('stopped',), 'not shown': ('not shown', 'between', 'OPEN, not resolved'), 'not valid': ('not valid', 'not read', 'NOT READ for both encoders'), 'broken off': ('STOPPED, NOT FINISHED',), 'number only': ('number only',), 'describe': ('described',)}
    L = [json.loads(l) for l in open(f'{RA}/EXPERIMENT_LEDGER.jsonl') if l.strip()]
    C = collections.defaultdict(list)
    for r in L:
        if r['id'].startswith('X'):
            C[next((k for k, v in kind.items() if r['status'] in v), 'met a mark (default)')].append(r['id'])
    print('as printed:', {k: len(v) for k, v in C.items()})
    # K53's own SPEC: "Explanation only. No mark" -> same class as K42 and X6.LINES ("no mark")
    spec = open(f'{RA}/experiments/X10/K53/SPEC.md').read()
    print('K53 SPEC says no mark:', 'No mark, no method' in spec, '| K42 amendment says no mark:', 'no mark, no PASS' in open(f'{RA}/experiments/X4/K42/AMENDMENT_1.md').read())
    D = {k: list(v) for k, v in C.items()}; D['met a mark (default)'].remove('X10.K53'); D['describe'].append('X10.K53')
    print('by the records:', {k: len(v) for k, v in D.items()})
    k1b = open(f'{RA}/experiments/X4/K1b/RESULT.md').read(); am = open(f'{RA}/experiments/X4/K1b/AMENDMENT_1.md').read()
    print('K1b registered X1.7 kill rule:', '**X1.7.** Arm 8: correlation of r in with r out of the untouched host, within family. Below .30: killed.' in am, '| killed in result:', '**killed** by its rule' in k1b, '| swapper closed:', 'The swapper is closed.' in k1b)
    # 2. N117/N118 from judge_log.jsonl, and the records that say judge-half reads went unlogged
    J = [json.loads(l) for l in open(f'{RA}/experiments/R3_explore/judge_log.jsonl') if l.strip()]
    print('judge_log lines', len(J), 'check lines', sum(r['note'].strip().lower().startswith('check') for r in J))
    pat = re.compile(r'(not logged|not in the log|without a logged look|without logging|outside `?lib\.judge`?|outside it I read|computed twice)', re.I)
    import glob
    for f in sorted(glob.glob(f'{RA}/experiments/R3_explore/*/*.md')):
        for i, t in enumerate(open(f), 1):
            m = pat.search(t)
            if m: print('  unlogged:', f.split('R3_explore/')[1], i, m.group(0))
    print('ideas with no judge_log line:', sorted({'weak-supervision-1', 'test-time-1'} - {r['idea'] for r in J}))
    # 3. Row 1: written kill rule against final verdict
    W = [('driver-6', 'per-pixel-size/PLAN.md', 'at least 4 of 7 sets (point estimate)', 'per-pixel-size/CHECK.md', 'driver-6: rule met, but the gain is explained. Final: inconclusive'),
         ('weak-supervision-1', 'rangefinder/PLAN.md', 'Kill (idea text): sd > .08 on either set', 'rangefinder/CHECK.md', 'weak-supervision-1 step 1: tester says survived. Final: inconclusive'),
         ('driver-5', 'focal-gain/PLAN.md', 'Kill (as written): gain over the frozen ensemble under 3%, or a changes sign across folds', 'focal-gain/RESULT.md', 'driver-5: written kill rule not triggered')]
    for n, p, rule, c, fin in W:
        print(f'  {n}: rule in plan {rule in open(f"{RA}/experiments/R3_explore/{p}").read()}; record "{fin}" found {fin in open(f"{RA}/experiments/R3_explore/{c}").read()}')
    print('  values: driver-6 4 of 7 sets >= 10% (rule >= 4); weak-supervision-1 sd .07956 ARKit, .045 ETH3D-indoor (kill > .08); driver-5 +11.8% [7.5, 16.4] over frozen (kill < 3%)')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
