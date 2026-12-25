"""T05 candidate 3: Table 6 row 1 (N115) counts the checkers' verdicts, not the written kill rules that R3_explore/README.md rule 3 makes binding.
usage: py.sh T05_table6_tallies_vs_records_3.py   (read-only; committed records only)"""
import collections
import re

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'; R3 = f'{RA}/experiments/R3_explore'
txt = lambda p: ' '.join(open(p).read().split())


def need(path, *s):
    t = txt(path)
    for x in s:
        if ' '.join(x.split()) not in t: raise SystemExit(f'not in {path}: {x}')
    return True


def main(argc: int, *argv: str) -> int:
    # ORIGINAL logic: the hand tally = RESULTS.md table (checker verdicts) + addendum (normal-head killed, GPU sweep six killed)
    V = {}
    for line in open(f'{R3}/RESULTS.md'):
        c = [x.strip().strip('*') for x in line.split('|')]
        if len(c) > 3 and ':' in c[1] and c[2] not in ('Verdict', '---'):
            for idea in re.findall(r'\b[a-z]+(?:-[a-z]+)*-\d+\b', c[1].split(':')[0]): V[idea] = c[2]
    need(f'{R3}/RESULTS.md', 'Verdicts are the checker\'s', '**normal-head (architecture-2), scored 2026-12-23: killed.**', '**GPU sweep, six ideas: all killed and confirmed.**', 'Running total: 33 ideas tested, 26 killed, 5 inconclusive, 1 invalid, 1 survived and then dropped.')
    V['architecture-2'] = 'killed'
    for i in range(6): V[f'gpu-sweep-{i}'] = 'killed'
    b = lambda v: 'rejected' if v.startswith('killed') else 'unclear' if v == 'inconclusive' else 'not valid' if v == 'test invalid' else 'passed first test' if v.startswith('survived') else v
    T = collections.Counter(b(v) for v in V.values()); print(f'checker verdicts (as printed, N115): {len(V)} tested; ' + ', '.join(f'{k} {T[k]}' for k in ('rejected', 'unclear', 'not valid', 'passed first test')))
    # The frozen rules: README rule 3 (written kill thresholds bind), rule 4 (second agent checks for errors and leakage)
    need(f'{R3}/README.md', 'Kill thresholds are the ones written with the idea.', 'is checked by a second agent for errors and leakage')
    # Written rule against the checker, each read from the frozen PLAN and the result/check records
    W = {'driver-6': ('passed first test', need(f'{R3}/per-pixel-size/PLAN.md', 'kill unless sd(e_Z - e_f) is at least 10% smaller than sd(e_Z) in at least 4 of 7 sets (point estimate)') and need(f'{R3}/per-pixel-size/RESULT.md', '4 of 7 sets reach 10% (rule: at least 4).') and need(f'{R3}/per-pixel-size/CHECK.md', 'driver-6: rule met, but the gain is explained. Final: inconclusive')),
         'weak-supervision-1': ('passed first test', need(f'{R3}/rangefinder/PLAN.md', 'Kill (idea text): sd > .08 on either set.') and need(f'{R3}/rangefinder/CHECK.md', '| frozen: central .15, median | .0796 |', 'weak-supervision-1 step 1: tester says survived. Final: inconclusive')),
         'distillation-1': ('rejected', need(f'{R3}/rangefinder/CHECK.md', 'distillation-1: tester says killed. Final: inconclusive', 'The kill rule does fire as written')),
         'driver-5': ('passed first test', need(f'{R3}/focal-gain/PLAN.md', 'Kill (as written): gain over the frozen ensemble under 3%, or a changes sign across folds.', 'if partial is not better than full, the pass of the written rule does not support the idea') and need(f'{R3}/focal-gain/RESULT.md', 'driver-5: written kill rule not triggered') and need(f'{R3}/focal-gain/CHECK.md', '| driver-5 | inconclusive | **killed** |'))}
    for k, (w, ok) in W.items(): print(f'  {k}: checker {b(V[k])!r}, written rule {w!r} (record strings found: {ok})')
    for name, extra in (('written rules, strict (driver-5 survived its kill rule)', {}), ("written rules + driver-5's frozen added reading (its pass 'does not support the idea': unclear, the tester's verdict)", {'driver-5': 'unclear'})):
        U = {**{k: b(v) for k, v in V.items()}, **{k: w for k, (w, _) in W.items()}, **extra}; C = collections.Counter(U.values())
        print(f'{name}: ' + ', '.join(f'{k} {C[k]}' for k in ('rejected', 'unclear', 'not valid', 'passed first test')) + f' (sum {sum(C.values())}); passed: {", ".join(sorted(k for k, v in U.items() if v == "passed first test"))}')
    print('even if the checker may overrule driver-6 and distillation-1 (both test-design points) and driver-5 as the plan says, weak-supervision-1 (sd .0796 against a kill at > .08; checker reason: fragile, not an error) gives at least 2 that passed their first test.')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
