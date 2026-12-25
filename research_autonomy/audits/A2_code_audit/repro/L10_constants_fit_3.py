"""A2 / L10_constants_fit, candidate 3 (wording): section 5.4 ".0407 still brings 7.1% [4.0, 10.4]" without DIODE (N407) is the published run
(code/x12/e28_without_diode.out.txt line 25); the Table 5 note says 5.4 uses our own run unless it says otherwise. Prints the own-run values for comparison.
Read-only. usage: python L10_constants_fit_3.py"""
import json
import sys

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code')
import c1_score as c  # noqa: E402


def main(argc: int, *argv: str) -> int:
    runs = [f'{RA}/results/r4_C1/runs/b{i}' for i in range(3)]
    B = {s: c.rows([f'{d}/panel/{s}.jsonl' for d in runs], lambda r: True)[s] for s in c.SETS}; k = json.load(open(f'{RA}/results/r4_C1/verdict.json'))['shift']
    f = lambda g: '%.1f [%.1f, %.1f]' % tuple(g)
    print('own run, seven sets (N228, printed 7.6 [5.0, 10.4]):', f(c.compare(B, lambda r: r['old'], lambda r: r['old']+k)['gain']))
    print('own run, without DIODE:', f(c.compare({s: R for s, R in B.items() if s != 'DIODE'}, lambda r: r['old'], lambda r: r['old']+k)['gain']))
    print('published run, without DIODE (stored e28_without_diode.out.txt line 25):', open(f'{RA}/code/x12/e28_without_diode.out.txt').read().splitlines()[24])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
