"""T05 candidate 2: Table 6 row 9 says the five tests that met a mark 'all ... only explain something or opened a further test'; X4.K1b also killed idea X1.7 by its registered rule and closed the swapper.
usage: py.sh T05_table6_tallies_vs_records_2.py   (read-only)"""
import json

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
has = lambda p, s: ' '.join(s.split()) in ' '.join(open(f'{RA}/{p}').read().split())


def main(argc: int, *argv: str) -> int:
    # ORIGINAL logic, code/paper_numbers_3.py search(): exact status match, one bucket per test, default 'met at least one mark'
    kind = {'rejected': ('killed', 'KILL'), 'stopped at its gate': ('stopped',), 'not shown': ('not shown', 'between', 'OPEN, not resolved'), 'not valid or not readable': ('not valid', 'not read', 'NOT READ for both encoders'), 'broken off unfinished, no result': ('STOPPED, NOT FINISHED',), 'missed both marks, a number only': ('number only',), 'description without a mark': ('described',)}; C = {}
    for r in map(json.loads, filter(str.strip, open(f'{RA}/EXPERIMENT_LEDGER.jsonl'))):
        if r['id'].startswith('X'): C.setdefault(next((k for k, v in kind.items() if r['status'] in v), 'met at least one mark'), []).append(r['id'])
    print(f'as printed (N445): {sum(map(len, C.values()))} tests; rejected {len(C["rejected"])}; met at least one mark {len(C["met at least one mark"])} ({", ".join(C["met at least one mark"])})')
    print('K1b in the records: X1.7 kill rule registered', has('experiments/X4/K1b/AMENDMENT_1.md', '**X1.7.** Arm 8: correlation of r in with r out of the untouched host, within family. Below .30: killed.'),
          '| fired (.250 [.077, .395] against .30):', has('experiments/X4/K1b/RESULT.md', '| X1.7: random place, correlation with the host\'s error | .250 [.077, .395] | .30 | **killed** by its rule |'),
          '| swapper closed:', has('experiments/X4/K1b/RESULT.md', 'The swapper is closed.'), '| opened nothing:', has('experiments/X4/K1b/RESULT.md', 'No method opens, and nothing further is run.'))
    print('code output line (paper_numbers_3.out.txt):', has('code/paper_numbers_3.out.txt', 'X4.K1b (Q1 met; Q2, Q3 missed, one idea killed)'), '| paper clause "all five only explain something or opened a further test":', has('reports/PAPER_DRAFT.md', 'and all five only explain something or opened a further test'), '| paper mentions the X1.7 kill:', has('reports/PAPER_DRAFT.md', 'X1.7'))
    print('FIXED: counts unchanged (one bucket per test, 23 in all: rejected 5, met a mark 5); only the clause changes, e.g. "... all five only explain something or opened a further test, and one of them (K1b) also killed idea X1.7 by its rule".')
    print('A count of registered rejections per idea instead (6, K1b counted twice) would break the 23-test partition the row prints, so it is not the fix.')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
