"""T01: the four confirmed fixes (#1 split sb1/em1, #2 registered selection without gate stops, #3 R2.D no registered bar,
#7 shared-bias-3 AND clause) applied together, and each alone, on PA1's own classify functions."""
import copy

from _t01_common import load, tally


def fixes(ext, ids, gate, which):
    U = {i: copy.deepcopy(ext[i]) for i in ids}
    if 1 in which:
        u = U.pop('R3.sb1-em1')
        U['R3.sb1'] = dict(u, conditions=u['conditions'][:2])
        U['R3.em1'] = dict(u, conditions=u['conditions'][2:])
    if 2 in which:
        U = {i: u for i, u in U.items() if i not in gate}
    if 3 in which:
        U['R2.D']['conditions'][0]['bar'] = None
    if 7 in which:
        U['R3.sweep.1']['conditions'] = [U['R3.sweep.1']['conditions'][1]]
    return U


def main(argc: int, *argv: str) -> int:
    ext, ids, gate = load()
    for w in ((), (1,), (2,), (3,), (7,), (1, 2, 3, 7)):
        print(f"{'as printed' if not w else 'fix ' + '+'.join(map(str, w)):12s} {tally(fixes(ext, ids, gate, w))}")
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
