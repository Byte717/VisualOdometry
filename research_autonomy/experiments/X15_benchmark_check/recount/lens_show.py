"""Print a verdict file in short lines."""
import json


def main(argc: int, *argv: str) -> int:
    for path in argv[1:]:
        V = json.load(open(path))
        print('==', path.split('/')[-2], '| ANSWER:', V['answer'], '| usable', V['usable'], V['side'], V['tilt'], 'scenes', V['scenes'], '| free fx %.2f fy %.2f turn %.3f %.3f' % (V['free_fx'], V['free_fy'], V['turn_side'], V['turn_tilt']))
        print('   dropped', V['dropped']['side'], V['dropped']['tilt'])
        for c, q in V['cands'].items():
            g = V['signs'][c]
            print('   %-6s near %.4f %.4f %.4f | s %.4f %.4f | best %.3f %.3f | stated %.3f %.3f | beats %.4f | marks %s win %s | signs %s sum %.3f tied %d next %s' % (
                c, q['near_all'], q['near_side'], q['near_tilt'], q['s_side'], q['s_tilt'], q['best_side'], q['best_tilt'], q['stated_side'], q['stated_tilt'], q['beats'], q['marks'], q['win'], g['choice'], g['sum'], g['n_tied'], [(round(a, 2), b) for a, b in g['next']]))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
