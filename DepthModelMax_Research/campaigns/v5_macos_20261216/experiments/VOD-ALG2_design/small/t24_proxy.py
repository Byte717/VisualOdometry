"""T24 (11 pairs on B1..B22) Lambda with the two missing pairs (19-20, 21-22) proxied by pair 17-18's curves
(x1.0 and x1.5 rho scaling). DERIVED/PREDICTED only: no statistics exist for blocks 19-22."""
import copy, sys
sys.path.insert(0, '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/small')
import t_route as TR
import predict as PR

T24_RANK0 = 304_368_640 - 11 * 12_582_912


def main(argc, *argv):
    base = TR.load('ps')
    last = [it for it in base if it['pair'] == '17-18']
    for scale in (1.0, 1.5):
        items = list(base)
        for name in ('19-20', '21-22'):
            for it in last:
                c = copy.deepcopy(it)
                c['pair'] = name
                c['rho0'] *= scale
                c['opts'] = [(cost, rho * scale, lab) for cost, rho, lab in c['opts']]
                items.append(c)
        for P in (200_000_000, 190_000_000, 180_000_000, 170_000_000):
            B = P - T24_RANK0
            lam, ch, cost = TR.dp_simple(items, B - B % TR.G)
            m = PR.lpT_models(lam)
            print('T24 proxy x%.1f  P %.0fM  B %.2fM  Lambda %.3f  lp curve %.1f pow188 %.1f pow118 %.1f' % (
                scale, P / 1e6, B / 1e6, lam, m['curve'], m['pow188'], m['pow118']))
        print('   T24 rank0 trunk', T24_RANK0, 'Lambda0 %.3f' % sum(it['rho0'] for it in items))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
