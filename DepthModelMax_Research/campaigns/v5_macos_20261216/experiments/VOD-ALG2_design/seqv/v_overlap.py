"""Is the proxy gain larger on fidelity frames whose group also occurs in the 48 statistics frames (in-group) than on
frames from groups absent from the statistics (new-group)? Group bootstrap of (delta_in - delta_new), 100 ln units."""
import csv, math
import numpy as np
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/seq/out'
FR = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E018_wridge_plan/frames.csv'


def main(argc, *argv):
    rows = list(csv.DictReader(open(FR)))
    sg = {(r['dataset'], r['group']) for r in rows if r['use'] == 'stats'}
    rng = np.random.default_rng(2)
    for ref, sub, key in (('static', 'absorb_sp', 'rel_mean'), ('static', 'absorb_sp', 'rel4'),
                          ('tie_static', 'tie_staticTail', 'rel4'), ('static', 'teacher', 'rel_mean')):
        A = {r['image']: r for r in csv.DictReader(open(f'{OUT}/fid_{ref}.csv'))}
        B = {r['image']: r for r in csv.DictReader(open(f'{OUT}/fid_{sub}.csv'))}
        units = {}
        for i in A:
            units.setdefault((A[i]['dataset'], A[i]['group']), []).append((float(A[i][key]), float(B[i][key])))
        ins = [u for u in units if u in sg]; new = [u for u in units if u not in sg]
        def d(us):
            a = sum(x for u in us for x, _ in units[u]); b = sum(y for u in us for _, y in units[u])
            return 100 * math.log(b / a)
        draws = []
        for _ in range(5000):
            pi = [ins[j] for j in rng.integers(0, len(ins), len(ins))]
            pn = [new[j] for j in rng.integers(0, len(new), len(new))]
            draws.append(d(pi) - d(pn))
        lo, hi = np.percentile(draws, [5, 95])
        print(f'{sub} vs {ref} {key}: in-group ({len(ins)} groups) {d(ins):+.2f}, new-group ({len(new)} groups) '
              f'{d(new):+.2f}, diff {d(ins) - d(new):+.2f} [90%: {lo:+.2f}, {hi:+.2f}]')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
