"""Independent re-check of SEQ proxy deltas: vectorised group bootstrap (groups resampled within family, 10k, seed 1),
plus split of each delta by fid groups that do / do not also occur in the 48 statistics frames."""
import csv, math, sys
import numpy as np
OUT = '/private/tmp/claude-502/s/825626827942/scratchpad/alg2/seq/out'
FR = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E018_wridge_plan/frames.csv'


def load(lab):
    return {r['image']: r for r in csv.DictReader(open(f'{OUT}/fid_{lab}.csv'))}


def boot(a, b, units, fams, rng, B=10000):
    per = {f: [u for u in units if u[0] == f] for f in fams}
    out = np.empty(B)
    for t in range(B):
        sa = sb = 0.0; n = 0
        for f in fams:
            us = per[f]
            for p in rng.integers(0, len(us), len(us)):
                ii = units[us[p]]
                sa += a[ii].sum(); sb += b[ii].sum(); n += len(ii)
        out[t] = 100 * math.log(sb / sa)
    return np.percentile(out, [5, 95])


def main(argc, *argv):
    rows = list(csv.DictReader(open(FR)))
    stats_groups = {(r['dataset'], r['group']) for r in rows if r['use'] == 'stats'}
    pairs = [('static', 'teacher'), ('static', 'teacher_sp'), ('static', 'absorb'), ('static', 'absorb_sp'),
             ('static', 'absorbbias_sp'), ('absorb', 'absorb_sp'), ('absorbbias_sp', 'absorb_sp'),
             ('tie_static', 'tie_staticTail'), ('tie_static', 'tie_staticB'), ('tie_static', 'tie_seqT_e0.01'),
             ('tie_static', 'tie_seqT_e1'), ('tie_static', 'tie_seqTTail_e0.01')]
    rng = np.random.default_rng(1)
    for ref, sub in pairs:
        A, Bm = load(ref), load(sub)
        ids = sorted(set(A) & set(Bm))
        assert len(ids) == 48
        idx = {i: n for n, i in enumerate(ids)}
        units = {}
        for i in ids:
            units.setdefault((A[i]['dataset'], A[i]['group']), []).append(idx[i])
        units = {k: np.array(v) for k, v in units.items()}
        fams = sorted({u[0] for u in units})
        line = [f'{sub:22s} vs {ref:14s} n={len(ids)} g={len(units)}']
        for key in ('rel_mean', 'rel4'):
            a = np.array([float(A[i][key]) for i in ids]); b = np.array([float(Bm[i][key]) for i in ids])
            d = 100 * math.log(b.mean() / a.mean())
            ci = boot(a, b, units, fams, rng, 10000 if key == 'rel_mean' else 4000)
            ov = np.array([(A[i]['dataset'], A[i]['group']) in stats_groups for i in ids])
            d_in = 100 * math.log(b[ov].mean() / a[ov].mean()); d_out = 100 * math.log(b[~ov].mean() / a[~ov].mean())
            line.append(f'{key} {d:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] in-stats-groups({ov.sum()}f) {d_in:+.2f} '
                        f'new-groups({(~ov).sum()}f) {d_out:+.2f}')
        print(' | '.join(line), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
