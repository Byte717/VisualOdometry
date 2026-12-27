"""Paired comparison of fidelity proxies (fid rel_mean on the 48 E018 fidelity frames) between two runs:
mean difference and log ratio of the frame-mean, group bootstrap (groups resampled within family, 10k draws, seed 0)."""
import csv, sys, math
import numpy as np


def load(lab):
    return {r['image']: r for r in csv.DictReader(open(f'out/fid_{lab}.csv'))}


def main(argc, *argv):
    ref = argv[1]
    A = load(ref)
    rng = np.random.default_rng(0)
    for lab in argv[2:]:
        B = load(lab)
        ids = sorted(set(A) & set(B))
        fam = {i: A[i]['dataset'] for i in ids}
        grp = {i: A[i]['group'] for i in ids}
        units = {}
        for i in ids:
            units.setdefault((fam[i], grp[i]), []).append(i)
        fams = sorted({f for f, _ in units})
        per = {f: [u for u in units if u[0] == f] for f in fams}
        out = {}
        for key in ('rel_mean', 'rel1', 'rel2', 'rel3', 'rel4'):
            a = np.array([float(A[i][key]) for i in ids]); b = np.array([float(B[i][key]) for i in ids])
            idx = {i: n for n, i in enumerate(ids)}
            draws_d, draws_l = [], []
            for _ in range(10000):
                sel = []
                for f in fams:
                    us = per[f]
                    pick = rng.integers(0, len(us), len(us))
                    for p in pick:
                        sel += [idx[i] for i in units[us[p]]]
                sel = np.array(sel)
                draws_d.append(b[sel].mean() - a[sel].mean())
                draws_l.append(100 * math.log(b[sel].mean() / a[sel].mean()))
            out[key] = (a.mean(), b.mean(), b.mean() - a.mean(), 100 * math.log(b.mean() / a.mean()),
                        np.percentile(draws_d, [5, 95]), np.percentile(draws_l, [5, 95]))
        print(f'== {lab} vs {ref}: n={len(ids)} frames, {len(units)} groups')
        for key, (ma, mb, d, l, cd, cl) in out.items():
            print(f'  {key:8s} ref {ma:.5f} subj {mb:.5f} diff {d:+.5f} [{cd[0]:+.5f}, {cd[1]:+.5f}]  '
                  f'100 ln ratio {l:+.2f} [{cl[0]:+.2f}, {cl[1]:+.2f}]')
        fam_lines = []
        for f in fams:
            ii = [i for i in ids if fam[i] == f]
            fa = np.mean([float(A[i]['rel_mean']) for i in ii]); fb = np.mean([float(B[i]['rel_mean']) for i in ii])
            fam_lines.append(f'{f} {fa:.5f}->{fb:.5f} ({100 * math.log(fb / fa):+.1f})')
        print('  per family rel_mean:', '; '.join(fam_lines))
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
