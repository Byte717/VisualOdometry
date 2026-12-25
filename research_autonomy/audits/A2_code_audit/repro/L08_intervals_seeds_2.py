"""L08 candidate 2: section 5.5 / Table S7, UniK3D-L over MoGe-2, camera unknown, whole photos, seven sets: printed 9.5 [-.0, 18.1], 'not shown ... only just'
(N600; experiments/X22_table5_uncut/judge.out.txt), and contribution 1 / section 7 'with unknown camera only MetricAnything is shown ahead'.
(a) original logic: judge.table on the X22 records (seeds [D.SEED, i], 10,000 draws, frozen in SPEC.md line 26) -> the printed value.
(b) the same bootstrap with negligible draw noise (N draws, default 4,000,000), for whole and cut photos, and the share of draws <= 0.
For comparison: Table 5 column 3 (own constants), whose single seed gave 10.2 [-0.1, 19.0] and whose 40,000 draws gave [0.11, 19.03] (PN2 B5, B5b).
usage: py.sh L08_intervals_seeds_2.py [draws in millions, default 4]"""
import sys
import time

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/code/x22')
import judge as J  # noqa: E402


def main(argc: int, *argv: str) -> int:
    t0 = time.time(); D = J.D; P, ds, pl, *_ = D.read_public(); fn = np.load(f'{J.ROOT}/results/dimed_errors/errors_44runs.npz')['fn'].astype(str); R = J.load(f'{RA}/results/x22', ds, fn); keys = list(zip(ds.tolist(), fn.tolist()))
    was = {(m, c): P[m+J.KEY[c]] for m in J.FIVE for c in 'UK'}
    new = {(m, c): np.array([was[m, c][j] if s == 'DIODE' else R[m, s, i, 'W', c]['e'] for j, (s, i) in enumerate(keys)], float) for m, c in was}
    assert np.isfinite(np.stack(list(new.values()))).all()
    for name, z in (('cut', was), ('whole', new)):
        q = J.table(z, ds, pl, D.SEVEN)[0]['U', 'unik3d']; print(f'(a) {name}, judge.table, seed {D.SEED}, {D.DRAWS:,} draws: {D.t(q, 2)} -> {D.t(q)}; verdict by judge.side: {J.side(q, "ahead", "behind")}')
    X = np.stack([np.abs(was['moge2', 'U']), np.abs(was['unik3d', 'U']), np.abs(new['moge2', 'U']), np.abs(new['unik3d', 'U'])], 1); S = {}
    for s in D.SEVEN:
        k = ds == s; _, j = np.unique(pl[k], return_inverse=True); n = j.max()+1; T = np.zeros((n, 4)); np.add.at(T, j, X[k]); S[s] = T/np.bincount(j)[:, None]
    pt = np.mean([a.mean(0) for a in S.values()], 0); total = int(float(argv[1])*1e6) if argc > 1 else 4000000; chunk = 100000; rng = np.random.default_rng(20261298); gc, gw = [], []
    for _ in range(total//chunk):
        m = np.mean([rng.multinomial(len(a), np.full(len(a), 1/len(a)), chunk)/len(a)@a for a in S.values()], 0); gc.append(100*(1-m[:, 1]/m[:, 0])); gw.append(100*(1-m[:, 3]/m[:, 2]))
    for name, g, p0 in (('cut', np.concatenate(gc), 100*(1-pt[1]/pt[0])), ('whole', np.concatenate(gw), 100*(1-pt[3]/pt[2]))):
        f = np.mean(g <= 0); se = np.sqrt(f*(1-f)/len(g)); lo, hi = np.percentile(g, [2.5, 97.5])
        print(f'(b) {name}, {len(g):,} draws: {p0:.2f} [{lo:.2f}, {hi:.2f}] -> {p0:.1f} [{lo:.1f}, {hi:.1f}]; share of draws <= 0: {100*f:.3f}% (+- {100*se:.3f} s.e.), {(.025-f)/se:+.1f} s.e. below the 2.5% line; lower end {"above 0" if lo > 0 else "holds 0"}')
    print(f'{time.time()-t0:.0f} s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
