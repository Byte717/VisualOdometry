"""L03 check: Table 1 'average of four' is an averaged map (arms.py ensemble). Elsewhere (5.1 seven benchmarks, TUM-Ref, S8, Table 3) an 'average' is the mean of per-photo median errors. How far apart are the two on the Table 1 photos?"""
import gzip, json, os
import numpy as np
RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
ENS = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']


def main(argc, *argv):
    g = np.random.default_rng(20261223)
    for arm in 'UK':
        A = {}
        for s, f in (('ZEDD', 'zedd'), ('RELLIS-3D', 'rellis'), ('FIORD', 'fiord')):
            R = {}
            for r in map(json.loads, gzip.open(f'{RA}/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt')):
                m, a = r['arm'].rsplit('/', 1)
                if a == arm and r.get('e_med') is not None: R.setdefault(r['id'], {})[m] = (r['e_med'], r['scene'])
            P = {}
            for i, v in R.items():
                if all(m in v for m in ENS + ['ensemble']):
                    mm = np.mean([v[m][0] for m in ENS]); P.setdefault(v['ensemble'][1], []).append([abs(v['ensemble'][0]), abs(mm), abs(v['metricanything_pointmap'][0]), v['ensemble'][0] - mm])
            A[s] = np.array([np.mean(x, 0) for x in P.values()])
            d = np.concatenate([np.array(x)[:, 3] for x in P.values()])
            print(arm, s, 'photos', len(d), 'ensemble e minus mean of member e: median', round(float(np.median(d)), 4), 'mean |.|', round(float(np.abs(d).mean()), 4), 'max |.|', round(float(np.abs(d).max()), 4))
        M = np.mean([a.mean(0) for a in A.values()], 0)
        D = np.mean([np.einsum('ij,jk->ik', g.multinomial(len(a), np.full(len(a), 1/len(a)), size=10000)/len(a), a[:, :3]) for a in A.values()], 0)
        f = lambda X, i: 100*(1-X[..., i]/X[..., 2])
        for i, n in ((0, 'averaged map (Table 1)'), (1, 'mean of member medians')):
            print(arm, n, 'over MA: %.1f [%.1f, %.1f]' % (f(M, i), *np.percentile(f(D, i), [2.5, 97.5])))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
