"""Side checks: SD loop vs np.std, redraw noise of U (other seeds, independent draws per run)."""
import importlib.util, json, sys
import numpy as np


def main(argc: int, *argv: str) -> int:
    spec = importlib.util.spec_from_file_location('rc', argv[1]); rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
    R = json.load(open(argv[2]))
    per = R['per_run']
    # rebuild place means quickly via module pieces
    import gzip, os
    root = argv[3]
    T = json.load(gzip.open(os.path.join(root, rc.T4_FILE), 'rt'))
    D = np.load(os.path.join(root, rc.DIMED_FILE), allow_pickle=False)
    runs, E, ds = [str(r) for r in D['runs']], D['E'], np.array([str(x) for x in D['ds']])
    for s in ['DDAD', 'NYUv2', 'KITTI', 'iBims-1']:
        e5 = np.array(T['sets'][s]['e']); p = np.array(T['sets'][s]['place'])
        rows = np.where(ds == s)[0]
        names = [n for n in per[f'{s}|camera unknown']]
        X = []
        for n in names:
            if n in rc.COMBOS:
                v = np.mean([e5[rc.FIVE.index(m)] for m in rc.COMBOS[n]], axis=0)
            else:
                v = E[rows, runs.index(n)]
            pm = np.array([v[p == j].mean() for j in np.unique(p)])
            X.append(pm)
            assert abs(pm.std() - per[f'{s}|camera unknown'][n][0]) < 1e-12, (s, n)
        X = np.array(X); k = X.shape[1]; q = 1 - .05 / len(names)
        Us = []
        for seed in (1, 2, 3, 20261224):
            g = np.random.default_rng(seed)
            idx = g.integers(0, k, size=(20000, k))
            Us.append(np.quantile(X[:, idx].std(axis=2), q, axis=1).min())
        g = np.random.default_rng(5)
        Ui = min(np.quantile(x[g.integers(0, k, size=(20000, k))].std(axis=1), q) for x in X)
        print(s, 'np.std agrees; U other shared seeds', ['%.4f' % u for u in Us], 'independent per run %.4f' % Ui)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
