"""Alternative reading for the 'Whole minus cut' column: cut and whole gains redrawn independently (unpaired).
Primary reading (boot.py) uses the same draw for both feedings."""
import json
import numpy as np
import importlib.util

OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G08a_tableS7'
spec = importlib.util.spec_from_file_location('boot', OUT + '/boot.py')
boot = importlib.util.module_from_spec(spec); spec.loader.exec_module(boot)


def main(argc: int, *argv: str) -> int:
    z = np.load(OUT + '/place_means.npz', allow_pickle=False)
    cfgs = [tuple(c.split('|')) for c in z['cfgs']]
    ci = {c: i for i, c in enumerate(cfgs)}
    pm = {s: z['pm_' + s] for s in boot.SETS7}
    ends = {line: np.zeros((boot.N_SEEDS, 2)) for line, *_ in boot.ROWS}
    for seed in range(boot.N_SEEDS):
        rng = np.random.default_rng(777000 + seed)
        draws = []
        for rep in range(2):
            bm = {s: pm[s][rng.integers(0, pm[s].shape[0], size=(boot.B, pm[s].shape[0]))].mean(axis=1) for s in boot.SETS7}
            draws.append(np.mean([bm[s] for s in boot.SETS7], axis=0))
        for line, cam, x, ref in boot.ROWS:
            g = lambda A, feed: 100.0 * (1.0 - A[:, ci[(feed, cam, x)]] / A[:, ci[(feed, cam, ref)]])
            d = g(draws[1], 'whole') - g(draws[0], 'cut')
            ends[line][seed] = np.percentile(d, boot.PCT)
    res = {}
    for line, *_ in boot.ROWS:
        res[f'L{line}.4'] = {'lo': float(ends[line][:, 0].mean()), 'hi': float(ends[line][:, 1].mean()),
                             'lo_sd': float(ends[line][:, 0].std(ddof=1)), 'hi_sd': float(ends[line][:, 1].std(ddof=1))}
        print(line, {k: round(v, 2) for k, v in res[f'L{line}.4'].items()})
    json.dump(res, open(OUT + '/alt_unpaired.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
