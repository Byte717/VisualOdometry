"""V6S2-06 controlled diversity / sample-count scaling (one foundation, regime U, recipe R0 spec C, ERM). Training cohorts are drawn from the TRAIN-bucket pool.
Axes (fixed N = 180 views unless stated): scenes (10/30/90/180 scene groups), families (1/2/4/7), datasets (1/2/3/4), sample count (N = 45..full) at full diversity.
Metrics per cohort: in-domain = dev-bucket views of families present in the cohort; unseen = train+dev views of families absent from the cohort (adequate families only if >= 1).
Usage: s2_06_scaling.py FOUNDATION [draws=4] [seeds=2] [N=180]"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s2common import *


def main(argc, *argv):
    import pandas as pd
    f = argv[1]
    o = dict(a.split('=', 1) for a in argv[2:argc])
    draws, seeds, N = int(o.get('draws', 4)), int(o.get('seeds', 2)), int(o.get('N', 180))
    W = World(f, 'U')
    co = W.co
    pool = (co.bucket == 'train') & W.ok
    fams_all, dsets_all = np.unique(W.fam), np.unique(W.dset)
    fam_n = {c: int((pool & (W.fam == c)).sum()) for c in fams_all}
    rows = []
    t0 = time.time()

    def draw_views(rng, mask, n, n_groups=None):
        idx = np.nonzero(mask)[0]
        if n_groups is None:
            return rng.choice(idx, min(n, len(idx)), replace=False)
        gs = np.unique(W.gkey[idx]); gs = rng.choice(gs, min(n_groups, len(gs)), replace=False)
        per = int(np.ceil(n / len(gs))); out = []
        for g in gs:
            ii = idx[W.gkey[idx] == g]; out += list(rng.choice(ii, min(per, len(ii)), replace=False))
        return np.array(out[:n]) if len(out) >= n else np.array(out)

    def run(axis, level, draw, sel):
        tm = np.zeros(len(co), bool); tm[sel] = True
        fam_in = np.unique(W.fam[tm])
        in_mask = (co.bucket == 'dev') & np.isin(W.fam, fam_in) & W.ok
        un_mask = np.isin(co.bucket, ['train', 'dev']) & ~np.isin(W.fam, fam_in) & W.ok
        for sd in range(seeds):
            y, info = W.fold(tm, spec='C', strategy='R0', seed=sd, epochs=40)
            r = {'axis': axis, 'level': level, 'draw': draw, 'seed': sd, 'n_images': int(tm.sum()), 'n_scenes': int(len(np.unique(W.gkey[tm]))), 'n_families': int(len(fam_in)),
                 'n_datasets': int(len(np.unique(W.dset[tm]))), 'n_fit': info['n_fit']}
            for tag, em in (('in', in_mask), ('unseen', un_mask)):
                if em.sum() < 20:
                    r[f'{tag}_rel'] = None; continue
                rows_, agg = W.evaluate(y, em, n=100, seed=sd)
                a = agg.get('adequate') or agg.get('all')
                ar = W.ar(y)
                r[f'{tag}_rel'] = a['rel']; r[f'{tag}_n_families'] = a['n_families']
                r[f'{tag}_worst_family_rel'] = max(v['rel'] for v in rows_.values())
                orc = np.mean([W.oracle[em & (W.fam == c)].mean() for c in rows_]); b0 = np.mean([W.base[em & (W.fam == c)].mean() for c in rows_]); m_ = np.mean([ar[em & (W.fam == c)].mean() for c in rows_])
                r[f'{tag}_oracle_fraction'] = float((b0 - m_) / (b0 - orc))
            rows.append(r)
        print(axis, level, draw, f'{time.time() - t0:.0f}s', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items() if k in ('in_rel', 'unseen_rel', 'n_scenes', 'n_families')}, flush=True)

    for d in range(draws):
        rng = np.random.default_rng(1000 + d)
        for g in (10, 30, 90, 180):
            run('scenes', g, d, draw_views(rng, pool, N, n_groups=g))
        elig = [c for c in fams_all if fam_n[c] >= N]
        for k in (1, 2, 4, 7):
            for _ in range(1):
                for attempt in range(50):
                    fs = rng.choice(fams_all, k, replace=False)
                    if sum(fam_n[c] for c in fs) >= N and (k > 1 or fam_n[fs[0]] >= N):
                        break
                run('families', k, d, draw_views(rng, pool & np.isin(W.fam, fs), N))
        for k in (1, 2, 3, 4):
            for attempt in range(50):
                ds = rng.choice(dsets_all, k, replace=False)
                if int((pool & np.isin(W.dset, ds)).sum()) >= N:
                    break
            run('datasets', k, d, draw_views(rng, pool & np.isin(W.dset, ds), N))
        for n in (45, 90, 180, 360, 720, 10 ** 6):
            run('n_images', min(n, int(pool.sum())), d, draw_views(rng, pool, n))
    df = pd.DataFrame(rows)
    out = C.CAMPAIGN / 'session2' / 'experiments' / 'V6S2-06_scaling'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f'scaling_{f}.csv', index=False)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
