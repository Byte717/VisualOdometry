"""ITR-05 evaluation: focal consensus / recomposition / log-depth fusion with leave-one-family-out estimation of the bias vector and error covariance (TRAINING-bucket views of the other
families only). Depth at the consensus focal = linear interpolation (in log f) of EXACT solves stored on a grid centred on the foundations' own mean solver focal (itr05_extract.py).
Fusions compared: equal-weight, covariance-weighted (BLUE), robust bounded-weight (BLUE weights clipped to [0.25, 0.75]); all bias-corrected with training-only biases.
Reports per held-out family: focal RMSE, raw AbsRel at own vs consensus focal, ensemble at own vs consensus focal, clipped-view counts. Usage: itr05_eval.py"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s2common import *

OFFS = np.array([-0.15, -0.075, 0.0, 0.075, 0.15])


def main(argc, *argv):
    import pandas as pd
    WL, WG = World('A.vitl', 'U'), World('foundationgeo', 'U')
    assert (WL.co.view_id == WG.co.view_id).all()
    vid2i = {v: i for i, v in enumerate(WL.co.view_id)}
    ex = {}
    for f in ('A.vitl', 'foundationgeo'):
        man = [json.loads(l) for l in (C.CAMPAIGN / 'session2' / 'manifests' / f'itr05_{f}.jsonl').read_text().splitlines()]
        ex[f] = {m['id']: m for m in man}
    ids = [i for i in ex['A.vitl'] if i in ex['foundationgeo'] and i in vid2i]
    ids = sorted(ids)
    ii = np.array([vid2i[i] for i in ids])
    grids = {f: np.stack([np.load(C.SCRATCH / 'cache_itr05' / f / f'{i}.npz')['logD_grid'] for i in ids]) for f in ex}       # (V,5,N)
    mids = np.array([ex['A.vitl'][i]['mid'] for i in ids])
    fails = sum(ex[f][i]['solve_failures'] for f in ex for i in ids)
    fam, gk = WL.fam[ii], WL.gkey[ii]
    dL, dG = WL.co.log_f_u - WL.co.log_f_true, WG.co.log_f_u - WG.co.log_f_true
    fu = np.stack([WL.co.log_f_u, WG.co.log_f_u], 1)
    ftrue = WL.co.log_f_true
    trainb = WL.co.bucket == 'train'
    gt = WL.co.gt[ii]

    def interp(grid, x):
        pos = np.clip((x - (-0.15)) / 0.075, 0, 4 - 1e-9); j = np.floor(pos).astype(int); w = pos - j
        return (1 - w)[:, None] * grid[np.arange(len(grid)), j] + w[:, None] * grid[np.arange(len(grid)), j + 1]
    rows = []
    for F in np.unique(fam):
        tm = trainb & (WL.fam != F)
        D_ = np.stack([dL[tm], dG[tm]], 1)
        b = D_.mean(0); Sg = np.cov((D_ - b).T)
        wb = np.linalg.solve(Sg, np.ones(2)); wb /= wb.sum()
        W_ = {'equal': np.array([.5, .5]), 'blue': wb, 'robust_bounded': np.clip(wb, 0.25, 0.75) / np.clip(wb, 0.25, 0.75).sum()}
        sel = np.nonzero(fam == F)[0]
        if len(sel) < 5:
            continue
        for wn, w in W_.items():
            lf = (fu[ii[sel]] - b) @ w                                 # consensus log focal (deployable)
            x = lf - mids[sel]
            clipped = int((np.abs(x) > 0.15).sum())
            ld = {f: interp(grids[f][sel], x) for f in grids}
            own = {'A.vitl': WL.logD[ii[sel]], 'foundationgeo': WG.logD[ii[sel]]}
            ens_own = 0.5 * (own['A.vitl'] + own['foundationgeo']); ens_cons = 0.5 * (ld['A.vitl'] + ld['foundationgeo'])
            V = {'vitl_own': own['A.vitl'], 'vitl_consensus': ld['A.vitl'], 'fg_own': own['foundationgeo'], 'fg_consensus': ld['foundationgeo'], 'ens_own': ens_own, 'ens_consensus': ens_cons}
            ar = {k: cd.absrel_rows(v, gt[sel]) for k, v in V.items()}
            r = {'family': F, 'weights': wn, 'w_vitl': float(w[0]), 'n_views': len(sel), 'n_groups': len(np.unique(gk[sel])), 'n_clipped_to_grid_edge': clipped,
                 'focal_rmse_consensus': float(np.sqrt(np.mean((lf - ftrue[ii[sel]]) ** 2))), 'focal_rmse_vitl_raw': float(np.sqrt(np.mean((fu[ii[sel], 0] - ftrue[ii[sel]]) ** 2))),
                 'focal_rmse_fg_raw': float(np.sqrt(np.mean((fu[ii[sel], 1] - ftrue[ii[sel]]) ** 2))), 'focal_rmse_vitl_biascorr': float(np.sqrt(np.mean((fu[ii[sel], 0] - b[0] - ftrue[ii[sel]]) ** 2))),
                 'focal_rmse_fg_biascorr': float(np.sqrt(np.mean((fu[ii[sel], 1] - b[1] - ftrue[ii[sel]]) ** 2))),
                 **{f'absrel_{k}': float(v.mean()) for k, v in ar.items()}}
            # paired cluster bootstrap of relative changes
            for a_, b_ in (('vitl_own', 'vitl_consensus'), ('fg_own', 'fg_consensus'), ('ens_own', 'ens_consensus')):
                rng = np.random.default_rng(0); gs = np.unique(gk[sel]); bs = []
                for _ in range(300):
                    ids_ = np.concatenate([np.nonzero(gk[sel] == g)[0] for g in rng.choice(gs, len(gs))])
                    bs.append(ar[b_][ids_].mean() / ar[a_][ids_].mean() - 1)
                r[f'rel_{b_}_vs_{a_}'] = float(ar[b_].mean() / ar[a_].mean() - 1); r[f'ci_{b_}_vs_{a_}'] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            best = np.minimum(ar['vitl_own'].mean(), ar['fg_own'].mean())
            r['rel_ens_consensus_vs_best_member_own'] = float(ar['ens_consensus'].mean() / best - 1); r['rel_ens_own_vs_best_member_own'] = float(ar['ens_own'].mean() / best - 1)
            rows.append(r)
    df = pd.DataFrame(rows)
    od = C.CAMPAIGN / 'session2' / 'experiments' / 'ITR-05_focal_consensus'
    od.mkdir(parents=True, exist_ok=True)
    df.to_csv(od / 'itr05_rows.csv', index=False)
    C.save_json(od / 'run_info.json', {'n_views': len(ids), 'solve_failures_total': int(fails)})
    ad = df[(df.n_groups >= 20)]
    for wn, g in ad.groupby('weights'):
        print(wn, 'adequate families', list(g.family), '\n  focal rmse cons', g.focal_rmse_consensus.round(3).tolist(), 'vitl', g.focal_rmse_vitl_biascorr.round(3).tolist(), 'fg', g.focal_rmse_fg_biascorr.round(3).tolist(),
              '\n  rel vitl cons vs own', (100 * g['rel_vitl_consensus_vs_vitl_own']).round(1).tolist(), 'ens cons vs own', (100 * g['rel_ens_consensus_vs_ens_own']).round(1).tolist(),
              '\n  ens cons vs best member', (100 * g.rel_ens_consensus_vs_best_member_own).round(1).tolist(), 'ens own vs best', (100 * g.rel_ens_own_vs_best_member_own).round(1).tolist(), 'clipped', g.n_clipped_to_grid_edge.tolist())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
