"""ITR-04 on paired CENTRED crops (frac 0.7; pixel-matched). Usage: itr04_analysis.py FOUNDATION mode=diag|train [lams=0.3,1.0] [seeds=3]
Quantities per pair (base view v, crop c; the SAME valid GT pixels S inside the crop window): dy* = y*_c(S) - y*_v(S) (required correction change; global-scale part),
spatial disagreement s = sd_S[(logD_c - logD_v) - median] (relative-geometry change a scalar correction cannot remove).
diag: retained session-1 head (and, for ViT-B, an ERM head trained on all train views): corr(dy_hat, dy*), RMSE(dy_hat - dy*) vs RMSE(dy*) (ignore-baseline); pass < 0.7 x ignore.
train (ITR-04b, oracle-paired, GT-dependent only through TRAINING pairs): ERM + lam*|dy_hat - dy*| paired term (crops never enter the pixel loss); LOFO over families + dev crop violation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from s2common import *


def build_pairs(W, f, suffix='__c70'):
    co = W.co
    cc = S2.Cohort2(f, views=('crop',), buckets=('train', 'dev'), load_tokens=False)
    row = {v: i for i, v in enumerate(co.view_id)}
    keep = [j for j, i in enumerate(cc.id) if i in row and cc.view_id[j].endswith(suffix)]
    rows_o = np.array([row[cc.id[j]] for j in keep]); cc = cc.select(np.array(keep))
    n = len(rows_o)
    dy = np.full(len(co), np.nan); spat = np.full(len(co), np.nan); has = np.zeros(len(co), bool)
    Gc = W.G.copy(); Pc = W.P.copy()
    Gcr, Pcr = R.geom(cc, W.regime), R.pooled_of(cc)
    logDc = R.logD_of(cc, W.regime)
    for k in range(n):
        o = rows_o[k]
        oi = np.load(C.SCRATCH / 'cache' / f / f'{cc.view_id[k]}.npz')['orig_pixel_index'].astype(int)
        m = len(oi)
        lo, gt = W.logD[o][oi], co.gt[o][oi]
        lc = logDc[k][:m]
        ok = np.isfinite(lo) & np.isfinite(lc) & np.isfinite(gt)
        if ok.sum() < 150:
            continue
        yo = cd.oracle_log_scale(lo[ok][None], gt[ok][None])[0]; yc = cd.oracle_log_scale(lc[ok][None], gt[ok][None])[0]
        d = lc[ok] - lo[ok]
        dy[o], spat[o], has[o] = yc - yo, np.std(d - np.median(d)), True
        Gc[o], Pc[o] = Gcr[k], Pcr[k]
    return dy, spat, has, Gc, Pc


def main(argc, *argv):
    import pandas as pd
    f = argv[1]; o = dict(a.split('=', 1) for a in argv[2:argc])
    mode = o.get('mode', 'diag'); seeds = int(o.get('seeds', 3)); lams = [float(x) for x in o.get('lams', '0.3,1.0').split(',')]
    W = World(f, 'U')
    dy, spat, has, Gc, Pc = build_pairs(W, f)
    out = C.CAMPAIGN / 'session2' / 'experiments' / f'ITR-04_{mode}_{f}'
    out.mkdir(parents=True, exist_ok=True)
    dev = (W.co.bucket == 'dev') & has & W.ok
    res = {'n_pairs': int(has.sum()), 'n_dev_pairs': int(dev.sum()), 'dy_true_mean': float(np.nanmean(dy[has])), 'dy_true_sd': float(np.nanstd(dy[has])), 'spatial_disagreement_median': float(np.nanmedian(spat[has])),
           'spatial_disagreement_p90': float(np.nanpercentile(spat[has], 90))}
    def viol(yo, yc, mask):
        d_hat = yc - yo
        return {'corr': float(np.corrcoef(d_hat[mask], dy[mask])[0, 1]), 'rmse_violation': float(np.sqrt(np.mean((d_hat[mask] - dy[mask]) ** 2))), 'rmse_ignore': float(np.sqrt(np.mean(dy[mask] ** 2))),
                'mean_dy_hat': float(d_hat[mask].mean()), 'mean_dy_true': float(dy[mask].mean())}
    if mode == 'diag':
        import torch
        blob = torch.load(C.CAMPAIGN / 'checkpoints' / f'v6_scalehead_{f}.pt', map_location='cpu', weights_only=True)
        co_c = S2.Cohort2(f, views=('crop',), buckets=('train', 'dev'), load_tokens=False)
        # session-1 head on orig rows and on crop features (rows aligned to W by construction of Gc/Pc)
        class Tmp:  # minimal cohort-like object for apply_v6_checkpoint
            pass
        def apply(G, P):
            h = blob['U']
            from depthModelMax.v6 import scale as S
            zg = torch.from_numpy(((G - np.array(h['geo_mu'])) / np.array(h['geo_sd'])).astype(np.float32)); zp = torch.from_numpy(((P - np.array(h['vis_mu'])) / np.array(h['vis_sd'])).astype(np.float32))
            ys = []
            for st in h['states']:
                m = S.GlobalHead(h['config']['d_geo'], h['config']['d_vis'], hidden=h['config']['hidden']); m.load_state_dict(st); m.eval()
                with torch.no_grad():
                    ys.append(m(zg, zp)[:, 0].numpy())
            return np.clip(np.mean(ys, 0), h['y_lo'], h['y_hi'])
        yo, yc = apply(W.G, W.P), apply(Gc, Pc)
        res['session1_head_dev'] = viol(yo, yc, dev)
        res['session1_head_by_family'] = {c: viol(yo, yc, dev & (W.fam == c)) for c in np.unique(W.fam[dev]) if (dev & (W.fam == c)).sum() > 20}
        # ERM head trained on all train-bucket originals (this session's recipe) and its zoom response
        tm = W.co.bucket == 'train'
        for lam, tag in ((0.0, 'erm_spec_C'),):
            y, _ = W.fold(tm, spec='C', strategy='R0', seed=0)
            res[tag] = 'trained (response needs crop features through the same scaler; see paired runs)'
    else:
        pm = has & W.ok
        rows = []
        for lam in [0.0] + lams:
            for sd in range(seeds):
                paired = (Gc, Pc, np.nan_to_num(dy), pm, lam)
                # in-distribution (train bucket -> dev bucket) cost and crop violation
                tm = W.co.bucket == 'train'
                for unit_name, tmask, emask in [('indist', tm, W.co.bucket == 'dev')] + [(fm_, *W.lofo_masks(fm_)) for fm_ in np.unique(W.fam)]:
                    if emask.sum() < 8:
                        continue
                    y, info = W.fold(tmask, spec='C', strategy='R0', seed=sd, paired=paired)
                    rr, agg = W.evaluate(y, emask, n=200, seed=sd)
                    # crop response of the same head on dev crops of the held-out unit
                    rows.append({'lam': lam, 'seed': sd, 'unit': unit_name, **{f'rel_{k}': v['rel'] for k, v in rr.items()}, 'agg': (agg.get('adequate') or agg['all'])['rel'],
                                 **({f'viol_{k}': v for k, v in viol(y, info['y_crop'], emask & has & W.ok).items()} if (emask & has & W.ok).sum() > 20 else {})})
        pd.DataFrame(rows).to_csv(out / 'train_rows.csv', index=False)
        df = pd.DataFrame(rows)
        print(df.groupby(['lam', 'unit'])['agg'].mean().unstack().round(3).to_string()); print(df.groupby('lam')[['viol_corr', 'viol_rmse_violation', 'viol_rmse_ignore']].mean().round(3).to_string())
    C.save_json(out / 'results.json', res)
    print(res.get('session1_head_dev'), res['spatial_disagreement_median'], res['dy_true_mean'])
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
