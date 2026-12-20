"""V614: train and SAVE the retained V6 prototype heads (recipe of V604: MLP on geometry + pooled tokens, pixel AbsRel loss, originals of the TRAIN bucket,
early stopping on held-out train groups, 3 seeds, regimes U and K) for each foundation; hash them; verify numerically that the deployable wrapper
(depthModelMax/v6/pipeline.py, which recomputes every input from the image) reproduces the cache-based prediction on dev views.
Usage: v614_save_checkpoints.py FOUNDATION..."""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))


def main(argc, *argv):
    import numpy as np
    import torch
    from depthModelMax.v6 import campaign as C, cachedata as cd, scale as S, pipeline as PL, data as D
    from depthModelMax.v5 import backend
    torch.set_num_threads(4)
    ck = C.CAMPAIGN / 'checkpoints'
    ck.mkdir(exist_ok=True)
    report = {}
    for fname in argv[1:argc]:
        co = cd.Cohort(fname, views=('orig',), buckets=('train', 'dev'))
        blob = {}
        for regime in ('U', 'K'):
            logD = co.logD_u if regime == 'U' else co.logD_k
            ystar = cd.oracle_log_scale(logD, co.gt)
            ok = np.isfinite(ystar)
            G = S.geometry_features(co, log_f=(co.log_f_true if regime == 'K' else None), known=regime == 'K')
            pooled = np.concatenate([co.enc_cls, co.enc_mean], 1)
            tr_all = (co.bucket == 'train') & ok
            rng = np.random.default_rng(0)
            gtr = np.unique(co.group[tr_all])
            vg = set(rng.choice(gtr, max(2, int(0.15 * len(gtr))), replace=False))
            va = tr_all & np.isin(co.group, list(vg)); tr = tr_all & ~va
            mu_g, sd_g = G[tr].mean(0), G[tr].std(0); sd_g = np.where(sd_g < 1e-8, 1.0, sd_g)
            mu_p, sd_p = pooled[tr].mean(0), pooled[tr].std(0) + 1e-6
            Zg = torch.from_numpy(((G - mu_g) / sd_g).astype(np.float32))
            Zp = torch.from_numpy(((pooled - mu_p) / sd_p).astype(np.float32))
            TlogD, Tgt, Ty = torch.from_numpy(logD), torch.from_numpy(co.gt), torch.from_numpy(np.where(ok, ystar, 0).astype(np.float32))
            lo, hi = np.percentile(ystar[tr_all], [0.5, 99.5])
            states, curves = [], []
            for sd in range(3):
                m, hist = S.fit_head(lambda: S.GlobalHead(G.shape[1], pooled.shape[1]), Zg, Zp, None, TlogD, Tgt, Ty, np.nonzero(tr)[0], np.nonzero(va)[0], seed=sd)
                states.append({k: v.clone() for k, v in m.state_dict().items()}); curves.append(hist)
                last = m
            C.save_json(C.CAMPAIGN / 'experiments' / f'V614_curves_{fname}_{regime}.json', curves)
            blob[regime] = {'states': states, 'geo_mu': mu_g.tolist(), 'geo_sd': sd_g.tolist(), 'vis_mu': mu_p.tolist(), 'vis_sd': sd_p.tolist(), 'y_lo': float(lo), 'y_hi': float(hi),
                            'config': {'d_geo': int(G.shape[1]), 'd_vis': int(pooled.shape[1]), 'hidden': 128, 'trainable_params': int(sum(p.numel() for p in last.parameters())),
                                       'train_views': int(tr.sum()), 'val_views': int(va.sum()), 'recipe': 'V604 mlp_GP, aug=0, 3 seeds'}}
            # in-process prediction for parity check
            with torch.no_grad():
                ys = []
                for st in states:
                    mm = S.GlobalHead(G.shape[1], pooled.shape[1]); mm.load_state_dict(st); mm.eval()
                    ys.append(mm(Zg, Zp)[:, 0].numpy())
            blob[regime]['cache_pred'] = np.clip(np.mean(ys, 0), lo, hi)
        path = ck / f'v6_scalehead_{fname}.pt'
        cache_pred = {r: blob[r].pop('cache_pred') for r in blob}
        torch.save(blob, path)
        sha = C.sha256_file(path)
        # parity: wrapper vs cache on 12 dev views (unknown camera), mps
        device = backend.select_device('mps')
        est = PL.V6Estimator(fname, path, device, 'U')
        man = {m['view_id']: i for i, m in enumerate(co.meta)}
        recs = [r for r in D.manifest() if r['bucket'] == 'dev'][::max(1, len([r for r in D.manifest() if r['bucket'] == 'dev']) // 12)][:12]
        diffs = []
        for r in recs:
            rgb, depth = D.load_sample(D.sample_dir(r), r['id'])
            y, mu, d0, d = est.correction(rgb)
            diffs.append(abs(y - float(cache_pred['U'][man[r['id']]])))
        report[fname] = {'checkpoint': str(path), 'sha256': sha, 'bytes': path.stat().st_size, 'parity_max_abs_diff_log_scale_wrapper_vs_cache': float(max(diffs)),
                         'parity_mean_abs_diff': float(np.mean(diffs)), 'head_params': blob['U']['config']['trainable_params'], 'foundation_sha256': est.fm.sha256,
                         'foundation_params': est.fm.params}
        print(fname, report[fname], flush=True)
        del est
    C.save_json(ck / 'checkpoints_manifest.json', report)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
