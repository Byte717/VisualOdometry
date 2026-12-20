"""V6S2-01 (part 2): dynamic test that the deployed features do not depend on ground truth, and wrapper parity re-check.
For a few dev views the SAME rgb is passed to cache.extract with (i) the true depth/K, (ii) depth*0.5 (different GT scale) and 50 % of the GT pixels removed,
(iii) wrong K. Every statistic that is a model INPUT (scalars of the unknown-camera base depth, pooled tokens) must be identical. Parity: V6Estimator
(recomputes from the image) vs the retained checkpoint applied to the cached features."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
INPUT_KEYS = ['focal_u', 'shift_u', 'metric_scale', 'valid_frac', 'logD_q', 'logD_mean', 'logD_std', 'mask_mean', 'z_nonpos_frac', 'hw_fed']


def main(argc, *argv):
    import numpy as np
    import torch
    from depthModelMax.v6 import cache, campaign as C, data as D, foundations as FD, pipeline as PL, cachedata as cd, scale as S
    from depthModelMax.v5 import backend
    out = C.CAMPAIGN / 'session2' / 'experiments' / 'V6S2-01_audit'
    fname = argv[1] if argc > 1 else 'A.vitb'
    dev = backend.select_device('mps')
    fm = FD.load(fname, dev)
    recs = [r for r in D.manifest() if r['bucket'] == 'dev']
    picks = [r for r in recs if r['dataset'] == 'av2'][::97][:2] + [r for r in recs if r['dataset'] == 'sunrgbd'][::61][:3]
    rows = []
    for r in picks:
        rgb, depth = D.load_sample(D.sample_dir(r), r['id'])
        K = tuple(r['K'])
        hi = 100.0 if r['dataset'] == 'av2' else 10.0
        a = cache.extract(fm, PL.TOKENS[fname], rgb, depth, K, r['id'], hi=hi)
        rng = np.random.default_rng(0)
        d2 = depth * 0.5 * (rng.random(depth.shape) < 0.5)
        b = cache.extract(fm, PL.TOKENS[fname], rgb, d2, K, r['id'] + 'x', hi=hi)
        K3 = (K[0] * 1.37, K[1] * 1.37, K[2], K[3])
        c = cache.extract(fm, PL.TOKENS[fname], rgb, depth, K3, r['id'], hi=hi)
        def diff(x, y):
            d = {}
            for k in INPUT_KEYS:
                u, v = np.asarray(x['scalars'][k], float), np.asarray(y['scalars'][k], float)
                d[k] = float(np.max(np.abs(u - v)))
            d['enc_cls'] = float(np.max(np.abs(x['enc_cls'].astype(np.float32) - y['enc_cls'].astype(np.float32))))
            d['enc_mean'] = float(np.max(np.abs(x['enc_mean'].astype(np.float32) - y['enc_mean'].astype(np.float32))))
            return d
        da, dc = diff(a, b), diff(a, c)
        rows.append({'id': r['id'], 'max_abs_diff_features_gt_perturbed': max(da.values()), 'max_abs_diff_features_wrongK': max(dc.values()),
                     'logD_u_at_common_pixels_identical_wrongK': bool(np.allclose(a['logD_u'], c['logD_u'], equal_nan=True)),
                     'focal_true_changes_with_K(expected, K-only,not a U-feature)': (a['scalars']['focal_true'], c['scalars']['focal_true']),
                     'n_gt_px': (a['scalars']['n_valid_gt'], b['scalars']['n_valid_gt'])})
        print(rows[-1], flush=True)
    # ----- wrapper parity: checkpoint on cached features vs the image-level wrapper
    ck = C.CAMPAIGN / 'checkpoints' / f'v6_scalehead_{fname}.pt'
    blob = torch.load(ck, map_location='cpu', weights_only=True)
    h = blob['U']
    co = cd.Cohort(fname, views=('orig',), buckets=('dev',))
    G = S.geometry_features(co)
    pooled = np.concatenate([co.enc_cls, co.enc_mean], 1)
    zg = torch.from_numpy(((G - np.array(h['geo_mu'])) / np.array(h['geo_sd'])).astype(np.float32))
    zp = torch.from_numpy(((pooled - np.array(h['vis_mu'])) / np.array(h['vis_sd'])).astype(np.float32))
    ys = []
    for st in h['states']:
        m = S.GlobalHead(h['config']['d_geo'], h['config']['d_vis'], hidden=h['config']['hidden']); m.load_state_dict(st); m.eval()
        with torch.no_grad():
            ys.append(m(zg, zp)[:, 0].numpy())
    ycache = np.clip(np.mean(ys, 0), h['y_lo'], h['y_hi'])
    est = PL.V6Estimator(fname, ck, dev, 'U')
    est.fm = fm
    idx = {v: i for i, v in enumerate(co.view_id)}
    par = []
    for r in picks:
        rgb, _ = D.load_sample(D.sample_dir(r), r['id'])
        y, *_ = est.correction(rgb)
        par.append({'id': r['id'], 'wrapper': y, 'cache_checkpoint': float(ycache[idx[r['id']]]), 'abs_diff': abs(y - float(ycache[idx[r['id']]]))})
    print(par)
    C.save_json(out / f'gt_independence_and_parity_{fname}.json', {'foundation': fname, 'gt_independence': rows, 'parity': par,
                'static_findings': {'features_G': 'derived from the unknown-camera base depth statistics and predicted mask (raw[mask] = model output); known flag; log aspect',
                                    'feature_K_regime': 'log f uses the SUPPLIED intrinsics (legitimate only in known-camera mode)',
                                    'gt_used_for': 'targets y*, pixel loss, evaluation, validity selection of the 2048 sampled pixels (not features)'}})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
