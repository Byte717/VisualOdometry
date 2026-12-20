"""V6S2-09 full-map evaluation on a stratified DEV subset (<= per_family views per family, dev bucket only), actual valid depth maps at the GT grid.
Variants per foundation: raw (unknown camera), raw with TRUE intrinsics (camera-adjusted geometry), V6 (unknown camera); plus geometric-mean ensemble raw / ensemble of corrected members.
Metrics: AbsRel, SqRel, RMSE, MAE, delta1/2/3, median-aligned AbsRel, scalar-aligned AbsRel, mean log bias, invalid prediction rate, catastrophic (AbsRel>1) flag,
boundary F1 (dense-GT datasets), normal error (ARKitScenes only; mesh-derived GT), pairwise-ratio preservation of the global scale, runtime, peak RSS.
Usage: s2_09_fullmap.py ckptdir=<dir with v6_scalehead_<f>.pt> protocol=matched|native per_family=12 tag=V6S2-09 [foundations=A.vitl,foundationgeo]"""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
TOK = {'matched': {'A.vitb': 1800, 'A.vitl': 1800, 'foundationgeo': 1378}, 'native': {'A.vitb': 1800, 'A.vitl': 3600, 'foundationgeo': 2500}}
DENSE = ('sunrgbd', 'arkitscenes', 'tum')


def edges(d, thr=0.2231435513):
    import numpy as np
    ld = np.log(np.where(d > 0, d, np.nan))
    ex = np.abs(ld[:, 1:] - ld[:, :-1]); ey = np.abs(ld[1:, :] - ld[:-1, :])
    E = np.zeros(d.shape, bool)
    E[:, :-1] |= np.nan_to_num(ex) > thr; E[:-1, :] |= np.nan_to_num(ey) > thr
    return E


def normals(d, K):
    import numpy as np
    fx, fy, cx, cy = K
    h, w = d.shape
    v, u = np.mgrid[0:h, 0:w]
    P = np.stack([(u - cx) * d / fx, (v - cy) * d / fy, d], -1)
    dx = P[1:-1, 2:] - P[1:-1, :-2]; dy = P[2:, 1:-1] - P[:-2, 1:-1]
    n = np.cross(dx, dy); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    c = d[1:-1, 1:-1]
    ok = (d[1:-1, 2:] > 0) & (d[1:-1, :-2] > 0) & (d[2:, 1:-1] > 0) & (d[:-2, 1:-1] > 0) & (c > 0)
    ok &= (np.abs(d[1:-1, 2:] - d[1:-1, :-2]) < 0.05 * c) & (np.abs(d[2:, 1:-1] - d[:-2, 1:-1]) < 0.05 * c)
    return n, ok


def map_metrics(pred, gt, hi, K=None, dense=False, normals_ok=False):
    import cv2
    import numpy as np
    from depthModelMax.v6 import cachedata as cd
    valid = (gt >= 0.1) & (gt <= hi) & np.isfinite(gt)
    pv = np.isfinite(pred) & (pred > 0)
    m = valid & pv
    out = {'n_valid_gt': int(valid.sum()), 'invalid_pred_rate': float(1 - pv[valid].mean()) if valid.any() else None}
    if m.sum() < 100:
        return out
    p, g = pred[m].astype(np.float64), gt[m].astype(np.float64)
    r = p / g
    out.update({'absrel': float(np.mean(np.abs(p - g) / g)), 'sqrel': float(np.mean((p - g) ** 2 / g)), 'rmse': float(np.sqrt(np.mean((p - g) ** 2))), 'mae': float(np.mean(np.abs(p - g))),
                'd1': float(np.mean(np.maximum(r, 1 / r) < 1.25)), 'd2': float(np.mean(np.maximum(r, 1 / r) < 1.25 ** 2)), 'd3': float(np.mean(np.maximum(r, 1 / r) < 1.25 ** 3)),
                'bias_logratio': float(np.mean(np.log(r)))})
    s_med = np.median(g / p); out['absrel_median_aligned'] = float(np.mean(np.abs(s_med * p - g) / g))
    s_opt = float(cd.weighted_median_rows((g / p)[None], (p / g)[None])[0])
    out['absrel_scalar_aligned'] = float(np.mean(np.abs(s_opt * p - g) / g)); out['scalar_opt'] = float(s_opt)
    out['catastrophic'] = bool(out['absrel'] > 1.0)
    if dense:
        pm = np.where(m, pred, 0.0); gm = np.where(valid, gt, 0.0)
        eg, ep = edges(gm), edges(pm)
        tol = np.ones((3, 3), np.uint8)
        egd, epd = cv2.dilate(eg.astype(np.uint8), tol) > 0, cv2.dilate(ep.astype(np.uint8), tol) > 0
        prec = (ep & egd).sum() / max(ep.sum(), 1); rec = (eg & epd).sum() / max(eg.sum(), 1)
        out['boundary_f1'] = float(2 * prec * rec / max(prec + rec, 1e-9)); out['boundary_n_gt_edges'] = int(eg.sum())
    if normals_ok and K is not None:
        s = s_opt   # normals of the scalar-aligned prediction (angle is scale invariant for a global scale; this removes nothing)
        ng, okg = normals(np.where(valid, gt, 0.0), K); npd, okp = normals(np.where(m, pred, 0.0), K)
        o = okg & okp
        if o.sum() > 1000:
            ang = np.degrees(np.arccos(np.clip((ng[o] * npd[o]).sum(-1), -1, 1)))
            out['normal_median_deg'] = float(np.median(ang)); out['normal_acc_11deg'] = float(np.mean(ang < 11.25)); out['normal_n'] = int(o.sum())
    return out


def main(argc, *argv):
    import numpy as np
    import pandas as pd
    import torch
    from depthModelMax.v6 import campaign as C, data as D, foundations as FD, pipeline as PL, s2cohort as S2
    from depthModelMax.v5 import backend, diagnostics as dg
    from depthModelMax.v4.evaluation import feed_image
    o = dict(a.split('=', 1) for a in argv[1:argc])
    ckdir = Path(o.get('ckptdir', str(C.CAMPAIGN / 'checkpoints')))
    protocol, per_family, tag = o.get('protocol', 'matched'), int(o.get('per_family', 12)), o.get('tag', 'V6S2-09')
    fnames = o.get('foundations', 'A.vitl,foundationgeo').split(',')
    device = backend.select_device('mps')
    recs = [r for r in D.manifest(('av2', 'sunrgbd', 'arkitscenes', 'tum')) if r['bucket'] == 'dev']
    sel = []
    for fam in sorted({S2.family_of(r['dataset'], r['camera_id']) for r in recs}):
        rr = [r for r in recs if S2.family_of(r['dataset'], r['camera_id']) == fam]
        sel += D.stable_pick(rr, lambda r: r['id'], per_family, 'fullmap')
    print('views', len(sel), flush=True)
    fms = {f: FD.load(f, device) for f in fnames}
    ests = {(f, rg): PL.V6Estimator(f, ckdir / f'v6_scalehead_{f}.pt', device, rg, fm=fms[f]) for f in fnames for rg in ('U',)}
    import pandas as pd
    alpha = {}
    for f in fnames:
        cp = C.CAMPAIGN / 'session2' / 'experiments' / f'V6S2-ITR09_family_{f}_U' / 'calibration_choices.csv'
        alpha[f] = float(pd.read_csv(cp).alpha_amp.mean()) if cp.exists() else 0.4          # nested-LOUO amplitude (ITR-09), mean over folds/seeds
    rows, pair_dev = [], []
    t0 = time.time()
    for n, r in enumerate(sel):
        rgb, gt = D.load_sample(D.sample_dir(r), r['id'])
        K = tuple(r['K']); H, Wd = gt.shape
        hi = S2.HI[r['dataset']]
        fam = S2.family_of(r['dataset'], r['camera_id'])
        dense = r['dataset'] in DENSE
        maps = {}
        for f in fnames:
            img, Kf = feed_image(rgb, 'native', K, torch.device('cpu'), short=384) if protocol == 'native' else __import__('depthModelMax.v6.cache', fromlist=['feed']).feed(rgb, gt, K)
            fm = fms[f]
            t1 = time.perf_counter()
            raw = fm.raw(img, TOK[protocol][f])
            if device.type == 'mps':
                torch.mps.synchronize()
            fwd = time.perf_counter() - t1
            mu = fm.metric(raw, None, 'lm')
            f_true = D.moge_focal(Kf, *raw['hw'])
            muK = fm.metric(raw, None, 'lm', focal=f_true)
            inp = PL.build_inputs(raw, mu, 'U')
            x = PL.feature_vector(inp, 'U', np.log(mu['focal']))
            est = ests[(f, 'U')]
            zx = torch.from_numpy(((x - est.mu_g) / est.sd_g).astype(np.float32))[None]
            zp = torch.from_numpy(((np.concatenate([inp['enc_cls'], inp['enc_mean']]) - est.mu_p) / est.sd_p).astype(np.float32))[None]
            y = float(np.clip(np.mean([m(zx, zp)[0, 0].item() for m in est.heads]), est.y_lo, est.y_hi))
            g = lambda m_: [t.numpy() for t in dg.to_gt_grid(m_['depth'], m_['valid_raw'], (H, Wd))]
            d0, v0 = g(mu); dk, vk = g(muK)
            maps[f] = {'raw': np.where(v0, d0, np.nan), 'rawK': np.where(vk, dk, np.nan), 'v6': np.where(v0, d0 * np.exp(y), np.nan), 'v6a': np.where(v0, d0 * np.exp(alpha[f] * y), np.nan), 'y': y, 'fwd': fwd}
            ii = np.random.default_rng(n).integers(0, d0.size, (2, 4000))
            dd = d0.flatten(); ok = (dd[ii[0]] > 0) & (dd[ii[1]] > 0)
            lr0 = np.log(dd[ii[0]][ok] / dd[ii[1]][ok]); lr6 = np.log(dd[ii[0]][ok] * np.exp(y) / (dd[ii[1]][ok] * np.exp(y)))
            pair_dev.append(float(np.max(np.abs(lr0 - lr6))) if ok.any() else 0.0)
        variants = {}
        for f in fnames:
            variants[f'{f} raw'] = maps[f]['raw']; variants[f'{f} raw(true K)'] = maps[f]['rawK']; variants[f'{f} + V6'] = maps[f]['v6']; variants[f'{f} + V6(alpha={alpha[f]:.2f})'] = maps[f]['v6a']
        if len(fnames) == 2:
            a, b = fnames
            variants['ensemble raw'] = np.exp(0.5 * (np.log(maps[a]['raw']) + np.log(maps[b]['raw'])))
            variants['ensemble + V6(alpha) members'] = np.exp(0.5 * (np.log(maps[a]['v6a']) + np.log(maps[b]['v6a'])))
            variants['ensemble of corrected members'] = np.exp(0.5 * (np.log(maps[a]['v6']) + np.log(maps[b]['v6'])))
        for vn, pm in variants.items():
            mm = map_metrics(pm, gt, hi, K=K, dense=dense, normals_ok=(r['dataset'] == 'arkitscenes' and protocol == 'matched'))
            rows.append({'protocol': protocol, 'view': r['id'], 'family': fam, 'group': f"{r['dataset']}:{r['group']}", 'variant': vn, **mm,
                         'forward_s': float(np.mean([maps[f]['fwd'] for f in fnames])), 'y_hat': maps[fnames[0]]['y']})
        if (n + 1) % 10 == 0:
            print(n + 1, f'{time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows)
    out = C.CAMPAIGN / 'session2' / 'experiments' / f'{tag}_fullmap_{protocol}'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'fullmap_per_view.csv', index=False)
    C.save_json(out / 'run_info.json', {'n_views': len(sel), 'protocol': protocol, 'tokens': TOK[protocol], 'ckptdir': str(ckdir), 'pairwise_ratio_max_abs_log_deviation_global_scale': float(max(pair_dev)),
                                        'peak_rss_MB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 'seconds': time.time() - t0})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
