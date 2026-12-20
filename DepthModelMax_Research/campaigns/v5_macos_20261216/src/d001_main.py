"""D001/D002/D005 main sweep: every local checkpoint x diagnostic cohort x {unknown, known} camera, FP32, batch 1, common protocol
(short side 384, 1800 tokens). One network pass per (model, image); all component interventions are recomposed from it.

Usage: d001_main.py OUT_DIR [models=a,b] [domains=x,y] [per_domain=N] [device=mps]
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp  # noqa: E402

VIT_PAIRS = {'vitl.scale.s1': 'A.vitl', 'vitl.decoder.w0411': 'A.vitl', 'V4-A1': 'A.vitb'}
DEFAULT_MODELS = ['A.vitl', 'A.vitb', 'V4-A1', 'vitl.scale.s1', 'vitl.decoder.w0411']
SAMPLE_PIXELS = 8192
MAP_WIDTH = 192


def f(x):
    return None if x is None else float(x)


def main(argc, *argv):
    import numpy as np
    import torch
    import torch.nn.functional as F
    backend = camp.setup_path()
    from depthModelMax.v2.metrics import aligned_metrics, boundary_metrics, depth_metrics
    from depthModelMax.v4.evaluation import feed_image, image_metrics
    from depthModelMax.v5 import diagnostics as dg
    import cohort

    out = Path(argv[1])
    opts = dict(a.split('=', 1) for a in argv[2:argc])
    names = opts.get('models', ','.join(DEFAULT_MODELS)).split(',')
    man = cohort.manifest()
    domains = opts.get('domains', ','.join(man['domains'])).split(',')
    per_domain = int(opts.get('per_domain', 40))
    TOK = int(opts.get('tokens', 1800))
    device = backend.select_device(opts.get('device', 'mps'))
    cpu = torch.device('cpu')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'samples').mkdir(exist_ok=True)
    (out / 'maps').mkdir(exist_ok=True)
    rec_path = out / 'records.jsonl'
    done = set()
    if rec_path.exists():
        for line in rec_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r['domain'], r['index']))
    models, digests = {}, {}
    for n in names:
        est, digest = camp.load_model(n, device)
        models[n], digests[n] = est, digest
    students = {n: dg.student_of(e) for n, e in models.items()}
    camp.save_json(out / 'models.json', {'sha256': digests, 'device': str(device), 'precision': 'fp32', 'tokens': TOK,
                                         'env': backend.environment_report()})
    camp.event('d001_start', out=str(out), models=names, domains=domains, per_domain=per_domain)
    feats = {n: {} for n in names}
    parity_done = False
    t_start = time.time()
    for domain in domains:
        lo, hi = man['domains'][domain]['depth_range']
        entries = man['domains'][domain]['entries'][:per_domain]
        for entry in entries:
            i = entry['index']
            if (domain, i) in done:
                continue
            rgb, gt_np, Kgt = cohort.load(domain, i)
            gt = torch.from_numpy(gt_np.astype(np.float32))
            mask = torch.isfinite(gt) & (gt >= lo) & (gt <= hi)
            if int(mask.sum()) < 10:
                with open(rec_path, 'a') as fh:
                    fh.write(json.dumps({'domain': domain, 'index': i, 'excluded': True}) + '\n')
                continue
            safe_gt = torch.where(mask, gt, torch.zeros_like(gt))
            img_by_cam = {}
            for cam in ('unknown', 'known'):
                if cam == 'known' and Kgt is None:
                    continue
                img_by_cam[cam] = feed_image(rgb, 'common', Kgt if cam == 'known' else None, cpu, short=384)
            img, K_in_known = feed_image(rgb, 'common', Kgt, cpu, short=384)
            rec = {'domain': domain, 'index': i, 'source': entry['source'], 'scene': entry['scene'], 'hw': list(gt.shape),
                   'fed_hw': list(img.shape[-2:]), 'tokens': TOK, 'gt_pixels': int(mask.sum()), 'gt_median': float(gt[mask].median()),
                   'K_available': Kgt is not None, 'models': {}}
            rgen = np.random.default_rng(i * 7919 + len(domain) * 104729)
            flat_idx = torch.nonzero(mask.flatten()).squeeze(1).numpy()
            pick = np.sort(rgen.choice(flat_idx, min(SAMPLE_PIXELS, len(flat_idx)), replace=False))
            samples = {'gt': gt.flatten().numpy()[pick].astype(np.float32), 'pick': pick.astype(np.int64)}
            maps = {}
            store = {}     # per model, per cam: base depth map etc. for swap interventions

            def score(depth_map, valid_raw, extra=False, aligned_edges=False):
                pred, pv = dg.to_gt_grid(depth_map, valid_raw, tuple(gt.shape))
                invalid = int((~pv & mask).sum())
                m = mask & pv
                if int(m.sum()) < 10:
                    return None, pred, pv, invalid
                met = image_metrics(torch.where(pv, pred, torch.zeros_like(pred)), safe_gt, m, Kgt if extra else None, extra=extra)
                met['n_scored'] = int(m.sum())
                met['n_invalid_gt'] = invalid
                if aligned_edges and extra:
                    s = float(gt[m].median() / pred[m].median().clamp_min(1e-6))
                    be = boundary_metrics((pred * s)[None], safe_gt[None], m[None])
                    if be:
                        met['edge_abs_rel_aligned'] = be[0]['edge_abs_rel']
                        met['edge_rmse_aligned'] = be[0]['edge_rmse']
                return met, pred, pv, invalid

            for name in names:
                est, student = models[name], students[name]
                rm = {}
                t = {}
                backend.reset_peak(device)
                with backend.timed(device, t, 'forward_s'):
                    raw = dg.raw_forward(student, img.to(device), TOK)
                rm['forward_s'] = t['forward_s']
                rm['memory'] = backend.memory_report(device)
                feats[name][f'{domain}_{i:03d}'] = (raw['cls'][0].cpu().numpy(), raw['neck0'].mean((2, 3))[0].cpu().numpy())
                rm['metric_scale'] = float(raw['scale'][0])
                rm['mask_prob_mean'] = float(raw['mask'].mean())
                for cam in img_by_cam:
                    K_in = img_by_cam[cam][1]
                    ts = time.perf_counter()
                    geom = dg.geometry(raw, K_in)
                    base = dg.compose(raw, geom['shift'])
                    camf = dg.cam_features(K_in, *raw['hw'])
                    dglob = dg.global_correction(student, raw, base, camf)
                    solve_s = time.perf_counter() - ts
                    b_depth = base['depth'][0].detach().cpu()
                    f_depth = b_depth * math.exp(dglob)
                    vraw = base['valid_raw'][0].cpu()
                    z = base['z'][0].cpu()
                    c = {'focal': geom['focal'], 'shift': geom['shift'], 'delta_global': dglob, 'solve_s': solve_s,
                         'z_nonpositive_px': int((z <= 0).sum()), 'z_median': float(z.median()), 'z_min': float(z.min()),
                         'raw_invalid_px': int((~vraw).sum()), 'model_valid_frac': float(base['valid_model'].float().mean())}
                    final, pred_f, pv_f, inv_f = score(f_depth, vraw, extra=True, aligned_edges=True)
                    c['final_metrics'] = final
                    c['n_invalid_gt_final'] = inv_f
                    if final is not None:
                        mm = mask & pv_f
                        p = pred_f[mm].double().numpy()
                        g = gt[mm].double().numpy()
                        c['log_ratio_median_of_medians'] = float(np.log(np.median(p)) - np.log(np.median(g)))
                        lr = np.log(p) - np.log(g)
                        c['log_ratio_mean'] = float(lr.mean())
                        c['log_ratio_median_px'] = float(np.median(lr))
                        c['log_ratio_std_px'] = float(lr.std())
                        opt = dg.scalar_optima(p, g)
                        c['oracle_scalar'] = opt
                        c['absrel_at_oracle'] = {k: dg.absrel(p, g, v) for k, v in opt.items()}
                        c['rmse_at_oracle_rmse'] = float(np.sqrt(np.mean((opt['rmse'] * p - g) ** 2)))
                        c['absrel_at_median_scale'] = dg.absrel(p, g, float(np.median(g) / np.median(p)))
                        c['absrel_at_one'] = dg.absrel(p, g, 1.0)
                        # depth-binned log error for error-vs-depth analysis (per image, per model)
                        edges = [0, 2, 5, 10, 20, 40, 80, 1e9]
                        bins = {}
                        gg = g
                        for a, b in zip(edges[:-1], edges[1:]):
                            sel = (gg >= a) & (gg < b)
                            if sel.any():
                                bins[f'{a}-{b}'] = [int(sel.sum()), float((np.abs(p[sel] - g[sel]) / g[sel]).sum()),
                                                    float(lr[sel].sum())]
                        c['depth_bins_n_absrelsum_logsum'] = bins
                        samples[f'{name}|{cam}|final'] = pred_f.flatten().numpy()[pick].astype(np.float32)
                    if student.heads is not None:
                        basem, pred_b, pv_b, _ = score(b_depth, vraw)
                        c['base_metrics'] = basem
                        samples[f'{name}|{cam}|base'] = pred_b.flatten().numpy()[pick].astype(np.float32)
                    else:
                        c['base_metrics'] = None
                    store[(name, cam)] = {'base': b_depth, 'vraw': vraw, 'scale': float(raw['scale'][0]), 'dg': dglob}
                    if cam == 'unknown' and final is not None:
                        h2 = max(16, int(round(gt.shape[0] * MAP_WIDTH / gt.shape[1])))
                        maps[f'{name}'] = F.interpolate(pred_f[None, None], (h2, MAP_WIDTH), mode='bilinear',
                                                        align_corners=False)[0, 0].numpy().astype(np.float16)
                    rm[cam] = c
                    if not parity_done and cam == 'unknown' and TOK == 1800:
                        pr = est.predict_for_evaluation(img, None)
                        ref, _ = dg.to_gt_grid(pr.depth.cpu(), pr.valid.cpu(), tuple(gt.shape))
                        diff = float((ref - pred_f).abs().max())
                        camp.event('parity', model=name, max_abs_diff_m=diff)
                        rm['parity_max_abs_diff_vs_estimator'] = diff
                rec['models'][name] = rm
                del raw
            parity_done = True
            # ---- cross-model component swaps (geometry from one model, scale from the other) -------------------
            swaps = {}
            for x, r in VIT_PAIRS.items():
                if x not in names or r not in names:
                    continue
                for cam in img_by_cam:
                    X, R = store[(x, cam)], store[(r, cam)]
                    variants = {
                        'X_geometry_R_scale': (X['base'] * (R['scale'] / X['scale']), X['vraw']),
                        'R_geometry_X_scale_nohead': (R['base'] * (X['scale'] / R['scale']), R['vraw']),
                        'R_geometry_X_scale_withhead': (R['base'] * (X['scale'] * math.exp(X['dg']) / R['scale']), R['vraw']),
                    }
                    for k, (dm, vr) in variants.items():
                        met, *_ = score(dm, vr)
                        swaps[f'{x}|{cam}|{k}'] = met
            rec['swaps'] = swaps
            np.savez_compressed(out / 'samples' / f'{domain}_{i:03d}.npz', **samples)
            gtmap = F.interpolate(torch.where(mask, gt, torch.zeros_like(gt))[None, None], (max(16, int(round(gt.shape[0] * MAP_WIDTH / gt.shape[1]))), MAP_WIDTH), mode='nearest')[0, 0].numpy().astype(np.float16)
            rgbmap = F.interpolate(torch.from_numpy(rgb).permute(2, 0, 1)[None].float(), gtmap.shape, mode='area')[0].permute(1, 2, 0).numpy().astype(np.uint8)
            np.savez_compressed(out / 'maps' / f'{domain}_{i:03d}.npz', gt=gtmap, rgb=rgbmap, **maps)
            with open(rec_path, 'a') as fh:
                fh.write(json.dumps(rec, default=float) + '\n')
            done.add((domain, i))
            print(f'{domain} {i:03d} done  elapsed {time.time() - t_start:.0f}s', flush=True)
        for n in names:
            keys = sorted(feats[n])
            if keys:
                np.savez_compressed(out / f'features_{n}_{domain}.npz', keys=np.array(keys),
                                    cls=np.stack([feats[n][k][0] for k in keys]), neck0=np.stack([feats[n][k][1] for k in keys]))
                feats[n] = {}
    camp.event('d001_end', out=str(out), seconds=time.time() - t_start)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
