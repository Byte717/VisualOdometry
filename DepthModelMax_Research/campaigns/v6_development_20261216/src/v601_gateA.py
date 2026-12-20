"""V601 Gate A: foundation benchmark + oracle ladder on the exposed 200-image V5 cohort (DIAGNOSTIC ONLY; never used for final selection).

Usage: v601_gateA.py OUT_DIR protocol=matched|native [models=a,b] [per_domain=40] [device=mps]
One network pass per (model, image); metric depth is recomposed for {unknown, known} camera. Ladder: see depthModelMax/v6/oracle.py.
"""
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'DepthModelMax_Research/campaigns/v5_macos_20261216/src'))

TOKENS = {'A.vitl': {'matched': 1800, 'native': 3600}, 'A.vitb': {'matched': 1800, 'native': 1800},
          'foundationgeo': {'matched': 1378, 'native': 2500}, 'depthpro2-l': {'matched': None, 'native': None}}
NATIVE_CAP_PX = 1.0e6      # Depth Pro 2 at native resolution is capped at 1 MP on this 32 GiB machine (memory); documented in the report
BINS = [0, 2, 5, 10, 20, 40, 80, 1e9]


def main(argc, *argv):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from depthModelMax.v6 import campaign as C, foundations as FD, oracle
    from depthModelMax.v5 import backend, diagnostics as dg
    from depthModelMax.v2.metrics import boundary_metrics
    from depthModelMax.v4.evaluation import feed_image, image_metrics
    import cohort

    out = Path(argv[1])
    opts = dict(a.split('=', 1) for a in argv[2:argc])
    protocol = opts.get('protocol', 'matched')
    names = opts.get('models', 'A.vitl,A.vitb,foundationgeo,depthpro2-l').split(',')
    per_domain = int(opts.get('per_domain', 40))
    device = backend.select_device(opts.get('device', 'mps'))
    cpu = torch.device('cpu')
    out.mkdir(parents=True, exist_ok=True)
    man = cohort.manifest()
    domains = opts.get('domains', ','.join(man['domains'])).split(',')
    rec_path = out / 'records.jsonl'
    done = set()
    if rec_path.exists():
        for line in rec_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r['domain'], r['index']))
    models = {n: FD.load(n, device) for n in names}
    C.save_json(out / 'models.json', {'protocol': protocol, 'device': str(device), 'precision': 'fp32',
                                      'sha256': {n: getattr(m, 'sha256', None) for n, m in models.items()},
                                      'params': {n: m.params for n, m in models.items()}, 'tokens': {n: TOKENS[n][protocol] for n in names},
                                      'native_cap_px_depthpro2': NATIVE_CAP_PX, 'env': backend.environment_report()})
    C.event('v601_start', out=str(out), protocol=protocol, models=names)
    t_start = time.time()
    for domain in domains:
        lo, hi = man['domains'][domain]['depth_range']
        for entry in man['domains'][domain]['entries'][:per_domain]:
            i = entry['index']
            if (domain, i) in done:
                continue
            rgb, gt_np, Kgt = cohort.load(domain, i)
            gt = torch.from_numpy(gt_np.astype(np.float32))
            mask = torch.isfinite(gt) & (gt >= lo) & (gt <= hi)
            if int(mask.sum()) < 10:
                continue
            safe_gt = torch.where(mask, gt, torch.zeros_like(gt))
            H, W = gt.shape
            ys_all, xs_all = np.nonzero(mask.numpy())
            rec = {'domain': domain, 'index': i, 'scene': entry['scene'], 'hw': [H, W], 'gt_pixels': int(mask.sum()), 'protocol': protocol,
                   'K_gt': Kgt, 'models': {}}
            for name in names:
                fm = models[name]
                tok = TOKENS[name][protocol]
                img, Kf = feed_image(rgb, 'native' if protocol == 'native' else 'common', Kgt, cpu, short=384)
                if protocol == 'native' and name == 'depthpro2-l':
                    area = img.shape[-1] * img.shape[-2]
                    if area > NATIVE_CAP_PX:
                        f = math.sqrt(NATIVE_CAP_PX / area)
                        h2, w2 = int(round(img.shape[-2] * f / 32) * 32), int(round(img.shape[-1] * f / 32) * 32)
                        img = F.interpolate(img[None], (h2, w2), mode='bilinear', antialias=True, align_corners=False)[0].clamp(0, 1)
                        if Kf is not None:
                            sx, sy = w2 / rgb.shape[1], h2 / rgb.shape[0]
                            Kf = (Kgt[0] * sx, Kgt[1] * sy, Kgt[2] * sx, Kgt[3] * sy)
                mm = {'fed_hw': list(img.shape[-2:]), 'tokens': tok}
                tt = {}
                backend.reset_peak(device)
                with backend.timed(device, tt, 'forward_s'):
                    raw = fm.raw(img, tok)
                mm['forward_s'] = tt['forward_s']
                mm['memory'] = backend.memory_report(device)
                solvers = ['lm', 'robust'] if name != 'depthpro2-l' else [None]
                for cam in ('unknown', 'known'):
                    if cam == 'known' and Kf is None:
                        continue
                    K_in = Kf if cam == 'known' else None
                    cr = {}
                    for sv in solvers:
                        ts = time.perf_counter()
                        m = fm.metric(raw, K_in, sv)
                        solve_s = time.perf_counter() - ts
                        c = {'focal': m['focal'], 'shift': m['shift'], 'solve_s': solve_s, 'f_px': m.get('f_px')}
                        if m['depth'] is None:
                            c['failed'] = True
                            cr[str(sv)] = c
                            continue
                        pred, pv = dg.to_gt_grid(m['depth'], m['valid_raw'], (H, W))
                        c['invalid_gt_px'] = int((~pv & mask).sum())
                        c['model_nonpos_px'] = int((~m['valid_raw']).sum())
                        mk = mask & pv
                        if int(mk.sum()) < 10:
                            c['failed'] = True
                            cr[str(sv)] = c
                            continue
                        full = sv in (None, 'lm')
                        met = image_metrics(torch.where(pv, pred, torch.zeros_like(pred)), safe_gt, mk, Kgt if full else None, extra=full)
                        c['metrics'] = met
                        p = pred[mk].double().numpy()
                        g = gt[mk].double().numpy()
                        c['absrel'] = oracle.absrel(p, g)
                        c['log_ratio_median_px'] = float(np.median(np.log(p) - np.log(g)))
                        if full:
                            sel = mk.numpy()
                            yy, xx = np.nonzero(sel)
                            lad = oracle.ladder(p, g, yy.astype(float), xx.astype(float), (H, W), seed=i)
                            c['ladder'] = lad
                            s_al = float(gt[mk].median() / pred[mk].median())
                            be = boundary_metrics((pred * s_al)[None], safe_gt[None], mk[None])
                            if be:
                                c['edge_abs_rel_aligned'], c['edge_rmse_aligned'] = be[0]['edge_abs_rel'], be[0]['edge_rmse']
                            lr = np.log(p) - np.log(g)
                            bins = {}
                            for a, b in zip(BINS[:-1], BINS[1:]):
                                s_ = (g >= a) & (g < b)
                                if s_.any():
                                    bins[f'{a}-{b}'] = [int(s_.sum()), float((np.abs(p[s_] - g[s_]) / g[s_]).sum()), float(lr[s_].sum())]
                            c['depth_bins_n_absrel_log'] = bins
                        cr[str(sv)] = c
                    mm[cam] = cr
                rec['models'][name] = mm
                del raw
            with open(rec_path, 'a') as fh:
                fh.write(json.dumps(rec, default=float) + '\n')
            done.add((domain, i))
            print(f'{protocol} {domain} {i:03d} elapsed {time.time() - t_start:.0f}s', flush=True)
    C.event('v601_end', out=str(out), protocol=protocol, seconds=time.time() - t_start)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
