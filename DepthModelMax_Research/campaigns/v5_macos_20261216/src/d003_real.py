"""D003b: real-image camera attribution. Independently vary the camera used by the geometric solver and the camera features
fed to the global calibration head; perturb focal / principal point; swap in the feasibility-constrained solver.

Usage: d003_real.py OUT_DIR [models=..] [per_domain=N] [device=mps]
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp  # noqa: E402

EPS = (-0.2, -0.1, -0.05, 0.05, 0.1, 0.2)


def main(argc, *argv):
    import numpy as np
    import torch
    backend = camp.setup_path()
    from depthModelMax.v2.metrics import depth_metrics
    from depthModelMax.v4.evaluation import feed_image
    from depthModelMax.v5 import diagnostics as dg
    from depthModelMax.v5.geometry import recover_focal_shift_robust
    import cohort
    out = Path(argv[1])
    opts = dict(a.split('=', 1) for a in argv[2:argc])
    names = opts.get('models', 'A.vitl,vitl.scale.s1,vitl.decoder.w0411,A.vitb,V4-A1').split(',')
    per_domain = int(opts.get('per_domain', 12))
    device = backend.select_device(opts.get('device', 'mps'))
    out.mkdir(parents=True, exist_ok=True)
    man = cohort.manifest()
    models = {n: camp.load_model(n, device)[0] for n in names}
    students = {n: dg.student_of(e) for n, e in models.items()}
    rows = []
    t0 = time.time()
    for domain, spec in man['domains'].items():
        lo, hi = spec['depth_range']
        for entry in spec['entries'][:per_domain]:
            i = entry['index']
            rgb, gt_np, Kgt = cohort.load(domain, i)
            if Kgt is None:
                continue
            gt = torch.from_numpy(gt_np)
            mask = torch.isfinite(gt) & (gt >= lo) & (gt <= hi)
            img, K = feed_image(rgb, 'common', Kgt, torch.device('cpu'), short=384)
            h, w = img.shape[-2:]
            safe_gt = torch.where(mask, gt, torch.zeros_like(gt))

            def evaluate(base, dglob):
                depth = base['depth'][0].cpu() * math.exp(dglob)
                pred, pv = dg.to_gt_grid(depth, base['valid_raw'][0].cpu(), tuple(gt.shape))
                m = mask & pv
                if int(m.sum()) < 10:
                    return None
                r = depth_metrics(torch.where(pv, pred, torch.zeros_like(pred))[None], safe_gt[None], m[None])[0]
                r['log_ratio_median'] = float(torch.log(pred[m]).median() - torch.log(gt[m]).median())
                r['invalid_gt_px'] = int((~pv & mask).sum())
                r['nonpositive_z_px'] = int((base['z'] <= 0).sum())
                return r

            for name in names:
                student = students[name]
                raw = dg.raw_forward(student, img.to(device), 1800)
                has_head = student.heads is not None
                cases = []
                kx = list(K)
                # (solver camera, cam-feature camera, tag)
                cases += [('unknown', None, None, 'solver=unk cam=unk'), ('known', K, K, 'solver=known cam=known')]
                if has_head:
                    cases += [('mix', K, None, 'solver=known cam=zeros'), ('mix', None, K, 'solver=unk cam=known')]
                for e in EPS:
                    Kp = (K[0] * (1 + e), K[1] * (1 + e), K[2], K[3])
                    cases.append(('focal_solver', Kp, K, f'solver fx*{1 + e:.2f} (cam true)'))
                    if has_head:
                        cases.append(('focal_cam', K, Kp, f'solver true (cam fx*{1 + e:.2f})'))
                for dx in (0.05, -0.05):
                    Kp = (K[0], K[1], K[2] + dx * w, K[3])
                    if has_head:
                        cases.append(('pp_cam', K, Kp, f'cam cx{dx:+.2f}w'))
                cases.append(('fx_only_vs_fy', (K[1], K[1], K[2], K[3]), K, 'solver uses fy as fx'))
                for kind, Ks, Kc, tag in cases:
                    for solver in ('moge_lm', 'robust'):
                        if solver == 'robust' and kind not in ('unknown', 'known'):
                            continue
                        fn = recover_focal_shift_robust if solver == 'robust' else None
                        geom = dg.geometry(raw, Ks, solver=fn)
                        base = dg.compose(raw, geom['shift'])
                        dglob = dg.global_correction(student, raw, base, dg.cam_features(Kc, h, w)) if has_head else 0.0
                        met = evaluate(base, dglob)
                        row = {'domain': domain, 'index': i, 'scene': entry['scene'], 'model': name, 'kind': kind, 'tag': tag,
                               'solver': solver, 'focal': geom['focal'], 'shift': geom['shift'], 'delta_global': dglob,
                               'metric_scale': float(raw['scale'][0])}
                        if met:
                            row.update({k: met[k] for k in ('abs_rel', 'log_ratio_median', 'invalid_gt_px', 'nonpositive_z_px', 'd1')})
                        rows.append(row)
                del raw
            print(domain, i, f'{time.time() - t0:.0f}s', flush=True)
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out / 'real_camera_variants.csv', index=False)
    camp.event('d003_real_done', rows=len(df), seconds=time.time() - t0)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
