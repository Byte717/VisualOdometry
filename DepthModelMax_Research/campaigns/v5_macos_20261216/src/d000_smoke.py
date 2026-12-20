"""D000: synthetic single-image smoke test of every local checkpoint on CPU and MPS (FP32, batch 1)."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camp  # noqa: E402


def synthetic(h=288, w=384, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack([(xx / w * 255), (yy / h * 255), ((xx + yy) % 64) * 4], -1)
    img[h // 3:2 * h // 3, w // 3:2 * w // 3] = 200
    img = img + rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype('uint8')


def main(argc, *argv):
    import numpy as np
    import torch
    backend = camp.setup_path()
    names = argv[1].split(',') if argc > 1 else list(camp.MODELS)
    devices = argv[2].split(',') if argc > 2 else ['cpu', 'mps']
    img = synthetic()
    out, depths = [], {}
    for name in names:
        for dev in devices:
            device = backend.select_device(dev)
            rec = {'model': name, 'device': dev}
            try:
                t = {}
                backend.reset_peak(device)
                t0 = time.perf_counter()
                est, digest = camp.load_model(name, device)
                rec['load_s'] = time.perf_counter() - t0
                rec['sha256'] = digest
                for K, label in ((None, 'unknown'), ((300., 300., 192., 144.), 'known')):
                    with backend.timed(device, t, 'warm'):
                        p = est.predict_for_evaluation(img, K)
                    with backend.timed(device, t, 'run'):
                        p = est.predict_for_evaluation(img, K)
                    d = p.depth.cpu().numpy()
                    v = p.valid.cpu().numpy()
                    rec[label] = {'shape': list(d.shape), 'valid_frac': float(v.mean()), 'nan': int(np.isnan(d).sum()),
                                  'inf': int(np.isinf(d).sum()), 'min': float(d[v].min()) if v.any() else None,
                                  'max': float(d[v].max()) if v.any() else None, 'median': float(np.median(d[v])) if v.any() else None,
                                  'seconds': t['run'], 'first_call_s': t['warm']}
                    depths[(name, dev, label)] = d
                rec['memory'] = backend.memory_report(device)
                del est
                backend.empty_cache(device)
            except Exception as e:  # recorded, not hidden
                import traceback
                rec['error'] = f'{type(e).__name__}: {e}'
                rec['traceback'] = traceback.format_exc()[-1500:]
            out.append(rec)
            print(json.dumps({k: v for k, v in rec.items() if k != 'traceback'}, default=str)[:600], flush=True)
    agree = []
    for name in names:
        for label in ('unknown', 'known'):
            a, b = depths.get((name, 'cpu', label)), depths.get((name, 'mps', label))
            if a is not None and b is not None:
                rel = np.abs(a - b) / np.maximum(np.abs(a), 1e-6)
                agree.append({'model': name, 'camera': label, 'median_rel_diff': float(np.median(rel)),
                              'p99_rel_diff': float(np.percentile(rel, 99)), 'max_rel_diff': float(rel.max())})
    print(json.dumps(agree, indent=1))
    camp.save_json(camp.CAMPAIGN / 'experiments' / 'D000_smoke' / 'smoke.json',
                   {'env': backend.environment_report(), 'runs': out, 'cpu_vs_mps': agree})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
