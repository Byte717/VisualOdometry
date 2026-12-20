"""Create the inference-parity fixture shipped with the repository: three small frames (Hypersim CC BY-SA 3.0, TartanAir BSD-3-Clause) and the MoGe-2 ViT-B `infer` outputs
computed on the CPU in fp32 (1,800 tokens).  The GPU startup check recomputes the outputs on CUDA and compares (preflight.py).  usage: s4_make_parity_fixture.py <prepared_root>"""
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.models import moge_adapter as MA  # noqa: E402
from research_reset.training import compat  # noqa: E402


def main(argc: int, *argv: str) -> int:
    prepared = Path(argv[1])
    compat.install()
    fx = ROOT / 'research_reset/fixtures/parity'
    fx.mkdir(parents=True, exist_ok=True)
    picks = [('Hypersim', 0), ('Hypersim', 3), ('TartanAir', 1)]
    import cv2
    model, info = MA.load_moge2('moge2_vitb', 'cpu')
    model.eval()
    ref, man = {}, []
    for i, (ds, k) in enumerate(picks):
        rel = sorted((prepared / ds / '.index.txt').read_text().split())[k]
        src = prepared / ds / rel / 'image.jpg'
        dst = fx / f'frame_{i}.jpg'
        img = cv2.imread(str(src))
        h, w = img.shape[:2]
        f = min(1.0, math.sqrt(250_000 / (h * w)))
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        t = torch.from_numpy(cv2.cvtColor(cv2.imread(str(dst)), cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255)
        with torch.no_grad():
            o = model.infer(t, num_tokens=1800, use_fp16=False)
        d = o['depth'].numpy()
        ref[f'depth_{i}'] = d[::4, ::4].astype(np.float32)
        ref[f'fov_x_{i}'] = np.float32(math.degrees(2 * math.atan(0.5 / float(o['intrinsics'][0, 0]))))
        man.append({'file': dst.name, 'dataset': ds, 'source_instance': f'{ds}/{rel}', 'sha256': hashlib.sha256(dst.read_bytes()).hexdigest(), 'hw': list(t.shape[1:]),
                    'ref_fov_x_deg': float(ref[f'fov_x_{i}']), 'ref_median_depth_m': float(np.median(d[np.isfinite(d)]))})
    np.savez_compressed(fx / 'reference.npz', **ref)
    (fx / 'MANIFEST.json').write_text(json.dumps({'model': 'MoGe-2 ViT-B normal', 'checkpoint_sha256': info['sha256'] or MA.sha256_file(MA.CHECKPOINTS['moge2_vitb']), 'num_tokens': 1800,
                                                   'reference_device': 'cpu fp32 (Apple M5, torch ' + torch.__version__ + ')', 'depth_subsample': 4, 'frames': man,
                                                   'reference_sha256': hashlib.sha256((fx / 'reference.npz').read_bytes()).hexdigest()}, indent=1))
    (fx / 'ATTRIBUTION.md').write_text('Frames derived from Hypersim (Apple, CC BY-SA 3.0, https://github.com/apple/ml-hypersim) and TartanAir (CMU AirLab, BSD-3-Clause). Downscaled copies; share-alike applies to the Hypersim frames.\n')
    print(json.dumps(man, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
