"""The one strong MoGe-2 descendant still on this Mac (HYB221: MoGe-2 ViT-L reduced by a quarter, 247 M weights) on our development
photos: how good is it at our 1,200 tokens, what do 3,600 tokens add for a network trained on both, and at which scale of the
picture is it better than our models?  Inference only; its weights are checked against the recorded sha256 and loaded as tensors.
Development and training photos only (its own campaign keeps benchmarks closed).

    python b6_strong.py --trial          four photos, for the time
    python b6_strong.py                  development every 2nd photo at 1,200 tokens, every 6th at 3,600; training rooms every 4th"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'opus'))
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import torch  # noqa: E402

from b1_fields import grid, scores  # noqa: E402
from research_reset.vodepth import cohort  # noqa: E402


def main(argc, *argv):
    ap = argparse.ArgumentParser()
    ap.add_argument('--trial', action='store_true')
    a = ap.parse_args(argv[1:])
    # arkit rooms of the other campaign's sealed splits must not be read with this model
    rooms = sorted({r['group'] for r in C.E.data.rows('arkit', 'dev')} | {r['group'] for r in C.E.data.rows('arkit', 'train')})
    sealed = {v for v in rooms if cohort.role_of(cohort.bucket_of('ARKitScenes', v)) == 'dev_estimate'}
    print('ARKit rooms in the other campaign\'s sealed split (skipped):', len(sealed), flush=True)
    from research_reset.hyb_gpu.model import build_student
    model, _ = build_student('cpu')
    model = model.to('mps').eval().requires_grad_(False)
    clock = C.Clock()
    plan = [('arkit_dev', 1200, 2), ('hypersim_dev', 1200, 2), ('arkit_dev', 3600, 6), ('hypersim_dev', 3600, 6), ('arkit', 1200, 4), ('hypersim', 1200, 2)]
    keep = {k: [] for k in ('source', 'tokens', 'id', 'z', 'gt', 'full', 'df')}
    for name, tokens, every in plan:
        photos = C.dev(name) if name.endswith('_dev') else C.train(name, 1, seed=1)
        rows = []
        for i, (pid, group, image, depth, K) in enumerate(photos):
            ok = (depth >= .1) & (depth <= 20)
            if i % every or group in sealed or ok.sum() < 100:
                continue
            with torch.no_grad():
                out = model.infer(torch.from_numpy(image).permute(2, 0, 1).to('mps'), apply_mask=False, num_tokens=tokens, use_fp16=False)
            z = np.log(np.clip(out['depth'].float().cpu().numpy(), 1e-4, 1e4))
            f = float(out['intrinsics'][0, 0])                                  # in picture widths
            rows.append((*scores(z, depth), np.log(f * image.shape[1] / K[0, 0])))
            for k, v in zip(keep, (name, tokens, pid, grid(z).astype(np.float16), grid(np.where(ok, np.log(np.maximum(depth, 1e-6)), np.nan)).astype(np.float16), rows[-1][:3], rows[-1][3])):
                keep[k].append(v)
            if a.trial and len(rows) == 4:
                break
        r = np.array(rows)
        clock(name, tokens, 'tokens: n %d raw %.4f shape %.4f size mean %+.3f, mean abs %.3f, focal %+.3f' % (len(r), r[:, 0].mean(), r[:, 1].mean(), r[:, 2].mean(), np.abs(r[:, 2]).mean(), r[:, 3].mean()))
    if not a.trial:
        np.savez(HERE / 'strong.npz', **{k: np.array(v) for k, v in keep.items()})
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
