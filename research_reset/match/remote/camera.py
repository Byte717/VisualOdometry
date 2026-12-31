"""How does the guessed focal length react to changes of the development photos?  Inference only.

    python -m research_reset.match.remote.camera --out FILE.json [--runs a__long,reference_fit]

Conditions, with the change in log focal length an ideal reading would show:
  blur   shrunk to 0.6 and enlarged again (0)          long  centre 1/1.3 cut out and enlarged (+log 1.3)
  gauss  Gaussian blur, sigma 1.2; never trained on (0) grey  the photo at 0.8 on the grey canvas (log 0.8)
  soft, longsoft  the whole photo and the cut, both brought to 384 x 288 and enlarged, so equally sharp: the difference
                  of the two is the reading of the lens with sharpness taken away (+log 1.3)
For each: mean change of the guessed log focal length from the unchanged photo, mean change of the predicted size against
the truth, and raw AbsRel with the camera guessed (U) and given (K).  reference_fit is the MoGe-2 copy's weights through
the fitted readout.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from research_reset.match import bench, data, train, variants_loss
from research_reset.match.remote import diagnose

DEFAULT = 'detail12__long,detail12_all__long,detail12_moge5__long,reference_fit,moge_s__long'
CONDITIONS = ('plain', 'blur', 'gauss', 'long', 'grey', 'soft', 'longsoft')


def load_model(run: str, device):
    """A finished run's weights, in the design its own checkpoint names; reference_fit_* reads the MoGe-2 copy's."""
    fitted = run.startswith('reference_fit')            # e.g. reference_fit_all__long -> the weights of moge_s_all__long
    bigger = run.startswith('reference_fit_b_')         # and reference_fit_b_... -> those of the ViT-B copy, moge_b_...
    head = 'reference_fit_b' if bigger else 'reference_fit'
    weights = ('moge_b' if bigger else 'moge_s') + (run[len(head):] or '__long') if fitted else run
    saved = torch.load(train.RUNS / weights / 'last.pt', map_location='cpu', weights_only=True)
    if bigger:
        from research_reset.match.remote import copyb
        model = copyb.ReferenceFitB()
    else:
        model = variants_loss.ReferenceFit() if fitted else diagnose.build(saved['config']['model'])
    model.load_state_dict(saved['model'])
    return model.to(device).eval()


def changed(image, depth, K, condition):
    h, w = depth.shape
    K = K.copy()
    if condition == 'blur':
        small = cv2.resize(image, (round(w * .6), round(h * .6)), interpolation=cv2.INTER_AREA)
        image = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    elif condition == 'gauss':
        image = cv2.GaussianBlur(image, (0, 0), 1.2)
    elif condition == 'soft':
        small = cv2.resize(image, (round(w * .6), round(h * .6)), interpolation=cv2.INTER_AREA)
        image = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    elif condition in ('long', 'longsoft'):
        cw, ch = round(w / 1.3), round(h / 1.3)
        x, y = (w - cw) // 2, (h - ch) // 2
        cut = image[y:y + ch, x:x + cw]
        if condition == 'long':
            image = cv2.resize(cut, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            small = cv2.resize(cut, (round(w * .6), round(h * .6)), interpolation=cv2.INTER_AREA)
            image = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        depth = cv2.resize(depth[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_NEAREST)
        K[0, 2], K[1, 2] = K[0, 2] - x, K[1, 2] - y
        K[0] *= w / cw
        K[1] *= h / ch
    elif condition == 'grey':
        sw, sh = round(w * .8), round(h * .8)
        x, y = (w - sw) // 2, (h - sh) // 2
        canvas, far = np.empty_like(image), np.zeros_like(depth)
        canvas[:] = np.round(data.MEAN * 255).astype(np.uint8)
        canvas[y:y + sh, x:x + sw] = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA)
        far[y:y + sh, x:x + sw] = cv2.resize(depth, (sw, sh), interpolation=cv2.INTER_NEAREST)
        image, depth = canvas, far
        K[0] *= sw / w
        K[1] *= sh / h
        K[0, 2], K[1, 2] = K[0, 2] + x, K[1, 2] + y
    return image, depth, K


@torch.no_grad()
def measure(model, split, condition, device):
    focal, size, raw = [], [], {'U': [], 'K': []}
    for item in bench.items(split):
        image, depth, K = changed(item['image'], item['depth'], item['K'], condition)
        x = torch.from_numpy(image.astype(np.float32) / 255).permute(2, 0, 1)[None].contiguous().to(device)
        m = (depth >= bench.MIN_DEPTH) & (depth <= bench.MAX_DEPTH)
        for protocol, given in (('U', None), ('K', torch.from_numpy(K)[None].to(device))):
            out = model.predict(x, given)
            p = out['depth'][0].float().cpu().numpy()
            raw[protocol].append(float(np.mean(np.abs(p[m] - depth[m]) / depth[m])))
            if protocol == 'U':
                focal.append(float(np.log(float(out['K'][0, 0, 0]) / image.shape[1])))
                size.append(float(np.log(np.median(p[m]) / np.median(depth[m]))))
    return np.array(focal), np.array(size), {k: float(np.mean(v)) for k, v in raw.items()}


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', default=DEFAULT)
    a = ap.parse_args(argv[1:])
    device = bench.pick_device(None)
    out = Path(a.out)
    result = json.loads(out.read_text()) if out.exists() else {}
    for run in a.runs.split(','):
        model = load_model(run, device)
        result[run] = {}
        for split in ('arkit_dev', 'hypersim_dev'):
            plain = None
            for condition in CONDITIONS:
                focal, size, raw = measure(model, split, condition, device)
                plain = (focal, size) if plain is None else plain
                shift, resize = float(np.mean(focal - plain[0])), float(np.mean(size - plain[1]))
                result[run]['%s/%s' % (split, condition)] = {'focal_shift': shift, 'size_shift': resize, **raw}
                print(run, split, condition, 'focal %+.3f size %+.3f raw U %.3f K %.3f' % (shift, resize, raw['U'], raw['K']), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
