"""The targets: the released MoGe-2 and Depth Pro, run as their authors run them, scored by bench.py.

    python -m research_reset.match.originals depthpro|moge2_vitl|moge2_vitb|moge2_vits [--splits nyu,ibims,diode_in] [--protocol U|K]

Protocol U hands the model the RGB only; K also hands it the horizontal focal length in pixels (each release's own way).
No prediction mask, scale fit or test-time change.  Depth Pro needs timm (campaign pydeps on PYTHONPATH).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import types

import numpy as np
import torch

from research_reset.match import bench

CAMPAIGN = bench.REPO / 'DepthModelMax_Research/campaigns/depthpro75_20261227'
DEPTHPRO_CKPT = bench.SCRATCH / 'weights/depth_pro.pt'
DEPTHPRO_SHA256 = '3eb35ca68168ad3d14cb150f8947a4edf85589941661fdb2686259c80685c0ce'
MOGE_WEIGHTS = bench.REPO / 'DepthModelMax_Research/.scratch/v5_macos_20261216/vod/weights'


def load_depthpro(device):
    """The official classes, weights loaded with weights_only=True, half precision as the release's own command line uses."""
    # The release's utils.py imports pillow_heif only to open .heic files, which this never does: a stand-in avoids installing it.
    stub = types.ModuleType('pillow_heif')
    stub.register_heif_opener = lambda: None
    sys.modules.setdefault('pillow_heif', stub)
    sys.path.insert(0, str(bench.SCRATCH / 'code'))
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT, create_model_and_transforms
    import dataclasses
    model, _ = create_model_and_transforms(dataclasses.replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=None))
    state = torch.load(DEPTHPRO_CKPT, map_location='cpu', weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and all('fc_norm' in k for k in missing), (missing[:3], unexpected[:3])
    del state
    return model.half().to(device).eval()


def depthpro_predictor(device):
    model = load_depthpro(device)

    @torch.no_grad()
    def predict(image, K):
        x = torch.from_numpy(image).permute(2, 0, 1).to(device).half() / 127.5 - 1          # the release's Normalize(0.5, 0.5)
        f_px = None if K is None else torch.tensor(float(K[0, 0]), device=device)
        return model.infer(x, f_px=f_px)['depth'].float().cpu().numpy()
    return predict, sum(p.numel() for p in model.parameters())


def moge_predictor(name, device):
    import os
    size = name.split('_')[1]
    os.environ.setdefault(f'RR_CKPT_{size.upper()}', str(MOGE_WEIGHTS / f'moge-2-{size}-normal/model.pt'))
    from research_reset.models import moge_adapter
    from research_reset.training import compat
    compat.install()                                   # the repo's Python 3.9 shims for the pinned MoGe sources
    moge_adapter.CHECKPOINTS.setdefault('moge2_vits', bench.SCRATCH / 'weights/moge-2-vits-normal.pt')   # the copy's own size
    model, info = moge_adapter.load_moge2(name, device=str(device))

    @torch.no_grad()
    def predict(image, K):
        x = torch.from_numpy(image).permute(2, 0, 1).to(device).float() / 255
        fov_x = None if K is None else math.degrees(2 * math.atan(image.shape[1] / (2 * float(K[0, 0]))))
        return model.infer(x, fov_x=fov_x, apply_mask=False, resolution_level=9, use_fp16=False)['depth'].float().cpu().numpy()
    return predict, info['params']


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=['depthpro', 'moge2_vitl', 'moge2_vitb', 'moge2_vits'])
    ap.add_argument('--splits', default='nyu,ibims,diode_in,arkit_dev,hypersim_dev')
    ap.add_argument('--protocol', default='U', choices=['U', 'K'])
    ap.add_argument('--limit', type=int, default=None, help='first N images only (a trial; not a result)')
    ap.add_argument('--device', default=None)
    a = ap.parse_args(argv[1:])
    device = torch.device(a.device or ('mps' if torch.backends.mps.is_available() else 'cpu'))
    predict, params = depthpro_predictor(device) if a.model == 'depthpro' else moge_predictor(a.model, device)

    record = CAMPAIGN / 'experiments' / f"ORIG_{a.model}_{a.protocol}{'' if a.limit is None else f'_trial{a.limit}'}"
    result = {'model': a.model, 'protocol': a.protocol, 'params': params, 'device': str(device), 'limit': a.limit,
              'torch': torch.__version__, 'splits': {}}
    if (record / 'result.json').exists():                       # a later run for another split adds to the record
        result['splits'] = json.loads((record / 'result.json').read_text())['splits']
    for split in a.splits.split(','):
        began = time.time()
        summary, _ = bench.score(predict, split, a.protocol, a.limit, record / f'per_image_{split}.csv')
        summary['seconds_per_image'] = (time.time() - began) / summary['images']
        result['splits'][split] = summary
        record.mkdir(parents=True, exist_ok=True)
        (record / 'result.json').write_text(json.dumps(result, indent=1))
        print(a.model, a.protocol, split, {k: round(summary[k], 4) for k in ('absrel', 'd1', 'absrel_si', 'size', 'seconds_per_image')}, flush=True)
    return 0


if __name__ == '__main__':
    argv = np.array(sys.argv).tolist()
    exit(main(len(argv), *argv))
