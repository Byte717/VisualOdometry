"""Paths and models for offline work on the Mac copy in this folder.  Import this before anything else of the project.

    source <code>/Globals/globalEnv/bin/activate
    python your_script.py          # with:  import sys; sys.path.insert(0, THIS_FOLDER); import size_env

Photos:  size_env.items('arkit_dev'|'hypersim_dev'|'nyu'|'ibims')  -> dicts with image (uint8 HxWx3), depth (m), K, group
Train sample (for probes):  size_env.data.rows('arkit'|'hypersim', 'train'); size_env.data.load(row) -> image01, depth, K
Models:  size_env.model('detail12_moge5_blur_all__long', device='mps')   (also _s1, _s2; moge_s_blur_all, _s1)
Scoring one photo:  size_env.predict(model, device)(image, K_or_None) -> depth; size_env.bench.image_metrics(pred, depth)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.append(str(REPO / 'DepthModelMax_Research/.scratch/jepa_mac_20261227/pydeps'))
sys.dont_write_bytecode = True

import torch  # noqa: E402

from research_reset.match import bench  # noqa: E402

FIELD = HERE / 'field'
bench.SCRATCH = FIELD                                            # before data.py reads it

from research_reset.match import data, train, variants  # noqa: E402
from research_reset.match import variants_arch, variants_loss, variants_moge, variants_scale, variants_twelve  # noqa: E402
from research_reset.match.check import build  # noqa: E402

for module in (variants_loss, variants_arch, variants_scale, variants_twelve, variants_moge):
    variants.BUILD.update(module.BUILDERS)

items = bench.items
predict = train.predictor


def model(run: str, device: str = 'mps'):
    saved = torch.load(FIELD / 'runs' / run / 'last.pt', map_location='cpu', weights_only=True)
    net = build(saved['config']['model'])
    net.load_state_dict(saved['model'])
    return net.to(device).eval()
