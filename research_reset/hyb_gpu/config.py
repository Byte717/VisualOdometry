"""Paths and hashes of VOD-E038. Environment overrides: HYB_HOME, HYB_PKG, HYB_VITL, HYB_VITB, HYB_NATIVE."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CAMPAIGN = REPO / 'DepthModelMax_Research/campaigns/v5_macos_20261216'
SCRATCH = REPO / 'DepthModelMax_Research/.scratch/v5_macos_20261216/vod'


def _path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name) or default).expanduser()


def _checksums() -> dict:
    lines = (REPO / 'research_reset/deploy/checksums.txt').read_text().splitlines()
    return {name: sha for sha, name in (line.split() for line in lines if line.strip() and not line.startswith('#'))}


HOME = _path('HYB_HOME', Path('~/hyb221_runs'))
PKG = _path('HYB_PKG', SCRATCH / 'exports/HYB221_opencheck_20261225/hyb221.pt')
BUILD_JSON = CAMPAIGN / 'session_reports/hyb221_export_check/build.json'
PKG_SHA256 = 'd4700c602faaf0394ef18bdaf9012cf6db36bfce75deadcc24fd5a7deebebcaa'
WEIGHTS = {'vitl': _path('HYB_VITL', SCRATCH / 'weights/moge-2-vitl-normal/model.pt'),
           'vitb': _path('HYB_VITB', SCRATCH / 'weights/moge-2-vitb-normal/model.pt')}
WEIGHTS_SHA256 = {k: _checksums()[f'moge-2-{k}-normal/model.pt'] for k in WEIGHTS}
NATIVE = _path('HYB_NATIVE', SCRATCH / 'data/native')      # frames.jsonl + npz: 104 dev_select and 132 train frames

# Mac MPS fp32 reads at 1,200 tokens (gate G38a)
_EXP = CAMPAIGN / 'experiments'
REF_CSV = {'hyb221': _EXP / 'VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev/per_image.csv',
           'vitl': _EXP / 'VOD-E003_teacher_baselines/L1200_dev/per_image.csv',
           'vitb': _EXP / 'VOD-E003_teacher_baselines/B1200_dev/per_image.csv'}

PARAMS = 247_439_912            # unique parameters of HYB221
TRAINABLE = 247_438_888         # all but encoder.backbone.mask_token
PARAM_CAP = 248_176_158
SHARED = 20                     # names that repeat an earlier matrix
TOKENS = 1200
SEED = 20261224
DRAWS = 10_000
