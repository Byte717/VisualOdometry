"""Paths and the fixed settings every arm shares. Changing a value here changes the experiment for all arms."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CAMPAIGN = REPO / 'DepthModelMax_Research/campaigns/jepa_mac_20261227/round2'   # exploratory; the screen keeps its own
SCRATCH = Path(os.environ.get('JEPA_SCRATCH') or REPO / 'DepthModelMax_Research/.scratch/jepa_mac_20261227')
DATA = SCRATCH / 'data'
WEIGHTS = SCRATCH / 'weights'
RUNS = SCRATCH / 'runs_r2'                    # checkpoints and large logs; records are copied to CAMPAIGN/experiments

H, W = 210, 280                              # model input, 4:3 (15 x 20 patches of 14 px)
PATCH = 14
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MIN_DEPTH, MAX_DEPTH = 0.1, 20.0             # metres, indoor

STEPS = 3000
BATCH = 16                                   # labelled images per step
PAIR_BATCH = 16                              # pose pairs per step, only for arms with needs_pairs
LR_ENCODER, LR_HEAD = 1e-5, 2e-4             # AdamW, same for every arm
WEIGHT_DECAY, CLIP, WARMUP, LR_FLOOR = 0.05, 1.0, 200, 0.1
SEED = 20261227
ENCODER = 'dinov2-small'
