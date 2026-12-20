"""Deployable choice between an indoor and an outdoor metric-depth checkpoint (e.g. Depth Anything V2 Metric Indoor / Outdoor) WITHOUT dataset labels.

Privileged information (dataset name, sensor, camera id, family, GT depth statistics) must never choose the checkpoint. Two allowed modes:
  'both'  run BOTH checkpoints on every view and keep both cues (no selection; the analysis then reports each, and any combination rule is fitted on training families);
  'auto'  choose from a GT-free statistic of the SAME image: the median predicted depth of the foundation ensemble (the unlearned ViT-L + FoundationGeo log-mean).
          The threshold is a single parameter and its provenance is stated in every record: 'a_priori' (taken from the checkpoints' documented training depth ranges)
          or 'dataset_fitted' (chosen on training-family views). Never tuned on held-out families.
Not yet used on any model output. The function signature deliberately has no dataset/family argument.
"""
from __future__ import annotations

import math


def select_checkpoint(ensemble_median_depth_m, threshold_m, provenance):
    if provenance not in ('a_priori', 'dataset_fitted'):
        raise ValueError('state the threshold provenance')
    if not (math.isfinite(ensemble_median_depth_m) and ensemble_median_depth_m > 0):
        return {'checkpoint': 'both', 'reason': 'non_finite_ensemble_depth', 'threshold_m': threshold_m, 'threshold_provenance': provenance}
    return {'checkpoint': 'outdoor' if ensemble_median_depth_m > threshold_m else 'indoor', 'reason': 'median_depth_rule', 'threshold_m': threshold_m,
            'threshold_provenance': provenance, 'statistic_m': ensemble_median_depth_m}
