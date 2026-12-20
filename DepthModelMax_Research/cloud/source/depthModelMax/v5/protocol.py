"""Dependency-free validation of a V5 protocol manifest (not a scheduler)."""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Dict, List

REQUIRED_ARMS = frozenset('ABCDEFGH')
REQUIRED_BASELINES = frozenset(('moge3', 'da3_metric', 'unidepthv2', 'metric3dv2'))
_SHA = re.compile(r'^[0-9a-f]{64}$')


def digest(value: Dict[str, Any]) -> str:
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def validate(manifest: Dict[str, Any]) -> List[str]:
    """Return actionable errors. This checks declarations, not dataset content or model parity.

    Content hashes, scene identities, training histories and model contracts must
    additionally be checked against actual files and sources by the future runner.
    """
    errors = []
    if manifest.get('duration_hours') not in (72, 120, 168):
        errors.append('duration_hours must be 72, 120, or 168')
    if set(manifest.get('ablations', [])) != REQUIRED_ARMS:
        errors.append('all ablations A through H must be defined')
    if not REQUIRED_BASELINES.issubset(set(manifest.get('baselines', []))):
        errors.append('all required frontier model families must be included')
    seeds = manifest.get('principal_seeds', [])
    if len(set(seeds)) < 3:
        errors.append('at least three distinct principal seeds must be planned')
    rules = manifest.get('selection', {})
    for key in ('metric', 'domain_weighting', 'domain_regression_limit_relative', 'paired_bootstrap', 'efficiency_accuracy_margin_relative', 'latency_speedup_min'):
        if key not in rules:
            errors.append(f'selection missing {key}')
    for key in ('domain_regression_limit_relative', 'efficiency_accuracy_margin_relative', 'latency_speedup_min'):
        if key in rules and (not isinstance(rules[key], (int, float)) or isinstance(rules[key], bool) or not math.isfinite(rules[key]) or rules[key] <= 0):
            errors.append(f'selection {key} must be finite and positive')
    if rules.get('paired_bootstrap') is not True:
        errors.append('paired bootstrap must be enabled')
    datasets = manifest.get('splits', [])
    roles = set()
    seen_images, seen_scenes = {}, {}
    for split in datasets:
        name = split.get('name', '<unnamed>')
        role = split.get('role')
        roles.add(role)
        if role not in ('train', 'development', 'final'):
            errors.append(f'{name}: invalid role')
        if role == 'final' and split.get('previously_used_for_decisions') is not False:
            errors.append(f'{name}: final set must not have informed decisions')
        if not _SHA.fullmatch(str(split.get('manifest_sha256', ''))):
            errors.append(f'{name}: invalid manifest SHA-256')
        if not split.get('depth_convention') or not split.get('pretraining_overlap_status'):
            errors.append(f'{name}: depth convention and pretraining-overlap status are required')
        for field, seen in (('image_ids', seen_images), ('scene_ids', seen_scenes)):
            values = split.get(field)
            if not isinstance(values, list) or not values or len(values) != len(set(values)):
                errors.append(f'{name}: {field} must be a nonempty unique list')
                continue
            for value in values:
                previous = seen.get(value)
                if previous is not None and previous != role:
                    errors.append(f'{name}: {field} entry overlaps {previous} and {role}')
                else:
                    seen[value] = role
    if roles != {'train', 'development', 'final'}:
        errors.append('train, development, and final splits are all required')
    return errors
