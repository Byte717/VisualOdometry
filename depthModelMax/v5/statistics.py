"""Matched comparisons on saved V5 measurements. This module needs no model runtime."""
from __future__ import annotations

import math

from ..v4.cache_integrity import require_exact_coverage
from ..v4.integrity import evaluation_coverage, paired_manifest
from .config import DEV_DOMAINS


def score(results, domains):
    measures = [results.get(d, {}) for d in domains]
    if any(x.get('status') != 'ok' or 'abs_rel' not in x for x in measures):
        return None
    return math.exp(sum(math.log(max(x['abs_rel'], 1e-12)) for x in measures) / len(measures))


def measurements(cell):
    if 'records' in cell and 'per_image' in cell and cell['records'] != cell['per_image']:
        raise ValueError('conflicting records and per_image measurements')
    return cell.get('per_image', cell.get('records', []))


def fully_valid(row):
    # V5 appended a record only after valid[mask].all(). CUDA float32 mean of
    # an all-ones mask can round to either neighboring float around one.
    fraction = row.get('pred_valid_fraction')
    return isinstance(fraction, (int, float)) and abs(fraction - 1) <= 2**-23


def canonical(cell):
    records = measurements(cell)
    coverage = cell.get('coverage', {})
    failures = [*cell.get('failures', []), *coverage.get('failures', [])]
    actual = evaluation_coverage(cell.get('expected_ids', []), records, failures)
    if cell.get('status') != 'ok' or not actual['complete'] or coverage.get('complete') is False:
        raise ValueError(f'incomplete coverage: {actual["problems"] or cell.get("status")}')
    if any(not r.get('scene') or not fully_valid(r) or
           not isinstance(r.get('gt_valid_pixels'), int) or r['gt_valid_pixels'] < 10 for r in records):
        raise ValueError('missing scene, incomplete prediction or invalid GT pixel count')
    return {**cell, 'records': records}


def _failure_cost_records(cell, peer, cost):
    if cell.get('status') == 'ok':
        return canonical(cell)['records']
    if cell.get('status') != 'incomplete' or not cell.get('identity'):
        raise ValueError('no measured coverage for the failure-cost analysis')
    existing = measurements(cell)
    try:
        records = list(canonical({**cell, 'status': 'ok', 'expected_ids': [r['id'] for r in existing],
                                  'coverage': {}, 'failures': []})['records'])
    except ValueError as error:
        raise ValueError('remaining records are unsuitable for failure-cost analysis') from error
    peer_by_id = {r['id']: r for r in measurements(peer)}
    for failure in cell['coverage']['failures']:
        row = failure['id']
        total, invalid, valid_error = (failure.get(key) for key in ('gt_pixels', 'invalid_pixels', 'valid_absrel_sum'))
        if (not isinstance(total, int) or not isinstance(invalid, int) or not (0 < invalid <= total)
                or not isinstance(valid_error, (int, float)) or not math.isfinite(valid_error) or valid_error < 0):
            raise ValueError('failure is missing the invalid pixel counts or supported error sum')
        scene = failure.get('scene') or peer_by_id.get(row, {}).get('scene')
        if not scene:
            raise ValueError(f'no verified scene for row {row}')
        records.append({'id': row, 'scene': scene, 'gt_valid_pixels': total,
                        'abs_rel': (valid_error + invalid * cost) / total})
    require_exact_coverage({'rows': cell['expected_ids']}, {'rows': [r['id'] for r in records]})
    return records


def paired(a, b, domains=DEV_DOMAINS, seed=2026, metric='abs_rel', n=2000, invalid_pixel_cost=None):
    """Resample paired clusters within domain. Each domain has equal log-score weight."""
    import numpy as np

    if not domains or len(set(domains)) != len(domains) or n < 1:
        raise ValueError('expected distinct domains and positive resample count')
    rng = np.random.default_rng(seed)
    log_ratios = np.zeros(n)
    points, units, counts, groups = [], {}, {}, {}
    for d in domains:
        left, right = a.get(d, {}), b.get(d, {})
        try:
            if invalid_pixel_cost is None:
                check = paired_manifest(canonical(left), canonical(right), metric)
                if not check['ok']:
                    raise ValueError(check['why'])
                ids, ra, rb = check['ids'], check['a'], check['b']
            else:
                if metric != 'abs_rel' or not math.isfinite(invalid_pixel_cost) or invalid_pixel_cost < 0:
                    raise ValueError('failure-cost comparisons require AbsRel and a nonnegative finite cost')
                ids = left.get('expected_ids')
                if not ids or ids != right.get('expected_ids') or left.get('identity') != right.get('identity'):
                    raise ValueError('intended image sets or dataset identities differ')
                ra = {r['id']: r for r in _failure_cost_records(left, right, invalid_pixel_cost)}
                rb = {r['id']: r for r in _failure_cost_records(right, left, invalid_pixel_cost)}
                if any(ra[i]['scene'] != rb[i]['scene'] for i in ids):
                    raise ValueError('scene assignments differ')
        except (KeyError, ValueError) as error:
            return {'ok': False, 'why': f'{d}: {error}'}
        for field in ('gt_excluded_ids', 'missing_camera_ids', 'depth_range_m', 'eigen_crop', 'external_input'):
            if left.get(field) != right.get(field):
                return {'ok': False, 'why': f'{d}: different {field}'}
        if any(ra[i]['gt_valid_pixels'] != rb[i]['gt_valid_pixels'] for i in ids):
            return {'ok': False, 'why': f'{d}: different ground truth pixel counts'}
        scenes = [ra[i]['scene'] for i in ids]
        units[d] = 'scene'
        if set(scenes) == {'single_scene'} and left['identity'].get('archive_sha256'):
            scenes = ids
            units[d] = 'paired images, conditional on archive (scene grouping unavailable)'
        labels, mapping = np.unique(scenes, return_inverse=True)
        k = len(labels)
        if k < 2:
            return {'ok': False, 'why': f'{d}: insufficient independently grouped scenes'}
        # Both models have identical cluster sizes, so the image-count denominator cancels.
        sums = [np.bincount(mapping, weights=[r[i][metric] for i in ids]) for r in (ra, rb)]
        if min(s.sum() for s in sums) <= 0:
            return {'ok': False, 'why': f'{d}: zero score in relative comparison'}
        points.append(math.log(sums[0].sum() / sums[1].sum()))
        for start in range(0, n, 64):
            end = min(start + 64, n)
            draw = rng.integers(k, size=(end - start, k))
            x, y = (s[draw].sum(axis=1) for s in sums)
            if min(x.min(), y.min()) <= 0:
                return {'ok': False, 'why': f'{d}: zero bootstrap score'}
            log_ratios[start:end] += np.log(x / y)
        counts[d], groups[d] = len(ids), k
    deltas = np.expm1(log_ratios / len(domains))
    return {'ok': True, 'invalid_pixel_cost': invalid_pixel_cost, 'point': math.expm1(sum(points) / len(points)), 'ci95': np.percentile(deltas, [2.5, 97.5]).tolist(),
            'p_a_better': float((deltas < 0).mean()), 'resamples': n, 'seed': seed, 'metric': metric,
            'matched_images': counts, 'scenes': groups, 'resampling_unit': units, 'domain_weight': 1 / len(domains)}
