"""Exact and noisy checks of the three-vanishing-point pinhole camera node."""

import argparse
from pathlib import Path

import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from .distribution_queue import verify_source


HERE = Path(__file__).resolve().parent
CENTER = np.array([480., 320.])
PANEL = {'centred_exact': (False, 0., 140.), 'shifted_exact': (True, 0., 140.),
         'shifted_half_pixel': (True, .5, 140.), 'shifted_one_pixel': (True, 1., 140.),
         'shifted_short_support': (True, 1., 50.)}
SEED = 822193


def camera_from_points(points):
    a, b, c = points
    constraints = np.stack((b-c, a-c))
    right = np.sum(constraints*np.stack((a, b)), axis=1)
    condition = float(np.linalg.cond(constraints))
    origin = np.linalg.solve(constraints, right)
    f2 = -float((a-origin) @ (b-origin))
    return origin, np.sqrt(f2) if f2 > 0 else None, condition


def supported_point(point, random, noise, length):
    anchors = random.uniform([190, 150], [770, 490], (3, 2))
    toward = point-anchors
    toward /= np.linalg.norm(toward, axis=1, keepdims=True)
    endpoints = np.stack((anchors-length/2*toward, anchors+length/2*toward), axis=1)
    endpoints += noise*random.standard_normal(endpoints.shape)
    # Normalise homogeneous coordinates before fitting via SVD.
    coordinates = (endpoints-CENTER)/960.
    xy1 = np.concatenate((coordinates, np.ones((3, 2, 1))), axis=-1)
    lines = np.cross(xy1[:, 0], xy1[:, 1])
    lines /= np.linalg.norm(lines[:, :2], axis=1, keepdims=True)
    _, _, right = np.linalg.svd(lines)
    homogeneous = right[-1]
    return CENTER + 960.*homogeneous[:2]/homogeneous[2]


def run_panel(family, displaced, noise, length):
    scene_rng = np.random.default_rng(SEED)
    noise_rng = np.random.default_rng(SEED+1)
    rows = []
    for index in range(192):
        origin = CENTER+scene_rng.uniform(-50., 50., 2)*displaced
        focal = scene_rng.uniform(400., 700.)
        rotation, _ = np.linalg.qr(scene_rng.normal(0., 1., (3, 3)))
        ideal = origin + focal*(rotation[:2]/rotation[2:]).T
        points = np.array([supported_point(v, noise_rng, noise, length) for v in ideal])
        origin_unknown, focal_unknown, condition = camera_from_points(points)
        centred_guess = -float((points[0]-CENTER) @ (points[1]-CENTER))
        solvers = {'unknown_principal': (origin_unknown, focal_unknown),
                   'assumed_center': (CENTER, np.sqrt(centred_guess) if centred_guess > 0 else None),
                   'fixed': (CENTER, 550.)}
        for arm, (estimated_origin, estimated_focal) in solvers.items():
            valid = estimated_focal is not None and np.isfinite(estimated_focal) and np.isfinite(estimated_origin).all()
            fallback = float(estimated_focal) if valid else 550.
            rows.append(dict(panel=family, camera=index, arm=arm, valid=bool(valid), focal_px=float(focal),
                             estimated_focal_px=float(estimated_focal) if valid else None, condition=condition,
                             focal_absrel=abs(fallback/focal-1) if valid else None,
                             fallback_focal_absrel=abs(fallback/focal-1),
                             principal_error_px=float(np.linalg.norm(estimated_origin-origin)) if valid else None))
    return rows


def summarize(rows):
    results = []
    for panel in PANEL:
        for arm in ('unknown_principal', 'assumed_center', 'fixed'):
            cases = [r for r in rows if r['panel'] == panel and r['arm'] == arm]
            valid = [r for r in cases if r['valid']]
            paired = {r['camera'] for r in rows if r['panel'] == panel and r['arm'] == 'unknown_principal' and r['valid']}
            paired &= {r['camera'] for r in rows if r['panel'] == panel and r['arm'] == 'assumed_center' and r['valid']}
            matched = [r['focal_absrel'] for r in valid if r['camera'] in paired]
            groups = {label: [r['focal_absrel'] for r in valid if rule(r['condition'])]
                      for label, rule in (('well_conditioned', lambda x: x <= 100), ('ill_conditioned', lambda x: x > 100))}
            results.append(dict(panel=panel, arm=arm, total=len(cases), valid=len(valid), paired=len(matched),
                                median_absrel=float(np.median([r['focal_absrel'] for r in valid])),
                                paired_absrel=float(np.mean(matched)),
                                fallback_absrel=float(np.mean([r['fallback_focal_absrel'] for r in cases])),
                                median_principal_px=float(np.median([r['principal_error_px'] for r in valid])),
                                **{label+'_count': len(data) for label, data in groups.items()},
                                **{label+'_median_absrel': float(np.median(data)) if data else None
                                   for label, data in groups.items()}))
    return results


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E040'
    if (out/'done.json').exists():
        raise FileExistsError('E040 already completed')
    rows = [row for key, parameters in PANEL.items() for row in run_panel(key, *parameters)]
    summary = summarize(rows)
    recovered = [r for r in rows if r['panel'].endswith('exact') and r['arm'] == 'unknown_principal']
    assert len(recovered) == 384 and max(r['focal_absrel'] for r in recovered) < 1e-9
    assert max(r['principal_error_px'] for r in recovered) < 1e-7
    first, second = np.array([-250., 100.]), np.array([320., -180.])
    principals = np.array([[0., 0.], [50., 25.], [-40., -35.]])
    valid_focals = np.sqrt(-np.sum((first-principals)*(second-principals), axis=-1))
    assert np.all(np.isfinite(valid_focals)) and len(set(valid_focals)) == len(principals)
    write_csv(out/'per_camera.csv', rows)
    write_csv(out/'summary.csv', summary)
    save(out/'done.json', dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                              scene_seed=SEED, cameras_per_panel=192, rows=len(rows), exact_valid=len(recovered),
                              two_point_unknown_center_focals_px=valid_focals.tolist()))
    print('Camera solver recovered all exact shifted/centred views; logged noisy coverage and focal error', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
