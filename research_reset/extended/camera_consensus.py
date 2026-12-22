"""Deterministic per-direction consensus before the joint pinhole solver."""

import argparse
from itertools import combinations
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from .camera_cue_geometry import CENTER, HERE, camera_from_points
from .camera_line_fit import joint_fit, observations, vanishing_points
from .distribution_queue import verify_source


SEED, CAMERAS = 87173, 192
PANELS = {'clean': 0, 'one_outlier': 1, 'two_outliers': 2}


def membership(segments):
    normalized = (segments-CENTER)/960.
    endpoints = np.concatenate((normalized, np.ones((5, 2, 1))), axis=-1)
    lines = np.cross(endpoints[:, 0], endpoints[:, 1])
    vectors = np.array([np.cross(lines[i], lines[j]) for i, j in combinations(range(5), 2)])
    midpoint = normalized.mean(axis=1)
    tangent = normalized[:, 1]-normalized[:, 0]
    length = np.linalg.norm(tangent, axis=1)
    tangent /= length[:, None]
    direction = vectors[:, None, :2]-vectors[:, None, 2:]*midpoint
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True).clip(min=1e-16)
    error = (length * (tangent[:, 0]*direction[..., 1]-tangent[:, 1]*direction[..., 0]))**2
    ranked = np.argsort(error, axis=1)[:, :4]
    robust = np.take_along_axis(error, ranked, axis=1).sum(axis=1)
    robust[np.linalg.norm(vectors, axis=-1) < 1e-16] = np.inf
    return ranked[int(np.argmin(robust))]


def solve(lines):
    vanishing = vanishing_points(lines)
    try:
        center, focal, _ = camera_from_points(vanishing)
        valid_direct = focal is not None and np.isfinite(focal) and np.isfinite(center).all()
    except np.linalg.LinAlgError:
        valid_direct = False
    centre = CENTER+(center-CENTER).clip(-120, 120) if valid_direct else CENTER
    init = float(np.clip(focal, 250., 1000.)) if valid_direct else 550.
    try:
        (final, principal), converged = joint_fit(lines, vanishing, init, centre)
    except (ValueError, np.linalg.LinAlgError):
        final, principal, converged = 550., CENTER, False
    return (init, centre, valid_direct), (final, principal, converged)


def run(panel, count, deadline):
    cameras = np.random.default_rng(SEED)
    supports = np.random.default_rng(SEED+21)
    for case in range(CAMERAS):
        if time.monotonic() > deadline:
            raise TimeoutError('E042 reached the declared 150-second CPU limit')
        focal = cameras.uniform(400., 700.)
        center = CENTER+cameras.uniform(-50., 50., 2)
        axes = Rotation.random(random_state=cameras).as_matrix()
        points = center+focal*(axes[:2]/axes[2:]).T
        lines = observations(supports, points, 1., 50., count > 0)
        angle = supports.uniform(-np.pi, np.pi, 3)
        if count == 2:
            midpoint = lines[:, -2].mean(axis=1)
            vector = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
            lines[:, -2] = np.stack((midpoint-25*vector, midpoint+25*vector), axis=1)
        index = np.stack([membership(group) for group in lines])
        selected = lines[np.arange(3)[:, None], index]
        _, all_support = solve(lines)
        raw, chosen = solve(selected)
        excluded_bad = None if not count else int(3*count-np.count_nonzero(index >= 5-count))
        for arm, estimates in (('fixed', (550., CENTER, True)), ('all_joint', all_support),
                               ('consensus_direct', raw), ('consensus_joint', chosen)):
            f, c, valid = estimates
            yield dict(family=panel, camera=case, arm=arm, valid=bool(valid),
                       focal_absrel=abs(f/focal-1), principal_l2_px=float(np.linalg.norm(c-center)),
                       discarded_outliers=excluded_bad if arm.startswith('consensus') else None)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E042'
    if (out/'done.json').exists():
        raise FileExistsError('E042 already completed')
    start = time.monotonic()
    rows, summary = [], []
    for key, count in PANELS.items():
        panel = list(run(key, count, start+150))
        rows.extend(panel)
        write_csv(out/'per_camera.csv', rows)
        for arm in ('fixed', 'all_joint', 'consensus_direct', 'consensus_joint'):
            values = [r for r in panel if r['arm'] == arm]
            summary.append(dict(family=key, arm=arm, cases=len(values), valid=sum(r['valid'] for r in values),
                                focal_absrel=float(np.mean([r['focal_absrel'] for r in values])),
                                principal_l2_px=float(np.mean([r['principal_l2_px'] for r in values])),
                                mean_discarded_outliers=float(np.mean([r['discarded_outliers'] for r in values]))
                                if count and arm.startswith('consensus') else None))
        write_csv(out/'summary.csv', summary)
    values = {(r['family'], r['arm']): r for r in summary}
    proposal = values['one_outlier', 'consensus_joint']
    checks = dict(coverage=proposal['valid'] >= .9*CAMERAS,
                  cleaned_fit=all(proposal['focal_absrel'] < values['one_outlier', a]['focal_absrel']
                                  for a in ('fixed','all_joint')),
                  clean_noninferior=values['clean', 'consensus_joint']['focal_absrel']
                  <= values['clean', 'all_joint']['focal_absrel']+.015)
    save(out/'done.json', dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                              seed=SEED, rows=len(rows), checks=checks, supported=all(checks.values()),
                              seconds=time.monotonic()-start))
    print(f'E042 consensus geometry checks: {checks}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
