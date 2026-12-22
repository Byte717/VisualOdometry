"""Compare joint geometric calibration with direct vanishing-point recovery."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from .camera_cue_geometry import CENTER, HERE, camera_from_points
from .distribution_queue import verify_source


RNG_SEED = 921632
PANELS = {'long': (.5, 140., False), 'short': (1., 50., False), 'outlier': (1., 50., True)}


def observations(random, points, noise, length, outlier):
    midpoint = random.uniform([190., 150.], [770., 490.], (3, 5, 2))
    vector = points[:, None, :] - midpoint
    vector /= np.linalg.norm(vector, axis=-1, keepdims=True)
    other = random.uniform(-np.pi, np.pi, 3)
    if outlier:
        vector[:, -1, :] = np.stack((np.cos(other), np.sin(other)), axis=-1)
    endpoints = np.stack((midpoint-length/2*vector, midpoint+length/2*vector), axis=-2)
    endpoints += noise*random.standard_normal(endpoints.shape)
    return endpoints


def vanishing_points(lines):
    xy = (lines-CENTER)/960
    xy1 = np.concatenate((xy, np.ones(xy.shape[:-1]+(1,))), axis=-1)
    planes = np.cross(xy1[:, :, 0], xy1[:, :, 1])
    planes /= np.linalg.norm(planes[:, :, :2], axis=-1, keepdims=True)
    _, _, right = np.linalg.svd(planes)
    h = right[:, -1, :]
    return CENTER+960*h[:, :2]/h[:, 2:]


def joint_fit(lines, vanishing, init_focal, init_center):
    midpoint = lines.mean(axis=-2)
    tangent = lines[:, :, 1]-lines[:, :, 0]
    lengths = np.linalg.norm(tangent, axis=-1)
    angle = tangent/lengths[:, :, None]
    rays = np.column_stack(((vanishing-init_center)/init_focal, np.ones(3))).T
    rays /= np.linalg.norm(rays, axis=0)
    u, _, v = np.linalg.svd(rays)
    rotation = u @ v
    if np.linalg.det(rotation) < 0:
        rotation[:, -1] *= -1
    initial = np.r_[np.log(init_focal), (init_center-CENTER)/80, Rotation.from_matrix(rotation).as_rotvec()]

    def residual(parameters):
        focal = np.exp(parameters[0])
        center = CENTER+80*parameters[1:3]
        axes = Rotation.from_rotvec(parameters[3:]).as_matrix().T
        motion = focal*axes[:, None, :2] + (center-midpoint)*axes[:, None, 2:]
        motion /= np.linalg.norm(motion, axis=-1, keepdims=True).clip(min=1e-10)
        error = angle[..., 0]*motion[..., 1] - angle[..., 1]*motion[..., 0]
        prior = np.r_[(parameters[0]-np.log(550.))/.55, parameters[1:3]]
        return np.r_[(lengths*error).ravel(), prior]

    lo = np.r_[np.log(250.), -1.5, -1.5, np.full(3, -np.inf)]
    hi = np.r_[np.log(1000.), 1.5, 1.5, np.full(3, np.inf)]
    fit = least_squares(residual, initial, bounds=(lo, hi), loss='soft_l1', f_scale=1.,
                        max_nfev=65, ftol=1e-6, xtol=1e-6, gtol=1e-6)
    if not fit.success:
        return (550., CENTER), False
    focal, center = float(np.exp(fit.x[0])), CENTER+80*fit.x[1:3]
    return (focal, center), True


def run_panel(family, noise, length, outlier):
    rng = np.random.default_rng(RNG_SEED)
    row_rng = np.random.default_rng(RNG_SEED+21)
    for index in range(96):
        center = CENTER+rng.uniform(-50., 50., 2)
        focal = rng.uniform(400., 700.)
        rotation = Rotation.random(random_state=rng).as_matrix()
        points = center + focal*(rotation[:2]/rotation[2:]).T
        lines = observations(row_rng, points, noise, length, outlier)
        observed = vanishing_points(lines)
        try:
            proposal_center, proposal_focal, _ = camera_from_points(observed)
        except np.linalg.LinAlgError:
            proposal_center, proposal_focal = CENTER, None
        ok = proposal_focal is not None and np.isfinite(proposal_focal) and np.isfinite(proposal_center).all()
        direct_focal = float(np.clip(proposal_focal, 250., 1000.)) if ok else 550.
        direct_center = CENTER + (proposal_center-CENTER).clip(-120, 120) if ok else CENTER
        try:
            (fit_focal, fit_center), converged = joint_fit(lines, observed, direct_focal, direct_center)
        except (ValueError, np.linalg.LinAlgError):
            fit_focal, fit_center, converged = 550., CENTER, False
        for arm, f, c, valid in (('direct_bounded', direct_focal, direct_center, ok),
                                 ('joint', fit_focal, fit_center, converged), ('fixed', 550., CENTER, True)):
            yield dict(family=family, scene=index, arm=arm, valid=bool(valid), focal_absrel=abs(f/focal-1),
                       principal_l2_px=float(np.linalg.norm(c-center)), focal_px=float(focal),
                       predicted_focal_px=float(f))


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E041'
    if (out/'done.json').exists():
        raise FileExistsError('E041 already completed')
    rows = [r for family, config in PANELS.items() for r in run_panel(family, *config)]
    summary = []
    for panel in PANELS:
        for arm in ('direct_bounded', 'joint', 'fixed'):
            cohort = [r for r in rows if r['family'] == panel and r['arm'] == arm]
            summary.append(dict(family=panel, arm=arm, cameras=len(cohort), valid=sum(r['valid'] for r in cohort),
                                focal_absrel=float(np.mean([r['focal_absrel'] for r in cohort])),
                                principal_l2_px=float(np.mean([r['principal_l2_px'] for r in cohort]))))
    values = {(r['family'], r['arm']): r for r in summary}
    checks = {k: values[k, 'joint']['focal_absrel'] < min(values[k, a]['focal_absrel']
                                                        for a in ('fixed', 'direct_bounded'))
              and values[k, 'joint']['valid'] >= .90*values[k, 'joint']['cameras'] for k in PANELS}
    write_csv(out/'per_camera.csv', rows)
    write_csv(out/'summary.csv', summary)
    save(out/'done.json', dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                              seed=RNG_SEED, rows=len(rows), checks=checks, supported=all(checks.values())))
    print(f'E041 robust geometric camera checks: {checks}', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
