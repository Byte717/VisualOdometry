"""Read-only, matched RGB-D cohorts and CPU feature extraction."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from research_reset.data.interface import V5Cohort, group_kfold
from .features import extract, normalize

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / 'DepthModelMax_Research'
V5 = RESEARCH / 'campaigns' / 'v5_macos_20261216'
CACHE = V5 / 'experiments' / 'D001_main'
S9 = RESEARCH / '.scratch' / 'research_reset_s9'
SALT = 'pmcn-real-v1'
BASE_SHA = '280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01'


@dataclass(frozen=True)
class Row:
    sample_id: str
    family: str
    group: str
    domain: str
    index: int
    origin: str
    rgb_sha: str
    source: str


def index():
    cohort = V5Cohort()
    rows = []
    for domain, idx, group in cohort.index():
        entry = next(e for e in cohort.manifest['domains'][domain]['entries'] if e['index'] == idx)
        family = 'diode' if domain.startswith('diode_') else domain
        rows.append(Row(f'{domain}_{idx:03d}', family, f'{domain}/{group}', domain, idx, 'v5',
                        entry['rgb_sha256'], str(entry['source'])))
    for path in sorted((S9 / 'fresh').glob('*.json')):
        if path.stem not in {f'middlebury_{s}' for s in ('artroom', 'bandsaw', 'chess', 'ladder', 'pendulum',
                                                         'skates', 'traproom')} | {
            f'boreas_{s}' for s in ('farm', 'industrial', 'skyway', 'suburbs', 'tunnel_east')
        }:
            continue
        metadata = json.loads(path.read_text())
        family = path.stem.split('_')[0]
        rows.append(Row(path.stem, family, path.stem, family, -1, 's9',
                        metadata['rgb_sha256'], str(path.relative_to(ROOT))))
    if sum(row.origin == 'v5' for row in rows) != 191 or sum(row.origin == 's9' for row in rows) != 12:
        raise ValueError('Fixed RGB-D cohort is incomplete')
    if len({row.rgb_sha for row in rows}) != len(rows):
        raise ValueError('Exact input RGB duplicate across experiment groups')
    return rows


def load(row, cohort):
    if row.origin == 'v5':
        sample = cohort.load(row.domain, row.index)
        rgb, gt, camera = sample.rgb, sample.depth, sample.K
        with np.load(CACHE / 'maps' / f'{row.sample_id}.npz', allow_pickle=False) as obj:
            prior = obj['A.vitl'].astype(np.float32)
    else:
        path = S9 / 'fresh' / f'{row.sample_id}.npz'
        with np.load(path, allow_pickle=False) as obj:
            rgb, gt = obj['rgb'], obj['gt']
            fx, fy, cx, cy = obj['camera']
            camera = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
        with np.load(S9 / 'external_outputs' / f'{row.sample_id}_vitl.npz', allow_pickle=False) as obj:
            if str(obj['digest']) != BASE_SHA or str(obj['image_sha']) != row.rgb_sha:
                raise ValueError(f'Prediction provenance mismatch for {row.sample_id}')
            prior = obj['U1800']
    if sha256(rgb.tobytes()).hexdigest() != row.rgb_sha:
        raise ValueError(f'RGB provenance mismatch for {row.sample_id}')
    if camera is None or not np.isfinite(camera).all() or np.linalg.det(camera) <= 0:
        raise ValueError(f'Missing or invalid camera for {row.sample_id}')
    prior_raw = cv2.resize(prior, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
    prior_valid = cv2.resize((prior > 0).astype(np.uint8), (gt.shape[1], gt.shape[0]),
                             interpolation=cv2.INTER_NEAREST).astype(bool)
    prior = np.where(prior_valid, prior_raw, 0)
    return rgb, gt, camera, prior


def target(gt, baseline):
    valid = np.isfinite(gt) & (gt > 0)
    if baseline is not None:
        valid &= np.isfinite(baseline) & (baseline > 0)
    depth = gt[valid]
    log_ratio = np.log(depth) if baseline is None else np.log(depth) - np.log(baseline[valid])
    y = log_ratio.mean(dtype=np.float64)
    count = len(depth)
    if count == 0:
        raise ValueError('No matched evaluation pixels')
    grid = np.linspace(0, count - 1, 4096).round().astype(int)
    return y, (log_ratio[grid] - y).astype(np.float32), count


def record(rgb, gt, camera, geometry, mode, baseline=None, score_prior=None):
    feat = extract(rgb, geometry, camera)
    y, residuals, pixels = target(gt, baseline if score_prior is None else score_prior)
    feat['y'] = np.float32(y)
    feat['dense_residual'] = residuals
    feat['pixels'] = np.int64(pixels)
    feat['gt_pixels'] = np.int64(np.count_nonzero(np.isfinite(gt) & (gt > 0)))
    h, w = gt.shape
    feat['camera'] = np.asarray([np.log(camera[0, 0] / w), np.log(camera[1, 1] / h),
                                camera[0, 2] / w, camera[1, 2] / h, np.log(w / h), np.log(w / 640)],
                               dtype=np.float32)
    feat['support'] = np.r_[feat['support'], feat['gt_pixels']/gt.size].astype(np.float32)
    valid = np.isfinite(geometry) & (geometry > 0)
    if mode == 'predicted':
        vals = np.log(geometry[valid])
        # B uses only the frozen model and RGB, with no library IDs or K.
        depth_stats = np.quantile(vals, [.05, .25, .5, .75, .95])
        scale = normalize(baseline)[1]
        feat['baseline'] = np.r_[scale, depth_stats].astype(np.float32)
    else:
        feat['baseline'] = np.zeros(6, dtype=np.float32)
        if mode == 'oracle':
            # Oracle reconstruction uses exact valid GT shape and has zero
            # shape residual. Keep normalizer identical to extract().
            feat['dense_residual'] = np.zeros_like(residuals)
    return feat


def real_records(rows, mode, cache, perturb='clean', indices=None, deadline=None, guard=None):
    model = json.loads((CACHE / 'models.json').read_text())
    if model['sha256']['A.vitl'] != BASE_SHA:
        raise ValueError('Baseline checkpoint identity differs from the frozen plan')
    cohort = V5Cohort()
    indices = range(len(rows)) if indices is None else indices
    for i in indices:
        if guard is not None:
            guard(deadline)
        row = rows[i]
        path = cache / f'{mode}-{perturb}-{row.sample_id}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as obj:
                yield {k: obj[k] for k in obj.files}
            continue
        rgb, gt, camera, prior = load(row, cohort)
        shape, _ = normalize(gt if mode == 'oracle' else prior)
        if perturb == 'mask':
            # Change where oracle shape is available without altering scoring
            # or supplying the GT mask to any core model.
            rng = np.random.default_rng(int(row.rgb_sha[:8], 16))
            coarse = rng.random((16, 16)) >= .25
            holes = cv2.resize(coarse.astype(np.uint8), gt.shape[::-1], interpolation=cv2.INTER_NEAREST) == 0
            masked = np.where(holes, 0., shape)
            # Retain the clean oracle gauge; this changes only observations.
            shape = masked
        elif perturb == 'focal':
            camera[:2, :2] *= 1.25
        elif perturb == 'flatten':
            shape = np.where(shape > 0, shape ** .6, 0)
        elif perturb == 'frontoparallel':
            shape = np.ones_like(shape)
        # D001 map prediction validity is inferred from cached positive depths.
        fit = record(rgb, gt, camera, shape, mode, prior if mode == 'predicted' else None)
        if perturb == 'clean':
            print(f'features {mode} {row.sample_id} pixels={fit["pixels"]} '
                  f'fallback={fit["support"][-2]:.3f}', flush=True)
        tmp = path.with_suffix('.part')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream, **fit)
        tmp.replace(path)
        yield fit


def real_folds(rows):
    internal = np.array([i for i, row in enumerate(rows) if row.origin == 'v5'])
    groups = [rows[i].group for i in internal]
    families = [rows[i].family for i in internal]
    by_scene = np.asarray(group_kfold(groups, 3, SALT, strata=families))
    for i in range(3):
        yield f'scene-{i}', internal[by_scene != i], internal[by_scene == i]
    for family in sorted(set(families)):
        member = np.array(families) == family
        yield f'family-{family}', internal[~member], internal[member]
    outside = np.array([i for i, row in enumerate(rows) if row.origin == 's9'])
    yield 'external', internal, outside
