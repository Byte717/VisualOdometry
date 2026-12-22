"""Deterministic MoGe training views from the verified Session 10 corpus."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import warnings

import numpy as np
import torch

from research_reset.architecture_v1 import scenes
from research_reset.architecture_v1.s10.train import LABEL, manifest, read_arrays
from research_reset.architecture_v1.s10.supervision import verified
from research_reset.models.moge_adapter import sha256_file
from research_reset.architecture_v1.s6.cohort import split
from research_reset.prep.common import v6_locked
from research_reset.training.data import pipeline_class

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCRATCH = ROOT/'DepthModelMax_Research' / '.scratch' / 'research_reset_s11'
RECIPE = ROOT/'research_reset'/'configs'/'upstream_moge2_train_v2.json'


@dataclass
class Frame:
    id: str
    dataset: str
    label: str
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: np.ndarray


def seed_of(*parts):
    data = ':'.join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4], 'big')


def synthetic(seed):
    rendered = scenes.render(seed, h=288, w=384)
    color = rendered['image'][0].mul(255).round().byte().permute(1, 2, 0).numpy()
    return Frame(f'render_{seed}', 'render', 'A', color, rendered['depth'][0].numpy(),
                 rendered['intrinsics'][0].numpy())


def normal_from_depth(depth, intrinsics):
    import utils3d

    valid = np.isfinite(depth) & (depth > 0)
    normals, mask = utils3d.np.depth_map_to_normal_map(
        np.where(valid, depth, 1), intrinsics=intrinsics, mask=valid, edge_threshold=88
    )
    return torch.from_numpy(np.where(mask[..., None], normals, np.nan).astype(np.float32))


def as_batch(frame):
    depth = torch.from_numpy(frame.depth.copy())[None]
    normal = (normal_from_depth(frame.depth, frame.intrinsics)[None] if frame.label in ('A', 'B') else None)
    rgb = torch.from_numpy(np.ascontiguousarray(frame.rgb.transpose(2, 0, 1)))[None].float() / 255
    return dict(image=rgb, depth=depth, intrinsics=torch.from_numpy(frame.intrinsics.copy())[None],
                normal=normal, depth_mask_fin=torch.isfinite(depth), depth_mask_inf=torch.isinf(depth),
                is_metric=[True], label_type=[frame.label])


class Corpus:
    def __init__(self, workspace, views, seed, clean=False, expanded=False):
        self.views = views
        self.seed = seed
        self.data = {}
        self.dev = {}
        self.training = {}
        self.augmentations = {}
        self.fallbacks = []
        self.label_changes = {}
        config = json.loads(RECIPE.read_text())['data']
        self.pipe = pipeline_class()({**config, 'datasets': []}, batch_size=1, workspace=workspace)
        self.pipe.datasets = {d: dict(depth_unit=1., finite_depth_mask='only_known',
                                      min_valid_after_warp=.06 if label == 'C' else .4)
                              for d, label in {**LABEL, 'render': 'A'}.items()}
        rows = manifest()
        self.dataset_digests = {r['id']: r['staged_sha256'] for r in rows}
        for row in rows:
            rgb, primary, secondary, k = read_arrays(row)
            dataset = row['dataset']
            if clean and row['role'] == 'train':
                count = int(np.isfinite(primary).sum())
                primary, *_ = verified(primary, secondary, dataset == 'Argoverse2')
                self.label_changes[row['id']] = count - int(np.isfinite(primary).sum())
            self.add_real(row, rgb, primary, k)
        if expanded:
            self.add_expansion(rows)

    def add_real(self, row, rgb, depth, k):
        sid, dataset = row['id'], row['dataset']
        # Unknown observations are NaN, distinct from a known sky at +inf.
        z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
        frame = Frame(sid, dataset, LABEL[dataset], rgb.transpose(1, 2, 0), z, k)
        if row['role'] == 'dev':
            self.dev[sid] = frame
        else:
            self.data[sid] = frame
            self.training.setdefault(dataset, []).append(sid)

    def add_expansion(self, previous):
        rows = json.loads((HERE/'extra_manifest.json').read_text())
        plan = json.loads((HERE/'extra_plan.json').read_text())
        eligible = {r['id']: r for r in plan}
        groups = {(r['dataset'], r['scene']) for r in previous}
        for row in rows:
            sid, dataset, scene = (row[k] for k in ('id', 'dataset', 'scene'))
            if (sid not in eligible or any(row.get(k) != v for k, v in eligible[sid].items())
                    or sid in self.dataset_digests or (dataset, scene) in groups
                    or dataset not in LABEL or row['role'] != 'train' or split(dataset, scene) != 'train'
                    or v6_locked(dataset, scene, row['info'].get('video'))):
                raise ValueError(f'Ineligible expansion row: {sid}')
            groups.add((dataset, scene))
            path = SCRATCH/'extra'/f'{sid}.npz'
            if sha256_file(path) != row['staged_sha256']:
                raise ValueError(f'Expansion replay mismatch: {sid}')
            with np.load(path, allow_pickle=False) as data:
                self.add_real(row, data['rgb'], data['z'], data['intrinsics'])
            self.dataset_digests[sid] = row['staged_sha256']
        if any(len(ids) != 25 for ids in self.training.values()):
            raise ValueError('Expanded cohort must have 25 verified scenes per real family')

    def sample(self, step, micro, accumulation, mixture):
        # Balance each real source independently and cycle through all its
        # scenes before resampling. Mixed replaces one of four occurrences
        # in each source with a render; every run keeps the same update count.
        index = (step - 1) * accumulation + micro
        family = tuple(LABEL)[index % len(LABEL)]
        place = index // len(LABEL)
        if mixture == 'mixed' and place % 4 == 3:
            idx = (place // 4 * 2 + index % 2) % 64
            render_seed = 110000 + idx
            sid = f'render_{render_seed}'
            if sid not in self.data:
                self.data[sid] = synthetic(render_seed)
        else:
            available = self.training[family]
            epoch, offset = divmod(place, len(available))
            order = available.copy()
            random.Random(seed_of(self.seed, family, epoch)).shuffle(order)
            sid = order[offset]
        view = seed_of(self.seed, sid, place) % self.views
        return sid, view, self.get(sid, view)

    def get(self, sid, view):
        key = sid, view
        if key not in self.augmentations:
            frame = self.data[sid]
            if view == 0:
                batch = as_batch(frame)
            else:
                batch = self.warp(frame, view)
            self.augmentations[key] = batch
        return self.augmentations[key]

    def warp(self, frame, view):
        # Use the pinned implementation of FoV/pose, disparity-aware
        # resampling, mask-aware sampling, and appearance transforms.
        h, w = frame.depth.shape
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning, module=r'moge|utils3d')
            result = self.pipe._process_instance(dict(
                image=frame.rgb, depth=frame.depth, intrinsics=frame.intrinsics,
                height=h, width=w, label_type=frame.label, dataset=frame.dataset,
                seed=seed_of(self.seed, frame.id, view, 'warp'), path=frame.id, filename=frame.id,
            ))
        measured = result['depth_mask_fin']
        if (result['label_type'] == 'invalid' or int(measured.sum()) < 256
                or not torch.all(result['depth'][measured] > 0)):
            self.fallbacks.append((frame.id, view))
            return self.get(frame.id, 0)
        normal = (normal_from_depth(result['depth'].numpy(), result['intrinsics'].numpy())[None]
                  if frame.label in ('A', 'B') else None)
        batch = {key: result[key][None] for key in
                 ('image', 'depth', 'intrinsics', 'depth_mask_fin', 'depth_mask_inf')}
        if frame.label == 'C' or frame.label == 'B':
            # S10 real sources offer no verified infinite labels.
            batch['depth_mask_inf'].zero_()
        return dict(batch, normal=normal, is_metric=[True], label_type=[frame.label])
