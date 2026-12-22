"""Bounded lazy fitting corpus with a deterministic, matched draw schedule."""

from collections import OrderedDict, defaultdict
import json
import random

import cv2
import numpy as np

from research_reset.architecture_v1.s10.train import ASSETS, LABEL, manifest
from research_reset.architecture_v1.s11.data import (
    HERE as S11, SCRATCH as SCRATCH11, RECIPE, Corpus as Corpus11, Frame, as_batch, seed_of,
)
from research_reset.prep.common import v6_locked
from research_reset.prep.net import sha256_file
from research_reset.training.data import pipeline_class
from .probe import HERE, SCRATCH

ARMS = ('R50', 'R130', 'R158', 'S164')
SOURCE_LABELS = {**LABEL, 'Taskonomy': 'B', 'Hypersim': 'A', 'TartanAir': 'A'}
SOURCES = {
    'R50': (),
    'R130': ('replay',),
    'R158': ('replay', 'taskonomy'),
    'S164': ('replay', 'hypersim', 'tartanair'),
}
SIZE = (384, 288)


def slot(draw, arm):
    """Within each domain, one every four draw pairs is eligible for substitution."""
    block, pos = divmod(draw, 4)
    period, pair = divmod(block, 4)
    indoor = pos % 2 == 0
    in_pair = pos // 2
    source = 'ARKitScenes' if indoor else 'Argoverse2'
    between_sources = arm in ('R158', 'S164')
    if between_sources and pair == 3:
        source = (('Taskonomy' if indoor else 'AV2Side') if arm == 'R158' else
                  ('Hypersim' if indoor else 'TartanAir'))
        index = 2 * period + in_pair
    elif between_sources:
        index = 2 * (3 * period + pair) + in_pair
    else:
        index = 2 * block + in_pair
    # Within each pair, use each of the two views once. Alternate the pairing
    # with the S11 high-token rule over consecutive 16-draw periods.
    view = (in_pair + block + period) % 2
    return source, index, view


def read_rows(arm):
    rows = [(dict(r, stream=r['dataset']), ASSETS) for r in manifest()]
    rows += [(dict(r, stream=r['dataset']), SCRATCH11 / 'extra')
             for r in json.loads((S11 / 'extra_manifest.json').read_text())]
    for source in SOURCES[arm]:
        path = SCRATCH / source / 'manifest.json'
        entries = json.loads(path.read_text())
        if not entries['complete']:
            raise ValueError(f'Incomplete prepared corpus: {path}')
        rows += [(r, path.parent / 'prepared') for r in entries['samples']
                 if r['stream'] != 'AV2Side' or arm == 'R158']
    return rows


def original_grid(depth, label):
    """Resize dense labels by centre sample and keep all sparse observations."""
    h, w = depth.shape
    nw, nh = SIZE
    if (w, h) == SIZE:
        return depth
    if label != 'C':
        return cv2.resize(depth, SIZE, interpolation=cv2.INTER_NEAREST_EXACT)
    y, x = np.nonzero(np.isfinite(depth))
    grid = np.full((nh, nw), np.inf, np.float32)
    np.minimum.at(grid, (((y + .5) * nh / h).astype(int), ((x + .5) * nw / w).astype(int)), depth[y, x])
    grid[~np.isfinite(grid)] = np.nan
    return grid


class Corpus(Corpus11):
    def __init__(self, workspace, seed, arm):
        self.seed = seed
        self.augmentations = OrderedDict()
        self.fallbacks = []
        self.label_changes = {}
        self.dataset_digests = {}
        self.dev = {}
        self.rows = {}
        self.training = {}
        self.groups = defaultdict(lambda: defaultdict(list))
        self.verified = set()
        self.arm = arm
        config = json.loads(RECIPE.read_text())['data']
        self.pipe = pipeline_class()({**config, 'datasets': []}, batch_size=1, workspace=workspace)
        self.pipe.datasets = {key: dict(depth_unit=1., finite_depth_mask='only_known',
                                        min_valid_after_warp=.06 if label == 'C' else .4)
                              for key, label in SOURCE_LABELS.items()}
        group_roles = {}
        seen_rgb = set()
        for row, directory in read_rows(arm):
            sid, dataset, scene, role = (row[k] for k in ('id', 'dataset', 'scene', 'role'))
            group = dataset, scene
            if (sid in self.rows or row['rgb_sha256'] in seen_rgb or dataset not in SOURCE_LABELS
                    or role not in ('train', 'dev') or role != group_roles.setdefault(group, role)
                    or v6_locked(dataset, scene, row['info'].get('video'))):
                raise ValueError(f'Ineligible, overlapping, or duplicated corpus entry: {sid}')
            seen_rgb.add(row['rgb_sha256'])
            self.dataset_digests[sid] = row['staged_sha256']
            self.rows[sid] = row, directory / f'{sid}.npz'
            if role == 'dev':
                self.dev[sid] = self.load(sid, for_training=False)
            else:
                self.training.setdefault(row['stream'], []).append(sid)
                self.groups[row['stream']][scene].append(sid)
        expected = {
            'R50': {'ARKitScenes': 25, 'Argoverse2': 25},
            'R130': {'ARKitScenes': 65, 'Argoverse2': 65},
            'R158': {'ARKitScenes': 65, 'Argoverse2': 65, 'AV2Side': 12, 'Taskonomy': 16},
            'S164': {'ARKitScenes': 65, 'Argoverse2': 65, 'Hypersim': 24, 'TartanAir': 10},
        }
        if {s: len(g) for s, g in self.groups.items()} != expected[arm] or len(self.dev) != 8:
            raise ValueError(f'Corpus assembly differs from the frozen arm: {arm}')

    def load(self, sid, for_training=True):
        row, path = self.rows[sid]
        if sid not in self.verified:
            if sha256_file(path) != row['staged_sha256']:
                raise ValueError(f'Prepared sample digest changed: {path}')
            self.verified.add(sid)
        label = SOURCE_LABELS[row['dataset']]
        with np.load(path, allow_pickle=False) as arrays:
            rgb = arrays['rgb'].transpose(1, 2, 0)
            depth = arrays['z']
            k = arrays['intrinsics']
        # S10/11 encode missing real depth as +inf on disk. It is not sky.
        known = depth > 0 if row['dataset'] == 'TartanAir' else np.isfinite(depth) & (depth > 0)
        depth = np.where(known, depth, np.nan)
        if for_training:
            # Full-view resize keeps physical FoV and the normalized K.
            # Each aug/arm then uses the same exact patch counts.
            rgb = cv2.resize(rgb, SIZE, interpolation=cv2.INTER_AREA)
            depth = original_grid(depth, label)
        if int(np.isfinite(depth).sum()) < 256:
            raise ValueError(f'Insufficient supervision after rasterization: {sid}')
        return Frame(sid, row['dataset'], label, rgb, depth, k)

    def sample(self, step, micro, accumulation, mixture):
        del mixture
        source, index, view = slot((step - 1) * accumulation + micro, self.arm)
        by_group = self.groups[source]
        epoch, offset = divmod(index, len(by_group))
        order = sorted(by_group)
        random.Random(seed_of(self.seed, source, epoch)).shuffle(order)
        group = order[offset]
        samples = sorted(by_group[group])
        sid = samples[(epoch + seed_of(self.seed, source, group)) % len(samples)]
        return sid, view, self.get(sid, view)

    def get(self, sid, view):
        key = sid, view
        if key not in self.augmentations:
            frame = self.load(sid)
            self.augmentations[key] = self.warp(frame, view) if view else as_batch(frame)
        self.augmentations.move_to_end(key)
        if len(self.augmentations) > 12:
            self.augmentations.popitem(last=False)
        return self.augmentations[key]
