"""Session-2 cohort loader: session-1 cache (AV2, SUN RGB-D) + session-2 caches (ARKitScenes, TUM, SUN extension) with explicit physical-camera FAMILY labels.

Session-1 scripts keep using cachedata.Cohort untouched. Session-2 views are listed in manifests/cache2_<foundation>.jsonl (same npz directory, distinct view ids).
`family` is the unit of the leave-one-family-out protocol (see session2/PREREGISTRATION.md); `domain` is kept equal to `family`.
"""
from __future__ import annotations

import json

import numpy as np

from . import campaign as C, cachedata as cd
from .cache import DELTAS, N_PIX

HI = {'av2': 100.0, 'sunrgbd': 10.0, 'arkitscenes': 10.0, 'tum': 10.0}


def family_of(dataset, camera_id):
    if dataset == 'av2':
        return 'av2_ring'
    if dataset == 'sunrgbd':
        return 'sun_' + camera_id.split('/')[1]
    if dataset == 'arkitscenes':
        return 'arkit_ipad'
    if dataset == 'tum':
        return 'tum_' + camera_id.split('/')[1]
    raise ValueError(dataset)


class Cohort2(cd.Cohort):
    def __init__(self, foundation, views=('orig',), buckets=('train', 'dev'), datasets=None, load_tokens=True):
        man = []
        for fn in (f'cache_{foundation}.jsonl', f'cache2_{foundation}.jsonl'):
            p = C.CAMPAIGN / 'manifests' / fn
            if p.exists():
                man += [json.loads(l) for l in p.read_text().splitlines()]
        seen, out = set(), []
        for m in man:
            if m.get('failed') or m['view'] not in views or m['bucket'] not in buckets or (datasets is not None and m['dataset'] not in datasets):
                continue
            if m['view_id'] in seen:
                continue
            seen.add(m['view_id'])
            out.append(m)
        out.sort(key=lambda m: m['view_id'])
        man, V = out, len(out)
        self.meta = man
        self.view_id = np.array([m['view_id'] for m in man])
        for k in ('dataset', 'camera_id', 'group', 'bucket', 'view', 'id'):
            setattr(self, k, np.array([m[k] for m in man]))
        self.family = np.array([family_of(m['dataset'], m['camera_id']) for m in man])
        self.domain = self.family
        self.gkey = np.array([f"{m['dataset']}:{m['group']}" for m in man])          # globally unique scene group
        self.heldout_camera = np.array([bool(m.get('heldout_camera', False)) for m in man])
        self.crop_frac = np.array([m.get('crop_frac') or 1.0 for m in man])
        self.gt = np.full((V, N_PIX), np.nan, np.float32)
        self.logD_u = np.full((V, N_PIX), np.nan, np.float32)
        self.logD_k = np.full((V, N_PIX), np.nan, np.float32)
        self.logD_grid = np.full((V, len(DELTAS), N_PIX), np.nan, np.float32)
        self.yx = np.full((V, N_PIX, 2), np.nan, np.float32)
        scal, enc_cls, enc_mean, enc_grid = [], [], [], []
        d = C.SCRATCH / 'cache' / foundation
        for i, m in enumerate(man):
            z = np.load(d / f"{m['view_id']}.npz")
            n = len(z['gt'])
            self.gt[i, :n] = z['gt']; self.logD_u[i, :n] = z['logD_u']; self.logD_k[i, :n] = z['logD_k']
            self.logD_grid[i, :, :n] = z['logD_grid']; self.yx[i, :n] = z['yx']
            scal.append(json.loads(str(z['scalars'])))
            enc_cls.append(z['enc_cls']); enc_mean.append(z['enc_mean'])
            if load_tokens:
                enc_grid.append(z['enc_grid'])
        self.scal = scal
        self.enc_cls = np.stack(enc_cls).astype(np.float32)
        self.enc_mean = np.stack(enc_mean).astype(np.float32)
        self.enc_grid = np.stack(enc_grid).astype(np.float32) if load_tokens else np.zeros((V, 1, 1), np.float32)
        self.log_f_true = np.log([s['focal_true'] for s in scal])
        self.log_f_u = np.log([s['focal_u'] for s in scal])
        self.hw_fed = np.array([s['hw_fed'] for s in scal])
        self.valid_gt = np.isfinite(self.gt)
