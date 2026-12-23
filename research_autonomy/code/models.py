"""One interface for the public metric-depth models used in this campaign. One model per process (package names clash).

predict(rgb uint8 HxWx3, K or None, where=photo name for error messages) -> dict(depth HxW metres (nan = invalid), fov_x degrees)
K is a 3x3 pixel matrix. None means unknown intrinsics.
Every map passes depth_guard.check: a map that has not the photo's size, or has no usable value, stops the run.
"""
import glob
import math
import os
import sys
import types

import numpy as np
import torch

import depth_guard

BASE = os.environ.get('VO', f"/common/users/{os.environ['USER']}/vo")
CODE, HUB = f'{BASE}/code', f'{BASE}/weights/hf/hub'
NAMES = ['moge2', 'moge3', 'foundationgeo', 'metricanything_pointmap', 'unidepth_v2', 'unik3d']


def snap(repo, pattern='*'):
    p = sorted(glob.glob(f"{HUB}/models--{repo.replace('/', '--')}/snapshots/*/{pattern}"))
    if not p:
        raise FileNotFoundError(repo)
    return p[0]


def fov_from_K(K, w):
    return math.degrees(2*math.atan(w/(2*float(K[0, 0]))))


class MoGeLike:
    name = 'unnamed model'         # set by load()

    def __init__(self, cls, path, dev, depth_key='depth'):
        self.m = cls.from_pretrained(path).to(dev).eval(); self.dev = dev; self.key = depth_key

    @torch.inference_mode()
    def predict(self, rgb, K=None, where=None, **kw):
        x = torch.from_numpy(rgb).to(self.dev).permute(2, 0, 1).float()/255
        o = self.m.infer(x, fov_x=None if K is None else fov_from_K(K, rgb.shape[1]), apply_mask=False, use_fp16=False, **kw)
        d = o[self.key].float().cpu().numpy(); d[~np.isfinite(d) | (d <= 0)] = np.nan; d = depth_guard.check(d, rgb.shape[:2], self.name, where)
        k = o['intrinsics'].float().cpu().numpy()
        return dict(depth=d, fov_x=math.degrees(2*math.atan(1/(2*float(k[0, 0])))))


class Uni:
    name = 'unnamed model'         # set by load()

    def __init__(self, cls, path, dev, kind):
        self.m = cls.from_pretrained(path).to(dev).eval(); self.dev = dev; self.kind = kind
        if hasattr(self.m, 'interpolation_mode'):
            self.m.interpolation_mode = 'bilinear'
        self.m.resolution_level = 9

    @torch.inference_mode()
    def predict(self, rgb, K=None, where=None):
        x = torch.from_numpy(rgb).permute(2, 0, 1); cam = None
        if K is not None:
            if self.kind == 'unik3d':
                from unik3d.utils.camera import Pinhole
            else:
                from unidepth.utils.camera import Pinhole
            cam = Pinhole(K=torch.from_numpy(np.asarray(K, np.float32))[None])
        o = self.m.infer(x, cam)
        p = o['points'][0]; d = (p[2] if self.kind == 'unik3d' else o['depth'][0, 0]).float().cpu().numpy()
        d = depth_guard.check(np.where(np.isfinite(d) & (d > 0), d, np.nan), rgb.shape[:2], self.name, where)
        if 'intrinsics' in o:
            f = float(o['intrinsics'][0, 0, 0]); fov = math.degrees(2*math.atan(rgb.shape[1]/(2*f)))
        else:                      # horizontal angle spanned by the middle row of predicted rays
            q = p[:, p.shape[1]//2].float().cpu().numpy(); a = np.degrees(np.arctan2(q[0], q[2])); fov = float(a[-1]-a[0])
        return dict(depth=d.astype(np.float32), fov_x=fov)


def load(name, dev='cuda'):
    m = build(name, dev); m.name = name
    if name == 'unidepth_v2':
        depth_guard.repair_unidepth(m.m)
    return m


def build(name, dev):              # use load(): only load() repairs UniDepthV2 and names the model in error messages
    if name in ('unidepth_v2', 'unik3d'):          # imported by their training utilities only; nothing is logged
        sys.modules.setdefault('wandb', types.ModuleType('wandb'))
    if name in ('moge2', 'moge3', 'moge2_normal'):
        sys.path[:0] = [f'{CODE}/third_party/moge_pinned', f'{CODE}/third_party/utils3d_moge_pinned']
        if name == 'moge3':
            from moge.model.v3 import MoGeModel
            return MoGeLike(MoGeModel, snap('microsoft/moge-3-vitl', '*.pt'), dev)
        from moge.model.v2 import MoGeModel
        return MoGeLike(MoGeModel, snap('microsoft/moge-2-vitl' if name == 'moge2' else 'microsoft/moge-2-vitl-normal', '*.pt'), dev)
    if name == 'metricanything_pointmap':
        sys.path[:0] = [f'{CODE}/metric-anything/models/student_pointmap', f'{CODE}/third_party/utils3d_moge_pinned']
        import utils3d_moge
        sys.modules.setdefault('utils3d', utils3d_moge)
        from moge.model.v2 import MoGeModel
        return MoGeLike(MoGeModel, snap('yjh001/metricanything_student_pointmap', '*.pt'), dev)
    if name == 'foundationgeo':
        sys.path[:0] = [f'{CODE}/FoundationGeo', f'{CODE}/third_party/utils3d_moge_pinned']
        import utils3d_moge
        sys.modules.setdefault('utils3d', utils3d_moge)
        from foundationgeo.model.v1 import FoundationGeo
        return MoGeLike(FoundationGeo, snap('mxliu-hku/FoundationGeo-1.1', '*.pt'), dev, 'depth_metric')
    if name == 'unidepth_v2':
        sys.path.insert(0, f'{CODE}/UniDepth')
        from unidepth.models import UniDepthV2
        return Uni(UniDepthV2, os.path.dirname(snap('lpiccinelli/unidepth-v2-vitl14', 'config.json')), dev, 'unidepth')
    if name == 'unik3d':
        sys.path.insert(0, f'{CODE}/UniK3D')
        from unik3d.models import UniK3D
        return Uni(UniK3D, os.path.dirname(snap('lpiccinelli/unik3d-vitl', 'config.json')), dev, 'unik3d')
    raise ValueError(name)
