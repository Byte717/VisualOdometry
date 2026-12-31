"""One interface for the public metric-depth models used in this campaign. One model per process (package names clash).

predict(rgb uint8 HxWx3, K or None, where=photo name for error messages) -> dict(depth HxW metres (nan = invalid), fov_x degrees)
K is a 3x3 pixel matrix. None means unknown intrinsics.
Every map passes depth_guard.check: a map that has not the photo's size, or has no usable value, stops the run.
Every model runs in $VO/env. The models added on 2026-12-28 (PINNED) need only extra code on sys.path, added by build(): UniDepth/UniK3D as before,
$VO/code/Depth-Anything-3 plus $VO/pylib/da3 (omegaconf, antlr4, addict; pip --target) for DA3, $VO/code/FlexGEMM (pure Triton) for MoGe-3. See nextgen/EXTRA_MODELS.md.
"""
import contextlib
import glob
import hashlib
import math
import os
import subprocess
import sys
import types

import numpy as np
import torch

import depth_guard

BASE = os.environ.get('VO', f"/common/users/{os.environ['USER']}/vo")
CODE, HUB = f'{BASE}/code', f'{BASE}/weights/hf/hub'
NAMES = ['moge2', 'moge3', 'foundationgeo', 'metricanything_pointmap', 'unidepth_v2', 'unik3d', 'moge2_vitb', 'moge2_vits', 'depthpro2_h', 'da3metric_l',
         'unik3d_s', 'unik3d_b', 'unidepth_v2_s', 'unidepth_v2_b']
# Weight files per load name, for provenance records (weights()). build() reads its own repositories for the first seven names except moge3 (PINNED); this table is not on their path.
REPOS = {'moge2': ('microsoft/moge-2-vitl', '*.pt'), 'moge2_normal': ('microsoft/moge-2-vitl-normal', '*.pt'), 'moge3': ('microsoft/moge-3-vitl', '*.pt'),
         'metricanything_pointmap': ('yjh001/metricanything_student_pointmap', '*.pt'), 'foundationgeo': ('mxliu-hku/FoundationGeo-1.1', '*.pt'),
         'unidepth_v2': ('lpiccinelli/unidepth-v2-vitl14', '*.safetensors'), 'unik3d': ('lpiccinelli/unik3d-vitl', '*.safetensors'),
         'moge2_vitb': ('microsoft/moge-2-vitb-normal', 'model.pt'), 'moge2_vits': ('microsoft/moge-2-vits-normal', 'model.pt'),
         'unik3d_s': ('lpiccinelli/unik3d-vits', 'model.safetensors'), 'unik3d_b': ('lpiccinelli/unik3d-vitb', 'model.safetensors'),
         'unidepth_v2_s': ('lpiccinelli/unidepth-v2-vits14', 'model.safetensors'), 'unidepth_v2_b': ('lpiccinelli/unidepth-v2-vitb14', 'model.safetensors'),
         'da3metric_l': ('depth-anything/DA3METRIC-LARGE', 'model.safetensors')}
# Models added 2026-12-28 (nextgen/EXTRA_MODELS.md): load name -> (snapshot revision, weights file, sha256). build() reads exactly this file and refuses another sha256.
PINNED = {'unik3d_s': ('80a99bfeb8d983ca6af27125fd83c88b891e75ad', 'model.safetensors', '9f977d058961146582931c136cf2ce44964cff3153dae7823dd1209223489bc6'),
          'unik3d_b': ('c65bb3a8a4fa981a06ee9286ce847aebe7f66fe2', 'model.safetensors', '6fe560cd967256c73232c64d2fec53ea92b99e5bbc89e86f64131b40660f424f'),
          'unidepth_v2_s': ('038c238f06c87b6c2f5b3749fd51fbf442b1f218', 'model.safetensors', '93705cb3295dd7476b44911b8a55f5215bf74e8d5eccd27cecdb1b338270a648'),
          'unidepth_v2_b': ('6830c15e415da7f94babbe0e83b46e1a04bc28ea', 'model.safetensors', '871289bd6464fc1a8088fcd2a9bbe39f7746aa40cfa562c608f8e928bf053597'),
          'da3metric_l': ('4010e39f3634a45bc60553321fb49fb760bd594e', 'model.safetensors', 'bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776'),
          'moge3': ('cad1078e31a8f138e2d36af43f456832294eb814', 'model.pt', '9b41b7b9f65ad80aab7ad686f5e9cc0d1fd33f1964022618dfbcd52fc1fb7925')}
NEEDS_K = ('da3metric_l',)         # load names whose predict() needs the camera (their class has NEEDS_K = True); label.py refuses --cam U for them before loading
# Code they need besides $VO/env: directory under $VO/code -> pinned commit (checked at load, as for Depth Pro 2)
DA3_REPO, DA3_COMMIT, DA3_LIB = f'{CODE}/Depth-Anything-3', '3d835ec1a5802d64a8b8b15f817a1ab54809bfe4', f'{BASE}/pylib/da3'
FLEX_REPO, FLEX_COMMIT = f'{CODE}/FlexGEMM', 'b2fadb29d41846c7981ade6801ffc689fae119cf'      # the commit MoGe's pyproject pins
# The makers' smaller MoGe-2 models (normal variants), as X34 loaded them (experiments/X34_width_pruning/code/x34.py:29-30, 600-608)
SMALL_SHA = {'moge2_vitb': '16b8110e86d5dc5a849db120ca96ef3a223fd30b0c9146d1d81db504073da5f6', 'moge2_vits': '79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc'}
# Depth Pro 2 H as X36 ran it (code/x36/run.py:23-25). Apple research-only licence: loads only with NG_ALLOW_DEPTHPRO2=1, set after the owner's yes (NEXTGEN PLAN.md §6.2).
DP2_REPO, DP2_COMMIT, DP2_W, DP2_FAR = f'{CODE}/ml-depth-pro-2', 'aa389cbb0b74341664ed663a0966c859905cd6c0', f'{BASE}/weights/apple', 1000.
DP2_SHA = {'DepthPro2-H': 'cfc532336019abd2128b04be2c2967175522e46de69222ef72b87c6675ee3b17', 'DepthPro2-focal': '8f567d1c97ff916137288668f6bd306ce2094da2e2b852b0e4539dbb139c8c86'}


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
    def predict(self, rgb, K=None, where=None, return_mask=False, **kw):
        x = torch.from_numpy(rgb).to(self.dev).permute(2, 0, 1).float()/255
        o = self.m.infer(x, fov_x=None if K is None else fov_from_K(K, rgb.shape[1]), apply_mask=False, use_fp16=False, **kw)
        d = o[self.key].float().cpu().numpy(); d[~np.isfinite(d) | (d <= 0)] = np.nan; d = depth_guard.check(d, rgb.shape[:2], self.name, where)
        k = o['intrinsics'].float().cpu().numpy()
        r = dict(depth=d, fov_x=math.degrees(2*math.atan(1/(2*float(k[0, 0])))))
        if return_mask:            # only nextgen/label.py asks: the model's own validity (mask output > .5), None when it returns none
            mk = o.get('mask'); r['mask'] = None if mk is None else (mk.float() > .5).cpu().numpy()
        return r


class Uni:
    name = 'unnamed model'         # set by load()

    def __init__(self, cls, path, dev, kind):
        self.m = cls.from_pretrained(path).to(dev).eval(); self.dev = dev; self.kind = kind
        if hasattr(self.m, 'interpolation_mode'):
            self.m.interpolation_mode = 'bilinear'
        self.m.resolution_level = 9

    @torch.inference_mode()
    def predict(self, rgb, K=None, where=None, return_mask=False):
        if return_mask:            # only nextgen/label.py asks; these models return no validity mask
            return self.predict(rgb, K, where) | dict(mask=None)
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


class DepthPro2H:
    """Port of the Giant class of code/x36/run.py. The network runs once per picture; the camera enters only afterwards: depth = f / (width x inverse depth).
    Stored size, padded by the model to a multiple of 32, bfloat16; K = fx in pixels only; far values cut at 1000 m; no camera = the makers' own focal estimator."""
    name = 'unnamed model'         # set by load()

    def __init__(self, dev):
        for k, v in DP2_SHA.items():
            assert sha256(f'{DP2_W}/{k}/model.safetensors') == v, ('another weights file', k)
        git = lambda *a: subprocess.run(['git', '-C', DP2_REPO, *a], capture_output=True, text=True, check=True).stdout.strip()
        assert git('rev-parse', 'HEAD') == DP2_COMMIT and not git('status', '--porcelain', '--untracked-files=no'), 'another code'
        import timm, torchvision                                # noqa: F401  before the empty stand-ins below, which would disturb their own checks
        for k in ('av', 'pillow_heif'):                          # only for video and HEIC files, which are not used here
            sys.modules[k] = types.ModuleType(k)
        sys.modules['pillow_heif'].register_heif_opener = lambda: None
        sys.path.insert(0, f'{DP2_REPO}/src')
        from safetensors.torch import load_file
        from depth_pro_2.model import DepthPro2, to_normalized_tensor
        from depth_pro_2.network.fov import FOVEstimator
        m = DepthPro2.from_pretrained(f'{DP2_W}/DepthPro2-H', precision=torch.bfloat16, strict=True); m.fov = FOVEstimator(torch.bfloat16)
        m.fov.load_state_dict(load_file(f'{DP2_W}/DepthPro2-focal/model.safetensors'), strict=True)
        self.m = m.to(dev).eval(); self.dev = dev; self.norm = to_normalized_tensor

    @torch.inference_mode()
    def predict(self, rgb, K=None, where=None, return_mask=False):
        x = self.norm(rgb, torch.device(self.dev)); inv = self.m.predict_inverse_depth(x[None])[0].float(); w = rgb.shape[1]
        f = float(self.m.fov.focal_length_px(x[None])) if K is None else float(K[0, 0])
        d = torch.nan_to_num(f/(w*inv), nan=0., posinf=DP2_FAR).clamp_max(DP2_FAR).cpu().numpy(); d[d <= 0] = np.nan
        d = depth_guard.check(d, rgb.shape[:2], self.name, where)
        return dict(depth=d.astype(np.float32), fov_x=math.degrees(2*math.atan(w/(2*f)))) | (dict(mask=None) if return_mask else {})


class DA3Metric:
    """Depth Anything 3 metric (DA3METRIC-LARGE) on one photo, as the makers' DepthAnything3.inference prepares it: longest side 504 px, each side then rounded to the
    nearest multiple of 14 (cv2 INTER_AREA when shrinking, INTER_CUBIC when growing), ImageNet normalisation, bfloat16 autocast on CUDA (their forward; fp32 elsewhere).
    It needs the camera: metres = output x f / 300, f = mean of fx and fy in pixels of the network input (DA3 README; apply_metric_scaling). The principal point is not used.
    Without a camera it raises ValueError: it has no focal estimator. The map of the network input's size is checked, then resized bilinearly to the photo (as MoGe and UniDepth do
    inside their infer). Own mask = not sky (sky output < .3, the makers' threshold); the makers fill sky with the 99th percentile of the other depths."""
    name = 'unnamed model'         # set by load()
    NEEDS_K = True
    RES, PATCH, CANON = 504, 14, 300.
    tokens = RES                   # recorded by label.py: the longest side of the network input, px

    def __init__(self, path, dev):
        git_at(DA3_REPO, DA3_COMMIT)
        sys.path.insert(0, f'{DA3_REPO}/src'); sys.path.append(DA3_LIB)          # appended: $VO/env's own packages win
        from safetensors.torch import load_file
        from depth_anything_3.cfg import create_object, load_config
        from depth_anything_3.registry import MODEL_REGISTRY
        net = create_object(load_config(MODEL_REGISTRY['da3metric-large'])); sd = load_file(path)
        net.load_state_dict({k.removeprefix('model.'): v for k, v in sd.items()}, strict=True)
        self.m = net.to(dev).eval(); self.dev = dev

    @staticmethod
    def input_size(h, w):
        """(height, width) of the network input for a photo of h x w"""
        def near(x, p=DA3Metric.PATCH):
            down = x//p*p
            return max(1, down+p if abs(down+p-x) <= abs(x-down) else down)
        k = DA3Metric.RES/max(h, w)
        h1, w1 = (h, w) if k == 1 else (max(1, int(round(h*k))), max(1, int(round(w*k))))
        return (h1, w1), (near(h1), near(w1))

    @torch.inference_mode()
    def predict(self, rgb, K=None, where=None, return_mask=False):
        if K is None:
            raise ValueError(f'{self.name} needs the camera (metres = output x focal / 300) and has no focal estimator; run it with K, or feed a focal')
        import cv2
        H, W = rgb.shape[:2]; (h1, w1), (h, w) = self.input_size(H, W); x = rgb
        if (h1, w1) != (H, W):
            x = cv2.resize(x, (w1, h1), interpolation=cv2.INTER_CUBIC if h1*w1 > H*W else cv2.INTER_AREA)
        if (h, w) != (h1, w1):
            x = cv2.resize(x, (w, h), interpolation=cv2.INTER_CUBIC if (w > w1 or h > h1) else cv2.INTER_AREA)
        x = torch.from_numpy(np.ascontiguousarray(x)).to(self.dev).permute(2, 0, 1).float()/255
        mean, std = torch.tensor([.485, .456, .406], device=x.device)[:, None, None], torch.tensor([.229, .224, .225], device=x.device)[:, None, None]
        x = ((x-mean)/std)[None, None]; kind = torch.device(self.dev).type
        cast = torch.autocast(kind, dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if kind == 'cuda' else contextlib.nullcontext()
        with cast:
            o = self.m(x, None, None, [], False, False, 'saddle_balanced')
        raw = o['depth'].float().reshape(-1, *o['depth'].shape[-2:])[0]
        depth_guard.require(raw.cpu().numpy(), (h, w), self.name, where)     # the network's own size, before the resize
        f = .5*(float(K[0, 0])*w/W+float(K[1, 1])*h/H)
        d = (torch.nn.functional.interpolate(raw[None, None], (H, W), mode='bilinear', align_corners=False)[0, 0]*(f/self.CANON)).cpu().numpy()
        d[~np.isfinite(d) | (d <= 0)] = np.nan; d = depth_guard.check(d, (H, W), self.name, where)
        r = dict(depth=d.astype(np.float32), fov_x=fov_from_K(K, W))
        if return_mask:
            s = o.get('sky')
            r['mask'] = None if s is None else (torch.nn.functional.interpolate(s.float().reshape(-1, *s.shape[-2:])[:1, None], (H, W), mode='nearest')[0, 0] < .3).cpu().numpy()
        return r


def git_at(repo, commit):
    """the code in repo must be the pinned commit, without local changes"""
    git = lambda *a: subprocess.run(['git', '-C', repo, *a], capture_output=True, text=True, check=True).stdout.strip()
    if git('rev-parse', 'HEAD') != commit or git('status', '--porcelain', '--untracked-files=no'):
        raise RuntimeError(f'{repo} is not the pinned commit {commit[:12]} without local changes')


def pinned(name):
    """the weights file of a PINNED name: exists and has the recorded sha256, else FileNotFoundError / RuntimeError"""
    (repo, _), (rev, file, want) = REPOS[name], PINNED[name]
    p = f"{HUB}/models--{repo.replace('/', '--')}/snapshots/{rev}/{file}"
    if not os.path.exists(p):
        raise FileNotFoundError(f'{name}: {p}')
    if sha256(p) != want:
        raise RuntimeError(f'{name}: {p} has another sha256 than recorded ({want[:16]}...)')
    return p


def same_keys(net, keys, name):
    """every tensor the network saves must come from the weights file, and every tensor of the file must be used (the makers' loaders do not check)"""
    have, keys = set(net.state_dict()), set(keys)
    if have != keys:
        raise RuntimeError(f'{name}: network and weights file differ: {len(have-keys)} network tensors not in the file {sorted(have-keys)[:3]}, {len(keys-have)} file tensors unused {sorted(keys-have)[:3]}')
    return net


def strict_moge(cls, path):
    """cls.from_pretrained without its strict=False: every weight must load"""
    ck = torch.load(path, map_location='cpu', weights_only=True); net = cls(**ck['model_config'])
    net.load_state_dict(ck['model'], strict=True)
    return net


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def weights(name):
    """Paths of the weight files that load(name) reads, for provenance records (sha256 them). Raises FileNotFoundError when they are absent, ValueError for an unknown name."""
    if name == 'depthpro2_h':
        return [f'{DP2_W}/{k}/model.safetensors' for k in DP2_SHA]
    if name not in REPOS:
        raise ValueError(name)
    if name in PINNED:
        p = f"{HUB}/models--{REPOS[name][0].replace('/', '--')}/snapshots/{PINNED[name][0]}/{PINNED[name][1]}"
        if not os.path.exists(p):
            raise FileNotFoundError(f'{name}: {p}')
        return [p]
    return [snap(*REPOS[name])]


def load(name, dev='cuda'):
    m = build(name, dev); m.name = name
    if name in ('unidepth_v2', 'unidepth_v2_s', 'unidepth_v2_b'):          # the same code, so the same padding fault (D79)
        depth_guard.repair_unidepth(m.m)
    return m


def build(name, dev):              # use load(): only load() repairs UniDepthV2 and names the model in error messages
    if name in ('unidepth_v2', 'unik3d', 'unidepth_v2_s', 'unidepth_v2_b', 'unik3d_s', 'unik3d_b'):          # imported by their training utilities only; nothing is logged
        sys.modules.setdefault('wandb', types.ModuleType('wandb'))
    if name == 'moge3':            # with its sparse 3D refiner (FlexGEMM, pure Triton), 3 refinement steps as the makers' infer()
        if torch.device(dev).type != 'cuda':
            raise RuntimeError('moge3 needs a CUDA GPU: FlexGEMM asks for the GPU when it is imported, and its kernels are Triton')
        p = pinned(name); git_at(FLEX_REPO, FLEX_COMMIT)
        sys.path[:0] = [f'{CODE}/third_party/moge_pinned', f'{CODE}/third_party/utils3d_moge_pinned']; sys.path.append(FLEX_REPO)      # appended: it also holds 'tests' and 'benchmarks'
        from moge.model.v3 import MoGeModel
        return MoGeLike(types.SimpleNamespace(from_pretrained=lambda q: strict_moge(MoGeModel, q)), p, dev)
    if name in ('unidepth_v2_s', 'unidepth_v2_b', 'unik3d_s', 'unik3d_b'):          # the L loaders' code and settings, smaller weights
        p = pinned(name); uni = name.startswith('unik3d'); sys.path.insert(0, f'{CODE}/UniK3D' if uni else f'{CODE}/UniDepth')
        from safetensors import safe_open
        if uni:
            from unik3d.models import UniK3D as cls
        else:
            from unidepth.models import UniDepthV2 as cls
        m = Uni(cls, os.path.dirname(p), dev, 'unik3d' if uni else 'unidepth')
        with safe_open(p, 'pt') as f:
            same_keys(m.m, f.keys(), name)
        return m
    if name == 'da3metric_l':
        return DA3Metric(pinned(name), dev)
    if name in ('moge2', 'moge2_normal'):
        sys.path[:0] = [f'{CODE}/third_party/moge_pinned', f'{CODE}/third_party/utils3d_moge_pinned']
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
    if name in ('moge2_vitb', 'moge2_vits'):
        p = snap(*REPOS[name])
        if sha256(p) != SMALL_SHA[name]:
            raise RuntimeError(f'{name}: the weights file {os.path.basename(p)} has another sha256 than X34 recorded ({SMALL_SHA[name][:16]}...)')
        sys.path[:0] = [f'{CODE}/third_party/moge_pinned', f'{CODE}/third_party/utils3d_moge_pinned']
        from moge.model.v2 import MoGeModel
        return MoGeLike(MoGeModel, p, dev)
    if name == 'depthpro2_h':
        if os.environ.get('NG_ALLOW_DEPTHPRO2') != '1':
            raise PermissionError('depthpro2_h: Apple research-only licence, and the owner has not approved it as a teacher (NEXTGEN PLAN.md §6.2). '
                                  'Set NG_ALLOW_DEPTHPRO2=1 only after the owner\'s written yes.')
        return DepthPro2H(dev)
    raise ValueError(name)
