"""SEQ probe helpers (read-only use of the repo; CPU only; no labels read)."""
import os, sys, time, resource, csv, math
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '2')
os.environ['HF_HUB_OFFLINE'] = '1'
REPO = '/Users/Shared/Code/Projects/VisualOdometry'
sys.path.insert(0, REPO)
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(2)
EXP = REPO + '/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments'
PLAN_DIR = EXP + '/VOD-E018_wridge_plan'
RIDGE_NPZ = REPO + '/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/harness/VOD-E018_wridge_plan/ridge_Wobs-global_ridge.npz'
WEIGHTS = REPO + '/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/weights/moge-2-vitl-normal/model.pt'


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # macOS: bytes


def log(msg, t0=[time.time()]):
    print(f'[{time.time() - t0[0]:7.1f}s rss_max {rss_gb():.2f}GB] {msg}', flush=True)


def load_backbone():
    """MoGe-2 ViT-L backbone only (the pinned hub constructor, weights strict from the teacher checkpoint, mmap'd)."""
    from research_reset.models import moge_adapter as ma
    ma.add_pinned_moge()
    import importlib
    blob = torch.load(WEIGHTS, map_location='cpu', weights_only=True, mmap=True)
    cfg = blob['model_config']
    enc_cfg = cfg['encoder'] if 'encoder' in cfg else cfg
    hub = importlib.import_module('moge.model.modules.dinov2.hub.backbones')
    bb = getattr(hub, enc_cfg['backbone'])(pretrained=False)
    pre = 'encoder.backbone.'
    sd = {k[len(pre):]: v for k, v in blob['model'].items() if k.startswith(pre)}
    bb.load_state_dict(sd, strict=True)
    del sd, blob
    return bb.eval().requires_grad_(False), cfg


def frames(use):
    return [r for r in csv.DictReader(open(PLAN_DIR + '/frames.csv')) if r['use'] == use]


def image_tokens(bb, row, tokens=1200):
    """Teacher encode path up to the token sequence: harness.rgb_input (RGB only, <= 400k px), token grid,
    bilinear antialiased resize to 14 x grid, ImageNet normalisation, prepare_tokens_with_masks."""
    from research_reset.vodepth import harness as HN
    from research_reset.models import moge_adapter as ma
    x = HN.rgb_input(REPO + '/' + row['path'], 400000)
    bh, bw = ma.token_grid(tokens, x.shape[-2], x.shape[-1])
    img = F.interpolate(x, (bh * 14, bw * 14), mode='bilinear', align_corners=False, antialias=True)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.no_grad():
        h = bb.prepare_tokens_with_masks((img - mean) / std)
    return h, (bh, bw)


# ---- low-memory loading: meta-device skeleton + cloned tensors from a short-lived mmap of the checkpoint ----------
PRE = 'encoder.backbone.'


def meta_backbone():
    from research_reset.models import moge_adapter as ma
    ma.add_pinned_moge()
    import importlib
    hub = importlib.import_module('moge.model.modules.dinov2.hub.backbones')
    orig = torch.linspace          # the constructor calls linspace(...).item(): keep that one tensor on the CPU
    torch.linspace = lambda *a, **k: orig(*a, **{**k, 'device': 'cpu'})
    try:
        with torch.device('meta'):
            bb = hub.dinov2_vitl14(pretrained=False)
    finally:
        torch.linspace = orig
    assert all(p.device.type == 'meta' for p in bb.parameters())
    return bb.eval().requires_grad_(False)


def relieve():
    """Return free malloc pages to the OS (macOS libmalloc), so RSS tracks live memory."""
    import ctypes
    try:
        ctypes.CDLL('/usr/lib/libSystem.B.dylib').malloc_zone_pressure_relief(None, 0)
    except Exception:
        pass


def ckpt_tensors(prefix, keep=lambda name: True):
    """{name without prefix: cloned tensor} for checkpoint keys starting with PRE + prefix whose stripped name passes
    `keep` (only those pages are touched; the mapping is dropped after)."""
    blob = torch.load(WEIGHTS, map_location='cpu', weights_only=True, mmap=True)
    out = {}
    for k, v in blob['model'].items():
        if k.startswith(PRE + prefix) and keep(k[len(PRE + prefix):]):
            out[k[len(PRE + prefix):]] = v.clone()
    del blob
    return out


def materialise(module, sd):
    module.load_state_dict(sd, strict=True, assign=True)
    return module.requires_grad_(False)


def full_backbone():
    """Materialised part by part (embedding/norm, then one block at a time) so the mapped pages stay small."""
    bb = meta_backbone()
    bb.load_state_dict(ckpt_tensors('', lambda n: not n.startswith('blocks.')), strict=False, assign=True)
    for k in range(len(bb.blocks)):
        materialise(bb.blocks[k], ckpt_tensors(f'blocks.{k}.'))
    for n, p in list(bb.named_parameters()) + list(bb.named_buffers()):
        assert p.device.type == 'cpu', n
    return bb.requires_grad_(False)


def embed_only(bb_meta):
    """The token-preparation parameters (patch_embed, cls_token, pos_embed, mask_token) materialised in a shallow
    skeleton whose blocks stay on the meta device."""
    import copy
    sd = ckpt_tensors('', lambda n: not n.startswith('blocks.') and not n.startswith('norm.'))
    tok = copy.deepcopy(bb_meta)
    tok.load_state_dict(sd, strict=False, assign=True)
    return tok.requires_grad_(False)


def block_k(bb_meta, k):
    import copy
    blk = copy.deepcopy(bb_meta.blocks[k])
    return materialise(blk, ckpt_tensors(f'blocks.{k}.'))
