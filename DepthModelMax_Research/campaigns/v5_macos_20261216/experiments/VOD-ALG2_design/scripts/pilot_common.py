import sys, math, time, json
import numpy as np, torch, torch.nn.functional as F
import subprocess, os
def cur_rss_gb():
    return int(subprocess.run(['ps', '-o', 'rss=', '-p', str(os.getpid())], capture_output=True, text=True).stdout.strip()) * 1024 / 1e9
sys.path.insert(0, '/Users/Shared/Code/Projects/VisualOdometry')
torch.set_num_threads(2)
from research_reset.models import moge_adapter as ma
WEIGHTS = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/weights/moge-2-vitl-normal/model.pt'
DATA = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/native/'
def load_model():
    ma.add_pinned_moge()
    from moge.model.v2 import MoGeModel
    blob = torch.load(WEIGHTS, map_location='cpu', weights_only=True)    # anonymous memory, freed below
    cfg, state = blob['model_config'], blob['model']; del blob
    model = MoGeModel(**cfg)
    params = dict(model.named_parameters()); params.update(dict(model.named_buffers()))
    with torch.no_grad():
        for k in list(state.keys()):
            params[k].copy_(state.pop(k))          # free each loaded tensor right after its copy
    assert not state
    del state, params
    import gc; gc.collect()
    model.eval()
    return model
def load_rgb(rel, max_area=400_000):
    with np.load(DATA + rel) as z:
        rgb = z['rgb']                                   # the ONLY array read (no label)
    if rgb.shape[0] == 3: rgb = rgb.transpose(1, 2, 0)
    x = torch.from_numpy(np.ascontiguousarray(rgb.astype(np.float32) / 255.0)).permute(2, 0, 1)[None]
    h0, w0 = x.shape[-2:]; f = min(1.0, math.sqrt(max_area / (h0 * w0)))
    if f < 1.0: x = F.interpolate(x, (int(round(h0 * f)), int(round(w0 * f))), mode='bilinear', align_corners=False, antialias=True)
    return x
@torch.no_grad()
def trunk_states(model, image, tokens=1200):
    enc_mod = model.encoder; bb = enc_mod.backbone
    b, _, h, w = image.shape
    bh, bw = ma.token_grid(tokens, h, w)
    img14 = F.interpolate(image, (bh * 14, bw * 14), mode='bilinear', align_corners=False, antialias=True)
    img14 = (img14 - enc_mod.image_mean) / enc_mod.image_std
    x = bb.prepare_tokens_with_masks(img14)
    hs = [x]
    for blk in bb.blocks:
        x = blk(x); hs.append(x)
    taps = list(enc_mod.intermediate_layers)
    return dict(hs=hs, taps=taps, bh=bh, bw=bw, hw=(h, w))
def run_from(model, st, j, xj):
    """Re-run blocks j..23 (0-based) from residual state xj (= state index j, after j blocks)."""
    bb = model.encoder.backbone; hs = list(st['hs'][:j]) + [xj]; x = xj
    for blk in bb.blocks[j:]:
        x = blk(x); hs.append(x)
    return hs
def head_out(model, st, hs, readout='U'):
    enc_mod = model.encoder; bb = enc_mod.backbone
    bh, bw = st['bh'], st['bw']
    maps, cls = {}, None
    for l in st['taps']:
        o = bb.norm(hs[l + 1]); maps[l] = o[:, 1:].permute(0, 2, 1).unflatten(2, (bh, bw)); cls = o[:, 0]
    feat = torch.stack([proj(maps[l]) for proj, l in zip(enc_mod.output_projections, st['taps'])], dim=1).sum(dim=1)
    enc = {'features': feat, 'cls': cls, 'base_h': bh, 'base_w': bw, 'image_hw': st['hw']}
    dec = ma.decode(model, enc)
    rd = ma.recover_depth(dec['points'], dec['mask'], dec['log_scale'])
    return dict(log_scale=float(dec['log_scale'][0]), depth=rd['depth'][0], valid=rd['valid'][0], shift=float(rd['shift'][0]),
                focal=float(rd['focal'][0]), feat=feat, cls=cls)
