"""Verifier V5: mean of gamma^2 per block for ls1/ls2 in the DINOv2-L pretrain weights and in the MoGe-2 ViT-L
backbone (the trunk actually compressed by the harness), read-only, weights-only load."""
import json, torch
from pathlib import Path
R = Path('/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/.scratch/v5_macos_20261216/vod/weights')
out = {}
sd = torch.load(str(R/'dinov2/dinov2_vitl14_pretrain.pth'), map_location='cpu', weights_only=True, mmap=True)
out['dinov2'] = {k: dict(ls1=float((sd[f'blocks.{k}.ls1.gamma'].double()**2).mean()), ls2=float((sd[f'blocks.{k}.ls2.gamma'].double()**2).mean())) for k in range(24)}
del sd
try:
    md = torch.load(str(R/'moge-2-vitl-normal/model.pt'), map_location='cpu', weights_only=True, mmap=True)
    sdm = md.get('model', md) if isinstance(md, dict) else md
    keys = [k for k in sdm if k.endswith('blocks.0.ls2.gamma')]
    pre = keys[0][:-len('blocks.0.ls2.gamma')] if keys else None
    out['moge_prefix'] = pre
    if pre is not None:
        out['moge'] = {k: dict(ls1=float((sdm[f'{pre}blocks.{k}.ls1.gamma'].double()**2).mean()), ls2=float((sdm[f'{pre}blocks.{k}.ls2.gamma'].double()**2).mean())) for k in range(24)}
except Exception as e:
    out['moge_error'] = repr(e)[:300]
for k in (0, 1, 5, 6, 11, 12, 17, 18, 19, 23):
    print(k, {s: round(v, 4) for s, v in out['dinov2'][k].items()}, {s: round(v, 4) for s, v in out.get('moge', {}).get(k, {}).items()})
json.dump(out, open(Path(__file__).parent/'v5_layerscale.json', 'w'), indent=1)
