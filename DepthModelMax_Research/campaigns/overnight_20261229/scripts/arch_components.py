"""Group the per-module counts of architecture_cost.json into the components named in ../ARCHITECTURE.md.

    python DepthModelMax_Research/campaigns/overnight_20261229/scripts/arch_components.py

Writes ../architecture_components.json.  Counts at a module are cumulative over its children (FlopCounterMode and the
parameter tree both are); a ModuleList that is never called itself (ViT blocks, decoder lists) gets the sum of its direct
children.  "not in a module" is the root count minus the sum of the listed top-level components.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

DETAIL = [('encoder: patch embedding 14x14', ['encoder.backbone.patch_embed']),
          ('encoder: 12 transformer blocks', ['encoder.backbone.blocks']),
          ('encoder: rest (cls / pos / mask token, final norm)', ['encoder.backbone'], ['encoder.backbone.patch_embed', 'encoder.backbone.blocks']),
          ('project: 1x1 conv 4C->128 + GN + SiLU', ['project']),
          ('rgb: 3x3 conv 48->48 on 4x4-unshuffled photo', ['rgb']),
          ('mid: 3x3 conv 48->48 at 1/8', ['mid']),
          ('decoder.convs (level projections)', ['decoder.convs']),
          ('decoder.fusions.2 (1/16 -> 1/8)', ['decoder.fusions.2']),
          ('decoder.fusions.1 (1/8 -> 1/4)', ['decoder.fusions.1']),
          ('decoder.fusions.0 (at 1/4)', ['decoder.fusions.0']),
          ('head: 3x3 conv 64->32 + 1x1 conv 32->145 (depth + convex weights)', ['head']),
          ('scene MLP (log scale, focal, principal point)', ['scene'])]
DETAIL_TOP = ['encoder', 'project', 'rgb', 'mid', 'decoder', 'head', 'scene']
DETAIL_B = [(n, [p.replace('encoder.backbone', 'encoder') for p in ps], *[[x.replace('encoder.backbone', 'encoder') for x in r] for r in rest])
            for n, ps, *rest in DETAIL]

MOGE = [('encoder: patch embedding 14x14', ['model.encoder.backbone.patch_embed']),
        ('encoder: 12 transformer blocks', ['model.encoder.backbone.blocks']),
        ('encoder: rest (cls / pos / mask token, final norm)', ['model.encoder'],
         ['model.encoder.output_projections', 'model.encoder.backbone.patch_embed', 'model.encoder.backbone.blocks']),
        ('encoder.output_projections (2 x 1x1 conv, summed)', ['model.encoder.output_projections']),
        ('neck (shared ConvStack, 5 levels)', ['model.neck']),
        ('points_head (ConvStack, 5 levels)', ['model.points_head']),
        ('normal_head (ConvStack, 5 levels)', ['model.normal_head']),
        ('mask_head (ConvStack, 5 levels)', ['model.mask_head']),
        ('scale_head (MLP on cls token)', ['model.scale_head'])]
MOGE_TOP = ['model.encoder', 'model.neck', 'model.points_head', 'model.normal_head', 'model.mask_head', 'model.scale_head']

PRO = [('patch_encoder ViT (35 crops of 128 px)', ['net.encoder.patch_encoder']),
       ('image_encoder ViT (whole photo at 128 px; shared in _one)', ['net.encoder.image_encoder']),
       ('encoder upsample_latent0/1 (hooked blocks 3 and 6)', ['net.encoder.upsample_latent0', 'net.encoder.upsample_latent1']),
       ('encoder upsample0/1/2 (final tokens, 3 pyramid levels)', ['net.encoder.upsample0', 'net.encoder.upsample1', 'net.encoder.upsample2']),
       ('encoder upsample_lowres + fuse_lowres', ['net.encoder.upsample_lowres', 'net.encoder.fuse_lowres']),
       ('decoder.convs (level projections)', ['net.decoder.convs']),
       ('decoder.fusions (5 FeatureFusionBlock2d)', ['net.decoder.fusions']),
       ('head (conv, deconv x2, conv, ReLU, 1x1 conv, ReLU)', ['net.head']),
       ('fov: own ViT + Linear 384->32', ['net.fov.encoder']),
       ('fov: image_projection 1x1 conv 384->32', ['net.fov.image_projection']),
       ('fov: downsample + conv head', ['net.fov.downsample', 'net.fov.head'])]
PRO_TOP = ['net.encoder', 'net.decoder', 'net.head', 'net.fov']

GROUPS = {'detail12_moge5_blur': (DETAIL, DETAIL_TOP), 'detail12_moge5_blur_vitb': (DETAIL_B, DETAIL_TOP),
          'moge_s_blur': (MOGE, MOGE_TOP), 'reference_fit': (MOGE, MOGE_TOP), 'moge_b_blur': (MOGE, MOGE_TOP),
          'depthpro_s': (PRO, PRO_TOP), 'depthpro_s_nofov': (PRO, PRO_TOP), 'depthpro_s_one': (PRO, PRO_TOP)}


def value(table: dict, key: str, field=None) -> float:
    """Count at `key`, or the sum over its direct children when the module itself was never called / has no entry."""
    def get(k):
        v = table.get(k)
        return (v[field] if field else v) if v is not None else None
    v = get(key)
    if v:
        return v
    depth = key.count('.') + 1
    return sum(get(k) or 0 for k in table if k.startswith(key + '.') and k.count('.') == depth)


def main(argc: int, *argv: str) -> int:
    cost = json.loads((HERE / 'architecture_cost.json').read_text())
    out = {}
    for name, r in cost.items():
        groups, top = GROUPS[name]
        root = next(k for k in r['params_by_module'] if '.' not in k)
        P, F = r['params_by_module'], r['inference_by_module']
        rows = []
        for label, keys, *minus in groups:
            if not any(root + '.' + k in P for k in keys):
                continue
            p = sum(value(P, root + '.' + k, 'params') for k in keys)
            f = sum(value(F, root + '.' + k) for k in keys)
            for k in (minus[0] if minus else []):
                p -= value(P, root + '.' + k, 'params')
                f -= value(F, root + '.' + k)
            if name == 'depthpro_s_one' and keys == ['net.encoder.image_encoder']:
                label, p = 'image_encoder: the same module as patch_encoder (its low-resolution crop output is reused)', 0
            rows.append({'component': label, 'params': p, 'inference_GFLOP': round(f / 1e9, 3)})
        listed = sum(value(F, root + '.' + k) for k in top)
        rows.append({'component': 'not in a module (convex upsampling, resizes, read-out)', 'params': 0,
                     'inference_GFLOP': round((r['inference_FLOP'] - listed) / 1e9, 3)})
        out[name] = {'params': r['params'], 'trainable': r['trainable'],
                     'active_params_estimated_camera': r.get('active_params_estimated_camera'),
                     'inference_GFLOP': round(r['inference_FLOP'] / 1e9, 2),
                     'train_GFLOP_per_photo': round(r['train_FLOP_per_photo'] / 1e9, 2), 'components': rows}
    (HERE / 'architecture_components.json').write_text(json.dumps(out, indent=1) + '\n')
    for name, r in out.items():
        print('==', name, r['params'], r['trainable'], r['active_params_estimated_camera'], r['inference_GFLOP'], r['train_GFLOP_per_photo'])
        for row in r['components']:
            print('   %-80s %11d %9.3f' % (row['component'], row['params'], row['inference_GFLOP']))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
