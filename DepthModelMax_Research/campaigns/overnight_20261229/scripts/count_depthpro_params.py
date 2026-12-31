"""Count Depth Pro parameters without timm and without any weights.

The non-ViT modules (encoder projections/upsamplers, decoder, depth head, FOV head) are the real classes, imported from a
source tree given on the command line.  The ViTs are replaced by a stand-in with exactly the parameter tensors of timm's
DINOv2 VisionTransformer (patch_embed.proj, cls_token, pos_embed, per block norm1/qkv/proj/ls1/norm2/fc1/fc2/ls2, final
norm; no mask token, no reg tokens, fc_norm and head are Identity), resized as Apple's vit_factory resizes them (16-px
patches, pos_embed resampled to the crop grid).  Everything is built on the meta device: no memory, no download.

usage: python -I count_depthpro_params.py <official_src_dir containing depth_pro/> <repo third_party/depth_pro_s dir>
"""
import importlib
import sys
import types


def main(argc: int, *argv: str) -> int:
    import torch
    import torchvision.transforms  # noqa: F401  (import before the meta-device context)
    from torch import nn

    # timm is not installed here; vit_factory / vit import it at module level but none of its functions are called.
    timm = types.ModuleType('timm')
    layers = types.ModuleType('timm.layers')
    layers.resample_abs_pos_embed = lambda *a, **k: None
    timm.layers = layers
    sys.modules['timm'], sys.modules['timm.layers'] = timm, layers

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.norm1 = nn.LayerNorm(d)
            self.attn = nn.Module()
            self.attn.qkv, self.attn.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.ls1 = nn.Module(); self.ls1.gamma = nn.Parameter(torch.empty(d))
            self.norm2 = nn.LayerNorm(d)
            self.mlp = nn.Module()
            self.mlp.fc1, self.mlp.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
            self.ls2 = nn.Module(); self.ls2.gamma = nn.Parameter(torch.empty(d))

    class ViT(nn.Module):
        def __init__(self, d, depth, img, patch=16):
            super().__init__()
            self.embed_dim = d
            self.patch_embed = nn.Module()
            self.patch_embed.proj = nn.Conv2d(3, d, patch, patch)
            self.patch_embed.img_size, self.patch_embed.patch_size = (img, img), (patch, patch)
            self.cls_token = nn.Parameter(torch.empty(1, 1, d))
            self.pos_embed = nn.Parameter(torch.empty(1, (img // patch) ** 2 + 1, d))
            self.blocks = nn.ModuleList(Block(d) for _ in range(depth))
            self.norm = nn.LayerNorm(d)

    def load(root, pkg):
        sys.path.insert(0, root)
        package = types.ModuleType(pkg); package.__path__ = [f'{root}/{pkg}']
        net = types.ModuleType(f'{pkg}.network'); net.__path__ = [f'{root}/{pkg}/network']
        sys.modules[pkg], sys.modules[f'{pkg}.network'] = package, net
        return (importlib.import_module(f'{pkg}.depth_pro'), importlib.import_module(f'{pkg}.network.encoder'),
                importlib.import_module(f'{pkg}.network.decoder'))

    n = lambda m: sum(p.numel() for p in m.parameters())

    def report(name, model, vits):
        enc = model.encoder
        seen = set()
        def uniq(m):
            ps = [p for p in m.parameters() if id(p) not in seen]
            seen.update(id(p) for p in ps)
            return sum(p.numel() for p in ps)
        rows = {}
        rows['patch encoder ViT'] = uniq(enc.patch_encoder)
        rows['image encoder ViT (separate weights only)'] = uniq(enc.image_encoder)
        rows['encoder projections/upsamplers/fuse_lowres'] = sum(uniq(getattr(enc, k)) for k in (
            'upsample_latent0', 'upsample_latent1', 'upsample0', 'upsample1', 'upsample2', 'upsample_lowres', 'fuse_lowres'))
        rows['decoder (MultiresConvDecoder)'] = uniq(model.decoder)
        rows['depth head'] = uniq(model.head)
        fov = getattr(model, 'fov', None)
        if fov is not None:
            if hasattr(fov, 'encoder'):
                rows['FOV ViT'] = uniq(fov.encoder[0])
                rows['FOV ViT->feature Linear'] = uniq(fov.encoder[1])
            if hasattr(fov, 'image_projection'):
                rows['FOV image-grid projection (1x1 conv)'] = uniq(fov.image_projection)
            rows['FOV conv head (downsample + head)'] = uniq(fov)
        total = n(model)
        assert total == sum(rows.values()), (total, sum(rows.values()))
        print(f'== {name}: total {total:,}')
        for k, v in rows.items():
            print(f'   {k:45s} {v:>13,}')
        print(f'   one ViT alone: {vits:,}')
        return total

    with torch.device('meta'):
        dp, encm, decm = load(argv[1], 'depth_pro')
        vit = lambda: ViT(1024, 24, 384)
        p, i, f = vit(), vit(), vit()
        e = encm.DepthProEncoder([256, 512, 1024, 1024], p, i, [5, 11, 17, 23], 256)
        d = decm.MultiresConvDecoder([256] + e.dims_encoder, 256)
        official = dp.DepthPro(e, d, last_dims=(32, 1), use_fov_head=True, fov_encoder=f)
        t = report('official Depth Pro (dinov2l16_384 x3, decoder 256)', official, n(p))
        print(f'   75% of total: {0.75 * t:,.0f}')
        t2 = report('official Depth Pro without FOV head (use_fov_head=False)',
                    dp.DepthPro(encm.DepthProEncoder([256, 512, 1024, 1024], vit(), vit(), [5, 11, 17, 23], 256),
                                decm.MultiresConvDecoder([256, 256, 512, 1024, 1024], 256), (32, 1), use_fov_head=False), 0)

        for k in [k for k in list(sys.modules) if k == 'depth_pro' or k.startswith('depth_pro.')]:
            del sys.modules[k]
        sys.path.pop(0)
        dps, encs, decs = load(argv[2], 'depth_pro_s')
        for variant in ('depthpro_s', 'depthpro_s_nofov', 'depthpro_s_one'):
            vs = lambda: ViT(384, 12, 128)
            p = vs()
            i = p if variant == 'depthpro_s_one' else vs()
            f = vs() if variant == 'depthpro_s' else None
            e = encs.DepthProEncoder([64, 128, 256, 256], p, i, [2, 5, 8, 11], 64)
            d = decs.MultiresConvDecoder([64] + e.dims_encoder, 64)
            m = dps.DepthPro(e, d, last_dims=(32, 1), fov_encoder=f, fov_from_image_encoder=f is None)
            report(f'our copy {variant}', m, n(p))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
