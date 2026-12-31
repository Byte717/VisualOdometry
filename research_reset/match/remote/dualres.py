"""Global + local feature extraction on the MoGe-2 copy (brief B, PREREG stage 23).  Lives in remote/ so other runs keep their code fingerprint.

The copy (moge_s) reads one DINOv2-S pass over the whole photo (about 1,200 tokens), a scale from the class token, and decodes five levels, the finer four of
which see only the picture's uv grid.  Here a second, local ViT-S reads the photo at twice the token grid (2R x 2C tokens, R x C being the global grid) and its features
enter the decoder at level 1, whose grid is also 2R x 2C, as 64 extra channels next to the uv grid.  Everything else, the scale MLP on the global class token included,
is the copy's.

    dual_b_blur   B: separate local ViT-S, four overlapping tiles of the 2x photo, each R x C tokens (+ overlap), ordinary softmax attention
    dual_c_blur   C: as B with the local pass using the global encoder's own weights (no new encoder parameters)
    dual_d_blur   D: separate local ViT-S over the whole 2x photo at once (4 R C tokens), attention linear in the number of tokens, no crops

The local ViT has `depth` blocks (default 6: the first six of DINOv2-S; its features are read after blocks depth/2-1 and depth-1, as the copy reads blocks 5 and 11).
Linear attention: phi(x) = elu(x) + 1, out_i = phi(q_i) . sum_j phi(k_j) v_j^T / (phi(q_i) . sum_j phi(k_j)); `exact_cls` replaces the class row by exact softmax attention and
`keep` leaves chosen blocks as softmax (hybrid).  A linear-attention ViT started from softmax weights is damaged; `--align` first trains it to reproduce the
frozen softmax ViT's block outputs on the 2x photos of the training stream (ViT-AdaLA's first stage, without labels) and writes an encoder file for --encoder.

    python -m research_reset.match.remote.dualres --run NAME --model dual_b_blur --sources arkit,hypersim ...       # train.py's own arguments
    python -m research_reset.match.remote.dualres --align --run NAME --steps 1500 [--depth 6] [--sources arkit,hypersim]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_reset.match import bench, data, moge_s, train, variants, variants_twelve
from research_reset.match.base import MetricModel
from moge.model.modules.dinov2.hub.backbones import dinov2_vits14
from moge.model.modules.dinov2.layers.attention import Attention
from moge.utils.geometry_torch import normalized_view_plane_uv
from research_reset.match.remote import train_tilt

DIM, LOCAL_CHANNELS = 384, 64
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class LinearAttention(Attention):
    """DINOv2's attention with the softmax replaced by a kernel feature map.  Same parameters (qkv, proj); swapped in place by class assignment."""

    exact_cls = False

    def forward(self, x: Tensor, attn_bias=None) -> Tensor:
        B, N, C = x.shape
        h = self.num_heads
        q, k, v = self.qkv(x).reshape(B, N, 3, h, C // h).permute(2, 0, 3, 1, 4).unbind(0)          # B, h, N, d
        fq, fk, vf = F.elu(q.float()) + 1, F.elu(k.float()) + 1, v.float()
        kv = torch.einsum('bhnd,bhne->bhde', fk, vf)
        norm = torch.einsum('bhnd,bhd->bhn', fq, fk.sum(2)).clamp_min(1e-6)
        out = torch.einsum('bhnd,bhde->bhne', fq, kv) / norm[..., None]
        if self.exact_cls:
            first = F.scaled_dot_product_attention(q[:, :, :1], k, v).float()
            out = torch.cat([first, out[:, :, 1:]], 2)
        out = out.to(x.dtype).permute(0, 2, 1, 3).reshape(B, N, C)
        return self.proj_drop(self.proj(out))


def make_linear(backbone: nn.Module, keep: Sequence[int] = (), exact_cls: bool = False) -> None:
    """Every block's attention except those listed in `keep` (they stay softmax)."""
    for i, block in enumerate(backbone.blocks):
        if i not in keep:
            block.attn.__class__ = LinearAttention
            block.attn.exact_cls = exact_cls


def truncated(depth: int) -> nn.Module:
    backbone = dinov2_vits14(pretrained=False)
    backbone.blocks = backbone.blocks[:depth]
    return backbone


def fit_state(state: Dict[str, Tensor], depth: int) -> Dict[str, Tensor]:
    """A full DINOv2-S state dict reduced to the first `depth` blocks."""
    keep = {}
    for k, v in state.items():
        if k.startswith('blocks.'):
            if int(k.split('.')[1]) >= depth:
                continue
        keep[k] = v
    return keep


def layers_of(depth: int) -> Tuple[int, int]:
    return depth // 2 - 1, depth - 1


class LocalBranch(nn.Module):
    """Features at twice the token grid.  `mode`: 'tiles' (own weights), 'shared' (the global encoder's blocks), 'linear' (own weights, one pass, linear attention)."""

    def __init__(self, mode: str, depth: int = 6, shared: Optional[nn.Module] = None, overlap: int = 2, channels: int = LOCAL_CHANNELS,
                 keep: Sequence[int] = (), exact_cls: bool = False):
        super().__init__()
        assert mode in ('tiles', 'shared', 'linear')
        self.mode, self.depth, self.overlap, self.layers = mode, depth, overlap, layers_of(depth)
        if mode == 'shared':
            object.__setattr__(self, '_shared', shared)                       # the global backbone, registered once, in the encoder
        else:
            self.backbone = truncated(depth)
            if mode == 'linear':
                make_linear(self.backbone, keep, exact_cls)
        self.proj = nn.ModuleList([nn.Conv2d(DIM, channels, 1) for _ in self.layers])
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1))

    @property
    def vit(self) -> nn.Module:
        return self._shared if self.mode == 'shared' else self.backbone

    def read(self, pixels: Tensor, rows: int, cols: int) -> Tensor:
        """Projected features, B x channels x rows x cols, of `pixels` (B x 3 x 14 rows x 14 cols), the first `depth` blocks only."""
        vit = self.vit
        saved = vit.blocks
        if self.mode == 'shared':
            vit.blocks = saved[:self.depth]
        try:
            got = vit.get_intermediate_layers((pixels - self.mean) / self.std, n=list(self.layers), return_class_token=True)
        finally:
            vit.blocks = saved
        return sum(p(f.permute(0, 2, 1).unflatten(2, (rows, cols)).contiguous()) for p, (f, _) in zip(self.proj, got))

    def forward(self, image: Tensor, rows: int, cols: int) -> Tensor:
        """image in [0, 1], any size; the answer covers 2 rows x 2 cols tokens."""
        big = F.interpolate(image, (2 * rows * 14, 2 * cols * 14), mode='bilinear', align_corners=False)
        if self.mode == 'linear':
            return self.read(big, 2 * rows, 2 * cols)
        o = self.overlap
        tiles, spans = [], []
        for i in range(2):
            for j in range(2):
                r0, c0 = (0, 0) if i == 0 else (rows - o, 0)
                if j == 1:
                    c0 = cols - o
                tiles.append(big[:, :, r0 * 14:(r0 + rows + o) * 14, c0 * 14:(c0 + cols + o) * 14])
                spans.append((i, j))
        got = self.read(torch.cat(tiles, 0), rows + o, cols + o)                        # (4 B) x C x (rows + o) x (cols + o)
        B = image.shape[0]
        out = got.new_zeros(B, got.shape[1], 2 * rows, 2 * cols)
        for n, (i, j) in enumerate(spans):
            part = got[n * B:(n + 1) * B]
            part = part[:, :, (0 if i == 0 else o):(rows if i == 0 else rows + o), (0 if j == 0 else o):(cols if j == 0 else cols + o)]
            out[:, :, i * rows:(i + 1) * rows, j * cols:(j + 1) * cols] = part
        return out


class DualModel(moge_s.MoGeModel):
    """MoGe-2's forward with the local features entering at level 1."""

    def forward(self, image: Tensor, num_tokens) -> Dict[str, Tensor]:
        batch_size, _, img_h, img_w = image.shape
        device, dtype = image.device, image.dtype
        aspect_ratio = img_w / img_h
        base_h, base_w = round((num_tokens / aspect_ratio) ** 0.5), round((num_tokens * aspect_ratio) ** 0.5)
        features, cls_token = self.encoder(image, base_h, base_w, return_class_token=True)
        features = [features, self.local(image, base_h, base_w), None, None, None]
        for level in range(5):
            uv = normalized_view_plane_uv(width=base_w * 2 ** level, height=base_h * 2 ** level, aspect_ratio=aspect_ratio, dtype=dtype, device=device)
            uv = uv.permute(2, 0, 1).unsqueeze(0).expand(batch_size, -1, -1, -1)
            features[level] = uv if features[level] is None else torch.concat([features[level], uv], dim=1)
        features = self.neck(features)
        points, normal, mask = (getattr(self, h)(features)[-1] if hasattr(self, h) else None for h in ['points_head', 'normal_head', 'mask_head'])
        metric_scale = self.scale_head(cls_token) if hasattr(self, 'scale_head') else None
        points, normal, mask = (F.interpolate(v, (img_h, img_w), mode='bilinear', align_corners=False, antialias=False) if v is not None else None
                                for v in [points, normal, mask])
        points = self._remap_points(points.permute(0, 2, 3, 1))
        normal = F.normalize(normal.permute(0, 2, 3, 1), dim=-1)
        out = {'points': points, 'normal': normal, 'mask': mask.squeeze(1).sigmoid(), 'metric_scale': metric_scale.squeeze(1).exp()}
        return out


def config(channels: int = LOCAL_CHANNELS):
    base = moge_s.config()
    base['neck']['dim_in'] = [386, channels + 2, 2, 2, 2]
    return base


class DualMoGeS(moge_s.MoGeS):
    name = 'dual_b'
    mode, depth, keep, exact_cls = 'tiles', 6, (), False

    def __init__(self, num_tokens: int = 1200, checkpointing: bool = False):
        MetricModel.__init__(self)                                  # not MoGeS's, which builds the plain model
        self.num_tokens = num_tokens
        self.model = DualModel(**config())
        self.model.encoder.onnx_compatible_mode = True
        self.model.encoder.backbone.onnx_compatible_mode = False
        self.model.points_head.fp32_output_projection = False
        self.model.normal_head.fp32_output_projection = False
        self.model.local = LocalBranch(self.mode, self.depth, shared=self.model.encoder.backbone, keep=self.keep, exact_cls=self.exact_cls)
        if self.mode != 'shared':
            self.model.local.backbone.onnx_compatible_mode = False
        if checkpointing:
            self.model.enable_gradient_checkpointing()

    def load_encoder(self, state_dict):
        """A plain DINOv2-S state dict, or {'global': ..., 'local': ...} when the local blocks come from an alignment run."""
        glob, local = (state_dict['global'], state_dict['local']) if 'global' in state_dict else (state_dict, state_dict)
        self.model.encoder.backbone.load_state_dict(glob, strict=True)
        if self.mode != 'shared':
            self.model.local.backbone.load_state_dict(fit_state(local, self.depth), strict=True)

    def param_groups(self):
        encoder = list(self.model.encoder.backbone.parameters())
        if self.mode != 'shared':
            encoder += list(self.model.local.backbone.parameters())
        ids = {id(p) for p in encoder}
        return encoder, [p for p in self.parameters() if id(p) not in ids]


class DualB(DualMoGeS):
    name = 'dual_b'


class DualC(DualMoGeS):
    name, mode = 'dual_c', 'shared'


class DualD(DualMoGeS):
    name, mode = 'dual_d', 'linear'


class DualBBlur(variants_twelve.Soft, DualB):
    name = 'dual_b_blur'


class DualCBlur(variants_twelve.Soft, DualC):
    name = 'dual_c_blur'


class DualDBlur(variants_twelve.Soft, DualD):
    name = 'dual_d_blur'


BUILDERS = {c.name: c for c in (DualBBlur, DualCBlur, DualDBlur)}


def align(argv: List[str]) -> int:
    """Train the linear-attention local ViT to reproduce the frozen softmax one's block outputs at the 2x token grid (no labels)."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--align', action='store_true')
    ap.add_argument('--run', required=True)
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--depth', type=int, default=6)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--sources', default='arkit,hypersim')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--keep', default='', help='comma list of blocks that stay softmax')
    ap.add_argument('--exact-cls', action='store_true')
    ap.add_argument('--rows', type=int, default=30)
    ap.add_argument('--cols', type=int, default=40)
    ap.add_argument('--device', default=None)
    a = ap.parse_args(argv)
    device = bench.pick_device(a.device)
    torch.manual_seed(a.seed)
    state = torch.load(train.DINO, map_location='cpu', weights_only=True)
    teacher, student = truncated(a.depth), truncated(a.depth)
    for m in (teacher, student):
        m.load_state_dict(fit_state(state, a.depth), strict=True)
    keep = [int(x) for x in a.keep.split(',') if x]
    make_linear(student, keep, a.exact_cls)
    teacher.to(device).eval().requires_grad_(False)
    student.to(device).train()
    mean, std = torch.tensor(MEAN, device=device).view(1, 3, 1, 1), torch.tensor(STD, device=device).view(1, 3, 1, 1)
    data.SOURCES.update({source: train_tilt.MERGED / source for source in ('arkit', 'hypersim')})        # the lists the runs train on
    stream = data.Stream(a.sources.split(','), a.batch, a.seed, 1.25, 0.8, None, 0.5)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=0.0)
    out, scratch = train.CAMPAIGN / 'experiments' / a.run, train.RUNS / a.run
    scratch.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / 'train.jsonl').open('a')
    began = time.time()

    def blocks(model, x):
        x = model.prepare_tokens_with_masks(x)
        outs = []
        for blk in model.blocks:
            x = blk(x)
            outs.append(x)
        return outs

    first = last = None
    for step in range(a.steps):
        for g in opt.param_groups:
            g['lr'] = a.lr * train.schedule(step, a.steps, max(1, a.steps // 10))
        batch = stream(step, device)
        big = F.interpolate(variants_twelve.soften(batch['image']), (2 * a.rows * 14, 2 * a.cols * 14), mode='bilinear', align_corners=False)
        x = (big - mean) / std
        with torch.no_grad():
            want = blocks(teacher, x)
        got = blocks(student, x)
        per = [F.mse_loss(g, w) / w.var().clamp_min(1e-6) for g, w in zip(got, want)]
        loss = sum(per) / len(per)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if step % 20 == 0 or step == a.steps - 1:
            rec = {'step': step, 'seconds': round(time.time() - began, 1), 'loss': round(float(loss), 6), 'per_block': [round(float(p), 5) for p in per]}
            first = first or rec
            last = rec
            log.write(json.dumps(rec) + '\n')
            log.flush()
            print(a.run, json.dumps(rec), flush=True)
    torch.save({'global': state, 'local': student.state_dict()}, scratch / 'encoder.pt')
    train.write(out / 'result.json', {'status': 'complete', 'kind': 'linear_alignment', 'depth': a.depth, 'keep': keep, 'exact_cls': a.exact_cls, 'steps': a.steps,
                                      'grid': [2 * a.rows, 2 * a.cols], 'first': first, 'last': last, 'seconds': round(time.time() - began, 1)})
    return 0


def main(argc: int, *argv: str) -> int:
    if '--align' in argv:
        return align(list(argv[1:]))
    variants.BUILD.update(BUILDERS)
    return train_tilt.main(argc, *argv)


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
