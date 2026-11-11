"""DepthModelMax V2: DINOv2 backbone -> DPT-style fusion -> depth head -> RGB-guided refiner.

The expensive transformer runs once per image. Distance queries are answered
afterwards from the per-pixel depth representation with cheap tensor ops:

* ``direct`` head: one log-depth per pixel, S(q) = min(q/z, z/q).
* ``bins`` head (structured ratio-query experiment): K log-spaced depth
  candidates z_j with per-pixel softmax weights w_j,
  S(q) = sum_j w_j min(q/z_j, z_j/q),  depth = exp(sum_j w_j log z_j).

The weights are a learned mixture, not calibrated probabilities.

Inputs are RGB in [0, 1] normalized with ImageNet mean/std (``normalize``),
H and W multiples of 14 (the trainer and ``predict`` handle this).
Output depth is metric, in meters.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BACKBONES = {
    # name: (timm id, intermediate block indices, decoder width)
    'small': ('vit_small_patch14_dinov2.lvd142m', (2, 5, 8, 11), 128),
    'base': ('vit_base_patch14_dinov2.lvd142m', (2, 5, 8, 11), 192),
    'large': ('vit_large_patch14_dinov2.lvd142m', (4, 11, 17, 23), 256),
    'giant': ('vit_giant_patch14_dinov2.lvd142m', (9, 19, 29, 39), 384),
}


@dataclass
class ModelConfig:
    backbone: str = 'large'
    head: str = 'direct'            # direct | bins
    bins: int = 64                  # K for the bins head
    min_depth: float = 0.05         # global output range (meters)
    max_depth: float = 300.0
    refiner: bool = True
    refiner_hidden: int = 32
    decoder_width: int | None = None
    grad_checkpointing: bool = False
    pretrained: bool = True
    backbone_overrides: dict = field(default_factory=dict)  # e.g. {'depth': 2} for tests

    def to_dict(self) -> dict:
        return asdict(self)


def normalize(rgb01: torch.Tensor) -> torch.Tensor:
    mean = rgb01.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = rgb01.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (rgb01 - mean) / std


def conv_block(cin: int, cout: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, padding=dilation, dilation=dilation, bias=False),
                         nn.GroupNorm(min(8, cout), cout), nn.GELU())


class ResidualConv(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class FusionBlock(nn.Module):
    """DPT/RefineNet fusion: refine the skip, add the coarser path, upsample x2."""

    def __init__(self, ch: int) -> None:
        super().__init__()
        self.skip = ResidualConv(ch)
        self.out = ResidualConv(ch)
        self.project = nn.Conv2d(ch, ch, 1)

    def forward(self, coarse: torch.Tensor | None, skip: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        x = self.skip(skip)  # always used, so DDP sees no unused parameters
        if coarse is not None:
            x = x + F.interpolate(coarse, skip.shape[-2:], mode='bilinear', align_corners=False)
        x = self.out(x)
        return self.project(F.interpolate(x, size, mode='bilinear', align_corners=False))


class Refiner(nn.Module):
    """RGB-guided residual correction of log-depth at full resolution.

    Extends ``depthModel.components.ChunkDecoder.ImageGuidedRefiner``: it sees
    the coarse map, the image, and decoder features, uses dilated convolutions
    to cross the coarse map's upsampling artifacts, and its last layer starts at
    zero so it initially leaves the coarse prediction unchanged.
    """

    def __init__(self, feat_ch: int, hidden: int = 32, max_correction: float = 1.0) -> None:
        super().__init__()
        self.max_correction = max_correction
        self.body = nn.Sequential(conv_block(1 + 3 + feat_ch, hidden), conv_block(hidden, hidden, dilation=2),
                                  conv_block(hidden, hidden, dilation=4), conv_block(hidden, hidden))
        self.correction = nn.Conv2d(hidden, 1, 3, padding=1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, coarse_norm: torch.Tensor, image: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        x = self.body(torch.cat((coarse_norm, image, feats), 1))
        return self.max_correction * torch.tanh(self.correction(x))  # bounded log-depth residual


class DepthModelV2(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        import timm  # imported lazily so data-only tools do not need it

        self.config = config = config or ModelConfig()
        if config.backbone not in BACKBONES:
            raise ValueError(f'backbone must be one of {list(BACKBONES)}')
        if config.head not in ('direct', 'bins'):
            raise ValueError('head must be direct or bins')
        timm_id, indices, width = BACKBONES[config.backbone]
        self.backbone_id = timm_id
        self.backbone = timm.create_model(timm_id, pretrained=config.pretrained, dynamic_img_size=True,
                                          num_classes=0, **config.backbone_overrides)
        depth = len(self.backbone.blocks)
        self.indices = [min(i, depth - 1) for i in indices] if depth >= 4 else list(range(depth))
        self.patch = self.backbone.patch_embed.patch_size[0]
        if config.grad_checkpointing:
            self.backbone.set_grad_checkpointing(True)
        embed = self.backbone.embed_dim
        width = config.decoder_width or width
        levels = len(self.indices)

        # Reassemble ViT tokens at strides 4, 8, 16, 32 relative to the patch grid (x4, x2, x1, x0.5).
        self.readout = nn.ModuleList(nn.Linear(2 * embed, embed) for _ in range(levels))
        self.reassemble = nn.ModuleList()
        scales = [4, 2, 1, 0.5][-levels:] if levels <= 4 else [1] * levels
        for scale in scales:
            layers = [nn.Conv2d(embed, width, 1)]
            if scale == 4:
                layers.append(nn.ConvTranspose2d(width, width, 4, 4))
            elif scale == 2:
                layers.append(nn.ConvTranspose2d(width, width, 2, 2))
            elif scale == 0.5:
                layers.append(nn.Conv2d(width, width, 3, 2, 1))
            layers.append(nn.Conv2d(width, width, 3, padding=1, bias=False))
            self.reassemble.append(nn.Sequential(*layers))
        self.fusion = nn.ModuleList(FusionBlock(width) for _ in range(levels))

        # Full- and half-resolution RGB skips keep boundaries sharp.
        self.rgb_half = nn.Sequential(conv_block(3, 32, stride=2), conv_block(32, 32))
        self.head_trunk = nn.Sequential(conv_block(width + 32, 128), conv_block(128, 64))
        out_ch = 1 if config.head == 'direct' else config.bins
        self.head_out = nn.Conv2d(64, out_ch, 3, padding=1)
        if config.refiner:
            self.rgb_full = conv_block(3, 16)
            self.feat_reduce = nn.Conv2d(64, 16, 1)
            self.refiner = Refiner(16 + 16, config.refiner_hidden)
        else:
            self.refiner = None
        self.log_min, self.log_max = math.log(config.min_depth), math.log(config.max_depth)
        self.register_buffer('log_bins', torch.linspace(self.log_min, self.log_max, config.bins), persistent=False)
        nn.init.zeros_(self.head_out.weight)
        nn.init.zeros_(self.head_out.bias)  # start at the geometric middle of the range / uniform bins

    # ------------------------------------------------------------------
    def new_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith('backbone.')]

    def backbone_parameters(self):
        return list(self.backbone.parameters())

    def set_backbone_trainable(self, last_blocks: int) -> int:
        """Freeze everything in the backbone except the last ``last_blocks`` blocks (-1 = all). Returns trainable count."""
        blocks = self.backbone.blocks
        n = len(blocks) if last_blocks < 0 else min(last_blocks, len(blocks))
        for p in self.backbone.parameters():
            p.requires_grad_(last_blocks < 0)
        for block in list(blocks)[len(blocks) - n:]:
            for p in block.parameters():
                p.requires_grad_(True)
        if n and hasattr(self.backbone, 'norm'):
            for p in self.backbone.norm.parameters():
                p.requires_grad_(True)
        return sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)

    # ------------------------------------------------------------------
    def encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        trainable = any(p.requires_grad for p in self.backbone.parameters())
        with torch.set_grad_enabled(trainable and torch.is_grad_enabled()):
            feats, prefix = zip(*self.backbone.forward_intermediates(
                x, indices=self.indices, norm=True, output_fmt='NCHW', intermediates_only=True, return_prefix_tokens=True))
        out = []
        for i, (f, cls) in enumerate(zip(feats, prefix)):
            cls = cls[:, 0][:, :, None, None].expand_as(f)
            f = self.readout[i](torch.cat((f, cls), 1).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)  # DPT "project" readout
            out.append(self.reassemble[i](F.gelu(f)))
        return out

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        B, _, H, W = x.shape
        if H % self.patch or W % self.patch:
            raise ValueError(f'input H, W must be multiples of {self.patch}; use predict() for arbitrary sizes')
        levels = self.encode(x)
        path = None
        for i in reversed(range(len(levels))):
            target = levels[i - 1].shape[-2:] if i > 0 else (levels[0].shape[-2] * 2, levels[0].shape[-1] * 2)
            path = self.fusion[i](path, levels[i], target)
        half = (H // 2, W // 2)
        path = F.interpolate(path, half, mode='bilinear', align_corners=False)
        feats = self.head_trunk(torch.cat((path, self.rgb_half(x)), 1))
        logits = F.interpolate(self.head_out(feats).float(), (H, W), mode='bilinear', align_corners=False)
        out: dict[str, torch.Tensor] = {}
        if self.config.head == 'direct':
            coarse = self.log_min + torch.sigmoid(logits) * (self.log_max - self.log_min)
        else:
            weights = torch.softmax(logits, 1)
            out['weights'] = weights
            coarse = (weights * self.log_bins.view(1, -1, 1, 1)).sum(1, keepdim=True)
        out['coarse_log_depth'] = coarse
        shift = torch.zeros_like(coarse)
        if self.refiner is not None:
            mid, half_range = (self.log_max + self.log_min) / 2, (self.log_max - self.log_min) / 2
            f = torch.cat((F.interpolate(self.feat_reduce(feats), (H, W), mode='bilinear', align_corners=False),
                           self.rgb_full(x)), 1)
            shift = self.refiner(((coarse - mid) / half_range).to(f.dtype), x.to(f.dtype), f).float()
        log_depth = (coarse + shift).clamp(self.log_min, self.log_max)
        out['shift'] = shift
        out['log_depth'] = log_depth
        out['depth'] = log_depth.exp()
        return out

    # ------------------------------------------------------------------
    def ratio_response(self, out: dict[str, torch.Tensor], queries: torch.Tensor,
                       pixels: torch.Tensor | None = None) -> torch.Tensor:
        """S(q) for queries (B, Q). With ``pixels`` (B, P) flat indices returns (B, Q, P), else (B, Q, H, W).

        Uses min(q/z, z/q) = exp(-|log q - log z|), which is exact and stable.
        """
        lq = queries.float().clamp_min(1e-6).log()
        if self.config.head == 'direct':
            lz = out['log_depth'].flatten(2)                           # (B,1,N)
            if pixels is not None:
                lz = lz.gather(2, pixels[:, None])
            r = torch.exp(-(lq[:, :, None] - lz).abs())                 # (B,Q,N)
        else:
            w = out['weights'].flatten(2)                              # (B,K,N)
            s = out['shift'].flatten(2)                                # (B,1,N)
            if pixels is not None:
                w = w.gather(2, pixels[:, None].expand(-1, w.shape[1], -1))
                s = s.gather(2, pixels[:, None])
            lz = self.log_bins.view(1, -1, 1) + s                      # (B,K,N)
            r = torch.einsum('bkn,bqkn->bqn', w, torch.exp(-(lq[:, :, None, None] - lz[:, None]).abs()))
        if pixels is None:
            r = r.view(queries.shape[0], queries.shape[1], *out['depth'].shape[-2:])
        return r

    def response_maps(self, out: dict[str, torch.Tensor], queries: torch.Tensor) -> torch.Tensor:
        """Full (B, Q, H, W) responses computed one query at a time to bound memory."""
        return torch.cat([self.ratio_response(out, queries[:, i:i + 1]) for i in range(queries.shape[1])], 1)

    @torch.no_grad()
    def predict(self, rgb01: torch.Tensor, size: tuple[int, int] | None = None) -> torch.Tensor:
        """Metric depth (B, H, W) in meters for RGB in [0, 1] of any size.

        Resizes so the short side is ``size``'s short side (default 336), keeps
        aspect ratio, rounds to multiples of 14, and upsamples back.
        """
        B, _, H, W = rgb01.shape
        if size is None:
            scale = 336 / min(H, W)
            size = (max(14, round(H * scale / 14) * 14), max(14, round(W * scale / 14) * 14))
        x = normalize(F.interpolate(rgb01, size, mode='bilinear', align_corners=False, antialias=True))
        use_bf16 = x.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast('cuda', torch.bfloat16, enabled=use_bf16):
            log_depth = self(x)['log_depth']
        return F.interpolate(log_depth.float(), (H, W), mode='bilinear', align_corners=False).exp()[:, 0]


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone = sum(p.numel() for p in model.backbone.parameters()) if hasattr(model, 'backbone') else 0
    return {'total': total, 'trainable': trainable, 'backbone': backbone, 'new': total - backbone}


def load_inference(path, device: str | torch.device = 'cpu') -> DepthModelV2:
    """Load a portable checkpoint written by ``export.py`` or the trainer's ``best_infer.pt``."""
    blob = torch.load(path, map_location='cpu', weights_only=False)
    config = ModelConfig(**{**blob['model_config'], 'pretrained': False, 'grad_checkpointing': False})
    model = DepthModelV2(config)
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in blob['state_dict'].items()}
    model.load_state_dict(state)
    return model.to(device).eval()


if __name__ == '__main__':
    import sys
    for name in sys.argv[1:] or ['large']:
        m = DepthModelV2(ModelConfig(backbone=name, pretrained=False))
        print(name, count_parameters(m))
