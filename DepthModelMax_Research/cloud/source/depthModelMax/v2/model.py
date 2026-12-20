"""DepthModelMax V2: learned distance-conditioned similarity queries on a DINOv2 backbone.

Primary model (``head='query'``)::

    RGB ──> DINOv2 (run ONCE per image) ──> 4 intermediate layers + class-token readout
        ──> DPT reassemble + fusion ──> half-res trunk (+ RGB skip)          [shared]
        ──> query features F (stride 4) + low-rank basis P + image tokens   [shared]
    q ──> distance encoder e(q) ──> cross-attention to image tokens         [per query, tiny]
        ──> FiLM(F; e) ──> 2 x [depthwise 3x3 + FiLM + pointwise MLP]
        ──> logit + u(q)·P ──> sigmoid ──> S(q, x) ≈ min(q/z, z/q)          [per query, cheap]
    {S(q_i)} ──> differentiable ratio-curve fit (stable softmin, log-depth) ──> recovered depth
        ──> RGB-guided residual refiner (sees fit residual + posterior width) ──> metric depth

Experimental variants (``ModelConfig`` flags; defaults reproduce the historical V2 exactly):

* ``camera_rays`` (RayQuery): camera intrinsics K enter the query decoder. Per pixel, the unit ray
  direction and Fourier features of the ray slopes ((u - cx)/fx, (v - cy)/fy) are added to the
  shared query features at every query-conditioned resolution (so the rank-R basis P(x) and every
  FiLM block see geometry); per image, log focal length and principal point FiLM-modulate each
  query's distance embedding e(q) (the apparent size of a surface at distance q is f L / q pixels).
  ``forward``/``predict`` then require ``camera``; nothing is assumed when it is missing.
* ``spatial_query`` (SpatialQuery): the distance query also conditions coarse (stride 14) and
  mid (stride 7) DPT features with their own FiLM + query blocks, fused top-down into the stride-4
  per-query features; and the fitted log-depth is upsampled to full resolution by a learned convex
  (edge-preserving, RAFT-style) upsampler whose weights come from stride-2 image features, instead
  of bilinearly.
* both (GeoSpatialQuery).

Nothing query-dependent touches the transformer, so any number of distances can
be answered from one backbone pass. ``S`` is never computed from a predicted
depth: the query distance enters the learned computation through the distance
embedding, the FiLM parameters, the attention query, and the low-rank
coefficients.

Ablations kept behind ``ModelConfig.head``:

* ``mixture``: structured response. Per pixel, K learned log-depth centres
  c_k and weights w_k; S(q) = sum_k w_k exp(-|log q - c_k|). Supports any query
  analytically; depth is recovered with the same curve fit as ``query``.
* ``direct`` (the original V2 teacher): one log-depth per pixel; responses are
  computed from it analytically, S(q) = min(q/z, z/q).
* ``bins`` (original V2): 64 fixed log-bins with softmax weights;
  depth = exp(sum_j w_j log z_j).

The ``direct`` and ``bins`` code paths and parameter names are unchanged, so
existing ``teacher_v2`` checkpoints load with ``load_inference``.

Mixture weights and query responses are fitted to single-depth labels. They
are not calibrated probabilities, and their spread has not been shown to be a
measure of uncertainty.

Inputs are RGB in [0, 1], ImageNet-normalized (``normalize``), H and W
multiples of 14. ``predict`` handles arbitrary sizes and resizes to the
training pixel scale (``input_short_side``, the 384 px short side of the
training caches), padding instead of resizing to reach a multiple of 14.
Output depth is metric, in meters.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field, fields

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BACKBONES = {
    # name: (timm id, intermediate block indices, decoder width)
    'small': ('vit_small_patch14_dinov2.lvd142m', (2, 5, 8, 11), 128),
    'base': ('vit_base_patch14_dinov2.lvd142m', (2, 5, 8, 11), 192),
    'large': ('vit_large_patch14_dinov2.lvd142m', (4, 11, 17, 23), 256),
    'giant': ('vit_giant_patch14_dinov2.lvd142m', (9, 19, 29, 39), 384),
}
HEADS = ('query', 'mixture', 'direct', 'bins')
QUERY_HEADS = ('query', 'mixture')      # heads whose depth is recovered from query responses
DECODES = ('refined', 'soft', 'hard', 'hard_refined')
TRUNK_CH = 64                           # half-resolution trunk channels (shared by every head)


@dataclass
class ModelConfig:
    backbone: str = 'large'
    head: str = 'query'             # query | mixture | direct | bins
    bins: int = 64                  # K for the legacy bins head
    min_depth: float = 0.05         # global output range (meters)
    max_depth: float = 300.0
    refiner: bool = True
    refiner_hidden: int = 32
    decoder_width: int | None = None
    grad_checkpointing: bool = False
    pretrained: bool = True
    backbone_overrides: dict = field(default_factory=dict)  # e.g. {'depth': 2} for tests
    # ---- learned query decoder (head='query') ----
    query_stride: int = 4           # similarity maps at 1/2 or 1/4 of the input resolution
    query_channels: int = 96        # per-query feature width C
    query_dim: int = 192            # distance embedding width D
    query_freqs: int = 12           # Fourier frequencies of normalized log q
    query_blocks: int = 2           # FiLM-conditioned depthwise/pointwise blocks per query
    query_rank: int = 16            # rank R of the bilinear term u(q)^T P(x)
    query_attention: bool = True    # query-conditioned cross-attention to image tokens
    query_heads: int = 4
    query_chunk: int = 8            # queries decoded together (bounds activation memory)
    query_checkpoint: bool = True   # recompute per-query activations in backward when training
    # ---- structured mixture head (head='mixture') ----
    mixture_components: int = 16
    # ---- ratio-curve fit (query and mixture heads) ----
    fit_candidates: int = 256       # log-spaced candidate depths z_j
    fit_margin: float = 0.5         # candidates extend this far (log units) beyond the output range
    fit_sigma: float = 0.1          # softmin posterior std (log-depth) used at inference
    fit_window: float = 0.6         # soft average only within this log distance of the best candidate (0 = off)
    fit_refine_steps: int = 3       # Gauss-Newton steps on the exact ratio-curve residual after the softmin (0 = off)
    fit_refine_max_step: float = 0.25   # largest log-depth change per refinement step
    infer_queries: int = 32         # default query count at inference, log-spaced over [min_depth, max_depth]
    refiner_confidence: bool = True # give the refiner the fit residual and posterior width
    aux_direct: bool = False        # auxiliary direct log-depth head (training signal only, never the output)
    # ---- input scale ----
    input_short_side: int = 384     # pixel scale of the training caches; inference resizes to it
    # ---- camera ----
    # None (default, every existing checkpoint): outputs are metric depth for the camera the image came from,
    # with focal length inferred implicitly from content. A number F: the model was trained on depth
    # transformed to a canonical camera with focal F px at the input scale (z_c = z * F / f), and predict()
    # needs the image's focal length to return metric depth. No parameter shapes depend on it.
    canonical_focal: float | None = None
    # ---- experimental decoders (see the module docstring); False reproduces the historical V2 ----
    camera_rays: bool = False       # RayQuery: camera-ray features + camera FiLM of the distance embedding
    ray_freqs: int = 6              # Fourier frequencies of the ray slopes (pi/2 .. 16 pi per unit slope)
    ray_ref_focal: float = 400.0    # log-focal normalisation (px at the input scale; ~ the 384 px training scale)
    spatial_query: bool = False     # SpatialQuery: multiscale query conditioning + convex depth upsampling

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'ModelConfig':
        """Build from a saved config, ignoring unknown keys and defaulting fields older checkpoints lack."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def normalize(rgb01: torch.Tensor) -> torch.Tensor:
    mean = rgb01.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = rgb01.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (rgb01 - mean) / std


def canonical_size(h: int, w: int, short_side: int) -> tuple[int, int]:
    """Image size with the short side at ``short_side``, aspect ratio preserved (no rounding to 14)."""
    scale = short_side / min(h, w)
    return max(1, round(h * scale)), max(1, round(w * scale))


def prepare_input(rgb01: torch.Tensor, short_side: int, multiple: int = 14) -> tuple[torch.Tensor, tuple[int, int]]:
    """Resize RGB in [0,1] to the training pixel scale, normalize, and pad (not resize) to a multiple of 14.

    Training crops are taken from caches whose short side is 384 px without any
    rescaling, so a metric model has learned object sizes at that pixel scale.
    Evaluating at another scale changes the apparent focal length and biases
    metric depth by the same factor. Returns the padded input and the unpadded
    (h, w) to crop outputs back to.
    """
    _, _, H, W = rgb01.shape
    h, w = canonical_size(H, W, short_side)
    x = rgb01.float()
    if (h, w) != (H, W):
        x = F.interpolate(x, (h, w), mode='bilinear', align_corners=False, antialias=(h < H or w < W))
    x = normalize(x)
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode='reflect' if (ph < h and pw < w) else 'replicate')
    return x, (h, w)


def restore_map(t: torch.Tensor, input_hw: tuple[int, int], valid_hw: tuple[int, int],
                out_hw: tuple[int, int]) -> torch.Tensor:
    """Map (B,C,h',w') maps covering the padded input back to (B,C,H,W) at the caller's resolution."""
    t = t.float()
    if t.shape[-2:] != tuple(input_hw):
        t = F.interpolate(t, input_hw, mode='bilinear', align_corners=False)
    t = t[..., :valid_hw[0], :valid_hw[1]]
    if t.shape[-2:] != tuple(out_hw):
        t = F.interpolate(t, out_hw, mode='bilinear', align_corners=False)
    return t


def sample_maps(maps: torch.Tensor, pixels: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Bilinearly sample (B,Q,h,w) maps that cover an (H,W) image at flat full-resolution pixels (B,P) -> (B,Q,P)."""
    H, W = size
    y = torch.div(pixels, W, rounding_mode='floor').float()
    x = (pixels % W).float()
    grid = torch.stack(((x + 0.5) / W * 2 - 1, (y + 0.5) / H * 2 - 1), -1)[:, :, None]   # (B,P,1,2)
    return F.grid_sample(maps.float(), grid.to(maps.device), mode='bilinear', padding_mode='border',
                         align_corners=False)[..., 0]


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
    zero so it initially leaves the coarse prediction unchanged. Extra input
    channels (the query heads' fit confidence) are appended last, so the first
    ``1 + 3 + 32`` input channels match the original V2 refiner's weights.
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


# ----------------------------------------------------------------------------
# Learned query decoder
# ----------------------------------------------------------------------------

class DistanceEncoder(nn.Module):
    """Learnable embedding of a query distance: Fourier features of normalized log q, then an MLP."""

    def __init__(self, dim: int, freqs: int, log_min: float, log_max: float) -> None:
        super().__init__()
        self.mid, self.half = (log_max + log_min) / 2, (log_max - log_min) / 2
        # pi .. 64 pi over the normalized range [-1, 1]: resolves log-distance steps of ~0.1.
        self.register_buffer('omega', math.pi * 2.0 ** torch.linspace(0, 6, freqs), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(1 + 2 * freqs, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, log_q: torch.Tensor) -> torch.Tensor:              # (B,Q) -> (B,Q,D)
        t = ((log_q.float() - self.mid) / self.half)[..., None]
        angle = t * self.omega
        return self.mlp(torch.cat((t, angle.sin(), angle.cos()), -1))


class RayEncoder(nn.Module):
    """Camera geometry as features (RayQuery).

    Per pixel: the unit ray direction d = r / |r| with r = ((u - cx)/fx, (v - cy)/fy, 1) and sin/cos
    Fourier features of the two slopes. Per image: log fx, log fy (relative to ``ref_focal``) and the
    principal point offset from the image centre. Physical motivation: a surface of size L at depth z
    spans f L / z pixels, so metric depth from appearance needs f; the ray direction fixes planar
    structure (a floor h below the camera is at z = h fy / (v - cy)). Without K a model can only learn
    a dataset-average camera, and datasets here differ by up to 1.7x in focal length.
    """

    def __init__(self, out_ch: int, freqs: int, dim: int, ref_focal: float) -> None:
        super().__init__()
        self.register_buffer('omega', (math.pi / 2) * 2.0 ** torch.arange(freqs, dtype=torch.float32), persistent=False)
        self.ref = math.log(ref_focal)
        self.spatial = nn.Sequential(nn.Conv2d(3 + 4 * freqs, out_ch, 1), nn.GELU(), nn.Conv2d(out_ch, out_ch, 1))
        self.glob = nn.Sequential(nn.Linear(4, dim), nn.GELU(), nn.Linear(dim, dim))
        with torch.no_grad():   # a small but real camera effect from the first step; grows as it helps
            self.spatial[-1].weight.mul_(0.1)
            self.spatial[-1].bias.zero_()

    @staticmethod
    def slopes(camera: torch.Tensor, hw: tuple[int, int], input_hw: tuple[int, int]) -> torch.Tensor:
        """(B,4) K in input pixels -> (B,2,h,w) ray slopes at the centres of an (h,w) grid covering the input."""
        h, w = hw
        H, W = input_hw
        dev = camera.device
        u = (torch.arange(w, device=dev, dtype=torch.float32) + 0.5) * (W / w) - 0.5
        v = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) * (H / h) - 0.5
        fx, fy, cx, cy = camera.float().unbind(1)
        x = (u[None, None, :] - cx[:, None, None]) / fx[:, None, None]
        y = (v[None, :, None] - cy[:, None, None]) / fy[:, None, None]
        B = camera.shape[0]
        return torch.stack((x.expand(B, h, w), y.expand(B, h, w)), 1)

    def spatial_features(self, camera: torch.Tensor, hw: tuple[int, int], input_hw: tuple[int, int]) -> torch.Tensor:
        r = self.slopes(camera, hw, input_hw)                                     # (B,2,h,w)
        d = torch.cat((r, torch.ones_like(r[:, :1])), 1)
        d = d / d.norm(dim=1, keepdim=True)
        ang = (r[:, :, None] * self.omega[None, None, :, None, None]).flatten(1, 2)  # (B,2F,h,w)
        return self.spatial(torch.cat((d, ang.sin(), ang.cos()), 1))

    def global_features(self, camera: torch.Tensor, input_hw: tuple[int, int]) -> torch.Tensor:
        H, W = input_hw
        fx, fy, cx, cy = camera.float().unbind(1)
        g = torch.stack((fx.log() - self.ref, fy.log() - self.ref, (cx + 0.5) / W - 0.5, (cy + 0.5) / H - 0.5), 1)
        return self.glob(g)


class ConvexUpsampler(nn.Module):
    """Edge-preserving x4 upsampling of a stride-4 map (SpatialQuery).

    Each output pixel is a convex combination of the 3x3 coarse neighbours (RAFT-style), with weights
    predicted from stride-2 image features (which include the RGB skip). A depth edge between two
    coarse cells is therefore reproduced by choosing one side instead of being blurred across both.
    Zero-initialized weights start as a 3x3 box filter.
    """

    def __init__(self, in_ch: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(conv_block(in_ch, hidden), nn.Conv2d(hidden, 9 * 4, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, coarse: torch.Tensor, feats_half: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        B, _, h, w = coarse.shape
        m = self.net(feats_half).float()                                        # (B,36,H/2,W/2)
        ph, pw = 2 * h - m.shape[-2], 2 * w - m.shape[-1]
        if ph or pw:
            m = F.pad(m, (0, max(0, pw), 0, max(0, ph)), mode='replicate')[..., :2 * h, :2 * w]
        # Half-res pixel (2i+a, 2j+b) predicts, for each of its own 2x2 full-res sub-pixels (c, d), 9 weights.
        # pixel_unshuffle puts (a, b) last: channel = (k * 4 + (2c + d)) * 4 + (2a + b), k = neighbour.
        m = F.pixel_unshuffle(m, 2).view(B, 9, 16, h, w)
        m = torch.softmax(m, 1)                                                 # convex weights over the 9 neighbours
        nb = F.unfold(F.pad(coarse.float(), (1, 1, 1, 1), mode='replicate'), 3).view(B, 9, 1, h, w)
        up = (m * nb).sum(1).view(B, 2, 2, 2, 2, h, w)                          # (B, c, d, a, b, h, w)
        # full-res row = 4i + 2a + c, column = 4j + 2b + d
        up = up.permute(0, 5, 3, 1, 6, 4, 2).reshape(B, 1, 4 * h, 4 * w)
        return up[..., :out_hw[0], :out_hw[1]]


class QueryContext(nn.Module):
    """Each distance query attends over coarse image tokens (image-wide context per query)."""

    def __init__(self, dim: int, token_ch: int, heads: int) -> None:
        super().__init__()
        self.token_proj = nn.Linear(token_ch, dim)
        self.norm_t = nn.LayerNorm(dim)
        self.norm_q = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_m = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def tokens(self, level: torch.Tensor) -> torch.Tensor:              # (B,C,h,w) -> (B,M,D)
        return self.norm_t(self.token_proj(level.flatten(2).transpose(1, 2)))

    def forward(self, e: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        a, _ = self.attn(self.norm_q(e), tokens, tokens, need_weights=False)
        e = e + a
        return e + self.mlp(self.norm_m(e))


class QueryBlock(nn.Module):
    """Query-conditioned spatial block: depthwise 3x3 (neighbourhood context), FiLM by e(q), pointwise MLP."""

    def __init__(self, ch: int, dim: int, dilation: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, groups=ch)
        self.norm = nn.GroupNorm(min(8, ch), ch)
        self.film = nn.Linear(dim, 2 * ch)
        self.pw1 = nn.Conv2d(ch, 2 * ch, 1)
        self.pw2 = nn.Conv2d(2 * ch, ch, 1)
        for layer in (self.film, self.pw2):   # start as identity; gradients still reach both
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:  # h (N,C,y,x), e (N,D)
        g, b = self.film(e).chunk(2, -1)
        y = self.norm(self.dw(h)) * (1 + g[:, :, None, None]) + b[:, :, None, None]
        return h + self.pw2(F.gelu(self.pw1(y)))


class QueryDecoder(nn.Module):
    """S(q, x) for a batch of distance queries from shared features.

    ``shared`` runs once per image; ``forward`` runs per query chunk and holds
    all query-dependent computation. Output logits are (B, Q, h, w) in fp32.
    """

    def __init__(self, in_ch: int, token_ch: int, cfg: ModelConfig, log_min: float, log_max: float) -> None:
        super().__init__()
        C, D, R = cfg.query_channels, cfg.query_dim, cfg.query_rank
        self.chunk = max(1, cfg.query_chunk)
        self.use_checkpoint = cfg.query_checkpoint
        self.inp = nn.Sequential(nn.Conv2d(in_ch, C, 1), nn.GroupNorm(min(8, C), C), nn.GELU(),
                                 nn.Conv2d(C, C, 3, padding=1))
        self.lowrank = nn.Conv2d(C, R, 1)                   # P(x): shared rank-R basis
        self.distance = DistanceEncoder(D, cfg.query_freqs, log_min, log_max)
        self.context = QueryContext(D, token_ch, cfg.query_heads) if cfg.query_attention else None
        self.film0 = nn.Linear(D, 2 * C)
        dilations = (1, 2, 4)
        self.blocks = nn.ModuleList(QueryBlock(C, D, dilations[i % 3]) for i in range(cfg.query_blocks))
        self.out = nn.Conv2d(C, 1, 1)
        self.coef = nn.Linear(D, R + 1)                     # u(q) and a per-query bias
        # RayQuery: camera geometry in the shared features (all scales) and in the distance embedding.
        self.ray = RayEncoder(C, cfg.ray_freqs, D, cfg.ray_ref_focal) if cfg.camera_rays else None
        self.cam_film = nn.Linear(D, 2 * D) if cfg.camera_rays else None
        # SpatialQuery: the query also conditions coarse (stride 14) and mid (stride 7) features, fused top-down.
        self.multiscale = cfg.spatial_query
        if self.multiscale:
            width = cfg.decoder_width or token_ch
            self.inp_c = nn.Sequential(nn.Conv2d(width, C, 1), nn.GroupNorm(min(8, C), C), nn.GELU())
            self.inp_m = nn.Sequential(nn.Conv2d(width, C, 1), nn.GroupNorm(min(8, C), C), nn.GELU())
            self.film_c, self.film_m = nn.Linear(D, 2 * C), nn.Linear(D, 2 * C)
            self.block_c, self.block_m = QueryBlock(C, D, 1), QueryBlock(C, D, 2)
            self.fuse_m, self.fuse_f = nn.Conv2d(C, C, 1), nn.Conv2d(C, C, 1)
        # Initialization: S starts near 0.27 (the typical target level) with a small but real dependence on q,
        # so the very first backward pass reaches the distance encoder. Zero output weights would make S
        # independent of q and block every gradient into the query path until the second step.
        # * film0 at 0.1x default scale: FiLM modulation of a few percent;
        # * out ~ N(0, 0.01): per-query features reach the logit (|logit - bias| ~ 0.1);
        # * coef ~ N(0, 0.01): the rank-R term u(q).P(x) varies directly with e(q) (~0.1 logit);
        # * the residual blocks keep zero film/pw2 (identity at init); they receive gradient through out.
        with torch.no_grad():
            self.film0.weight.mul_(0.1)
            if self.multiscale:
                self.film_c.weight.mul_(0.1)
                self.film_m.weight.mul_(0.1)
        if self.multiscale:      # top-down paths start closed (the decoder starts as the single-scale one) and open
            for layer in (self.fuse_m, self.fuse_f):          # as they help; zero weights still receive gradient
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        if self.cam_film is not None:
            nn.init.zeros_(self.cam_film.weight)
            nn.init.zeros_(self.cam_film.bias)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.constant_(self.out.bias, -1.0)
        nn.init.normal_(self.coef.weight, std=0.01)
        nn.init.zeros_(self.coef.bias)

    def shared(self, feats: torch.Tensor, token_level: torch.Tensor, camera: torch.Tensor | None = None,
               input_hw: tuple[int, int] | None = None, pyramid: tuple[torch.Tensor, torch.Tensor] | None = None) -> dict:
        """Query-independent decoder state: fine features f, basis P, tokens, and (variants) camera / pyramid."""
        f = self.inp(feats)
        st: dict = {}
        if self.ray is not None:
            if camera is None:
                raise ValueError('this model uses camera rays: pass camera=(fx, fy, cx, cy) in input pixels')
            f = f + self.ray.spatial_features(camera, f.shape[-2:], input_hw).to(f.dtype)
            st['cam'] = self.ray.global_features(camera, input_hw)
        if self.multiscale:
            coarse, mid = pyramid
            c, m = self.inp_c(coarse), self.inp_m(mid)
            if self.ray is not None:
                c = c + self.ray.spatial_features(camera, c.shape[-2:], input_hw).to(c.dtype)
                m = m + self.ray.spatial_features(camera, m.shape[-2:], input_hw).to(m.dtype)
            st['coarse'], st['mid'] = c, m
        st.update(qf=f, basis=self.lowrank(f), tokens=self.context.tokens(token_level) if self.context is not None else None)
        return st

    def embed(self, log_q: torch.Tensor, tokens: torch.Tensor | None, cam: torch.Tensor | None = None) -> torch.Tensor:
        e = self.distance(log_q)
        if cam is not None:   # query-aware camera fusion: the camera FiLM-modulates every distance embedding
            g, b = self.cam_film(cam).chunk(2, -1)
            e = e * (1 + g[:, None]) + b[:, None]
        return self.context(e, tokens) if self.context is not None else e

    @staticmethod
    def _film(feat: torch.Tensor, film: nn.Linear, e: torch.Tensor) -> torch.Tensor:
        B, q, _ = e.shape
        C, h, w = feat.shape[1:]
        g, b = film(e).chunk(2, -1)
        return F.gelu(feat[:, None] * (1 + g[..., None, None]) + b[..., None, None]).reshape(B * q, C, h, w)

    def _decode_chunk(self, f: torch.Tensor, basis: torch.Tensor, e: torch.Tensor,
                      coarse: torch.Tensor | None = None, mid: torch.Tensor | None = None) -> torch.Tensor:
        B, q, D = e.shape
        C, h, w = f.shape[1:]
        ef = e.reshape(B * q, D)
        x = self._film(f, self.film0, e)
        if self.multiscale:    # coarse -> mid -> fine, each level conditioned on the query
            xc = self.block_c(self._film(coarse, self.film_c, e), ef)
            xm = self._film(mid, self.film_m, e) + self.fuse_m(F.interpolate(xc, mid.shape[-2:], mode='bilinear', align_corners=False))
            xm = self.block_m(xm, ef)
            x = x + self.fuse_f(F.interpolate(xm, (h, w), mode='bilinear', align_corners=False))
        for block in self.blocks:
            x = block(x, ef)
        logit = self.out(x).view(B, q, h, w).float()
        u = self.coef(e).float()                                                # (B,q,R+1)
        with torch.autocast(logit.device.type, enabled=False):                  # einsum would otherwise run in bf16
            low = torch.einsum('bqr,brhw->bqhw', u[..., :-1], basis.float())
        return logit + low + u[..., -1, None, None]

    def forward(self, f: torch.Tensor, basis: torch.Tensor, tokens: torch.Tensor | None,
                log_q: torch.Tensor, st: dict | None = None) -> torch.Tensor:
        st = st or {}
        e = self.embed(log_q, tokens, st.get('cam'))
        coarse, mid = st.get('coarse'), st.get('mid')
        recompute = self.use_checkpoint and self.training and torch.is_grad_enabled()
        out = []
        for s in range(0, e.shape[1], self.chunk):
            ec = e[:, s:s + self.chunk]
            if recompute:
                out.append(activation_checkpoint(self._decode_chunk, f, basis, ec, coarse, mid, use_reentrant=False))
            else:
                out.append(self._decode_chunk(f, basis, ec, coarse, mid))
        return torch.cat(out, 1)


class MixtureHead(nn.Module):
    """Structured response: per-pixel log-depth mixture with learned centres and weights."""

    def __init__(self, in_ch: int, components: int, log_min: float, log_max: float, hidden: int = 128) -> None:
        super().__init__()
        self.K = components
        self.log_min, self.span = log_min, log_max - log_min
        self.body = nn.Sequential(conv_block(in_ch, hidden), conv_block(hidden, hidden))
        self.out = nn.Conv2d(hidden, 2 * components, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():  # centres start evenly spread over the range, weights uniform
            p = (torch.arange(components) + 0.5) / components
            self.out.bias[:components] = torch.log(p / (1 - p))
            self.out.bias[components:] = 0

    def forward(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c, wl = self.out(self.body(feats)).float().chunk(2, 1)
        return self.log_min + self.span * torch.sigmoid(c), torch.softmax(wl, 1)

    @staticmethod
    def responses(centers: torch.Tensor, weights: torch.Tensor, log_q: torch.Tensor, chunk: int = 8) -> torch.Tensor:
        """S(q) = sum_k w_k exp(-|log q - c_k|): (B,K,h,w) x (B,Q) -> (B,Q,h,w)."""
        out = []
        for s in range(0, log_q.shape[1], chunk):
            lq = log_q[:, s:s + chunk, None, None, None].float()                # (B,q,1,1,1)
            out.append((weights[:, None] * torch.exp(-(lq - centers[:, None]).abs())).sum(2))
        return torch.cat(out, 1)


class CurveFit(nn.Module):
    """Recover log-depth from responses S(q_i) by matching ideal ratio curves.

    For candidates z_j:  E_j = mean_i (S(q_i) - min(q_i/z_j, z_j/q_i))^2, computed
    as mean S^2 - 2 mean S T_j + mean T_j^2 with one (B,K,Q)x(B,Q,N) matmul.

    * hard: argmin_j E_j plus a parabolic sub-candidate refinement (the
      original decoder, on a log grid).
    * soft: w_j = softmax(-(E_j - min E) / T), log z = sum_j w_j log z_j.
      T = 2 a sigma^2 with a = mean_i T_ij*^2, the Gauss-Newton curvature of E
      at the best candidate, so that for a well-fitting curve the weights are
      a Gaussian over log-depth with standard deviation ``sigma``. This makes
      the temperature independent of the number and placement of queries; it
      can neither collapse to a single candidate (sigma is kept >= 1.5 grid
      steps) nor flatten over the whole range (the average is restricted to
      +-``window`` around the best candidate, which also prevents averaging
      two separate minima).
    * refinement (soft only): the softmin mean is biased when queries are
      sparse, because E is asymmetric around its minimum (about 2.6% max
      error with 16 log-spaced ideal queries over 0.1-150 m). ``refine_steps``
      projected Gauss-Newton steps on the exact residual,
      u <- u + sum_i r_i J_i / sum_i J_i^2 with r_i = S_i - exp(-|lq_i - u|),
      J_i = d exp(-|lq_i - u|)/du, each clamped to +-``refine_max_step`` and
      to the output range, converge to the least-squares depth (0.000% interior
      error for 8-64 ideal queries in a pure-Python replica of this code). The
      softmin still chooses the basin, so the steps stay local. Gradients flow
      through every step; at convergence du/dS_i = J_i / sum J^2, the exact
      least-squares sensitivity. The hard fit is left unrefined as the baseline.
    """

    def __init__(self, log_min: float, log_max: float, candidates: int, margin: float,
                 refine_steps: int = 3, refine_max_step: float = 0.25) -> None:
        super().__init__()
        self.register_buffer('grid', torch.linspace(log_min - margin, log_max + margin, candidates), persistent=False)
        self.step = (log_max - log_min + 2 * margin) / (candidates - 1)
        self.log_min, self.log_max = log_min, log_max
        self.refine_steps, self.refine_max_step = refine_steps, refine_max_step

    def refine(self, u: torch.Tensor, S: torch.Tensor, log_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Projected Gauss-Newton on mean_i (S_i - exp(-|lq_i - u|))^2. u (B,n), S (B,Q,n) -> (u, residual)."""
        lq = log_q[:, :, None]
        for _ in range(self.refine_steps):
            d = lq - u[:, None]
            t = torch.exp(-d.abs())
            J = torch.where(d >= 0, t, -t)
            step = ((S - t) * J).sum(1) / J.square().sum(1).clamp_min(1e-6)
            u = (u + step.clamp(-self.refine_max_step, self.refine_max_step)).clamp(self.log_min, self.log_max)
        return u, (S - torch.exp(-(lq - u[:, None]).abs())).square().mean(1)

    def energies(self, S: torch.Tensor, log_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """S (B,Q,N), log_q (B,Q) -> E (B,K,N), mean_i T_ij^2 (B,K)."""
        T = torch.exp(-(log_q.float()[:, :, None] - self.grid).abs())          # (B,Q,K)
        Q = S.shape[1]
        cross = torch.einsum('bqn,bqk->bkn', S, T) / Q
        s2 = S.square().mean(1, keepdim=True)
        t2 = T.square().mean(1)
        return (s2 - 2 * cross + t2[:, :, None]).clamp_min(0), t2

    def forward(self, S: torch.Tensor, log_q: torch.Tensor, sigma: float, window: float = 0.0,
                hard: bool = False, chunk: int = 32768) -> dict[str, torch.Tensor]:
        """S (B,Q,N) in fp32 -> dict of (B,N): 'u' log-depth, 'err' min E, 'std' posterior width, 'neff'."""
        with torch.autocast(S.device.type, enabled=False):  # E differences are ~1e-4: never in bf16
            return self._fit(S.float(), log_q.float(), max(float(sigma), 1.5 * self.step), window, hard, chunk)

    def _fit(self, S, log_q, sigma, window, hard, chunk) -> dict[str, torch.Tensor]:
        res: dict[str, list[torch.Tensor]] = {'u': [], 'err': [], 'std': [], 'neff': []}
        for n0 in range(0, S.shape[-1], chunk):
            E, t2 = self.energies(S[..., n0:n0 + chunk], log_q)
            j = E.detach().argmin(1)                                                # (B,n), no gradient
            e_min = E.gather(1, j[:, None])[:, 0]                                   # residual, differentiable
            if hard:
                K = E.shape[1]
                jm = j.clamp(1, K - 2)
                em, e0, ep = (E.gather(1, (jm + d)[:, None])[:, 0] for d in (-1, 0, 1))
                denom = em - 2 * e0 + ep
                off = torch.where(denom > 1e-12, 0.5 * (em - ep) / denom.clamp_min(1e-12), torch.zeros_like(denom))
                u = self.grid[jm] + off.clamp(-1, 1) * self.step
                std = torch.full_like(u, self.step)
                neff = torch.ones_like(u)
            else:
                a = t2.gather(1, j).clamp_min(1e-4)                                 # (B,n), no gradient
                logits = -(E - e_min.detach()[:, None]) / (2 * a * sigma ** 2)[:, None]
                if window > 0:
                    far = (self.grid[None, :, None] - self.grid[j][:, None, :]).abs() > window
                    logits = logits.masked_fill(far, float('-inf'))
                w = torch.softmax(logits, 1)
                u = (w * self.grid[None, :, None]).sum(1)
                with torch.no_grad():
                    std = (w * (self.grid[None, :, None] - u[:, None]).square()).sum(1).clamp_min(0).sqrt()
                    neff = torch.exp(-(w * w.clamp_min(1e-12).log()).sum(1))
                if self.refine_steps:
                    u, e_min = self.refine(u, S[..., n0:n0 + chunk], log_q)   # residual at the refined depth
            for k, v in (('u', u), ('err', e_min), ('std', std), ('neff', neff)):
                res[k].append(v)
        return {k: torch.cat(v, -1) for k, v in res.items()}


# ----------------------------------------------------------------------------
# Full model
# ----------------------------------------------------------------------------

class DepthModelV2(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        import timm  # imported lazily so data-only tools do not need it

        self.config = config = config or ModelConfig()
        if config.backbone not in BACKBONES:
            raise ValueError(f'backbone must be one of {list(BACKBONES)}')
        if config.head not in HEADS:
            raise ValueError(f'head must be one of {HEADS}')
        if config.query_stride not in (2, 4):
            raise ValueError('query_stride must be 2 or 4')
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
        self.width = width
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
        self.head_trunk = nn.Sequential(conv_block(width + 32, 128), conv_block(128, TRUNK_CH))
        self.log_min, self.log_max = math.log(config.min_depth), math.log(config.max_depth)
        self.register_buffer('log_bins', torch.linspace(self.log_min, self.log_max, config.bins), persistent=False)
        if config.head in ('direct', 'bins'):
            out_ch = 1 if config.head == 'direct' else config.bins
            self.head_out = nn.Conv2d(TRUNK_CH, out_ch, 3, padding=1)
            nn.init.zeros_(self.head_out.weight)
            nn.init.zeros_(self.head_out.bias)  # start at the geometric middle of the range / uniform bins
        query_in = width + TRUNK_CH
        if config.head == 'query':
            self.query = QueryDecoder(query_in, width, config, self.log_min, self.log_max)
        elif config.head == 'mixture':
            self.mixture = MixtureHead(query_in, config.mixture_components, self.log_min, self.log_max)
        if (config.camera_rays or config.spatial_query) and config.head != 'query':
            raise ValueError('camera_rays / spatial_query are variants of the learned query decoder (head="query")')
        if config.spatial_query and config.query_stride != 4:
            raise ValueError('spatial_query upsamples the stride-4 fit x4; it needs query_stride=4')
        self.upsampler = ConvexUpsampler(TRUNK_CH) if config.spatial_query else None
        if config.head in QUERY_HEADS:
            self.fit = CurveFit(self.log_min, self.log_max, config.fit_candidates, config.fit_margin,
                                config.fit_refine_steps, config.fit_refine_max_step)
            if config.aux_direct:
                self.aux_head = nn.Conv2d(TRUNK_CH, 1, 1)
                nn.init.zeros_(self.aux_head.weight)
                nn.init.zeros_(self.aux_head.bias)
        self.confidence_ch = 2 if (config.head in QUERY_HEADS and config.refiner_confidence) else 0
        if config.refiner:
            self.rgb_full = conv_block(3, 16)
            self.feat_reduce = nn.Conv2d(TRUNK_CH, 16, 1)
            self.refiner = Refiner(16 + 16 + self.confidence_ch, config.refiner_hidden)
        else:
            self.refiner = None
        # Softmin width used while training (the trainer anneals it); eval mode uses config.fit_sigma.
        self.fit_sigma_train = config.fit_sigma

    # ------------------------------------------------------------------
    @property
    def is_query_head(self) -> bool:
        return self.config.head in QUERY_HEADS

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

    def current_sigma(self) -> float:
        sigma = self.fit_sigma_train if self.training else self.config.fit_sigma
        return max(float(sigma), 1.5 * self.fit.step) if hasattr(self, 'fit') else float(sigma)

    def default_queries(self, batch: int, count: int | None = None, device=None) -> torch.Tensor:
        """Log-spaced queries over the global output range, (B, Q) meters."""
        count = count or self.config.infer_queries
        q = torch.linspace(self.log_min, self.log_max, count, device=device or self.log_bins.device).exp()
        return q[None].expand(batch, -1)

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

    def shared_features(self, x: torch.Tensor, camera: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Everything computed once per image, independent of any query distance. ``camera`` (B,4) in x's pixels."""
        B, _, H, W = x.shape
        if H % self.patch or W % self.patch:
            raise ValueError(f'input H, W must be multiples of {self.patch}; use predict() for arbitrary sizes')
        levels = self.encode(x)
        path = None
        pyramid = []
        for i in reversed(range(len(levels))):
            target = levels[i - 1].shape[-2:] if i > 0 else (levels[0].shape[-2] * 2, levels[0].shape[-1] * 2)
            path = self.fusion[i](path, levels[i], target)
            pyramid.append(path)                                   # strides 14, 7, 3.5, 1.75 (patch 14)
        path = F.interpolate(path, (H // 2, W // 2), mode='bilinear', align_corners=False)
        feats = self.head_trunk(torch.cat((path, self.rgb_half(x)), 1))
        sh: dict[str, torch.Tensor] = {'feats': feats}
        if self.is_query_head:
            qin = torch.cat((path, feats), 1)
            if self.config.query_stride == 4:
                qin = F.adaptive_avg_pool2d(qin, ((qin.shape[-2] + 1) // 2, (qin.shape[-1] + 1) // 2))
            if self.config.head == 'query':
                pyr = (pyramid[0], pyramid[1]) if self.config.spatial_query and len(pyramid) >= 2 else None
                st = self.query.shared(qin, levels[-1], camera, (H, W), pyr)
                sh['qf'], sh['basis'], sh['tokens'] = st.pop('qf'), st.pop('basis'), st.pop('tokens')
                sh['query_state'] = st
            else:
                sh['centers'], sh['weights'] = self.mixture(qin)
            if self.config.aux_direct:
                aux = self.aux_head(F.adaptive_avg_pool2d(feats, qin.shape[-2:]) if feats.shape[-2:] != qin.shape[-2:] else feats)
                sh['aux_log_depth'] = self.log_min + torch.sigmoid(aux.float()) * (self.log_max - self.log_min)
        return sh

    def query_responses(self, sh: dict[str, torch.Tensor], queries: torch.Tensor) -> torch.Tensor:
        """S(q) maps (B,Q,h,w) in fp32 at the query grid, for queries (B,Q) in meters. No backbone work."""
        log_q = queries.float().clamp_min(1e-4).log()
        if self.config.head == 'query':
            tokens = sh.get('tokens')
            return torch.sigmoid(self.query(sh['qf'], sh['basis'], tokens, log_q, sh.get('query_state')))
        if self.config.head == 'mixture':
            return MixtureHead.responses(sh['centers'], sh['weights'], log_q)
        raise ValueError('query_responses is only defined for the query and mixture heads')

    def recover(self, S: torch.Tensor, queries: torch.Tensor, hard: bool = False,
                sigma: float | None = None) -> dict[str, torch.Tensor]:
        """Curve-fit (B,Q,h,w) responses -> dict of (B,1,h,w) maps: log_depth, err, std, neff."""
        B, _, h, w = S.shape
        fit = self.fit(S.flatten(2), queries.float().clamp_min(1e-4).log(), self.current_sigma() if sigma is None else sigma,
                       self.config.fit_window, hard=hard)
        return {('log_depth' if k == 'u' else k): v.view(B, 1, h, w) for k, v in fit.items()}

    def forward(self, x: torch.Tensor, queries: torch.Tensor | None = None, extra_queries: torch.Tensor | None = None,
                decode: str = 'soft', camera: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """``queries`` (B,Qr) recover depth; ``extra_queries`` (B,Qs) only add response maps (for supervision).

        ``decode`` = 'soft' (differentiable fit) or 'hard' (argmin fit) for the query heads.
        ``camera`` (B,4) = (fx, fy, cx, cy) in pixels of ``x``: required by ``camera_rays`` models, ignored otherwise.
        """
        if self.config.camera_rays and camera is None:
            raise ValueError('this model uses camera rays: pass camera=(fx, fy, cx, cy) in pixels of the input '
                             '(missing-camera policy: no intrinsics are assumed)')
        sh = self.shared_features(x, camera if self.config.camera_rays else None)
        if not self.is_query_head:
            return self._legacy_head(x, sh['feats'])
        B, _, H, W = x.shape
        if queries is None:
            queries = self.default_queries(B, device=x.device)
        queries = queries.to(x.device).float()
        all_q = queries if extra_queries is None else torch.cat((queries, extra_queries.to(queries)), 1)
        S = self.query_responses(sh, all_q)
        fit = self.recover(S[:, :queries.shape[1]], queries, hard=(decode == 'hard'))
        fit_log = fit['log_depth'].clamp(self.log_min, self.log_max)
        if self.upsampler is not None:
            coarse = self.upsampler(fit_log, sh['feats'], (H, W))     # edge-preserving (SpatialQuery)
        else:
            coarse = F.interpolate(fit_log, (H, W), mode='bilinear', align_corners=False)
        out: dict[str, torch.Tensor] = {'S': S, 'queries': all_q, 'num_recovery': int(queries.shape[1]),
                                        'fit_log_depth': fit_log, 'coarse_log_depth': coarse,
                                        'fit_err': fit['err'], 'fit_std': fit['std'], 'fit_neff': fit['neff']}
        for key in ('centers', 'weights', 'aux_log_depth'):
            if key in sh:
                out[key] = sh[key]
        conf = None
        if self.confidence_ch:
            err = ((torch.log10(fit['err'].detach() + 1e-5) + 2.5) / 2.5).clamp(-2, 2)
            std = (fit['std'].detach() / 0.25 - 1).clamp(-2, 2)
            conf = F.interpolate(torch.cat((err, std), 1), (H, W), mode='bilinear', align_corners=False)
        return self._refine(x, sh['feats'], coarse, out, conf)

    def _legacy_head(self, x: torch.Tensor, feats: torch.Tensor) -> dict[str, torch.Tensor]:
        """Original V2 direct / bins heads (unchanged numerics)."""
        H, W = x.shape[-2:]
        logits = F.interpolate(self.head_out(feats).float(), (H, W), mode='bilinear', align_corners=False)
        out: dict[str, torch.Tensor] = {}
        if self.config.head == 'direct':
            coarse = self.log_min + torch.sigmoid(logits) * (self.log_max - self.log_min)
        else:
            weights = torch.softmax(logits, 1)
            out['weights'] = weights
            coarse = (weights * self.log_bins.view(1, -1, 1, 1)).sum(1, keepdim=True)
        out['coarse_log_depth'] = coarse
        return self._refine(x, feats, coarse, out, None)

    def _refine(self, x, feats, coarse, out, conf) -> dict[str, torch.Tensor]:
        H, W = x.shape[-2:]
        shift = torch.zeros_like(coarse)
        if self.refiner is not None:
            mid, half_range = (self.log_max + self.log_min) / 2, (self.log_max - self.log_min) / 2
            f = torch.cat((F.interpolate(self.feat_reduce(feats), (H, W), mode='bilinear', align_corners=False),
                           self.rgb_full(x)), 1)
            if conf is not None:
                f = torch.cat((f, conf.to(f.dtype)), 1)
            shift = self.refiner(((coarse - mid) / half_range).to(f.dtype), x.to(f.dtype), f).float()
        log_depth = (coarse + shift).clamp(self.log_min, self.log_max)
        out['shift'] = shift
        out['log_depth'] = log_depth
        out['depth'] = log_depth.exp()
        return out

    # ------------------------------------------------------------------
    def ratio_response(self, out: dict[str, torch.Tensor], queries: torch.Tensor,
                       pixels: torch.Tensor | None = None) -> torch.Tensor:
        """Analytic S(q) of the legacy heads for queries (B, Q). With ``pixels`` (B, P) returns (B, Q, P), else (B, Q, H, W).

        Uses min(q/z, z/q) = exp(-|log q - log z|), which is exact and stable.
        For the query heads use ``out['S']`` (learned) or ``query_responses``.
        """
        if self.is_query_head:
            raise ValueError('the query heads predict S directly; use out["S"] / query_responses()')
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
        """Full-resolution (B, Q, H, W) responses for any head, one query at a time to bound memory."""
        if self.is_query_head:
            S = out['S'] if out['S'].shape[1] == queries.shape[1] else None
            if S is None:
                raise ValueError('pass the same queries used in forward(), or call query_responses()')
            return F.interpolate(S, out['depth'].shape[-2:], mode='bilinear', align_corners=False)
        return torch.cat([self.ratio_response(out, queries[:, i:i + 1]) for i in range(queries.shape[1])], 1)

    def camera_scale(self, focal: float | torch.Tensor | None, image_hw: tuple[int, int],
                     input_hw: tuple[int, int]) -> float | torch.Tensor:
        """Factor from canonical-camera depth to metric depth (1.0 for models without ``canonical_focal``).

        ``focal`` is the horizontal focal length in pixels of the image as
        passed in (size ``image_hw``); the model saw it resized to ``input_hw``.
        """
        F_c = self.config.canonical_focal
        if not F_c:
            return 1.0
        if focal is None:
            raise ValueError(f'this checkpoint predicts depth for a canonical camera (focal {F_c} px); pass focal= '
                             '(horizontal focal length in pixels of the input image) to get metric depth')
        f_in = focal * (input_hw[1] / image_hw[1])
        if isinstance(f_in, torch.Tensor):
            f_in = f_in.float().view(-1, *([1] * 2))
        return f_in / F_c

    @torch.no_grad()
    def predict(self, rgb01: torch.Tensor, decode: str = 'refined', queries: torch.Tensor | None = None,
                short_side: int | None = None, return_all: bool = False, full_maps: bool = False,
                focal: float | torch.Tensor | None = None, camera=None):
        """Metric depth (B, H, W) in meters for RGB in [0, 1] of any size.

        Resizes to the training pixel scale (short side ``input_short_side``),
        pads to a multiple of 14, and maps outputs back to (H, W).
        ``decode``: refined (default) | soft (curve fit, no refiner) | hard (argmin fit, no refiner)
        | hard_refined. With ``return_all`` returns a dict with every decode the head supports,
        and the response maps ``S`` (query grid) / ``S_full`` (input resolution, if ``full_maps``).
        ``focal`` (pixels, for the image as given) is required only by models trained with
        ``canonical_focal``; ``queries`` are then canonical-camera distances and the returned
        ``queries`` are converted to metric meters (responses are ratios, so ``S`` is unchanged).
        ``camera`` = (fx, fy, cx, cy) in pixels of the image as given ((4,) or (B,4)): required by
        ``camera_rays`` models; it is transformed exactly to the resized model input.
        """
        if decode not in DECODES:
            raise ValueError(f'decode must be one of {DECODES}')
        B, _, H, W = rgb01.shape
        x, valid = prepare_input(rgb01, short_side or self.config.input_short_side, self.patch)
        K = self.input_camera(camera, B, (H, W), valid, x.device)
        cam = self.camera_scale(focal, (H, W), valid)
        if not isinstance(cam, float) or cam != 1.0:
            res = self._predict(rgb01, x, valid, decode, queries, return_all, full_maps, K)
            if not return_all:
                return res * cam
            for k in ('depth', 'fit_depth', 'hard_depth'):
                if k in res:
                    res[k] = res[k] * cam
            if 'queries' in res:
                res['queries'] = res['queries'] * (cam.view(-1, 1) if isinstance(cam, torch.Tensor) else cam)
            return res
        return self._predict(rgb01, x, valid, decode, queries, return_all, full_maps, K)

    def input_camera(self, camera, batch: int, image_hw: tuple[int, int], input_hw: tuple[int, int], device):
        """K of the image as given -> K of the resized model input (padding is bottom/right: no shift)."""
        if not self.config.camera_rays:
            return None
        if camera is None:
            raise ValueError('this checkpoint uses camera rays: pass camera=(fx, fy, cx, cy) of the input image in pixels '
                             '(no intrinsics are assumed when they are missing)')
        K = torch.as_tensor(camera, dtype=torch.float32, device=device)
        K = K.view(1, 4).expand(batch, 4) if K.dim() == 1 else K
        sx, sy = input_hw[1] / image_hw[1], input_hw[0] / image_hw[0]
        return torch.stack((K[:, 0] * sx, K[:, 1] * sy, sx * (K[:, 2] + 0.5) - 0.5, sy * (K[:, 3] + 0.5) - 0.5), 1)

    def _predict(self, rgb01, x, valid, decode, queries, return_all, full_maps, K=None):
        B, _, H, W = rgb01.shape
        if queries is not None and queries.dim() == 1:
            queries = queries[None].expand(B, -1)
        use_bf16 = x.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast('cuda', torch.bfloat16, enabled=use_bf16):
            if self.is_query_head:
                out = self(x, queries=queries, decode='hard' if decode == 'hard_refined' else 'soft', camera=K)
            else:
                out = self(x)
        back = lambda t: restore_map(t, x.shape[-2:], valid, (H, W))[:, 0].exp()
        if not return_all:
            key = 'coarse_log_depth' if decode in ('soft', 'hard') else 'log_depth'
            if decode == 'hard' and self.is_query_head:
                q = out['queries'][:, :int(out['num_recovery'])]
                return back(self.recover(out['S'][:, :q.shape[1]], q, hard=True)['log_depth'].clamp(self.log_min, self.log_max))
            return back(out[key])
        res = {'depth': back(out['log_depth']), 'fit_depth': back(out['coarse_log_depth'])}
        if self.is_query_head:
            q = out['queries'][:, :int(out['num_recovery'])]
            hard = self.recover(out['S'][:, :q.shape[1]], q, hard=True)['log_depth'].clamp(self.log_min, self.log_max)
            res.update(hard_depth=back(hard), S=out['S'], queries=q, fit_err=out['fit_err'], fit_std=out['fit_std'])
            if full_maps:
                res['S_full'] = restore_map(out['S'], x.shape[-2:], valid, (H, W))
        elif full_maps and queries is not None:
            res['S_full'] = restore_map(self.response_maps(out, queries.to(x.device)), x.shape[-2:], valid, (H, W))
        return res


# ----------------------------------------------------------------------------
# Parameters, loading, and initialization from older checkpoints
# ----------------------------------------------------------------------------

PARAM_GROUPS = (('backbone', 'backbone.'), ('dpt_decoder', ('readout.', 'reassemble.', 'fusion.')),
                ('trunk', ('rgb_half.', 'head_trunk.')), ('camera_rays', ('query.ray.', 'query.cam_film.')),
                ('query_multiscale', ('query.inp_c.', 'query.inp_m.', 'query.film_c.', 'query.film_m.', 'query.block_c.',
                                      'query.block_m.', 'query.fuse_m.', 'query.fuse_f.')),
                ('convex_upsampler', 'upsampler.'), ('query_decoder', 'query.'), ('mixture_head', 'mixture.'),
                ('legacy_head', 'head_out.'), ('aux_head', 'aux_head.'), ('refiner', ('rgb_full.', 'feat_reduce.', 'refiner.')))


def _group_of(name: str) -> str:
    for group, prefix in PARAM_GROUPS:
        if name.startswith(prefix):
            return group
    return 'other'


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone = sum(p.numel() for p in model.backbone.parameters()) if hasattr(model, 'backbone') else 0
    groups: dict[str, int] = {}
    for n, p in model.named_parameters():
        groups[_group_of(n)] = groups.get(_group_of(n), 0) + p.numel()
    return {'total': total, 'trainable': trainable, 'backbone': backbone, 'new': total - backbone,
            **{f'group_{k}': v for k, v in groups.items()}}


def load_inference(path, device: str | torch.device = 'cpu') -> DepthModelV2:
    """Load a portable checkpoint written by ``export.py`` or the trainer's ``best_infer.pt``."""
    blob = torch.load(path, map_location='cpu', weights_only=False)
    config = ModelConfig.from_dict({**blob['model_config'], 'pretrained': False, 'grad_checkpointing': False})
    model = DepthModelV2(config)
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in blob['state_dict'].items()}
    model.load_state_dict(state)
    return model.to(device).eval()


def _checkpoint_state(blob: dict) -> dict[str, torch.Tensor]:
    state = blob.get('model') if isinstance(blob.get('model'), dict) else blob.get('state_dict')
    if not isinstance(state, dict):
        raise ValueError('checkpoint has neither "model" (full training state) nor "state_dict" (inference export)')
    clean = {}
    for k, v in state.items():
        k = re.sub(r'^(module\.|_orig_mod\.)+', '', k)
        clean[k] = v
    return clean


@torch.no_grad()
def init_from_checkpoint(model: DepthModelV2, path, exclude: list[str] | tuple[str, ...] = (),
                         log=print) -> dict:
    """Initialize ``model`` from an older V2 checkpoint, reusing only compatible tensors.

    The checkpoint is only read. Rules:
    * same name and shape -> copied ("reused");
    * a conv weight whose input-channel count grew (the refiner's first layer
      gains the fit-confidence channels, appended last) -> old channels copied,
      new channels zero ("extended"), so the layer computes what it did before;
    * anything else keeps its fresh initialization ("new");
    * names matching an ``exclude`` regex are never copied.
    The optimizer state, schedule, and step are never taken from it: the
    architecture changed, so a new run starts its own optimizer.
    """
    blob = torch.load(path, map_location='cpu', weights_only=False)
    src = _checkpoint_state(blob)
    src_cfg = blob.get('model_config', {}) or {}
    own = model.state_dict()
    reused, extended, mismatched, fresh, excluded = [], [], [], [], []
    for name, cur in own.items():
        if any(re.search(p, name) for p in exclude):
            excluded.append(name)
            continue
        old = src.get(name)
        if old is None:
            fresh.append(name)
        elif old.shape == cur.shape:
            own[name] = old.to(cur.dtype)
            reused.append(name)
        elif (old.ndim == cur.ndim == 4 and old.shape[0] == cur.shape[0] and old.shape[2:] == cur.shape[2:]
              and old.shape[1] < cur.shape[1]):
            new = torch.zeros_like(cur)
            new[:, :old.shape[1]] = old.to(cur.dtype)
            own[name] = new
            extended.append(f'{name} {tuple(old.shape)} -> {tuple(cur.shape)}')
        else:
            mismatched.append(f'{name} {tuple(old.shape)} vs {tuple(cur.shape)}')
    model.load_state_dict(own)
    unused = sorted(k for k in src if k not in own)

    def by_group(names):
        counts: dict[str, list[int]] = {}
        for n in names:
            n = n.split(' ')[0]
            g = counts.setdefault(_group_of(n), [0, 0])
            g[0] += 1
            g[1] += own[n].numel() if n in own else src[n].numel()
        return {k: {'tensors': c, 'elements': e} for k, (c, e) in sorted(counts.items())}

    report = {'source': str(path), 'source_format': blob.get('format'), 'source_step': blob.get('step'),
              'source_head': src_cfg.get('head'), 'source_backbone': src_cfg.get('backbone'),
              'target_head': model.config.head, 'target_backbone': model.config.backbone,
              'reused': by_group(reused), 'extended': extended, 'shape_mismatch': mismatched,
              'new': by_group(fresh), 'excluded': by_group(excluded), 'unused_in_checkpoint': unused,
              'reused_names': reused, 'new_names': fresh,
              'optimizer_state': 'not loaded (architecture changed; a new optimizer starts from step 0)'}
    if src_cfg.get('backbone') and src_cfg.get('backbone') != model.config.backbone:
        log(f'init: WARNING checkpoint backbone {src_cfg.get("backbone")} != model backbone {model.config.backbone}')
    log(f'init from {path} (format {report["source_format"]}, step {report["source_step"]}, '
        f'head {report["source_head"]} -> {report["target_head"]})')
    for g, v in report['reused'].items():
        log(f'  reused   {g:14s} {v["tensors"]:5d} tensors {v["elements"]:>13,} values')
    for e in extended:
        log(f'  extended {e} (old input channels copied, new channels zero)')
    for g, v in report['new'].items():
        log(f'  new      {g:14s} {v["tensors"]:5d} tensors {v["elements"]:>13,} values (fresh init)')
    for g, v in report['excluded'].items():
        log(f'  excluded {g:14s} {v["tensors"]:5d} tensors (by --init-exclude)')
    for m in mismatched:
        log(f'  shape mismatch, fresh init: {m}')
    if unused:
        log(f'  unused checkpoint tensors ({len(unused)}): {", ".join(unused[:12])}{" ..." if len(unused) > 12 else ""}')
    log('  optimizer state: not loaded (architecture changed)')
    return report


if __name__ == '__main__':
    import sys
    for name in sys.argv[1:] or ['large']:
        for head in HEADS:
            m = DepthModelV2(ModelConfig(backbone=name, head=head, pretrained=False))
            print(name, head, count_parameters(m))
