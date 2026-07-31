"""
depth_net.py
============

PyTorch implementation of the two-frame, motion-parallax depth estimation
architecture described in the design doc:

    Stage 1: Shallow CNN feature extractor      (siamese, RGB -> 64ch features)
    Stage 2: Cost volume (cross-correlation)      (F1, F2 -> 81ch correlation map)
    Stage 3: Encoder-Decoder CNN                  ([cost volume, F1, F2] -> latent)
    Stage 4: Depth probability head               (latent -> softmax over N depth bins => M(f,d))
    Stage 5: Expected-value depth regression      (M(f,d) -> single depth map)

NOTE ON A SPEC DISCREPANCY (flagged, not silently resolved):
The original written stage breakdown (doc 1) concatenates only [cost_volume, F1]
into the encoder-decoder (81 + 64 = 145 channels). The later plain-English
description explicitly says the encoder-decoder receives the cost volume, F1,
*and* F2 (81 + 64 + 64 = 209 channels). This implementation follows the more
recent, more explicit description (F1 and F2 both included) because giving the
decoder direct access to F2 -- not just the correlation summary -- is also
what comparable optical-flow/depth architectures (PWC-Net, RAFT) do, and it
gives the network strictly more information to work with. This is switchable
via `use_f2_in_decoder=False` if you want to match the original 145-channel doc.

BUGS THAT WERE PRESENT IN A NAIVE TRANSLATION OF THE SPEC AND WERE FIXED HERE:
1. Un-normalized correlation. A raw dot product between two 64-dim feature
   vectors grows in expectation with the number of channels, which destabilizes
   training (large/inconsistent logit magnitudes going into the encoder-decoder).
   Fixed by dividing by sqrt(C) (standard scaled dot-product, as in attention).
2. Spatial-size mismatches in the U-Net decoder. If H or W isn't divisible by 8
   (2^3 downsampling stages), the decoder's upsampled tensors won't line up
   with the encoder's skip connections and torch.cat will throw a shape error
   (or silently misalign features if you center-crop carelessly). Fixed by
   padding the input to the nearest multiple of 8 before the forward pass and
   cropping the output back to the original H, W.
3. Softmax axis. It's easy to accidentally softmax over the spatial dims
   instead of the bin dimension. Explicitly softmax over dim=1 (channels/bins).
4. Depth bin buffers not moving with .to(device). Bin centers are registered
   as buffers (not plain tensors) so `.to(device)` / `.cuda()` moves them
   automatically along with the rest of the model.
5. Weight sharing for the two-frame feature extractor. A "siamese" network
   means the *same* weights are applied to both frames -- implemented by
   calling one shared nn.Module instance twice, not two separate modules.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Stage 1: Shallow feature extractor (siamese -- shared weights across frames)
# ---------------------------------------------------------------------------
class FeatureExtractor(nn.Module):
    """
    INPUT:  (B, 3, H, W) raw RGB frame
    OUTPUT: (B, feat_channels, H, W) geometric feature map (color discarded)

    Kept deliberately shallow per the spec ("Shallow CNN") -- a handful of
    conv/ReLU blocks, no downsampling, so the cost volume in Stage 2 operates
    at full input resolution.
    """

    def __init__(self, in_channels: int = 3, feat_channels: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, feat_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(feat_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Stage 2: Cost volume via local cross-correlation
# ---------------------------------------------------------------------------
class CostVolume(nn.Module):
    """
    INPUT:  F1, F2 each (B, C, H, W)
    OUTPUT: (B, (2*max_disp+1)^2, H, W)

    For every pixel in F1, computes a scaled dot product against every pixel
    in F2 within a (2*max_disp+1) x (2*max_disp+1) local search window.
    max_disp=4 -> 9x9=81 window, matching the spec's "9-by-9" example.
    """

    def __init__(self, max_disp: int = 4):
        super().__init__()
        self.max_disp = max_disp

    def forward(self, F1: torch.Tensor, F2: torch.Tensor) -> torch.Tensor:
        B, C, H, W = F1.shape
        d = self.max_disp
        F2_padded = F.pad(F2, [d, d, d, d])  # pad left, right, top, bottom

        scale = C ** 0.5  # scaled dot product for numerical stability (bug fix #1)
        scores = []
        for dy in range(-d, d + 1):
            for dx in range(-d, d + 1):
                # Slice out the shifted window from the padded F2.
                F2_shifted = F2_padded[:, :, d + dy: d + dy + H, d + dx: d + dx + W]
                corr = (F1 * F2_shifted).sum(dim=1, keepdim=True) / scale
                scores.append(corr)
        return torch.cat(scores, dim=1)  # (B, (2d+1)^2, H, W)

    @property
    def num_channels(self) -> int:
        return (2 * self.max_disp + 1) ** 2


# ---------------------------------------------------------------------------
# Stage 3: Encoder-Decoder CNN (U-Net style, with skip connections)
# ---------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EncoderDecoder(nn.Module):
    """
    INPUT:  concatenated tensor (B, in_channels, H, W)
            [cost_volume (+F1) (+F2)] per the spec
    OUTPUT: (B, out_channels, H, W) latent representation, same spatial size
            as the input (guaranteed via skip connections + matching up/down
            sampling counts; caller is responsible for padding H, W to a
            multiple of 8 beforehand -- see TwoFrameDepthNet).
    """

    def __init__(self, in_channels: int, out_channels: int = 64, base_ch: int = 64):
        super().__init__()
        # Encoder
        self.enc1 = ConvBlock(in_channels, base_ch)          # full res
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1)
        self.enc2 = ConvBlock(base_ch * 2, base_ch * 2)        # /2
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 4, 3, stride=2, padding=1)
        self.enc3 = ConvBlock(base_ch * 4, base_ch * 4)        # /4
        self.down3 = nn.Conv2d(base_ch * 4, base_ch * 4, 3, stride=2, padding=1)
        self.bottleneck = ConvBlock(base_ch * 4, base_ch * 4)  # /8 (big picture)

        # Decoder
        self.up3 = nn.ConvTranspose2d(base_ch * 4, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_ch * 4 + base_ch * 4, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_ch * 2 + base_ch * 2, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_ch + base_ch, base_ch)

        self.out_proj = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)                 # (B, base_ch,   H,   W)
        s2 = self.enc2(self.down1(s1))    # (B, base_ch*2, H/2, W/2)
        s3 = self.enc3(self.down2(s2))    # (B, base_ch*4, H/4, W/4)
        bottleneck = self.bottleneck(self.down3(s3))  # (B, base_ch*4, H/8, W/8)

        d3 = self.up3(bottleneck)
        d3 = self.dec3(torch.cat([d3, s3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, s2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, s1], dim=1))

        return self.out_proj(d1)


# ---------------------------------------------------------------------------
# Stage 4 + 5: Depth probability head + expected-value regression
# ---------------------------------------------------------------------------
class DepthProbabilityHead(nn.Module):
    """
    INPUT:  latent (B, in_channels, H, W)
    OUTPUT: logits (B, N, H, W), probs M(f,d) (B, N, H, W) [softmax over bins]

    `spacing` controls how the N depth bins are laid out between min_depth and
    max_depth:
      - "linear": uniform spacing.
      - "log":    finer bins near the camera, coarser far away (this is the
                  standard choice in depth-estimation literature, e.g. DORN,
                  because relative depth error, not absolute error, is what
                  matters perceptually and for parallax sensitivity).
    """

    def __init__(
        self,
        in_channels: int,
        num_bins: int = 64,
        min_depth: float = 0.5,
        max_depth: float = 64.0,
        spacing: str = "log",
    ):
        super().__init__()
        self.num_bins = num_bins
        self.head = nn.Conv2d(in_channels, num_bins, kernel_size=3, padding=1)

        if spacing == "linear":
            centers = torch.linspace(min_depth, max_depth, num_bins)
        elif spacing == "log":
            centers = torch.exp(
                torch.linspace(torch.log(torch.tensor(min_depth)),
                                torch.log(torch.tensor(max_depth)),
                                num_bins)
            )
        else:
            raise ValueError(f"Unknown spacing mode: {spacing}")

        # Registered as a buffer (bug fix #4): moves with .to(device)/.cuda(),
        # gets saved/loaded with state_dict, but is NOT a trainable parameter.
        self.register_buffer("bin_centers", centers)

    def forward(self, latent: torch.Tensor):
        logits = self.head(latent)                # (B, N, H, W)
        probs = F.softmax(logits, dim=1)           # softmax over BIN dim (bug fix #3)
        return logits, probs

    def expected_depth(self, probs: torch.Tensor) -> torch.Tensor:
        # (1, N, 1, 1) broadcast against (B, N, H, W), weighted sum over bins.
        centers = self.bin_centers.view(1, -1, 1, 1)
        depth = (probs * centers).sum(dim=1, keepdim=True)  # (B, 1, H, W)
        return depth


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
class TwoFrameDepthNet(nn.Module):
    """
    Wires stages 1-5 together end to end.

    forward(frame_i, frame_j) -> dict with:
        "logits":       (B, N, H, W)  raw depth-bin logits
        "probs":        (B, N, H, W)  M(f, d) -- softmax probability matrix
        "depth":        (B, 1, H, W)  expected-value depth map
        "feat_i", "feat_j": intermediate feature maps (useful for debugging /
                             visualizing what stage 1 actually learned)
    """

    def __init__(
        self,
        feat_channels: int = 64,
        max_disp: int = 4,
        num_bins: int = 64,
        min_depth: float = 0.5,
        max_depth: float = 64.0,
        bin_spacing: str = "log",
        use_f2_in_decoder: bool = True,
        decoder_base_ch: int = 64,
    ):
        super().__init__()
        self.use_f2_in_decoder = use_f2_in_decoder

        self.feature_extractor = FeatureExtractor(in_channels=3, feat_channels=feat_channels)
        self.cost_volume = CostVolume(max_disp=max_disp)

        decoder_in_ch = self.cost_volume.num_channels + feat_channels
        if use_f2_in_decoder:
            decoder_in_ch += feat_channels

        self.encoder_decoder = EncoderDecoder(
            in_channels=decoder_in_ch, out_channels=feat_channels, base_ch=decoder_base_ch
        )
        self.depth_head = DepthProbabilityHead(
            in_channels=feat_channels,
            num_bins=num_bins,
            min_depth=min_depth,
            max_depth=max_depth,
            spacing=bin_spacing,
        )

        # U-Net has 3 downsampling stages -> spatial dims must be divisible by 8.
        self._size_divisor = 8

    def _pad_to_divisor(self, x: torch.Tensor):
        """Bug fix #2: pad H, W up to a multiple of 8 so encoder/decoder skip
        connections always line up exactly; remember the padding to crop it
        back off the output afterwards."""
        H, W = x.shape[-2:]
        pad_h = (self._size_divisor - H % self._size_divisor) % self._size_divisor
        pad_w = (self._size_divisor - W % self._size_divisor) % self._size_divisor
        # pad on the bottom/right only, so top-left pixel coordinates are unchanged
        x_padded = F.pad(x, [0, pad_w, 0, pad_h], mode="replicate")
        return x_padded, (H, W)

    def forward(self, frame_i: torch.Tensor, frame_j: torch.Tensor) -> dict:
        assert frame_i.shape == frame_j.shape, "frame_i and frame_j must have the same shape"

        frame_i_p, orig_size = self._pad_to_divisor(frame_i)
        frame_j_p, _ = self._pad_to_divisor(frame_j)

        # Stage 1 -- siamese: SAME feature_extractor instance called on both
        # frames, i.e. weight-shared (bug fix #5), not two separate networks.
        F1 = self.feature_extractor(frame_i_p)
        F2 = self.feature_extractor(frame_j_p)

        # Stage 2
        cost_vol = self.cost_volume(F1, F2)

        # Stage 3
        if self.use_f2_in_decoder:
            decoder_input = torch.cat([cost_vol, F1, F2], dim=1)
        else:
            decoder_input = torch.cat([cost_vol, F1], dim=1)
        latent = self.encoder_decoder(decoder_input)

        # Stage 4
        logits, probs = self.depth_head(latent)

        # Stage 5
        depth = self.depth_head.expected_depth(probs)

        # Crop back to the original, un-padded resolution.
        H, W = orig_size
        logits = logits[..., :H, :W]
        probs = probs[..., :H, :W]
        depth = depth[..., :H, :W]
        F1 = F1[..., :H, :W]
        F2 = F2[..., :H, :W]

        return {
            "logits": logits,
            "probs": probs,
            "depth": depth,
            "feat_i": F1,
            "feat_j": F2,
        }


if __name__ == "__main__":
    # Minimal self-test: shape check + gradient flow check.
    torch.manual_seed(0)
    model = TwoFrameDepthNet(num_bins=32)
    B, H, W = 2, 67, 91  # deliberately NOT divisible by 8, to exercise bug fix #2
    fi = torch.rand(B, 3, H, W)
    fj = torch.rand(B, 3, H, W)

    out = model(fi, fj)
    for k, v in out.items():
        print(f"{k:10s} -> {tuple(v.shape)}")

    assert out["depth"].shape == (B, 1, H, W)
    assert out["probs"].shape == (B, 32, H, W)
    assert torch.allclose(out["probs"].sum(dim=1), torch.ones(B, H, W), atol=1e-4), \
        "Softmax probabilities must sum to 1 across bins"

    loss = out["depth"].mean()
    loss.backward()
    n_grad = sum(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    n_total = sum(1 for _ in model.parameters())
    print(f"Params receiving gradient: {n_grad}/{n_total}")
    print("Self-test passed.")
