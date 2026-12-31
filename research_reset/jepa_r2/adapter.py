"""Fixed feature conditioning for an encoder comparison, written by GPT-6.3 Astra (OpenCode, 2026-12-27), reviewed before use.
Protocol: campaigns/jepa_mac_20261227/external_adapter_gpt63.md."""

import torch


class Adapter(torch.nn.Module):
    """Keep native cls and grid; expose both spatial and global cues in layers.

    balanced: fixed training-set statistics, with separate local/global scales.
    local:    same calibration, discard the image mean (ablation).
    image:    use only this image's statistics; no calibration needed.
    raw:      bypass all processing.
    """

    floor = 0.05  # in native feature units; cap each inverse scale at 20

    def __init__(self, encoder, mode="image"):
        super().__init__()
        if mode not in ("balanced", "local", "image", "raw"):
            raise ValueError(f"Unknown adapter mode: {mode}")
        self.encoder = encoder
        self.dim, self.patch, self.taps = encoder.dim, encoder.patch, encoder.taps
        self.mode = mode
        self._fitted = False
        if mode in ("balanced", "local"):
            shape = (len(self.taps), self.dim)
            device = next(encoder.parameters(), torch.empty(0)).device
            self.register_buffer("center", torch.zeros(shape, device=device))
            self.register_buffer("local_gain", torch.ones(shape, device=device))
            self.register_buffer("global_gain", torch.ones(shape, device=device))

    @property
    def vit(self):
        return self.encoder.vit

    def get_extra_state(self):
        return {"mode": self.mode, "fitted": self._fitted}

    def set_extra_state(self, state):
        if state["mode"] != self.mode:
            raise ValueError("Checkpoint and adapter modes differ")
        self._fitted = state["fitted"]

    @torch.no_grad()
    def calibrate(self, batches):
        """Fit once on normalised training images (iterable of BCHW tensors).

        Images must be on the encoder device. Keep only per-image means and
        summed spatial variances on CPU; each image gets the same weight.
        """
        if self.mode not in ("balanced", "local") or self._fitted:
            raise RuntimeError("Calibration requires a fresh balanced or local adapter")
        means = []
        spatial = torch.zeros_like(self.center, device="cpu", dtype=torch.float32)
        training = self.encoder.training
        self.encoder.eval()
        try:
            for images in batches:
                layers = self.encoder(images)["layers"]
                batch_means, batch_vars = [], []
                for tokens in layers:
                    x = tokens.float()
                    m = x.mean(dim=1)
                    batch_means.append(m)
                    batch_vars.append((x - m[:, None]).square().mean(1).sum(0))
                means.append(torch.stack(batch_means, dim=1).cpu())
                spatial.add_(torch.stack(batch_vars).cpu())
        finally:
            self.encoder.train(training)

        if not means or sum(len(m) for m in means) < 2:
            raise ValueError("Calibration needs at least two training images")
        means = torch.cat(means, dim=0)  # images x taps x channels
        center = means.mean(0)
        within = spatial / len(means)
        between = (means - center).square().mean(0)
        if not torch.isfinite(torch.stack((center, within, between))).all():
            raise ValueError("Non-finite calibration statistics")
        self.center.copy_(center)
        self.local_gain.copy_(within.clamp_min(self.floor ** 2).rsqrt())
        self.global_gain.copy_(between.clamp_min(self.floor ** 2).rsqrt())
        self._fitted = True
        return self

    def _adapt(self, tokens, i):
        x = tokens.float() if tokens.dtype in (torch.float16, torch.bfloat16) else tokens
        m = x.mean(dim=1, keepdim=True)
        r = x - m
        if self.mode == "image":
            local = r * r.square().mean(1, keepdim=True).clamp_min(self.floor ** 2).rsqrt()
            scene = m * m.square().mean(2, keepdim=True).clamp_min(self.floor ** 2).rsqrt()
        else:
            local = r * self.local_gain[i]
            if self.mode == "local":
                return local.to(tokens.dtype)
            scene = (m - self.center[i]) * self.global_gain[i]
        return ((local + scene) * (2 ** -0.5)).to(tokens.dtype)

    def forward(self, images, patch_mask=None):
        if self.mode in ("balanced", "local") and not self._fitted:
            raise RuntimeError("Calibrate on training images or load a fitted checkpoint first")
        out = self.encoder(images, patch_mask=patch_mask)
        if self.mode == "raw":
            return out
        if len(out["layers"]) != len(self.taps):
            raise ValueError("Encoder returned an unexpected number of taps")
        layers = [self._adapt(x, i) for i, x in enumerate(out["layers"])]
        return {**out, "layers": layers}
