"""Scale-head transplant on the MoGe-2 copy's frozen network (brief B phase 3; PREREG stage 24).

The copy predicts its metric scale from the class token with a 3-layer MLP.  Our model reads a scene head on [class token, mean of the patch tokens] and expresses depth in
Depth Pro's canonical form.  Here a trained copy (seed 0 of the rooms recipe) is frozen entirely, apart from a new scale head, so that one shape prediction meets different
ways of finding the scale; the head is trained on the usual photos with the copy's own scale loss only (the other terms have no trainable input).

    scalehead_cls_blur       the copy's own head (same layers and input, class token), retrained from random weights: the control that tells whether retraining recovers the original
    scalehead_pool_blur      LayerNorm + MLP on [class token, mean of the last block's patch tokens] (768 inputs), as our scene head reads its tokens
    scalehead_pool_k_blur    as pool, plus log(fx / width) of the true camera and a flag, the camera hidden from half of the training photos; at test the flag is 1 only when K is given

    python -m research_reset.match.remote.scalehead --make        # write scalehead_trunks/copy_full.pt from the copy's last checkpoint (everything but its scale head)
    python -m research_reset.match.remote.scalehead --run NAME --model scalehead_pool_blur --encoder scalehead_trunks/copy_full.pt \\
        --sources arkit,hypersim --steps 1500 --seed 0 --still 0.5                               # train.py's own arguments
"""
from __future__ import annotations

import hashlib
import sys

import torch
from torch import Tensor, nn

from research_reset.match import moge_s, train, variants, variants_twelve
from moge.model.modules.mlp import MLP
from research_reset.match.remote import train_tilt

DONOR = 'moge_s_blur_all_still_rooms__long'
FILE = train.RUNS / 'scalehead_trunks' / 'copy_full.pt'
HIDDEN = 384


class ScaleHead(nn.Module):
    """Reads the last block's normalised tokens, which a hook on the backbone's final norm hands over; the class token argument of the upstream call is ignored."""

    def __init__(self, kind: str):
        super().__init__()
        assert kind in ('cls', 'pool', 'pool_k')
        self.kind = kind
        din = {'cls': 384, 'pool': 768, 'pool_k': 770}[kind]
        self.norm = nn.Identity() if kind == 'cls' else nn.LayerNorm(din)
        self.mlp = MLP(dims=[din, HIDDEN, HIDDEN, 1])
        self.tokens: Tensor = None
        self.camera: Tensor = None                              # B x 2: log(fx / width), known flag; only pool_k reads it

    def stash(self, module, inputs, output) -> None:         # a forward hook on the backbone's final norm; the last call is the last block
        self.tokens = output

    def forward(self, _cls: Tensor) -> Tensor:
        t = self.tokens
        cls, mean = t[:, 0], t[:, 1:].mean(1)
        if self.kind == 'cls':
            x = cls
        elif self.kind == 'pool':
            x = torch.cat([cls, mean], 1)
        else:
            x = torch.cat([cls, mean, self.camera.to(cls.dtype)], 1)
        return self.mlp(self.norm(x))


class ScaleHeadCopy(moge_s.MoGeS):
    name = 'scalehead_cls'
    kind = 'cls'

    def __init__(self, num_tokens: int = 1200, checkpointing: bool = False):
        super().__init__(num_tokens, checkpointing)
        self.model.scale_head = ScaleHead(self.kind)
        self.model.encoder.backbone.norm.register_forward_hook(self.model.scale_head.stash)

    def load_encoder(self, state_dict):
        """The copy's weights without its scale head; everything but the new head is frozen and kept in evaluation mode."""
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        new = [k for k in missing if not k.startswith('model.scale_head.')]
        assert not new and not unexpected, (new[:3], unexpected[:3])
        for name, p in self.named_parameters():
            p.requires_grad_(name.startswith('model.scale_head.'))

    def param_groups(self):
        head = list(self.model.scale_head.parameters())
        ids = {id(p) for p in head}
        return [p for p in self.parameters() if id(p) not in ids], head

    def train(self, mode: bool = True):
        super().train(mode)
        for module in self.children():
            module.eval()
        self.model.eval()
        self.model.scale_head.train(mode)
        return self

    def _camera(self, K, width: int, given: Tensor) -> None:
        log_f = (K[:, 0, 0].float().clamp_min(1e-4) / width).log()
        self.model.scale_head.camera = torch.stack([log_f * given, given], 1)

    def loss(self, batch, step):
        if self.kind == 'pool_k':
            given = (torch.arange(len(batch['K']), device=batch['K'].device) + step) % 2 == 0          # as the other camera-aware heads: half of the photos
            self._camera(batch['K'], batch['image'].shape[-1], given.float())
        total, logs = super().loss(batch, step)
        return total + sum(p.sum() for p in self.model.scale_head.parameters()) * 0, logs         # still differentiable if no photo of the micro-batch is usable

    @torch.no_grad()
    def predict(self, image, K=None):
        if self.kind == 'pool_k':
            ones = torch.ones(len(image), device=image.device)
            self._camera(torch.eye(3, device=image.device).repeat(len(image), 1, 1) if K is None else K, image.shape[-1], ones * (0.0 if K is None else 1.0))
        return super().predict(image, K)


class Cls(variants_twelve.Soft, ScaleHeadCopy):
    name, kind = 'scalehead_cls_blur', 'cls'


class Pool(variants_twelve.Soft, ScaleHeadCopy):
    name, kind = 'scalehead_pool_blur', 'pool'


class PoolK(variants_twelve.Soft, ScaleHeadCopy):
    name, kind = 'scalehead_pool_k_blur', 'pool_k'


BUILDERS = {c.name: c for c in (Cls, Pool, PoolK)}


def make() -> int:
    saved = torch.load(train.RUNS / DONOR / 'last.pt', map_location='cpu', weights_only=True)
    weights = {k: v for k, v in saved['model'].items() if not k.startswith('model.scale_head.')}
    FILE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, FILE)
    print('from', DONOR, '(step %s)' % saved.get('step'), len(weights), 'tensors', FILE.stat().st_size, 'bytes', 'sha256', hashlib.sha256(FILE.read_bytes()).hexdigest(), flush=True)
    return 0


def main(argc: int, *argv: str) -> int:
    if '--make' in argv:
        return make()
    variants.BUILD.update(BUILDERS)
    return train_tilt.main(argc, *argv)


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
