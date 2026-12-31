"""Decoder transplantation on frozen trunks (PREREG stage 20).

A trained run's ViT (its "trunk") is copied into a model whose decoder is new, the trunk is frozen, and the decoder is trained on the
usual photos: so one trunk meets each design's decoder and loss.  Four cells of {our decoder, the MoGe-2 copy's decoder} x {our
trunk, the copy's trunk}.

    python -m research_reset.match.remote.transplant --make          # write the two trunks (once; prints their hashes)
    python -m research_reset.match.remote.transplant --run NAME --model detail12_moge5_blur_frozen \\
        --encoder transplant_trunks/ours.pt --sources arkit,hypersim --steps 4000 --seed 0 --still 0.5     # train.py's arguments

The trunk file holds the donor's backbone weights under the key names of the pretrained DINOv2 file, which both designs' load_encoder
accept.  Frozen means no gradient and no weight change in the backbone, and the backbone stays in evaluation mode; the pooled
read-outs of the donor (the copy's output projections, our four-tap projection) are part of the decoder and are new.
"""
from __future__ import annotations

import hashlib
import sys

import torch

from research_reset.match import train, variants, variants_moge
from research_reset.match.remote import train_tilt

TRUNKS = train.RUNS / 'transplant_trunks'
DONORS = {'ours': 'detail12_moge5_blur_all_still_rooms__long', 'copy': 'moge_s_blur_all_still_rooms__long'}
PREFIXES = ('encoder.backbone.', 'model.encoder.backbone.')            # ours; the copy (MoGeS wraps the upstream model)


def backbone_weights(state: dict) -> dict:
    """The backbone entries of a saved model, with the prefix removed."""
    for prefix in PREFIXES:
        got = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if got:
            return got
    raise ValueError('no backbone weights found; keys start with %s' % sorted({k.split('.')[0] for k in state}))


class Frozen:
    """Mixed in front of a design: whatever load_encoder puts in the backbone stays there."""

    def trunk(self):
        return self.encoder.backbone if hasattr(self, 'encoder') else self.model.encoder.backbone

    def load_encoder(self, state_dict):
        super().load_encoder(state_dict)
        self.trunk().requires_grad_(False)
        self.trunk().eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.trunk().eval()
        return self


class OursFrozen(Frozen, variants_moge.Detail12Moge5Blur):
    name = 'detail12_moge5_blur_frozen'


class CopyFrozen(Frozen, variants_moge.MoGeSBlur):
    name = 'moge_s_blur_frozen'


BUILDERS = {cls.name: cls for cls in (OursFrozen, CopyFrozen)}


def make() -> int:
    TRUNKS.mkdir(parents=True, exist_ok=True)
    for name, run in DONORS.items():
        saved = torch.load(train.RUNS / run / 'last.pt', map_location='cpu', weights_only=True)
        weights = backbone_weights(saved['model'])
        path = TRUNKS / (name + '.pt')
        torch.save(weights, path)
        print(name, 'from', run, '(step %s)' % saved.get('step'), len(weights), 'tensors', path.stat().st_size, 'bytes',
              'sha256', hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    return 0


def main(argc: int, *argv: str) -> int:
    if list(argv[1:]) == ['--make']:
        return make()
    variants.BUILD.update(BUILDERS)
    return train_tilt.main(argc, *argv)


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
