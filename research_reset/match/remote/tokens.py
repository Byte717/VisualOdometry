"""Our small model on 1,600 image tokens instead of 1,200, the whole network at the finer size (PREREG stage 16).

    python -m research_reset.match.remote.tokens --run NAME --model detail12_moge5_blur_1600 ...     # train.py's arguments

`forward` is candidates.DetailDepth's with the token count taken from the class.  (detail12_tokens1600 is another thing:
it shrinks the features back to the old grid.)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from research_reset.match import candidates as c
from research_reset.match import variants, variants_moge
from research_reset.match.remote import train_tilt


class Detail12Moge5Blur1600(variants_moge.Detail12Moge5Blur):
    name = 'detail12_moge5_blur_1600'
    tokens = 1600

    def forward(self, image):
        h, w = c._grid(image, self.tokens)
        maps, pooled = self.encoder(image, (h, w))
        rgb = F.pixel_unshuffle(c._resize(image, (16 * h, 16 * w)), 4)
        fine = self.rgb(rgb - .5)
        mid = self.mid(F.avg_pool2d(fine, 2))
        features, _ = self.decoder([fine, mid, self.project(maps)])
        out = self.head(features)
        b, _, rows, cols = out.shape
        weights = out[:, 1:].reshape(b, 9, 16, rows, cols).softmax(1)
        z = F.pad(out[:, :1], (1, 1, 1, 1), mode="replicate")
        neighbours = torch.cat([z[:, :, y:y + rows, x:x + cols] for y in range(3) for x in range(3)], 1)
        raw = F.pixel_shuffle((weights * neighbours[:, :, None]).sum(1), 4)
        return self._canonical(image, raw, pooled)


BUILDERS = {Detail12Moge5Blur1600.name: Detail12Moge5Blur1600}


def main(argc: int, *argv: str) -> int:
    variants.BUILD.update(BUILDERS)
    return train_tilt.main(argc, *argv)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
