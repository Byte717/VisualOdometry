"""The MoGe-2 copy trained with a heavier scale term (PREREG stage 26).

The copy's scale head reads the class token and is trained with the squared log error of its scale against the scale that aligns its own points to the labels,
weighted 0.1 next to the shape terms (upstream's weight).  Stage 20 found that only our decoder on our trunk reaches our scale error; the hypothesis is that our trunk
learns absolute scale because our loss acts on it with full weight.  This model is the copy, unchanged, except that the scale term is multiplied by `factor` (10, so
its weight is 1.0) on the way into the total; the scale head, the trunk, the data and everything else are the copy's.  Lives in remote/ so that the code fingerprint
of the other runs does not change.

    python -m research_reset.match.remote.scaleweight --run NAME --model moge_s_blur_scale10 ...    # train.py's arguments
"""
from __future__ import annotations

from research_reset.match import moge_s, variants, variants_twelve
from research_reset.match.remote import train_tilt

FACTOR = 10.0


class CopyScale(moge_s.MoGeS):
    name = 'moge_s_scale'
    factor = FACTOR

    def loss(self, batch, step):
        """The copy's loss with its metric-scale term times `factor`; the logged 'metric_scale' is the term as it enters the total (10 x the copy's)."""
        original = moge_s.losses.metric_scale_loss

        def heavier(*args, **kwargs):
            value, extra = original(*args, **kwargs)
            return value * self.factor, extra

        moge_s.losses.metric_scale_loss = heavier
        try:
            return super().loss(batch, step)
        finally:
            moge_s.losses.metric_scale_loss = original


class CopyScale10Blur(variants_twelve.Soft, CopyScale):
    name = 'moge_s_blur_scale10'


BUILDERS = {CopyScale10Blur.name: CopyScale10Blur}


def main(argc: int, *argv: str) -> int:
    variants.BUILD.update(BUILDERS)
    return train_tilt.main(argc, *argv)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
