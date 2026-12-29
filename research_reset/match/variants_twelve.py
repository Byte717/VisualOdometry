"""The loss designs of variants_loss.py on the 12-block encoder of detail12.

The classes add nothing but a name: the loss comes from the variants_loss class, the constructor, the encoder loading and
the parameter groups from Detail12.

    python -m research_reset.match.variants_twelve --run NAME --model detail12_patches ...
"""
from __future__ import annotations

from research_reset.match import variants, variants_loss


class Detail12Patches(variants_loss.DetailPatches, variants.Detail12):
    name = 'detail12_patches'


class Detail12Split(variants_loss.DetailSplit, variants.Detail12):
    name = 'detail12_split'


BUILDERS = {cls.name: cls for cls in (Detail12Patches, Detail12Split)}


if __name__ == '__main__':
    from research_reset.match import train

    variants.BUILD.update(BUILDERS)
    raise SystemExit(train.main())
