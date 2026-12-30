"""Our small model taught by our DINOv2-B model (PREREG stage 16).

The student's own losses are unchanged.  One more term pulls its log depth, with each photo's mean removed, towards the
teacher's on the same training view (unblurred for the teacher), everywhere inside the picture, labelled or not.  The
teacher is the frozen last weights of the ViT-B run; it is not part of the saved model, the optimiser or inference.

    python -m research_reset.match.remote.distil --run NAME --model detail12_moge5_blur_taught ...   # train.py's arguments
"""
from __future__ import annotations

import torch

from research_reset.match import candidates as c
from research_reset.match import train, variants, variants_moge
from research_reset.match.remote import train_tilt, vitb

TEACHER = 'detail12_moge5_blur_vitb_all_still_rooms__long'
WEIGHT = 0.5


def content(valid):
    """The picture without its flat padded border: the rows and columns that hold any label."""
    return valid.any(-1, keepdim=True) & valid.any(-2, keepdim=True)


def shape_gap(field, target, inside):
    """Robust difference of two log-depth maps after removing each photo's mean over `inside`, averaged over photos."""
    count = inside.sum((-2, -1), keepdim=True).clamp_min(1)
    centred = lambda x: x - torch.where(inside, x, 0.).sum((-2, -1), keepdim=True) / count
    return c._masked(c._robust(centred(field) - centred(target)), inside)


class Detail12Moge5BlurTaught(variants_moge.Detail12Moge5Blur):
    name = 'detail12_moge5_blur_taught'

    def teacher(self, device):
        if '_teacher' not in self.__dict__:
            net = vitb.Detail12Moge5BlurViTB(checkpoint_blocks=False)
            saved = torch.load(train.RUNS / TEACHER / 'last.pt', map_location='cpu', weights_only=True)
            net.load_state_dict(saved['model'])
            self.__dict__['_teacher'] = net.to(device).eval().requires_grad_(False)      # not a submodule: not saved
        return self.__dict__['_teacher']

    def loss(self, batch, step):
        with torch.no_grad():                                                           # before the training blur
            self.__dict__['_target'] = self.teacher(batch['image'].device)(batch['image'])[0].float()
        return super().loss(batch, step)

    def parts(self, batch):
        ours, moge, field = super().parts(batch)
        ours['taught'] = WEIGHT * shape_gap(field.float(), self._target, content(batch['valid']))
        return ours, moge, field


BUILDERS = {Detail12Moge5BlurTaught.name: Detail12Moge5BlurTaught}


def main(argc: int, *argv: str) -> int:
    variants.BUILD.update(BUILDERS)
    return train_tilt.main(argc, *argv)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
