"""Parameters and floating-point operations of every level-field model, per 640 x 480 photo.

    python -m research_reset.match.cost [<model> ...]

Operations are torch's FlopCounterMode count on the CPU (matrix multiplies, convolutions and attention; two operations per
multiply-add; activations, normalisations and resizing are not counted).  torch does not count the CPU form of
scaled_dot_product_attention, which every ViT here uses, so it is added by hand (torch's own formula for the other forms).  "train" is one forward and backward of the loss.
"""
from __future__ import annotations

import json
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode, sdpa_backward_flop_count, sdpa_flop_count

from research_reset.match import bench
from research_reset.match.check import DINO, build, synthetic
from research_reset.match.train import CAMPAIGN, write

NAMES = ('moge_s', 'depthpro_s', 'depthpro_s_nofov', 'depthpro_s_one', 'detail_depth', 'ray_range', 'tile_depth',
         'detail_loop', 'detail12', 'detail_metric', 'detail_ray', 'detail_focal', 'detail_once', 'detail_shared', 'detail_untied')


def _attention(query, key, value, *args, out_shape=None, **kwargs):
    return sdpa_flop_count(query, key, value)


def _attention_backward(grad_out, query, key, value, *args, out_shape=None, **kwargs):
    return sdpa_backward_flop_count(grad_out, query, key, value)


ATTENTION = {torch.ops.aten._scaled_dot_product_flash_attention_for_cpu: _attention,
             torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward: _attention_backward}


def counter():
    return FlopCounterMode(display=False, custom_mapping=ATTENTION)


def count(name: str) -> dict:
    torch.manual_seed(0)
    model = build(name)
    model.load_encoder(torch.load(DINO, map_location='cpu', weights_only=True))
    model.eval()
    data = synthetic(2, torch.device('cpu'))
    with counter() as inference:
        model.predict(data['image'][:1])
    model.train()
    with counter() as training:
        model.loss(data, 0)[0].backward()
    return {'params_M': round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
            'inference_GFLOP': round(inference.get_total_flops() / 1e9, 2),
            'train_GFLOP_per_photo': round(training.get_total_flops() / 2e9, 2)}


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(4)
    out = CAMPAIGN.parent / 'recurrent_depth_20261228' / 'manifests' / 'cost.json'
    table = json.loads(out.read_text()) if out.exists() else {}
    for name in argv[1:] or NAMES:
        table[name] = count(name)
        write(out, table)
        print(name, table[name], flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
