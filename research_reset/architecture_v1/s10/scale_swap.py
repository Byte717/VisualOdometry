"""Diagnostic 2×2 swap of pretrained and ordinary-adapted scale/point readouts."""

from copy import deepcopy
import time

import torch

from research_reset.models import moge_adapter as ma
from research_reset.training import compat
from .score import (aggregate, cases_for_inference, external_targets, paired_scores,
                    read_predictions, targets, write_csv)
from .train import HERE, SCRATCH, WEIGHT_SHA, resource_check


@torch.no_grad()
def run():
    compat.install()
    torch.set_num_threads(4)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    start = time.monotonic()
    base_checkpoint = ma.CHECKPOINTS['moge2_vitl']
    if ma.sha256_file(base_checkpoint) != WEIGHT_SHA:
        raise ValueError('Unexpected base checkpoint')
    model, _ = ma.load_moge2('moge2_vitl', str(device))
    state = torch.load(SCRATCH/'runs/O1200/weights_0320.pt', map_location='cpu', weights_only=True)
    tuned_scale = deepcopy(model.scale_head)
    prefix = 'scale_head.'
    tuned_scale.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, strict=True)
    del state
    ratios = []
    rows = []
    # The encoder is identical between these frozen-encoder checkpoints. Since
    # infer multiplies positive metric scale after the point-map/mask solve,
    # swapping scale can reuse the exact already-computed point predictions.
    for split, truth in [('dev', targets), ('external', external_targets)]:
        cases = cases_for_inference(split)
        predictions = SCRATCH/'evaluation'/split
        truth_rows = truth()
        for tokens in (1728, 3600):
            original = read_predictions(predictions/f'O1200_0000_{tokens}.npz')
            tuned = read_predictions(predictions/f'O1200_0320_{tokens}.npz')
            originals_with_new_scale, tuned_with_old_scale = {}, {}
            for case, _ in cases:
                rgb = case.rgb.to(device=device, dtype=torch.float32) / 255.
                cls = ma.encode(model, rgb, tokens)['cls']
                ratio = float((tuned_scale(cls) - model.scale_head(cls)).exp())
                if not 0 < ratio < float('inf'):
                    raise ArithmeticError(f'Bad learned scale ratio: {case.id}')
                originals_with_new_scale[case.id] = original[case.id] * ratio
                tuned_with_old_scale[case.id] = tuned[case.id] / ratio
                ratios.append(dict(split=split, id=case.id, tokens=tokens, tuned_over_original=ratio))
                resource_check(start, 480, device)
            rows.extend(paired_scores(truth_rows, {('untouched', 0, tokens): original,
                                                  ('adapted', 320, tokens): tuned,
                                                  ('scale_only_swap', 320, tokens): originals_with_new_scale,
                                                  ('points_only_swap', 320, tokens): tuned_with_old_scale}))
    output = HERE/'results'
    write_csv(output/'scale_swap_per_frame.csv', rows)
    write_csv(output/'scale_swap.csv', list(aggregate(rows)))
    write_csv(output/'scale_swap_ratios.csv', ratios)


def main(argc: int, *argv: str) -> int:
    run()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
