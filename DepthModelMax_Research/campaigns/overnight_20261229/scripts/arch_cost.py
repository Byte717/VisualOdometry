"""Parameters and FLOPs per component of the models described in ../ARCHITECTURE.md (CPU, batch 1, random weights).

    PYTHONPATH=DepthModelMax_Research/.scratch/jepa_mac_20261227/pydeps \
        python DepthModelMax_Research/campaigns/overnight_20261229/scripts/arch_cost.py [<model> ...]

Run from the repository root (timm is needed only by the Depth Pro copies and is read from that existing scratch folder;
nothing is installed).  The FLOP protocol is research_reset/match/cost.py's, unchanged and imported from there: torch's
FlopCounterMode on the CPU with scaled_dot_product_attention added by its own formula, a 640 x 480 photo, two FLOPs per
multiply-add, activations / normalisations / resizing not counted; "train" is one forward and backward of the model's own
loss on cost.py's synthetic batch of two, divided by two.  This script adds only the split of the inference count per
module (the module tree FlopCounterMode records), output shapes per module, and the count of parameters that receive a
gradient from the inference read-out with the camera estimated ("active").
Pretrained weights are not loaded: neither parameter counts nor FLOPs depend on them.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from research_reset.match import variants, variants_loss, variants_moge  # noqa: E402
from research_reset.match.check import build, synthetic  # noqa: E402
from research_reset.match.cost import counter  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'architecture_cost.json'
NAMES = ('detail12_moge5_blur', 'detail12_moge5_blur_vitb', 'moge_s_blur', 'reference_fit', 'moge_b_blur',
         'depthpro_s', 'depthpro_s_nofov', 'depthpro_s_one')


def register():
    from research_reset.match.remote import copyb, vitb
    variants.BUILD.update(variants_moge.BUILDERS)
    variants.BUILD.update(variants_loss.BUILDERS)
    variants.BUILD.update(vitb.BUILDERS)
    variants.BUILD.update(copyb.BUILDERS)


def make(name: str, train: bool = False):
    if name == 'detail12_moge5_blur_vitb':
        from research_reset.match.remote import vitb
        return vitb.Detail12Moge5BlurViTB(checkpoint_blocks=False)    # no recomputation: algorithmic FLOPs only
    return build(name)


def tree_params(model: torch.nn.Module, depth: int) -> dict:
    """Unique parameter count of every module down to `depth` dots below the root, keyed like FlopCounterMode."""
    root = type(model).__name__
    out = {}
    for fqn, module in model.named_modules(remove_duplicate=False):
        if fqn.count('.') + (1 if fqn else 0) > depth:
            continue
        seen, total, trainable = set(), 0, 0
        for p in module.parameters():
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
            trainable += p.numel() if p.requires_grad else 0
        key = root + ('.' + fqn if fqn else '')
        out[key] = {'params': total, 'trainable': trainable}
    return out


def flops_by_module(mode) -> dict:
    return {k: sum(v.values()) for k, v in mode.get_flop_counts().items() if k != 'Global'}


def record_shapes(model: torch.nn.Module, depth: int):
    """Forward hooks that note the output shape of every module down to `depth` (first tensor of the output)."""
    root, shapes, handles = type(model).__name__, {}, []

    def hook(key):
        def note(module, inputs, output):
            first = output
            while isinstance(first, (tuple, list)) and first:
                first = first[0]
            if isinstance(first, dict):
                first = next(iter(first.values()))
            if isinstance(first, torch.Tensor):
                shapes.setdefault(key, list(first.shape))
        return note

    for fqn, module in model.named_modules(remove_duplicate=False):
        if fqn and fqn.count('.') + 1 <= depth:
            handles.append(module.register_forward_hook(hook(root + '.' + fqn)))
    return shapes, handles


def active(model, image) -> int:
    """Parameters that receive a gradient through the model's own inference read-out (camera estimated)."""
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        out = type(model).predict.__wrapped__(model, image)
        (out['depth'].float().mean() + out['K'].float().sum() * 0 + out['K'][:, 0, 0].float().mean()).backward()
    seen, n = set(), 0
    for p in model.parameters():
        if id(p) not in seen and p.grad is not None:
            seen.add(id(p))
            n += p.numel()
    model.zero_grad(set_to_none=True)
    return n


def count(name: str) -> dict:
    torch.manual_seed(0)
    model = make(name)
    model.eval()
    data = synthetic(2, torch.device('cpu'))
    shapes, handles = record_shapes(model, 5)
    with counter() as inference:
        model.predict(data['image'][:1])
    for h in handles:
        h.remove()
    result = {'params': sum(p.numel() for p in {id(p): p for p in model.parameters()}.values()),
              'trainable': sum(p.numel() for p in {id(p): p for p in model.parameters()}.values() if p.requires_grad),
              'inference_FLOP': inference.get_total_flops(),
              'inference_by_module': flops_by_module(inference),
              'params_by_module': tree_params(model, 6),
              'output_shapes_batch1': shapes}
    try:
        result['active_params_estimated_camera'] = active(model, data['image'][:1])
    except Exception as error:                                             # recorded, not hidden
        result['active_params_error'] = repr(error)[:300]
    model.train()
    with counter() as training:
        model.loss(data, 0)[0].backward()
    result['train_FLOP_per_photo'] = training.get_total_flops() / 2
    # The per-module split of the training count is not kept: torch attributes backward operations to modules unreliably.
    return result


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(4)
    register()
    table = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name in argv[1:] or NAMES:
        table[name] = count(name)
        OUT.write_text(json.dumps(table, indent=1) + '\n')
        r = table[name]
        print(name, '%.3f M' % (r['params'] / 1e6), '%.2f GFLOP' % (r['inference_FLOP'] / 1e9),
              'train %.2f' % (r['train_FLOP_per_photo'] / 1e9), 'active', r.get('active_params_estimated_camera'), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
