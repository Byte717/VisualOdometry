"""What the GPU machine gains from other settings, for the record (brief D, "investigate GPU utilisation without compromising validity").

    python -m research_reset.match.remote.gpu_tune --run NAME [--models detail12_moge5_blur,detail12_moge5_blur_vitb]

For each model: training-step time per photo and peak memory at micro-batch 2, 4 and 8, in fp32 (the recipe), with TF32 matrix products and
with bf16 autocast, on the same synthetic batch (a tilted wall with holes, as check.py); and how far TF32 and bf16 move the loss and the
gradient from fp32's on one identical batch (relative loss difference, cosine of the whole gradient).  Measurement only: nothing here changes
a recipe; the fp32 numbers are the ones every existing run used.  Run it with the card otherwise idle (it is a queue job).  Writes
experiments/NAME/result.json.
"""
from __future__ import annotations

import argparse
import contextlib
import time

import torch

from research_reset.match import bench, check, train, variants, variants_moge
from research_reset.match.remote import coupled, loops, vitb

MODES = ('fp32', 'tf32', 'bf16')


def build(name: str):
    variants.BUILD.setdefault('detail12_moge5_blur', variants_moge.Detail12Moge5Blur)
    variants.BUILD.setdefault('detail12_moge5_blur_vitb', vitb.Detail12Moge5BlurViTB)
    variants.BUILD.update(loops.BUILDERS)
    variants.BUILD.update(coupled.BUILDERS)
    return variants.BUILD[name]()


@contextlib.contextmanager
def setting(mode: str):
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = mode in ('tf32', 'bf16')
    try:
        with (torch.autocast('cuda', dtype=torch.bfloat16) if mode == 'bf16' else contextlib.nullcontext()):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def gradient(model, batch):
    model.zero_grad(set_to_none=True)
    total, _ = model.loss(batch, 0)
    total.backward()
    flat = torch.cat([p.grad.flatten().float() for p in model.parameters() if p.grad is not None])
    return float(total.detach()), flat


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True)
    ap.add_argument('--models', default='detail12_moge5_blur,detail12_moge5_blur_vitb')
    a = ap.parse_args(argv[1:])
    device = bench.pick_device('cuda')
    out = train.CAMPAIGN / 'experiments' / a.run
    out.mkdir(parents=True, exist_ok=True)
    result = {'status': 'measuring', 'device': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'models': {}}
    for name in a.models.split(','):
        torch.manual_seed(0)
        model = build(name).to(device).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
        rows = {}
        for micro in (2, 4, 8):
            batch = check.synthetic(micro, device)
            for mode in MODES:
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    with setting(mode):
                        for _ in range(3):                                   # warm-up
                            opt.zero_grad(set_to_none=True)
                            model.loss(batch, 0)[0].backward()
                            opt.step()
                        torch.cuda.synchronize()
                        began = time.time()
                        for i in range(8):
                            opt.zero_grad(set_to_none=True)
                            model.loss(batch, i)[0].backward()
                            opt.step()
                        torch.cuda.synchronize()
                    seconds = (time.time() - began) / 8
                    rows['micro%d_%s' % (micro, mode)] = {'seconds_per_step': round(seconds, 4), 'ms_per_photo': round(1000 * seconds / micro, 1),
                                                          'peak_GB': round(torch.cuda.max_memory_allocated() / 1e9, 2)}
                except Exception as error:                                   # out of memory at micro-batch 8 on the wide model, say
                    rows['micro%d_%s' % (micro, mode)] = {'error': repr(error)[:160]}
                    torch.cuda.empty_cache()
                print(name, 'micro', micro, mode, rows['micro%d_%s' % (micro, mode)], flush=True)
        # how far the cheaper arithmetic moves the loss and the gradient (same weights, same batch, micro-batch 2, no optimiser step between)
        batch = check.synthetic(2, device)
        base_model = build(name).to(device).train()
        base_model.load_state_dict(model.state_dict())
        reference = None
        numerics = {}
        for mode in MODES:
            torch.manual_seed(1)
            with setting(mode):
                loss, flat = gradient(base_model, batch)
            if reference is None:
                reference = (loss, flat)
            numerics[mode] = {'loss': round(loss, 5), 'relative_loss_difference': round(abs(loss - reference[0]) / abs(reference[0]), 6),
                              'gradient_cosine_with_fp32': round(float(torch.nn.functional.cosine_similarity(flat, reference[1], dim=0)), 6)}
        result['models'][name] = {'timing': rows, 'numerics': numerics, 'params': sum(p.numel() for p in model.parameters())}
        train.write(out / 'result.json', result)
        del model, base_model, opt
        torch.cuda.empty_cache()
    result['status'] = 'complete'
    train.write(out / 'result.json', result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
