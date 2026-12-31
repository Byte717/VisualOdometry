"""Gate G2: before a full run, every arm must be able to learn a handful of photos.

  python -m research_reset.jepa_r2.gate [--arms plain,jepa_motion] [--steps 150]
Fixed 8 labelled photos (and 8 pose pairs), higher learning rates.  Pass = all finite, the error of predict() against those
photos' own depth falls below FALL x its starting value, and predict() agrees between this device and the CPU within 1 %.  Also records seconds per step and parameter counts."""
from __future__ import annotations

import argparse
import json
import time
import traceback

import torch

from research_reset.jepa_r2 import config, data
from research_reset.jepa_r2.arms import registry
from research_reset.jepa_r2.model import device as pick_device
from research_reset.jepa_r2.train import build

FALL = 0.5
N = 8


def log_error(arm, batch) -> float:
    was = arm.training
    arm.eval()
    with torch.no_grad():
        visible = {k: batch[k] for k in (('image', 'K') if arm.protocol == 'K' else ('image',))}
        pred = arm.predict(visible)
    arm.train(was)
    v = batch['valid']
    return float((pred[v].log() - batch['depth'][v].log()).abs().mean())


def backend_gap(arm, dev, batch) -> float:
    """Largest relative difference between predict() on this device and on the CPU, same weights."""
    arm.eval()
    visible = {k: batch[k][:2] for k in (('image', 'K') if arm.protocol == 'K' else ('image',))}
    here = arm.predict(visible).cpu()
    there = arm.to('cpu').predict({k: v.cpu() for k, v in visible.items()})
    arm.to(dev)
    return float(((here - there).abs() / there).max())


def check(name: str, steps: int, dev, labelled: dict, pair: dict) -> dict:
    arm = build(name, None, 0, dev)
    gap = backend_gap(arm, dev, labelled) if dev.type != 'cpu' else 0.0
    enc, other = arm.trainable()
    opt = torch.optim.AdamW([{'params': enc, 'lr': 3e-5}, {'params': other, 'lr': 1e-3}], weight_decay=0.0)
    arm.train()
    first, times, pair_losses = log_error(arm, labelled), [], []
    for step in range(steps):
        torch.manual_seed(step)
        t0 = time.time()
        loss, _ = arm.supervised_loss(labelled)
        if arm.needs_pairs:
            extra, _ = arm.pair_loss(pair, step)
            pair_losses.append(float(extra.detach()))
            loss = loss + extra
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc + other, config.CLIP)
        opt.step()
        arm.after_step(step)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'loss is not finite at step {step}')
        times.append(time.time() - t0)
    last = log_error(arm, labelled)
    out = {'pass': last < FALL * first and gap < 0.01, 'log_error_first': first, 'log_error_last': last, 'protocol': arm.protocol,
           'backend_gap': gap,
           'sec_per_step_8': sorted(times)[len(times) // 2], 'params_trained': sum(p.numel() for p in enc + other)}
    if pair_losses:
        out.update(pair_loss_first=pair_losses[0], pair_loss_last=pair_losses[-1])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default=None)
    ap.add_argument('--steps', type=int, default=150)
    ap.add_argument('--device', default=None)
    a = ap.parse_args(argv)
    dev = pick_device(a.device)
    to = lambda b: {k: v.to(dev) for k, v in b.items() if torch.is_tensor(v)}
    labelled = to(data.LabelledSampler('train_scarce', N, 0).batch(0))
    pair = to(data.PairSampler(N, 0).batch(0))
    path = config.CAMPAIGN / 'experiments' / 'JEPA-G2_overfit' / 'result.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    out = json.loads(path.read_text())['arms'] if path.exists() else {}
    for name in (a.arms.split(',') if a.arms else sorted(registry())):
        try:
            out[name] = check(name, a.steps, dev, labelled, pair)
        except Exception as error:                  # one broken arm must not hide the others
            out[name] = {'pass': False, 'error': repr(error), 'trace': traceback.format_exc()[-1500:]}
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[name].items() if k != 'trace'}, flush=True)
        path.write_text(json.dumps({'gate': 'G2', 'steps': a.steps, 'fall_needed': FALL, 'arms': out}, indent=1))
        if dev.type == 'mps':
            torch.mps.empty_cache()
    return 0 if all(v.get('pass') for v in out.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
