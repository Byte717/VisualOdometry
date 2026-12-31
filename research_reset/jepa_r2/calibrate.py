"""Gate G3: set every pair arm's loss weight by one rule, before any score exists.

  python -m research_reset.jepa_r2.calibrate
Rule: the pair loss pushes the parameters that produce depth RATIO times as hard as the labels do (gradient norms on encoder,
decoder and head; median over BATCHES fixed training batches), measured at a common warm state: a plain model trained WARM
steps on the scarce labels.  Nothing here reads dev or test.  jepa_dir takes jepa_motion's weight (it is that arm's control)."""
from __future__ import annotations

import argparse
import json
import math
import statistics

import torch

from research_reset.jepa_r2 import config, data, gate
from research_reset.jepa_r2.arms import registry
from research_reset.jepa_r2.model import device as pick_device
from research_reset.jepa_r2.train import build, code_digest, lr_factor

RATIO, WARM, BATCHES = 0.25, 300, 6
SHARE = {'jepa_dir': 'jepa_motion'}
SHARED_PARTS = ('encoder.', 'decoder.', 'head.')


def warm_state(dev, path) -> dict:
    key = f'{data.manifest_digest()} steps={WARM}'
    if path.exists():
        cached = torch.load(path, map_location='cpu', weights_only=True)
        if cached.get('key') == key:
            return cached['state']
    arm = build('plain', None, 0, dev)
    arm.train()
    enc, other = arm.trainable()
    opt = torch.optim.AdamW([{'params': enc, 'lr': config.LR_ENCODER}, {'params': other, 'lr': config.LR_HEAD}], weight_decay=config.WEIGHT_DECAY)
    sampler = data.LabelledSampler('train_scarce', config.BATCH, 1234)
    for step in range(WARM):
        for g, lr in zip(opt.param_groups, (config.LR_ENCODER, config.LR_HEAD)):
            g['lr'] = lr * lr_factor(step, config.STEPS)
        loss, _ = arm.supervised_loss({k: v.to(dev) for k, v in sampler.batch(step).items() if torch.is_tensor(v)})
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'warm-up loss is not finite at step {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc + other, config.CLIP)
        opt.step()
        if (step + 1) % 100 == 0:
            print('warm', step + 1, round(float(loss), 4), flush=True)
    state = {k: v.detach().cpu() for k, v in arm.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'key': key, 'state': state}, path)
    return state


def norm(loss, params) -> float:
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return float(sum(g.detach().square().sum() for g in grads if g is not None) ** 0.5)


def warmed(name: str, weight, state: dict, dev):
    arm = build(name, weight, 0, dev)
    own = arm.state_dict()                        # the copied designs have other heads: they take only what fits them
    shared = {k: v for k, v in state.items() if k.startswith(SHARED_PARTS) and k in own and own[k].shape == v.shape}
    arm.load_state_dict(shared, strict=False)
    left = [k for k in own if k.startswith(SHARED_PARTS) and k not in shared]
    if arm.needs_pairs and left:                  # a pair arm is measured at the warm state, so all of it must be warm
        raise RuntimeError(f'{name}: warm weights do not cover {left[:3]}')
    if hasattr(arm, 'target'):                    # the slow teacher copy starts from the same warm encoder
        arm.target.net.load_state_dict({k[len('encoder.'):]: v for k, v in shared.items() if k.startswith('encoder.')})
    if hasattr(arm, '_ema_names'):                # ema_view_depth: its first update copies the student into the teacher
        arm.after_step(0)
    return arm


def measure(name: str, state: dict, dev, labelled: list, pairs: list) -> dict:
    arm = warmed(name, 1.0, state, dev)
    arm.train()
    params = [p for n, p in arm.named_parameters() if n.startswith(SHARED_PARTS) and p.requires_grad]
    rows = []
    for i, (batch, pair) in enumerate(zip(labelled, pairs)):
        torch.manual_seed(i)
        sup = norm(arm.supervised_loss(batch)[0], params)
        other = norm(arm.pair_loss(pair, max(WARM, getattr(arm, 'ramp_end', 0)))[0], params)   # measured at full strength
        rows.append((sup, other))
    good = [(s, o) for s, o in rows if math.isfinite(s) and math.isfinite(o) and s > 0 and o > 0]
    if len(good) < BATCHES - 2:
        raise RuntimeError(f'{name}: usable pair gradient on only {len(good)} of {BATCHES} batches: {rows}')
    return {'weight': RATIO / statistics.median(o / s for s, o in good), 'norms_labels_pairs': rows, 'batches_with_signal': len(good)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default=None)
    ap.add_argument('--arms', required=True, help='comma separated; round 2 measures only its own arms')
    a = ap.parse_args(argv)
    dev = pick_device(a.device)
    to = lambda b: {k: v.to(dev) for k, v in b.items() if torch.is_tensor(v)}
    state = warm_state(dev, config.RUNS / 'calibration' / 'warm.pt')
    lab, pos = data.LabelledSampler('train_scarce', config.BATCH, 1235), data.PairSampler(config.PAIR_BATCH, 1235)
    labelled, pairs = [to(lab.batch(i)) for i in range(BATCHES)], [to(pos.batch(i)) for i in range(BATCHES)]
    path = config.CAMPAIGN / 'experiments' / 'JEPA-G3_weights' / 'result.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    out, failed, gaps = {}, {}, {}
    wanted = a.arms.split(',')
    for name in wanted:                             # same weights on this device and on the CPU, now that the head is not zero
        gaps[name] = gate.backend_gap(warmed(name, None, state, dev), dev, labelled[0]) if dev.type != 'cpu' else 0.0
        if not gaps[name] < 0.01:
            failed[name] = f'CPU and {dev.type} predictions differ by {gaps[name]:.3g}'
    print('largest CPU gap', max(gaps.values()), flush=True)
    names = [n for n in wanted if registry()[n].needs_pairs and n not in failed]
    for name in names:
        if name in SHARE:
            continue
        try:
            out[name] = measure(name, state, dev, labelled, pairs)
            print(name, 'weight', round(out[name]['weight'], 5), 'batches', out[name]['batches_with_signal'], flush=True)
        except Exception as error:
            failed[name] = repr(error)
            print(name, 'FAILED', error, flush=True)
        if dev.type == 'mps':
            torch.mps.empty_cache()
    for name, of in SHARE.items():
        if name in names and of in out:
            out[name] = {'weight': out[of]['weight'], 'shared_with': of}
    path.write_text(json.dumps({'gate': 'G3', 'ratio': RATIO, 'warm_steps': WARM, 'batches': BATCHES, 'data_digest': data.manifest_digest(),
                                'arms': out, 'failed': failed, 'backend_gap': gaps, **code_digest()}, indent=1))
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
