"""Train one arm, score it on dev (and the zero-shot sets), save its record.  Resumable.

  python -m research_reset.jepa_r2.train --arm plain --labelled train_scarce --name plain__scarce__s0
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import inspect
import json
import math
import subprocess
import time
import traceback
from pathlib import Path

import torch

from research_reset.jepa_r2 import config, data, evaluate
from research_reset.jepa_r2.arms import registry
from research_reset.jepa_r2.model import Encoder, device as pick_device

EVAL_SPLITS = ('dev', 'nyu', 'ibims')          # 'test' is read separately, once, for finalists


def code_digest() -> dict:
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.rglob('*.py')):
        if 'tests' not in p.parts:
            h.update(p.name.encode() + p.read_bytes())
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=config.REPO, capture_output=True, text=True).stdout.strip()
    return {'jepa_sha256': h.hexdigest(), 'git_head': head}


def lr_factor(step: int, steps: int) -> float:
    if step < config.WARMUP:
        return (step + 1) / config.WARMUP
    x = (step - config.WARMUP) / max(steps - config.WARMUP, 1)
    return config.LR_FLOOR + (1 - config.LR_FLOOR) * 0.5 * (1 + math.cos(math.pi * min(x, 1.0)))


def _sync(dev):
    if dev.type == 'mps':
        torch.mps.synchronize()
    elif dev.type == 'cuda':
        torch.cuda.synchronize()


SPEC_KEYS = ('arm', 'labelled', 'steps', 'batch', 'pair_batch', 'weight', 'seed', 'encoder', 'data_digest')


def check_spec(stored: dict, wanted: dict, keys, where: str) -> None:
    """A run name stands for one specification: refuse to skip, resume or overwrite a different one."""
    differ = {k: (stored.get(k), wanted.get(k)) for k in keys if stored.get(k) != wanted.get(k)}
    if differ:
        raise ValueError(f'{where} belongs to a different run (stored, asked): {differ}. Use another --name.')


def write_json(path: Path, obj, strict: bool = True) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=not strict))
    tmp.replace(path)


def calibration_images(dev, batch: int = 16):
    """Every scarce-label training photo once, unaugmented, no labels: what '+balanced' feature scales are fitted on."""
    rows = data.rows_of('train_scarce')
    for s in range(0, len(rows), batch):
        yield torch.stack([data.normalise(data.read_rgb(r)) for r in rows[s:s + batch]]).to(dev)


def make_encoder(name: str, dev=None):
    if name.endswith('+balanced'):
        from research_reset.jepa_r2.adapter import Adapter
        inner = make_encoder(name[:-len('+balanced')]).to(dev)
        return Adapter(inner, 'balanced').calibrate(calibration_images(dev))
    if name == 'vjepa21-base':
        from research_reset.jepa_r2.encoder_vjepa import VJEPAEncoder
        return VJEPAEncoder()
    return Encoder(name)


def build(arm_name: str, weight, seed: int, dev, encoder_name: str = config.ENCODER):
    torch.manual_seed(config.SEED + seed)
    ctor = registry()[arm_name]
    encoder = make_encoder(encoder_name, dev)
    torch.manual_seed(config.SEED + seed)          # again: decoder and head start alike whatever the encoder consumed
    if weight is not None and 'weight' in inspect.signature(ctor).parameters:
        return ctor(encoder, weight=weight).to(dev)
    if weight is not None:
        raise ValueError(f'arm {arm_name} takes no --weight')
    return ctor(encoder).to(dev)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--labelled', default='train_scarce', choices=['train', 'train_scarce'])
    ap.add_argument('--steps', type=int, default=config.STEPS)
    ap.add_argument('--batch', type=int, default=config.BATCH)
    ap.add_argument('--pair-batch', type=int, default=config.PAIR_BATCH)
    ap.add_argument('--weight', type=float, default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default=None)
    ap.add_argument('--encoder', default=config.ENCODER, choices=['dinov2-small', 'dinov2-base', 'vjepa21-base', 'dinov2-base+balanced', 'vjepa21-base+balanced'])
    a = ap.parse_args(argv)

    run = config.RUNS / a.name
    record = config.CAMPAIGN / 'experiments' / a.name
    run.mkdir(parents=True, exist_ok=True)
    record.mkdir(parents=True, exist_ok=True)
    done = record / 'result.json'
    spec = {**{k: getattr(a, k) for k in SPEC_KEYS if k != 'data_digest'}, 'data_digest': data.manifest_digest()}
    if done.exists():
        old = json.loads(done.read_text())
        check_spec(old, spec, SPEC_KEYS, str(done))
        if old.get('status') == 'complete':
            print('already complete:', a.name)
            return 0

    dev = pick_device(a.device)
    arm = build(a.arm, a.weight, a.seed, dev, a.encoder)
    enc_params, other = arm.trainable()
    opt = torch.optim.AdamW([{'params': enc_params, 'lr': config.LR_ENCODER}, {'params': other, 'lr': config.LR_HEAD}], weight_decay=config.WEIGHT_DECAY)
    base_lr = [g['lr'] for g in opt.param_groups]
    cfg = {**vars(a), **spec, 'device': str(dev), 'protocol': arm.protocol, 'notes': arm.notes, 'needs_pairs': arm.needs_pairs,
           'weight_used': getattr(arm, 'weight', None) if isinstance(getattr(arm, 'weight', None), float) else None,
           'params_total': sum(p.numel() for p in arm.parameters()), 'params_trained': sum(p.numel() for p in enc_params + other), **code_digest()}
    (record / 'config.json').write_text(json.dumps(cfg, indent=1))

    latest, start = run / 'latest.pt', 0
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=True)
        check_spec(state['spec'], {**spec, 'code': cfg['jepa_sha256']}, (*SPEC_KEYS, 'code'), str(latest))
        arm.load_state_dict(state['arm']); opt.load_state_dict(state['opt']); start = state['step']
        del state
        print('resumed at step', start, flush=True)

    labelled = data.LabelledSampler(a.labelled, a.batch, a.seed)
    pairs = data.PairSampler(a.pair_batch, a.seed, getattr(arm, 'pair_split', 'train')) if arm.needs_pairs else None
    pool = futures.ThreadPoolExecutor(max_workers=2)
    fetch = lambda s: (labelled.batch(s), pairs.batch(s) if pairs else None)
    queue = {s: pool.submit(fetch, s) for s in range(start, min(start + 3, a.steps))}
    metrics = record / 'metrics.jsonl'
    if metrics.exists():                                             # drop rows written after the checkpoint we restart from
        keep = [line for line in metrics.read_text().splitlines() if line and json.loads(line)['step'] <= start]
        metrics.write_text(''.join(line + '\n' for line in keep))
    log = open(metrics, 'a', buffering=1)
    to = lambda b: {k: v.to(dev) for k, v in b.items() if torch.is_tensor(v)}
    arm.train()
    began, clock, recent, norms = time.time(), time.time(), [], []
    try:
        for step in range(start, a.steps):
            batch, pair = queue.pop(step).result()
            if step + 3 < a.steps:
                queue[step + 3] = pool.submit(fetch, step + 3)
            for g, lr in zip(opt.param_groups, base_lr):
                g['lr'] = lr * lr_factor(step, a.steps)
            torch.manual_seed((config.SEED + a.seed) * 1_000_003 + step)      # model-side draws repeat exactly after a resume
            opt.zero_grad(set_to_none=True)
            loss, logs = arm.supervised_loss(to(batch))
            if pair is not None:
                extra, pair_logs = arm.pair_loss(to(pair), step)
                loss = loss + extra
                logs.update({f'pair/{k}': v for k, v in pair_logs.items()})
            loss.backward()
            norms.append(torch.nn.utils.clip_grad_norm_(enc_params + other, config.CLIP).detach())
            opt.step()
            arm.after_step(step)
            recent.append(loss.detach())
            if (step + 1) % 50 == 0 or step + 1 == a.steps:
                mean = float(torch.stack(recent).mean())
                finite = bool(torch.isfinite(torch.stack(norms)).all())
                _sync(dev)
                row = {'step': step + 1, 'loss': mean, 'sec_per_step': (time.time() - clock) / len(recent), **logs}
                if dev.type == 'mps':
                    row['mem_gb'] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
                log.write(json.dumps(row) + '\n')
                print(a.name, row['step'], 'loss', round(mean, 4), 's/step', round(row['sec_per_step'], 3), flush=True)
                recent, norms, clock = [], [], time.time()
                if not (math.isfinite(mean) and finite):
                    raise FloatingPointError(f'loss or gradient is not finite by step {step + 1}')
            if (step + 1) % 500 == 0 or step + 1 == a.steps:     # the last one too: a failed scoring must not cost the training
                if step + 1 < a.steps:
                    _, s = evaluate.evaluate(arm, data.eval_batches('dev', a.batch), dev)
                    log.write(json.dumps({'step': step + 1, 'dev': s}) + '\n')
                torch.save({'arm': arm.state_dict(), 'opt': opt.state_dict(), 'step': step + 1,
                            'spec': {**spec, 'code': cfg['jepa_sha256']}}, run / 'latest.tmp')
                (run / 'latest.tmp').replace(latest)
                clock = time.time()
        scores = {}
        for split in EVAL_SPLITS:
            rows, scores[split] = evaluate.evaluate(arm, data.eval_batches(split, a.batch), dev)
            evaluate.write_rows(record / f'per_image_{split}.csv', rows)
            s = scores[split]
            if not s['photos'] or s['failed']:
                raise RuntimeError(f"{split}: {s['photos']} photos scored, {s['failed']} with non-finite or non-positive depth")
        kept = {k: v for k, v in arm.state_dict().items() if not k.startswith(('target.', '_ema_'))}   # teacher copies are not needed again
        torch.save({'arm': kept, 'config': cfg}, run / 'final.tmp')
        (run / 'final.tmp').replace(run / 'final.pt')
        write_json(done, {'status': 'complete', 'seconds_this_session': round(time.time() - began), 'scores': scores, **cfg})
        latest.unlink(missing_ok=True)
        print(a.name, 'complete', {k: {m: round(v[m], 4) for m in evaluate.METRICS} for k, v in scores.items()}, flush=True)
        return 0
    except BaseException as error:
        write_json(done, {'status': 'failed', 'error': repr(error), 'trace': traceback.format_exc()[-2000:], **cfg}, strict=False)
        raise
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        log.close()


if __name__ == '__main__':
    raise SystemExit(main())
