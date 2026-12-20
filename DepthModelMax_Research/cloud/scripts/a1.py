"""Prepare or execute the saved V4 A1 workflow on an explicitly allocated cloud GPU."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'cloud/source'))
MODEL = ROOT / 'models/v4_a1'
CONFIG = ROOT / 'cloud/configurations/A1.original.json'
CHECKPOINT = MODEL / 'training/ckpt'


def read(path):
    return json.loads(Path(path).read_text())


def verify_data(data):
    from depthModelMax.v4.common import sha256_file

    binding = read(ROOT / 'cloud/configurations/a1_cache_identity.json')
    for key, hashes in binding.items():
        root = data / key
        for name, sha in hashes.items():
            file = root / name
            print(f'Verifying {key}/{name}', flush=True)
            if file.is_file() and sha256_file(file) == sha:
                continue
            canonical = ROOT / 'cloud' / 'configurations' / 'cache_metadata' / (key.split('/')[0] + '.json')
            if name == 'meta.json' and file.is_file() and canonical.is_file() and sha256_file(canonical) == sha:
                previous, current = read(canonical), read(file)
                previous.pop('created', None)
                current.pop('created', None)
                if previous == current:
                    continue
            raise ValueError(f'{file} differs from the A1 campaign cache. A fresh run may use separately verified data.')


def prepare_reference():
    from depthModelMax.v4.common import Paths, sha256_file
    from depthModelMax.v4.registry import get, verify

    paths = Paths()
    rid = 'moge2_vitb_normal'
    spec = get(rid)
    original = MODEL / 'pretrained/model.pt'
    if not original.exists():
        baseline = verify(rid, paths.hf, compute_hash=True)
        if not baseline.ok:
            raise ValueError(f'Pinned official initialization is missing. {baseline.reason}')
        return
    if sha256_file(original) != spec.sha256:
        raise ValueError('packaged pretrained ViT-B hash differs from the registry')
    target = paths.hf / 'hub' / 'models--Ruicheng--moge-2-vitb-normal' / 'snapshots' / spec.hf_revision / spec.hf_file
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            os.link(original, target)
        except FileExistsError:
            pass
        except OSError:
            with tempfile.TemporaryDirectory(prefix='.vitb-', dir=target.parent) as temporary:
                copy = Path(temporary) / target.name
                shutil.copy2(original, copy)
                try:
                    os.link(copy, target)
                except FileExistsError:
                    pass
    if sha256_file(target) != spec.sha256:
        raise ValueError(f'{target} exists and has a mismatched hash')
    print(f'Pinned ViT-B available at {target}')


def training(args):
    from depthModelMax.v4.common import write_json
    from depthModelMax.v4.config import load_frozen

    saved = load_frozen(CONFIG)
    original_step = 1250
    if args.from_state == 'latest' and args.end_step <= original_step:
        raise ValueError('A1 already reached step 1250. An extension needs a larger final step.')
    if args.from_state != 'latest' and args.end_step < 1:
        raise ValueError('the planned number of updates must be positive')
    config = replace(saved, train=replace(saved.train, steps=args.end_step))
    if args.recipe:
        if args.from_state == 'latest':
            raise ValueError('an optimizer continuation cannot change the objective or sampling recipe')
        requested = load_frozen(args.recipe)
        config = replace(requested, train=replace(requested.train, steps=args.end_step))
    if args.range_balanced != config.id.startswith('D_range_'):
        raise ValueError('the range-balanced loss flag must match a D_range recipe')
    if args.end_step % config.train.val_every:
        raise ValueError(f'end step must be divisible by validation interval {config.train.val_every}')
    if args.micro_batch is not None and (args.micro_batch < 1 or
            (config.train.accum * config.train.batch) % args.micro_batch):
        raise ValueError('microbatch must divide the original effective batch')
    run = args.run.resolve()
    config_path = run / 'candidate.json'
    command = ['--config', str(config_path), '--run-dir', str(run), '--workers', str(args.workers)]
    if args.micro_batch:
        command.extend(['--micro-batch', str(args.micro_batch)])
    if args.grad_checkpointing:
        command.append('--grad-checkpointing')
    if args.deadline:
        command.extend(['--deadline-ts', str(args.deadline)])
    if args.from_state == 'best':
        command.extend(['--parent-ckpt', str(CHECKPOINT / 'best.pt'), '--parent-digest', saved.digest()])
    if not args.execute:
        print(json.dumps(dict(config=config.to_dict(), config_digest=config.digest(), planned_from=args.from_state,
                              training_worker_argv=command), indent=2))
        return 0
    if sys.platform != 'linux':
        raise RuntimeError('allocate a Linux CUDA machine for training')
    fresh_identity = None
    if args.recipe:
        from fresh_protocol import verify

        if args.fresh_protocol is None:
            raise ValueError('a prospective recipe requires the group-disjoint fresh evaluation protocol')
        fresh_identity = verify(args.fresh_protocol)
    if run.is_relative_to(ROOT / 'models') or run.is_relative_to(ROOT / 'benchmarks') or ROOT.is_relative_to(run):
        raise ValueError('use a separate run directory')
    from depthModelMax.v4.common import FileLock, Paths

    paths = Paths()
    if args.from_state == 'latest':
        if args.micro_batch and args.micro_batch != saved.train.batch:
            raise ValueError('matching the saved sampler offset requires the original microbatch')
        verify_data(paths.data)
    elif not all((paths.data / n / 'train' / 'COMPLETE').is_file()
                 for n in ('nyu', 'diode') if n in config.data.datasets):
        raise ValueError('prepare the requested real-scene data before running this configuration')
    prepare_reference()
    run.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(run.with_name(run.name + '.worker.lock'))
    if not lock.acquire():
        raise RuntimeError('this output already has a training worker')
    try:
        planned = {'from_state': args.from_state, 'source_digest': saved.digest(), 'target_digest': config.digest(),
                   'fresh_protocol_sha256': fresh_identity, 'range_balanced': args.range_balanced,
                   'micro_batch': args.micro_batch or config.train.batch, 'grad_checkpointing': args.grad_checkpointing}
        if run.exists():
            receipt = run / 'continuation.json'
            if load_frozen(config_path).digest() != config.digest() or not receipt.is_file():
                raise ValueError('existing run has a different recipe or has no continuation receipt')
            previous = read(receipt)
            if any(previous.get(key) != value for key, value in planned.items()):
                raise ValueError('existing run has a different initialization or training policy')
        else:
            with tempfile.TemporaryDirectory(prefix=f'.{run.name}.', dir=run.parent) as directory:
                work = Path(directory)
                write_json(work / config_path.name, {'config': config.to_dict(), 'digest': config.digest(), 'schema': config.schema})
                if args.from_state == 'latest':
                    restore_extension(work, saved, config, original_step, planned)
                write_json(work / 'continuation.json', planned)
                work.rename(run)
        from depthModelMax.v4 import train
        if args.range_balanced:
            from depthModelMax.v4 import losses
            from unittest.mock import patch

            with patch.dict(losses.TERMS, {'gt': range_balanced_gt}):
                return train.main(command)
        return train.main(command)
    finally:
        lock.release()


def restore_extension(work, original_config, config, start_step, receipt):
    import torch
    from depthModelMax.v4 import train
    from depthModelMax.v4.common import sha256_file, write_json

    payload, original = train.load_verified_checkpoint(CHECKPOINT / 'latest.pt', original_config.digest())
    if payload['step'] != start_step or payload.get('parent') is not None:
        raise ValueError('unexpected A1 optimizer continuation identity')
    receipt.update(checkpoint_sha256=sha256_file(original), source_step=payload['step'],
                   learning_rate_policy='original schedule evaluated against the explicitly extended horizon')
    payload.update(config_digest=config.digest(), config=config.to_dict())
    train.atomic_save(payload, work / 'ckpt/latest.pt')
    del payload
    # Rebind a copy of the selected best to the extension config.
    best_file = CHECKPOINT / 'best.pt'
    target = work / 'ckpt/best.pt'
    if sha256_file(best_file) != best_file.with_name('best.pt.sha256').read_text().strip():
        raise ValueError('the selected original A1 checkpoint hash differs')
    best = torch.load(best_file, map_location='cpu', weights_only=False)
    if best['config_digest'] != original_config.digest():
        raise ValueError('the selected original A1 checkpoint config differs')
    best.update(config_digest=config.digest(), config=config.to_dict())
    train.atomic_save(best, target)
    metadata = read(CHECKPOINT / 'best.json')
    metadata.update(config_digest=config.digest(), sha256=sha256_file(target))
    write_json(target.with_name('best.json'), metadata)


def range_balanced_gt(out, data):
    """Equal weight across occupied GT depth bins in each image, with the V4 pixel floor."""
    from depthModelMax.v4 import losses

    depth, valid = data['gt'], data['gt_mask']
    error = (out['log_depth'] - losses._log(depth)).abs()
    total = error.new_zeros(len(depth))
    occupied = total.clone()
    for lo, hi in ((0., 2.), (2., 5.), (5., 15.), (15., 40.), (40., float('inf'))):
        mask = valid & (depth >= lo) & (depth < hi)
        n = mask.flatten(1).sum(1)
        has_points = n >= losses.MIN_PIXELS
        total += (error.masked_fill(~mask, 0.).flatten(1).sum(1) / n.clamp_min(1)) * has_points
        occupied += has_points
    used = occupied > 0
    return ((total / occupied.clamp_min(1)) * used).sum() / used.sum().clamp_min(1)


def export(args):
    if not args.execute:
        print('Export uses the V4 clean-process parity check. Pass --execute on a CUDA server to generate a new export.')
        return 0
    if sys.platform != 'linux':
        raise RuntimeError('allocate a Linux CUDA machine for export')
    import torch
    from depthModelMax.v4.common import Paths
    from depthModelMax.v4.config import load_frozen
    from depthModelMax.v4.export import export_candidate

    run = args.run.resolve()
    config = load_frozen(run / 'candidate.json')
    best = run / 'ckpt/best.pt'
    tag = config.id
    state = {'candidates': {tag: {'config_path': str(run / 'candidate.json'), 'best_ckpt': str(best)}}}
    print(json.dumps(export_candidate(Paths(args.destination.resolve()), tag, 'cloud', state, torch.device('cuda:0')), indent=2))
    return 0


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    task = sub.add_parser('verify-data')
    task.add_argument('data', type=Path)
    sub.add_parser('link-pretrained')
    task = sub.add_parser('train')
    task.add_argument('--run', required=True, type=Path)
    task.add_argument('--end-step', type=int, required=True)
    task.add_argument('--from-state', choices=('latest', 'best', 'pretrained'), required=True)
    task.add_argument('--recipe', type=Path)
    task.add_argument('--fresh-protocol', type=Path)
    task.add_argument('--micro-batch', type=int)
    task.add_argument('--workers', type=int, default=4)
    task.add_argument('--deadline', type=float)
    task.add_argument('--grad-checkpointing', action='store_true')
    task.add_argument('--range-balanced', action='store_true')
    task.add_argument('--execute', action='store_true')
    task = sub.add_parser('export')
    task.add_argument('--run', required=True, type=Path)
    task.add_argument('--destination', required=True, type=Path)
    task.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv[1:argc])
    if args.command == 'verify-data':
        verify_data(args.data)
        return 0
    if args.command == 'link-pretrained':
        prepare_reference()
        return 0
    if args.command == 'export':
        return export(args)
    return training(args)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
