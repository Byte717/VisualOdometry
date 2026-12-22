"""Resource-bounded MoGe-2 fine-tuning with the pinned upstream B/C losses."""

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import shutil
import subprocess
import time

import cv2
import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.models import moge_adapter as ma
from research_reset.prep.common import v6_locked
from research_reset.training import compat
from research_reset.training.trainer import compute_loss
from .acquire import ASSETS, HERE, ROOT, SCRATCH, save_json
from .supervision import relation_loss, verified


WEIGHT_SHA = '280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01'
SEED = 10117
BASE_LR = 2.5e-5
MARKS = (0, 16, 64, 160, 320, 480, 640)
LABEL = {'ARKitScenes': 'B', 'Argoverse2': 'C'}


@dataclass
class Example:
    id: str
    role: str
    label: str
    rgb: torch.Tensor
    depth: torch.Tensor
    intrinsics: torch.Tensor
    normal: torch.Tensor
    relations: tuple


def event(kind, **fields):
    print(json.dumps(dict(event=kind, **fields), allow_nan=False), flush=True)


def resource_check(start, seconds, device):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if os.uname().sysname != 'Darwin':
        rss *= 1024
    driver = torch.mps.driver_allocated_memory() if device.type == 'mps' else 0
    elapsed = time.monotonic() - start
    if rss > 10_000_000_000 or driver > 18_000_000_000 or elapsed > seconds:
        raise RuntimeError(f'Resource limit: {rss=}, {driver=}, {elapsed=:.2f}')
    return dict(rss=rss, driver=driver, seconds=elapsed)


def mac_memory():
    swap = subprocess.check_output(['sysctl', '-n', 'vm.swapusage'], text=True)
    pressure = subprocess.check_output(['memory_pressure', '-Q'], text=True)
    used = float(re.search(r'used = ([0-9.]+)M', swap)[1])
    free = int(re.search(r'free percentage: (\d+)%', pressure)[1])
    return used, free


def manifest():
    rows = json.loads((HERE/'dataset_manifest.json').read_text())
    frozen = json.loads((HERE/'cohort_plan.json').read_text())
    if len(rows) != len(frozen) or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Incomplete or duplicated manifest')
    for plan, row in zip(frozen, rows):
        if (any(row[k] != v for k, v in plan.items()) or row['role'] not in ('train', 'dev')
                or row['dataset'] not in LABEL or v6_locked(row['dataset'], row['scene'], row['info'].get('video'))):
            raise ValueError(f'Manifest changed or ineligible: {plan["id"]}')
    return rows


def read_arrays(row):
    path = ASSETS/f"{row['id']}.npz"
    if ma.sha256_file(path) != row['staged_sha256'] or not row['same_s7_depth']:
        raise ValueError(f'Label replay mismatch: {row["id"]}')
    with np.load(path, allow_pickle=False) as data:
        return [data[k] for k in ('rgb', 'z', 'z2', 'intrinsics')]


def make_example(id_, role, label, rgb, depth, intrinsics, relations=()):
    import utils3d

    normal = None
    if label == 'B' and role == 'train':
        measured = np.isfinite(depth) & (depth > 0)
        # The pinned routine masks triangles after its arithmetic: a NaN
        # from an unknown neighbour would also erase the other valid triangles.
        safe_depth = np.where(measured, depth, 1)
        raw, valid = utils3d.np.depth_map_to_normal_map(safe_depth, intrinsics=intrinsics,
                                                       mask=measured, edge_threshold=88)
        normal = torch.from_numpy(np.where(valid[..., None], raw, np.nan).astype(np.float32))[None]
    return Example(id_, role, label, torch.from_numpy(rgb.copy())[None],
                   torch.from_numpy(depth.copy())[None], torch.from_numpy(intrinsics.copy())[None],
                   normal, relations)


def prepare(rows, arm, seed, subset):
    examples = {}
    qa = []
    for row in rows:
        sid, role, label = row['id'], row['role'], LABEL[row['dataset']]
        if role == 'train' and subset == 'core' and row['subset'] != 'core':
            continue
        rgb, z, z2, k = read_arrays(row)
        if role != 'train':
            examples[sid, 0] = make_example(sid, role, label, rgb, z, k)
            continue
        clean, regions, pairs, gaps, report = verified(z, z2, label == 'C')
        qa.append(dict(id=sid, dataset=row['dataset'], **report))
        depth = z if arm == 'ordinary' else clean
        examples[sid, 0] = make_example(sid, role, label, rgb, depth, k, (regions, pairs, gaps))
        rng = np.random.default_rng(fixed_seed(seed, sid))
        rgb2 = np.clip(rgb[:, :, ::-1] * rng.uniform(.85, 1.15, (3, 1, 1)) + rng.uniform(-9, 9),
                       0, 255).astype(np.uint8)
        k[0, 2] = 1 - k[0, 2]
        _, regions, pairs, gaps, _ = verified(z[:, ::-1], z2[:, ::-1], label == 'C')
        examples[sid, 1] = make_example(sid, role, label, rgb2, depth[:, ::-1], k, (regions, pairs, gaps))
    return examples, qa


def fixed_seed(seed, sid):
    return seed + int(sid[:12], 16)


def synthetic():
    rng = np.random.default_rng(SEED)
    y, x = np.mgrid[:112, :140]
    z = (.8 + .004*x + .015*y + (x > 65)*1.22).astype(np.float32)
    rgb = np.stack((x + 50, y + 70, rng.integers(0, 255, z.shape))).astype(np.uint8)
    k = np.array([[.91, 0, .5], [0, 1.1, .5], [0, 0, 1]], np.float32)
    _, regions, pairs, gaps, _ = verified(z, z * 1.01, False)
    return make_example('synthetic', 'train', 'B', rgb, z, k, (regions, pairs, gaps))


def forward(model, example, tokens, device, cache=None):
    key = example.id, id(example), tokens
    encoded = cache.get(key) if cache is not None else None
    if encoded is None:
        image = example.rgb.to(device=device, dtype=torch.float32).div(255.)
        encoded = ma.encode(model, image, tokens)
        encoded['image_hw'] = example.depth.shape[-2:]
        if cache is not None:
            cache[key] = {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in encoded.items()}
    else:
        encoded = {k: v.to(device) if torch.is_tensor(v) else v for k, v in encoded.items()}
    output = ma.decode(model, encoded)
    output['metric_scale'] = output.pop('log_scale').exp()
    return output


def objective(output, example, recipe, arm):
    out = {name: value.float().cpu() for name, value in output.items() if value is not None}
    valid = torch.isfinite(example.depth)
    batch = dict(depth=example.depth, intrinsics=example.intrinsics, normal=example.normal,
                 depth_mask_fin=valid, depth_mask_inf=torch.zeros_like(valid),
                 is_metric=[True], label_type=[example.label])
    loss, terms = compute_loss(out, batch, recipe, 'cpu')
    if arm == 'relation' and example.relations[1]:
        from moge.utils.geometry_torch import recover_focal_shift

        with torch.no_grad():
            _, shift = recover_focal_shift(out['points'].detach(), out['mask'].detach() > .5)
        wide = relation_loss(out['points'][0, ..., 2] + shift[0], *example.relations)
        loss = loss + .10 * wide
        terms['loss/relation'] = float(wide.detach())
    return loss, terms


def trainable(model, encoder):
    model.requires_grad_(False)
    decoder = (model.neck, model.points_head, model.scale_head, model.normal_head, model.mask_head)
    for module in decoder:
        module.requires_grad_(True)
    if encoder == 'late':
        model.encoder.backbone.blocks[-2:].requires_grad_(True)
        model.encoder.backbone.norm.requires_grad_(True)
        model.encoder.output_projections.requires_grad_(True)
    elif encoder == 'full':
        model.encoder.requires_grad_(True)
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def write_npz(path, **values):
    pending = path.with_suffix('.part')
    with pending.open('wb') as out:
        np.savez_compressed(out, **values)
    pending.replace(path)


@torch.no_grad()
def evaluation(model, examples, path, tokens, device, cache):
    values = {}
    for example in examples:
        out = forward(model, example, tokens, device, cache)
        rec = ma.recover_depth(out['points'].cpu(), out['mask'].cpu(), out['metric_scale'].cpu().log())
        z = torch.where(rec['valid'], rec['depth'], 0)[0]
        values[example.id] = z.numpy()
    write_npz(path, **values)


def save_weights(path, params):
    size = sum(p.numel() * p.element_size() for p in params.values())
    usage = sum(p.stat().st_size for p in SCRATCH.rglob('*') if p.is_file() and not p.is_symlink())
    if usage + size > 12_000_000_000 or shutil.disk_usage(SCRATCH).free < 15_000_000_000:
        raise RuntimeError('Checkpoint storage limit')
    tmp = path.with_suffix('.part')
    torch.save({name: p.detach().cpu() for name, p in params.items()}, tmp)
    tmp.replace(path)


def fit(args):
    start = time.monotonic()
    compat.install()
    device = torch.device(args.device)
    monitored = os.uname().sysname == 'Darwin'
    initial_swap = mac_memory()[0] if monitored else None
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    workspace = SCRATCH/'runs'/args.run
    workspace.mkdir(parents=True, exist_ok=False)
    checkpoint = ma.CHECKPOINTS['moge2_vitl']
    digest = ma.sha256_file(checkpoint)
    if digest != WEIGHT_SHA:
        raise ValueError(f'Initial weights mismatch: {checkpoint}')
    model, info = ma.load_moge2('moge2_vitl', str(device))
    params = trainable(model, args.encoder)
    encoder_params = [p for name, p in params.items() if name.startswith('encoder.')]
    decoder_params = [p for name, p in params.items() if not name.startswith('encoder.')]
    groups = [dict(params=decoder_params, lr=BASE_LR)]
    if encoder_params:
        groups.append(dict(params=encoder_params, lr=BASE_LR * args.encoder_lr_ratio))
    optimizer = torch.optim.AdamW(groups)
    recipe = json.loads((ROOT/'research_reset/configs/upstream_moge2_train_v2.json').read_text())['loss']
    recipe = {label: recipe[label] for label in ('B', 'C')}
    snapshot = os.environ.get('RR_S10_SOURCE')
    save_json(workspace/'config.json', dict(args=vars(args), model=info['name'], weights_sha256=digest,
              code_identity=code_identity(), loss=recipe, trainable=sum(p.numel() for p in params.values()),
              encoder_trainable=sum(p.numel() for p in encoder_params), model_params=info['params'],
              precision='fp32', loss_device='cpu', warmup=20, schedule_steps=640, final_lr_factor=.3,
              source_snapshot=snapshot, source_sha256=ma.sha256_file(Path(snapshot)) if snapshot else None))
    cache = {} if args.encoder == 'frozen' else None
    if args.synthetic:
        example = synthetic()
        examples = {('synthetic', 0): example}
        fitting = ['synthetic']
        dev = []
    else:
        rows = manifest()
        examples, qa = prepare(rows, args.arm, args.seed, args.subset)
        save_json(workspace/'supervision.json', qa)
        if args.arm == 'relation' and any(not any(r['dataset'] == d and r['pairs'] for r in qa) for d in LABEL):
            raise RuntimeError('One training family has no verified relations')
        fitting = [sid for (sid, view), ex in examples.items() if view == 0 and ex.role == 'train']
        dev = [ex for ex in examples.values() if ex.role == 'dev']
        # Fixed train panel de-duplicates the augmented views and complements random minibatch losses.
        dev.extend(examples[sid, 0] for sid in fitting[::max(1, len(fitting)//8)])
        save_json(workspace/'samples.json', dict(train=fitting, score=[ex.id for ex in dev]))
        evaluation(model, dev, workspace/'pred_0000.npz', args.tokens, device, cache)
    event('ready', train=len(fitting), score=len(dev), **resource_check(start, args.seconds, device))
    rng = random.Random(args.seed)
    schedule = fitting.copy()
    with (workspace/'updates.jsonl').open('w') as log:
        for step in range(1, args.steps + 1):
            i = (step - 1) % len(schedule)
            if i == 0:
                rng.shuffle(schedule)
            sid = schedule[i]
            view = 0 if args.synthetic else rng.randrange(2)
            example = examples[sid, view]
            factor = min(1., step / 20) * (.3 + .7 * .5 * (1 + math.cos(math.pi * min(step, 640) / 640)))
            for ix, group in enumerate(optimizer.param_groups):
                group['lr'] = BASE_LR * factor * (args.encoder_lr_ratio if ix else 1.)
            t = time.monotonic()
            torch.manual_seed(args.seed + step)
            output = forward(model, example, args.tokens, device, cache)
            loss, terms = objective(output, example, recipe, args.arm)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss: {sid}, {step}')
            loss.backward()
            if step == 1:
                branches = {'scale': [p for name, p in params.items() if name.startswith('scale_head.')]}
                if encoder_params:
                    branches['encoder'] = encoder_params
                for name, members in branches.items():
                    probe = [p.grad.norm() for p in members if p.grad is not None]
                    if not probe or not any(float(g) > 0 for g in probe):
                        raise ArithmeticError(f'Missing gradient for trainable {name} branch')
                event('gradient_paths', branches=list(branches))
            norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            del output
            if device.type == 'mps':
                torch.mps.synchronize()
                if step % 16 == 0:
                    torch.mps.empty_cache()
            record = dict(step=step, id=sid, view=view, loss=float(loss.detach()), grad_norm=float(norm),
                          lr=optimizer.param_groups[0]['lr'], step_seconds=time.monotonic() - t, **terms,
                          **resource_check(start, args.seconds, device))
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            if step == 1 or step % 16 == 0 or step == args.steps:
                if monitored:
                    used, free = mac_memory()
                    event('system_memory', step=step, swap_mb=used, free_pct=free)
                    if used - initial_swap > 768 or free < 20:
                        raise MemoryError(f'System memory stop: {used - initial_swap:.1f} MiB swap growth, {free}% free')
                event('update', **record)
            if dev and (step in MARKS or step == args.steps):
                evaluation(model, dev, workspace/f'pred_{step:04}.npz', args.tokens, device, cache)
                if step >= 64:
                    save_weights(workspace/f'weights_{step:04}.pt', params)
    save_json(workspace/'done.json', dict(updates=args.steps, **resource_check(start, args.seconds, device)))


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--arm', choices=('ordinary', 'clean', 'relation'), default='ordinary')
    parser.add_argument('--encoder', choices=('frozen', 'late', 'full'), default='frozen')
    parser.add_argument('--encoder-lr-ratio', type=float, default=.2)
    parser.add_argument('--subset', choices=('core', 'expanded'), default='expanded')
    parser.add_argument('--tokens', type=int, default=1728)
    parser.add_argument('--steps', type=int, default=320)
    parser.add_argument('--seconds', type=float, default=1200)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='mps')
    parser.add_argument('--synthetic', action='store_true')
    args = parser.parse_args(argv[1:])
    if not 0 < args.encoder_lr_ratio <= 1:
        parser.error('--encoder-lr-ratio must be in (0, 1]')
    fit(args)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
