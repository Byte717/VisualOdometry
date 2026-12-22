"""Replay the actual weighted S12 objectives under matched label and model interventions."""

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import random
import resource
import subprocess
import time

import cv2
import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s11.data import Frame, as_batch, normal_from_depth, seed_of
from research_reset.architecture_v1.s12.data import RECIPE
from research_reset.architecture_v1.s12.probe import HERE as S12_CODE, SCRATCH as S12, save
from research_reset.architecture_v1.s12.train import Fit, QUEUE, WEIGHT_SHA, numerical_slot
from research_reset.models import moge_adapter as ma
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from research_reset.training.trainer import compute_loss


HERE = Path(__file__).resolve().parent
SEED = 11117
PARTITIONS = {
    'global': ('global',), 'local': ('patch_4', 'patch_16', 'patch_64'),
    'edge': ('normal',), 'normal_map': ('normal_map',), 'scale': ('metric_scale',), 'mask': ('mask',),
}


def loss_partitions(recipe, label):
    for partition, terms in PARTITIONS.items():
        label_recipe = {}
        for group, specs in recipe[label].items():
            label_recipe[group] = {name: spec for name, spec in specs.items() if name in terms}
        if not any(label_recipe.values()):
            continue
        if partition in ('local', 'scale'):
            # Compute the global alignment before the patch objectives consume its scale.
            label_recipe['points'] = {'global': dict(recipe[label]['points']['global'], weight=0.),
                                      **label_recipe['points']}
        yield partition, {label: label_recipe}


def evaluate_loss(out, batch, recipe, seed):
    state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            # The pinned losses sample patches on CPU in the local recipe.
            torch.random.default_generator.manual_seed(seed)
            random.seed(seed)
            return compute_loss(out, batch, recipe, 'cpu')[0]
    finally:
        random.setstate(state)


def gradient_report(out, batch, recipe, groups, seed, full=None):
    total = evaluate_loss(out, batch, recipe, seed)
    if not bool(torch.isfinite(total)):
        raise ArithmeticError('Nonfinite ordinary objective')
    full_norm = None
    if full is not None:
        ordinary = torch.autograd.grad(total, full, allow_unused=True, retain_graph=True)
        squares = [g.detach().float().square().sum() for g in ordinary if g is not None]
        full_norm = float(torch.stack(squares).sum().sqrt().cpu())
        if not math.isfinite(full_norm):
            raise ArithmeticError('Nonfinite ordinary gradient norm')
        del ordinary, squares

    names = list(groups)
    inputs = tuple(groups.values())
    norms, alignments, parts, gradients = {}, [], {}, {}
    for partition, subrecipe in loss_partitions(recipe, batch['label_type'][0]):
        part = evaluate_loss(out, batch, subrecipe, seed)
        grad = torch.autograd.grad(part, inputs, retain_graph=True, allow_unused=True)
        vectors = [g.detach().float().cpu().reshape(-1) if g is not None else None for g in grad]
        gradient_norms = {name: float(torch.linalg.vector_norm(g)) if g is not None else 0.
                          for name, g in zip(names, vectors)}
        if not all(math.isfinite(v) for v in gradient_norms.values()):
            raise ArithmeticError(f'Nonfinite {partition} gradient norm')
        parts[partition] = float(part.detach())
        gradients[partition] = vectors
        norms[partition] = gradient_norms

    if not math.isclose(sum(parts.values()), float(total.detach()), rel_tol=2e-5, abs_tol=2e-7):
        raise ArithmeticError(f'Partition objective differs from ordinary: {parts}')
    for first, second in combinations(parts, 2):
        for i, name in enumerate(names):
            a, b = gradients[first][i], gradients[second][i]
            bound = norms[first][name] * norms[second][name]
            dot = float(torch.dot(a, b)) if bound else 0.
            alignments.append(dict(tensor=name, first=first, second=second, dot=dot,
                                   cosine=max(-1., min(1., dot / bound)) if bound else None))
    return dict(loss=float(total.detach()), weighted_parts=parts, norms=norms, alignments=alignments,
                full_grad_norm=full_norm, clipped=full_norm > 1. if full_norm is not None else None)


def synthetic_cases():
    rng = np.random.default_rng(SEED)
    h, w = 64, 96
    y, x = np.mgrid[:h, :w].astype(np.float32)
    k = np.array([[.92, 0, .5], [0, 1.3, .5], [0, 0, 1]], np.float32)
    rays = np.stack((((x + .5) / w - .5) / k[0, 0], ((y + .5) / h - .5) / k[1, 1], np.ones_like(x)), -1)
    for scene, (gauge, boundary) in enumerate(zip((.8, 2.5, 8., 25.), (29., 41., 52., 66.))):
        contrast = x - boundary - .25*y
        truth = np.asarray(gauge * (1. + .002*x + .004*y + .7 * (contrast > 0)), dtype=np.float32)
        sigmoid = 1. / (1. + np.exp(np.clip((2.5 - contrast) / .9, -40, 40)))
        shape = np.asarray(gauge * (.93 + .003*x + .003*y + .63 * sigmoid), dtype=np.float32)
        pred_points = torch.from_numpy(rays * shape[..., None])[None]
        pred_normals = normal_from_depth(shape, k).nan_to_num()[None]
        out = dict(points=pred_points, normal=pred_normals, mask=torch.full((1, h, w), .95),
                   metric_scale=torch.tensor([.84]))
        scan = (y.astype(np.int32) % 4) == (scene % 4)
        idx = rng.choice(h*w, size=int(scan.sum()), replace=False)
        subset = np.zeros(h*w, dtype=bool)
        subset[idx] = True
        sparse = subset.reshape(h, w)
        noise = rng.normal(size=(h, w)).clip(-2, 2)
        noise = (noise - noise.mean()).astype(np.float32)
        noise *= .03 / noise.std()
        variants = dict(full_B=(truth, 'B'), random_B=(np.where(sparse, truth, np.nan), 'B'),
                        scan_B=(np.where(scan, truth, np.nan), 'B'), noisy_B=(truth * np.exp(noise), 'B'),
                        scan_C=(np.where(scan, truth, np.nan), 'C'))
        for variant, (depth, label) in variants.items():
            fid = f'analytic_{scene}'
            frame = Frame(fid, 'analytic', label, np.zeros((h, w, 3), np.uint8), depth, k)
            output = {name: value.detach().requires_grad_(True) for name, value in out.items()}
            yield dict(anchor='analytic', id=fid, scenario=variant, gauge_m=gauge, seed=SEED+scene), as_batch(frame), output


def sections(params):
    names = ['encoder.backbone.blocks.22.attn.qkv.weight', 'encoder.backbone.blocks.23.attn.qkv.weight',
             'encoder.backbone.norm.weight']
    for prefix in ('neck.', 'points_head.', 'normal_head.', 'scale_head.'):
        names.append(next(name for name, p in params.items() if name.startswith(prefix) and p.ndim >= 2))
    return {name: params[name] for name in names}


def real_cases(output, seconds, completed, snapshot):
    historical = json.loads((S12 / 'training_source.json').read_text())
    selection = json.loads((S12_CODE / 'selection.json').read_text())
    if sha256_file(S12 / 'training_source.tar') != historical['sha256']:
        raise ValueError('S12 source snapshot changed')
    if ma.sha256_file(ma.CHECKPOINTS['moge2_vitl']) != WEIGHT_SHA:
        raise ValueError('Official initialization checksum mismatch')
    options = argparse.Namespace(run='R158', encoder='late', seed=SEED, seconds=seconds,
                                 scale_lr=1e-5, cache=False, bf16=False)
    runner = Fit(options, output, historical)
    runner.set_scope('late')
    tensors = sections(runner.params)
    plan = (13, 14, 15, 16, 29, 30, 31, 32)
    anchors = {'initial': WEIGHT_SHA, 'R158': selection['arms']['R158']['sha256']}
    save(output / 'data_identity.json', dict(anchors=anchors, historical_source=historical['sha256'],
                                             source_sha256=snapshot, plan=list(plan),
                                             selected_tensors={k: list(p.shape) for k, p in tensors.items()},
                                             active_parameters=sum(p.numel() for p in runner.active)))
    for anchor, sha in anchors.items():
        if all((anchor, step) in completed for step in plan):
            continue
        if anchor == 'R158':
            record = selection['arms'][anchor]
            overlay = Path(record['overlay'])
            if sha256_file(overlay) != sha:
                raise ValueError('R158 overlay hash changed')
            state = torch.load(overlay, map_location='cpu', weights_only=True, mmap=True)
            if (state['step'] != record['step']
                    or runner.model.load_state_dict(state['weights'], strict=False).unexpected_keys):
                raise ValueError('R158 overlay schema changed')
            del state
        for step in plan:
            if (anchor, step) in completed:
                continue
            runner.check(step, True)
            sid, view, batch = runner.corpus.sample(step, 0, 1, 'real')
            out = runner.forward(batch, 1200)
            out = {name: value.float().cpu() for name, value in out.items() if value is not None}
            row, _ = runner.corpus.rows[sid]
            meta = dict(anchor=anchor, step=step, id=sid, stream=row['stream'], dataset=row['dataset'], view=view,
                        tokens=1200, seed=seed_of(SEED, step, 0, 'loss'), data_sha256=row['staged_sha256'])
            yield meta, batch, out, dict(tensors, **{f'output.{name}': t for name, t in out.items()}), runner.active
            del out
            torch.mps.synchronize()
            torch.mps.empty_cache()
            runner.check(step, True)


def run(args):
    stage = 'E003A' if args.mode == 'synthetic' else 'E003B'
    target = HERE / 'experiments' / 'E003' / stage
    target.mkdir(parents=True, exist_ok=True)
    if (target / 'done.json').exists():
        raise FileExistsError(f'{stage} is already complete')
    snapshot = sha256_file(args.snapshot)
    identity = dict(stage=stage, code_identity=code_identity(), objective_sha256=sha256_file(RECIPE),
                    snapshot=str(args.snapshot), snapshot_sha256=snapshot, precision='FP32',
                    source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    torch=str(torch.__version__), base_seed=SEED)
    meta_path = target / 'run.json'
    if meta_path.exists() and json.loads(meta_path.read_text()) != identity:
        raise ValueError('A resumed replay requires the original source, recipe and runtime')
    save(meta_path, identity)
    recipe = json.loads(RECIPE.read_text())['loss']
    trace = target / 'samples.jsonl'
    done = set()
    if trace.exists():
        for line in trace.read_text().splitlines():
            row = json.loads(line)
            done.add((row['anchor'], row.get('step', (row['id'], row.get('scenario')))))
    if args.mode == 'synthetic':
        cases = ((meta, batch, out, out, None) for meta, batch, out in synthetic_cases())
    else:
        cases = real_cases(target, args.seconds, done, snapshot)
    start = time.monotonic()
    with trace.open('a') as stream:
        for metadata, batch, out, tensors, full in cases:
            key = metadata['anchor'], metadata.get('step', (metadata['id'], metadata.get('scenario')))
            if key in done:
                continue
            begin = time.monotonic()
            metrics = gradient_report(out, batch, recipe, tensors, metadata['seed'], full)
            mask = batch['depth_mask_fin'][0]
            result = dict(metadata, label=batch['label_type'][0], known_pixels=int(mask.sum()),
                          horizontal_pairs=int((mask[:, 1:] & mask[:, :-1]).sum()),
                          vertical_pairs=int((mask[1:, :] & mask[:-1, :]).sum()),
                          seconds=time.monotonic() - begin, **metrics)
            print(json.dumps(result, allow_nan=False), file=stream, flush=True)
            print(f'{stage} {key}: {result["seconds"]:.2f}s', flush=True)
            done.add(key)
    expected = 20 if args.mode == 'synthetic' else 16
    if len(done) != expected:
        raise ValueError(f'Incomplete {stage} report: {len(done)} of {expected}')
    save(target / 'done.json', dict(identity, status='complete', samples=len(done),
                                    seconds=time.monotonic() - start, trace_sha256=sha256_file(trace),
                                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('synthetic', 'real'))
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--seconds', type=int, default=720)
    parser.add_argument('--after-codex-stage')
    args = parser.parse_args(argv[1:])
    if args.seconds <= 0 or args.seconds > 720:
        parser.error('Replay time budget must be in 1..720 seconds')
    cv2.setNumThreads(1)
    torch.set_num_threads(1 if args.mode == 'synthetic' else 4)
    compat.install()
    if args.mode == 'real':
        print('Waiting for the shared training lock; no model is loaded', flush=True)
        with numerical_slot(wait=True):
            if args.after_codex_stage:
                markers = QUEUE.parent.glob(f'{args.after_codex_stage}-*/done.json')
                if not any(json.loads(path.read_text()).get('status') == 'completed' for path in markers):
                    print(f'Awaiting Codex {args.after_codex_stage}; releasing the shared lock', flush=True)
                    return 76
            run(args)
    else:
        run(args)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
