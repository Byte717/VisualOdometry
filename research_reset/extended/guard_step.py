"""E006: matched counterfactuals of an ordinary S12 AdamW update."""

import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import measure
from research_reset.architecture_v1.s11.data import seed_of, as_batch
from research_reset.architecture_v1.s12.probe import HERE as S12_CODE, SCRATCH as S12, save
from research_reset.architecture_v1.s12.train import Fit, QUEUE, WEIGHT_SHA, numerical_slot
from research_reset.models import moge_adapter as ma
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .gradient_audit import SEED, evaluate_loss, sections


HERE = Path(__file__).resolve().parent
TRIALS = tuple(zip((1, 2, 3, 4, 13, 14, 15, 16), (5, 7, 9, 11, 19, 23, 25, 33)))
TOKENS = 1200


def protect(delta, reference):
    """Project one actual increment, and match the projected norm without rotating."""
    dots = [float(torch.dot(d.flatten(), g.flatten())) for d, g in zip(delta, reference)]
    sqnorm = sum(float(torch.dot(g.flatten(), g.flatten())) for g in reference)
    length = math.sqrt(sum(float(torch.dot(d.flatten(), d.flatten())) for d in delta))
    if not all(math.isfinite(value) for value in (*dots, sqnorm, length)):
        raise ValueError('Nonfinite update or reference gradient')
    coeff = max(0., sum(dots)) / sqnorm if sqnorm else 0.
    projected = [d - coeff*g for d, g in zip(delta, reference)]
    limit = math.sqrt(sum(float(torch.dot(d.flatten(), d.flatten())) for d in projected))
    shrink = [d * (limit / length) for d in delta] if length else list(delta)
    return projected, shrink, dict(per_tensor_dots=dots, ordinary_dot=sum(dots),
                                   ordinary_norm=length, projected_norm=limit, guard_projection=coeff)


def signed_jumps(log_z):
    return (log_z.diff(dim=-1), log_z.diff(dim=-2))


def edge_support(gt, valid, threshold):
    truth = signed_jumps(torch.where(valid, gt, 1.).log())
    paired = (valid[..., 1:] & valid[..., :-1], valid[..., 1:, :] & valid[..., :-1, :])
    return tuple((g, mask & (g.abs() > threshold)) for g, mask in zip(truth, paired))


def edge_loss(z, edges):
    changes = signed_jumps(z.clamp_min(.001).log())
    size = sum(int(mask.sum()) for _, mask in edges)
    if not size:
        raise ValueError('Guard or witness has no eligible depth discontinuity')
    return sum(F.smooth_l1_loss(p[mask], g[mask], beta=.05, reduction='sum')
               for p, (g, mask) in zip(changes, edges)) / size


def recover(runner, batch):
    raw = runner.forward(batch, TOKENS)
    points, mask, scale = (raw[name].float().cpu() for name in ('points', 'mask', 'metric_scale'))
    inferred = ma.recover_depth(points, mask, scale.log())
    return inferred, points[..., 2]


def paired_scores(batch, predictions, dense):
    target = batch['depth'][0]
    gt_valid = torch.isfinite(target) & (target > 0)
    support = {a: gt_valid & r['valid'][0] & torch.isfinite(r['depth'][0]) for a, r in predictions.items()}
    common = torch.stack(list(support.values())).all(0)
    n = int(common.sum())
    if n < 10:
        raise ValueError('Too little common depth support')
    edges = edge_support(target, common, .1) if dense else ()
    has_edges = any(bool(mask.any()) for _, mask in edges)
    rows = {}
    for arm, inferred in predictions.items():
        depth = inferred['depth'][0]
        values = measure(depth.numpy(), target.numpy(), common.numpy(), dense)
        if has_edges:
            z = torch.where(common, inferred['z_rel'][0], 1.).log()
            err = [abs(p[mask] - gt[mask]) for p, (gt, mask) in zip(signed_jumps(z), edges)]
            values['signed_jump_mae'] = float(torch.cat(err).mean())
        rows[arm] = dict(values, common_pixels=n, eligible_pixels=int(gt_valid.sum()),
                         native_pixels=int(support[arm].sum()))
    return rows


def restore_optimizer(optimizer, source):
    # AdamW keeps its step counters on CPU on MPS. Loading them can alias the
    # original tensors, unlike the moments that are copied to the model device.
    state = {k: dict(v, step=v['step'].clone()) for k, v in source['state'].items()}
    optimizer.load_state_dict(dict(source, state=state))


def trial(runner, state, selected, draw, guard_draw, witness):
    message = runner.model.load_state_dict(state['weights'], strict=False)
    if message.unexpected_keys:
        raise ValueError('R158 ordinary checkpoint contains unexpected parameters')
    restore_optimizer(runner.optimizer, state['optimizer'])
    runner.optimizer.zero_grad(set_to_none=True)
    if not all(math.isfinite(group['lr']) and group['lr'] > 0 for group in runner.optimizer.param_groups):
        raise ValueError('Missing ordinary checkpoint learning rates')
    sid, view, batch = runner.corpus.sample(draw, 0, 1, 'real')
    gid, _, _ = runner.corpus.sample(guard_draw, 0, 1, 'real')
    gview = 0
    guard = runner.corpus.get(gid, gview)
    row, _ = runner.corpus.rows[sid]
    grow, _ = runner.corpus.rows[gid]
    wrow, _ = runner.corpus.rows[witness.id]
    if tuple(x['role'] for x in (row, grow, wrow)) != ('train', 'train', 'dev'):
        raise ValueError('Fit, guard, or witness has the wrong split')
    if len({(x['dataset'], x['scene']) for x in (row, grow, wrow)}) != 3:
        raise ValueError('Fit, guard, or witness groups overlap')
    witness_batch = as_batch(witness)
    names, params = tuple(selected), tuple(selected.values())

    # One backward on a different labeled training frame, before any fit step.
    base_guard, z = recover(runner, guard)
    gt = guard['depth']
    support = base_guard['valid'] & torch.isfinite(gt) & (gt > 0)
    fixed_edges = edge_support(gt, support, .1)
    fixed_shift = base_guard['shift'].detach()[:, None, None]
    loss_guard = edge_loss(z + fixed_shift, fixed_edges)
    guard_grad = [g.detach().cpu() for g in torch.autograd.grad(loss_guard, params)]
    fixed = {'anchor': float(loss_guard.detach())}
    guard_predictions = {'anchor': {k: v.detach() for k, v in base_guard.items()}}
    del loss_guard, z, base_guard

    # The ordinary optimizer observes exactly the supervised fitting step.
    fused = runner.forward(batch, TOKENS)
    fused = {k: v.float().cpu() for k, v in fused.items() if v is not None}
    loss = evaluate_loss(fused, batch, runner.recipe, seed_of(SEED, draw, 0, 'loss'))
    loss.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(runner.active, 1., error_if_nonfinite=True))
    loss_value = float(loss.detach())
    del loss, fused
    with torch.no_grad():
        fit_predictions = {'anchor': recover(runner, batch)[0]}
        witnesses = {'anchor': recover(runner, witness_batch)[0]}
        runner.optimizer.step()
        runner.optimizer.zero_grad(set_to_none=True)
        base = tuple(state['weights'][name] for name in names)
        delta = [p.detach().cpu() - b for p, b in zip(params, base)]
        projected, norm_matched, diagnostic = protect(delta, guard_grad)

        for arm, offsets in (('ordinary', None), ('projected', projected), ('norm_matched', norm_matched)):
            if offsets is not None:
                for p, b, d in zip(params, base, offsets):
                    p.copy_(b + d)
            inferred, z = recover(runner, guard)
            fixed[arm] = float(edge_loss(z + fixed_shift, fixed_edges))
            guard_predictions[arm] = inferred
            witnesses[arm] = recover(runner, witness_batch)[0]
            fit_predictions[arm] = recover(runner, batch)[0]

    return dict(draw=draw, guard_draw=guard_draw, fit_id=sid, fit_stream=row['stream'], fit_view=view,
                guard_id=gid, guard_view=gview, witness_id=witness.id,
                data_digests={x['id']: x['staged_sha256'] for x in (row, grow, wrow)},
                tokens=TOKENS, regime='U', fit_loss=loss_value, unclipped_norm=norm,
                tensors=list(names), fixed_shift_edge_loss=fixed, **diagnostic,
                fit=paired_scores(batch, fit_predictions, row['dataset'] in ('ARKitScenes', 'Taskonomy')),
                guard=paired_scores(guard, guard_predictions, True),
                witness=paired_scores(witness_batch, witnesses, True))


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--after-codex-stage')
    args = parser.parse_args(argv[1:])
    print('Waiting for the shared training lock; no model is loaded', flush=True)
    with numerical_slot(wait=True):
        if args.after_codex_stage and not any(
                json.loads(p.read_text()).get('status') == 'completed'
                for p in QUEUE.parent.glob(f'{args.after_codex_stage}-*/done.json')):
            print(f'Awaiting Codex {args.after_codex_stage}; releasing the shared lock', flush=True)
            return 76
        cv2.setNumThreads(1)
        torch.set_num_threads(4)
        compat.install()
        out = HERE / 'experiments' / 'E006'
        if (out / 'done.json').exists():
            raise FileExistsError('E006 is already complete')
        plan = dict(protocol_sha256=sha256_file(out / 'protocol.md'), code_identity=code_identity(),
                    source_sha256=sha256_file(args.snapshot), seed=SEED, trials=[list(t) for t in TRIALS],
                    tokens=TOKENS, device='mps', loss_device='cpu', torch=str(torch.__version__))
        source = json.loads((S12 / 'training_source.json').read_text())
        anchor = S12 / 'runs' / 'R158' / 'latest.pt'
        released = json.loads((S12_CODE / 'analysis' / 'results' / 'identity.json').read_text())
        sha = sha256_file(anchor)
        if sha != released['checkpoints']['R158']['latest_sha256']:
            raise ValueError('Unexpected S12 R158 ordinary anchor')
        if (sha256_file(S12 / 'training_source.tar') != source['sha256']
                or ma.sha256_file(ma.CHECKPOINTS['moge2_vitl']) != WEIGHT_SHA):
            raise ValueError('S12 source or official initialization changed')
        plan.update(anchor_sha256=sha, initial_sha256=WEIGHT_SHA, s12_source_sha256=source['sha256'])
        identity = out / 'run.json'
        if identity.exists() and json.loads(identity.read_text()) != plan:
            raise ValueError('Refusing to resume a different E006 replay')
        save(identity, plan)
        state = torch.load(anchor, weights_only=True, map_location='cpu', mmap=True)
        if state['step'] != 384:
            raise ValueError('Expected the endpoint with matched AdamW state')
        options = argparse.Namespace(run='R158', encoder='late', seed=SEED, seconds=720,
                                     scale_lr=1e-5, cache=False, bf16=False)
        runner = Fit(options, out, source)
        runner.set_scope('late')
        selected = {n: p for n, p in sections(runner.params).items()
                    if not n.startswith(('normal_head.', 'scale_head.'))}
        witnesses = sorted((f for f in runner.corpus.dev.values() if f.dataset == 'ARKitScenes'), key=lambda f: f.id)
        if len(witnesses) != 4 or not all(n in state['weights'] for n in selected):
            raise ValueError('Unexpected witness or checkpoint schema')
        receipts = {}
        for index, (draw, guard) in enumerate(TRIALS):
            result = out / f'trial_{draw:02d}.json'
            if not result.exists():
                runner.check(draw, True)
                measurements = trial(runner, state, selected, draw, guard, witnesses[index % 4])
                torch.mps.synchronize()
                torch.mps.empty_cache()
                save(result, dict(measurements, resources=runner.check(draw, True)))
                print(f'Finished E006 fit draw {draw} against guard draw {guard}', flush=True)
            receipts[result.name] = sha256_file(result)
        save(out / 'done.json', dict(plan, status='complete', trial_receipts=receipts))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
