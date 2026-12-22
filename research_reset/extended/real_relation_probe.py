"""Test relative-depth information in fixed natural-image encoder features."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from depthModelMax.v5.backend import select_device
from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s10.train import mac_memory
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.train import WEIGHT_SHA, numerical_slot
from research_reset.models import moge_adapter as ma
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .distribution_queue import verify_source
from .plane_charts import checkpoint, weights_hash
from .train_natural_depth import CAPTURE_ROOT, FIT_FILE, TOKENS, cache_reference, frozen_frames, prepare
from .train_relative_depth_graph import assert_resources


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1]/'DepthModelMax_Research'/'.scratch'/'research_reset_extended'/'E043'
SEEDS, STEPS, TRIPLETS = (11117, 27311), 192, 512


class RelationProbe(nn.Module):
    def __init__(self, features, pairwise):
        super().__init__()
        self.pairwise = pairwise
        self.endpoint = nn.Sequential(nn.Linear(features+2, 32), nn.LayerNorm(32), nn.SiLU())
        self.compare = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, ray0, ray1):
        a, b = self.endpoint(ray0), self.endpoint(ray1)
        if self.pairwise:
            forward = self.compare(torch.cat((a, b), dim=-1))
            backward = self.compare(torch.cat((b, a), dim=-1))
        else:
            forward = self.compare(torch.cat((a, a), dim=-1))
            backward = self.compare(torch.cat((b, b), dim=-1))
        return ((forward-backward)/2).squeeze(-1)


def triplets(sample, ids, shape):
    identity = int.from_bytes(hashlib.sha256(f'E043:{sample}'.encode()).digest()[:4], 'big')
    rng = np.random.default_rng(identity)
    height, width = shape
    candidates = rng.choice(ids, size=(32768, 3))
    y, x = np.divmod(candidates, width)
    coords = np.stack(((x+.5)/width, (y+.5)/height), axis=-1)
    distance = np.linalg.norm(coords-np.roll(coords, -1, axis=1), axis=-1)
    legal = (distance > .30).all(axis=-1)
    if int(legal.sum()) < TRIPLETS:
        raise ValueError(f'{sample}: only {int(legal.sum())} eligible triplets at matched support')
    return candidates[legal][:TRIPLETS], coords[legal][:TRIPLETS].astype(np.float32)


def endpoints(features, xy):
    coords = torch.from_numpy(xy).reshape(1, 1, -1, 2)
    sampled = F.grid_sample(features, coords*2.-1., mode='bilinear', padding_mode='border', align_corners=False)
    sampled = sampled[0, :, 0].T.reshape(TRIPLETS, 3, features.shape[1])
    return torch.cat((sampled, torch.from_numpy(xy)), dim=-1)


def expected_ratio(logz):
    return logz - np.roll(logz, -1, axis=-1)


def features_and_labels(records, fit, dev):
    training_features, training_targets, development = [], [], []
    for record, (features, rgb, ids, depth) in zip((r for r in records if r['role'] == 'train'), fit):
        chosen, xy = triplets(record['id'], ids.numpy(), rgb.shape[-2:])
        relative = depth[torch.searchsorted(ids, torch.from_numpy(chosen))]
        training_features.append(endpoints(features, xy))
        training_targets.append(torch.from_numpy(expected_ratio(relative.numpy())))
    for record, features, _, z, _, baseline in dev:
        support = np.isfinite(z)&(z > 0)
        common = support.copy()
        for estimate in baseline.values():
            common &= np.isfinite(estimate)&(estimate > 0)
        chosen, xy = triplets(record['id'], np.flatnonzero(common), z.shape)
        truth = expected_ratio(np.log(z.ravel()[chosen]))
        control = {arm: expected_ratio(np.log(values.ravel()[chosen])) for arm, values in baseline.items()}
        development.append((record, endpoints(features, xy), truth, control, int(support.sum()), int(common.sum())))
    return torch.cat(training_features), torch.cat(training_targets), development


def trained(arm, seed, rays, truth, plan, deadline, swap):
    torch.manual_seed(seed)
    model = RelationProbe(rays.shape[-1]-2, pairwise=arm == 'relative')
    init = weights_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    random = torch.Generator().manual_seed(seed+523)
    path = SCRATCH/f'{arm}-{seed}.pt'
    step = 0
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['plan'] != plan or saved['init'] != init:
            raise ValueError('Probe checkpoint identity mismatch')
        model.load_state_dict(saved['weights'])
        optimizer.load_state_dict(saved['optimizer'])
        random.set_state(saved['rng'])
        step = saved['step']
    while step < STEPS:
        if step % 16 == 0:
            assert_resources(deadline, swap)
        ids = torch.randint(len(rays), (96,), generator=random)
        xyz = rays[ids]
        predicted = model(xyz, xyz.roll(-1,dims=1))
        objective = F.smooth_l1_loss(predicted, truth[ids], beta=.10)
        if not torch.isfinite(objective):
            raise ArithmeticError('Nonfinite E043 probe loss')
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        step += 1
        if step % 96 == 0:
            checkpoint(path, plan=plan, init=init, step=step, rng=random.get_state(),
                       weights=model.state_dict(), optimizer=optimizer.state_dict())
            print(f'E043 {arm} seed={seed} step={step}, loss={float(objective):.5f}', flush=True)
    return model.eval(), dict(arm=arm, seed=seed, init=init, params=sum(p.numel() for p in model.parameters()),
                              path=str(path), sha256=sha256_file(path))


@torch.inference_mode()
def evaluate(models, seed, development):
    for item, rays, truth, baseline, total, common in development:
        output = dict(baseline)
        for arm, model in models.items():
            output[arm] = model(rays, rays.roll(-1,dims=1)).numpy()
        salient = abs(truth) >= .10
        if not salient.any():
            raise ValueError(f'{item["id"]}: no ordered triplet edges at the predeclared threshold')
        for arm, estimate in output.items():
            if not np.isfinite(estimate).all():
                raise ValueError(f'{arm} returned nonfinite relative depths: {item["id"]}')
            yield dict(arm=arm, seed=seed, family=item['family'], group=item['group'], id=item['id'],
                       rays=int(truth.size), eligible_pixels=total, paired_pixels=common,
                       log_ratio_mae=float(abs(truth-estimate).mean()),
                       wrong_order=float((truth[salient]*estimate[salient] <= 0.).mean()),
                       cycle_mae=float(abs(estimate.sum(-1)).mean()))


def summary(rows):
    metrics = ('log_ratio_mae', 'wrong_order', 'cycle_mae')
    groups = defaultdict(dict)
    for r in rows:
        groups[r['arm'], r['family']][r['seed'], r['group']] = r
    table, contrasts = [], []
    rng = np.random.default_rng(77623)
    seed = rng.integers(len(SEEDS), size=(4000, len(SEEDS), 1))
    views = rng.integers(4, size=(4000, 1, 4))
    for (arm, family), subset in groups.items():
        scenes = sorted({group for _,group in subset})
        assert len(scenes) == 4 and len(subset) == len(SEEDS)*4
        table.append(dict(arm=arm, family=family, groups=4,
                          **{metric: float(np.mean([r[metric] for r in subset.values()])) for metric in metrics}))
        if arm == 'relative':
            continue
        candidate = groups['relative', family]
        for metric in metrics:
            difference = np.array([[candidate[s, k][metric]-subset[s, k][metric] for k in scenes] for s in SEEDS])
            low, high = np.quantile(difference[seed, views].mean(axis=(1, 2)), [.025, .975])
            contrasts.append(dict(arm='relative', ref=arm, family=family, metric=metric,
                                  delta=float(difference.mean()), low=float(low), high=float(high)))
    return table, contrasts


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E043'
    if (out/'done.json').exists():
        raise FileExistsError('E043 already completed')
    with numerical_slot(wait=args.wait_turn):
        start = time.monotonic()
        deadline = start+420
        verify_source(args.snapshot)
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        compat.install()
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E043 requires the validated MPS feature extraction path: {device}')
        swap, _ = mac_memory()
        assert_resources(deadline, swap)
        expected = json.loads((HERE/'experiments'/'E006'/'done.json').read_text())['anchor_sha256']
        weights = dict(initial=sha256_file(ma.CHECKPOINTS['moge2_vitl']), R158=sha256_file(CAPTURE_ROOT))
        if weights != {'initial': WEIGHT_SHA, 'R158': expected}:
            raise ValueError('Official or R158 checkpoint identity differs')
        records = frozen_frames()
        identity = dict(weights=weights, inputs=sha256_file(FIT_FILE), tokens=TOKENS, torch=str(torch.__version__),
                        adapter=sha256_file(Path(ma.__file__)), run_source=sha256_file(args.snapshot))
        plan = dict(identity, code_identity=code_identity(), protocol=sha256_file(out/'protocol.md'),
                    seeds=list(SEEDS), steps=STEPS, triplets=TRIPLETS, feature_device=str(device), fit_device='cpu')
        plan_file = out/'plan.json'
        if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
            raise ValueError('Existing E043 probe plan differs')
        save(plan_file, plan)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        cache = SCRATCH/'features'
        cache_reference(records, cache, identity, device, deadline, swap)
        fit, dev = prepare(records, cache, identity)
        rays, truth, development = features_and_labels(records, fit, dev)
        rows, runs = [], []
        for seed in SEEDS:
            models = {}
            for arm in ('ordinary', 'relative'):
                models[arm], record = trained(arm, seed, rays, truth, plan, deadline, swap)
                runs.append(record)
            assert len({r['init'] for r in runs if r['seed'] == seed}) == 1
            assert len({r['params'] for r in runs}) == 1
            observations = list(evaluate(models, seed, development))
            save(out/f'seed_{seed}.json', observations)
            rows.extend(observations)
        estimates, comparisons = summary(rows)
        for name, output in (('per_scene', rows), ('summary', estimates), ('paired_changes', comparisons)):
            write_csv(out/f'{name}.csv', output)
        save(out/'done.json', dict(plan, status='complete', runs=runs, rows=len(rows), elapsed=time.monotonic()-start))
        print(f'E043 complete: {len(rows)} scene-arm observations', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
