"""Train a real-RGB log-depth readout with an explicit orthogonal detail subspace."""

import argparse
import json
import math
from pathlib import Path
import time

import cv2
import torch
from torch import nn
import torch.nn.functional as F

from depthModelMax.v5.backend import memory_report, select_device
from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s10.train import mac_memory
from research_reset.architecture_v1.s12.probe import save
from research_reset.architecture_v1.s12.train import numerical_slot
from research_reset.prep.net import sha256_file
from .distribution_queue import verify_source
from .natural_depth_readout import NaturalDepthDecoder
from .replay import score_case, summarize
from .train_natural_depth import FIT_FILE, SEEDS, STEPS, TOKENS, development_gate, fit, frozen_frames, prepare
from .train_relative_depth_graph import assert_resources


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1]/'DepthModelMax_Research'/'.scratch'/'research_reset_extended'
MODES = 5


def dct_basis(length, reference):
    rows = torch.arange(length, device=reference.device, dtype=reference.dtype)
    modes = torch.arange(MODES, device=reference.device, dtype=reference.dtype)
    normalizer = torch.sqrt((1.+(modes != 0).to(reference.dtype))/length)
    return torch.cos((rows[:, None]+.5)*modes*(math.pi/length))*normalizer


def projection(image, vertical, horizontal):
    return vertical @ (vertical.T @ image @ horizontal) @ horizontal.T


class OrthogonalReadout(NaturalDepthDecoder):
    def __init__(self, features, _mechanism):
        super().__init__(features, 'E020')
        self.head = nn.Conv2d(24, 1, 1, bias=False)
        self.low = nn.Linear(24*16, MODES**2)
        nn.init.zeros_(self.low.weight)
        nn.init.zeros_(self.low.bias)
        nn.init.zeros_(self.head.weight)

    def log_depth(self, features, rgb, ordinary):
        tokens = self.context(features)
        # A fixed grid retains camera/layout cues before the global coefficient head.
        context = F.interpolate(tokens, (4, 4), mode='bilinear', align_corners=False)
        height, width = rgb.shape[-2:]
        coefficients = self.low(context.flatten(1)).reshape(-1, MODES, MODES)*math.sqrt(height*width)
        full_context = F.interpolate(tokens, rgb.shape[-2:], mode='bilinear', align_corners=False)
        detail = self.head(self.fusion(torch.cat((full_context, self.rgb_skip(rgb)), dim=1)))[:, 0]
        v, u = (dct_basis(length, detail) for length in detail.shape[-2:])
        low = v @ coefficients @ u.T
        if not ordinary:
            detail = detail-projection(detail, v, u)
        return 1.1+low+detail

    def training_loss(self, features, rgb, ids, truth_log, ordinary):
        prediction = self.log_depth(features, rgb, ordinary)[0].flatten().index_select(0, ids)
        return F.smooth_l1_loss(prediction, truth_log, beta=.10)

    @torch.inference_mode()
    def predict(self, features, rgb, ordinary):
        return self.log_depth(features, rgb, ordinary)[0].exp().cpu().numpy()


def registered_cache(records):
    source = HERE/'experiments'/'E043'/'done.json'
    receipt = json.loads(source.read_text())
    if (receipt['inputs'] != sha256_file(FIT_FILE) or receipt['tokens'] != TOKENS
            or (HERE/'logs'/'E043.exit').read_text().strip() != '0'):
        raise ValueError('E043 feature cache does not match the frozen inputs')
    keys = ('weights', 'inputs', 'tokens', 'torch', 'adapter', 'run_source')
    identity = {key: receipt[key] for key in keys}
    cache = SCRATCH/'E043'/'features'
    files = [cache/f'adapted_{r["id"]}.pt' for r in records]
    files.extend(cache/f'initial_{r["id"]}.pt' for r in records if r['role'] == 'dev')
    return cache, identity, dict(parent_receipt_sha256=sha256_file(source),
                                 hashes={p.name:sha256_file(p) for p in files})


@torch.inference_mode()
def evaluate(models, dev, seed, device, deadline, swap):
    rows = []
    for record, features, rgb, labels, camera, baselines in dev:
        assert_resources(deadline, swap)
        features, rgb = features.to(device), rgb.to(device)
        predictions = dict(baselines)
        for arm, model in models.items():
            predictions[arm] = model.predict(features, rgb, ordinary=arm == 'ordinary')
        case = dict(panel=f'orthogonal_dev_seed_{seed}', family=record['family'], scene=record['group'],
                    id=record['id'], tokens=TOKENS, regime='U', seed=seed, role='development')
        rows.extend(score_case(case, labels, camera, predictions, treated=None))
    return rows


def report(out, plan, runs, rows, reporting):
    summary, comparisons = summarize(rows, 'E046', extra_references=('ordinary',), primary_reference='R158')
    gate = development_gate(summary, rows, arms=4, panel_prefix='orthogonal_dev_seed_')
    for name, data in (('per_scene', rows), ('summary', summary), ('paired_changes', comparisons)):
        write_csv(out/f'{name}.csv', data)
    save(out/'development_gate.json', gate)
    save(out/'done.json', dict(plan, runs=runs, rows=len(rows), gate_passed=gate['passed'], **reporting))
    print(f'E046 natural-development screen: {"pass" if gate["passed"] else "does not advance"}', flush=True)


def finalize_observations(out, snapshot, previous_source):
    """Recover the saved E046 observations after a report-only failure."""
    plan = json.loads((out/'plan.json').read_text())
    if plan['source_sha256'] != sha256_file(previous_source):
        raise ValueError('Stored E046 observations belong to a different training snapshot')
    expected_ids = {r['id'] for r in frozen_frames() if r['role'] == 'dev'}
    rows, runs = [], []
    for seed in SEEDS:
        observations = json.loads((out/f'seed_{seed}.json').read_text())
        required = {(arm, sample) for arm in ('initial', 'R158', 'ordinary', 'candidate') for sample in expected_ids}
        if len(observations) != len(required) or {(r['arm'],r['id']) for r in observations} != required:
            raise ValueError(f'Incomplete E046 observations for seed {seed}')
        rows.extend(observations)
        for arm in ('ordinary','candidate'):
            target = SCRATCH/'E046'/f'{arm}-{seed}.pt'
            state = torch.load(target, map_location='cpu', weights_only=True)
            if state['step'] != STEPS or state['plan'] != plan:
                raise ValueError(f'Incomplete or different E046 fit checkpoint: {target}')
            runs.append(dict(seed=seed, arm=arm, init=state['initial'], path=str(target),
                             params=sum(t.numel() for t in state['weights'].values()), sha256=sha256_file(target)))
        if len({r['init'] for r in runs if r['seed'] == seed}) != 1 or len({r['params'] for r in runs}) != 1:
            raise ValueError('Stored E046 fits are not matched')
    failed_exit = int((HERE/'logs'/'E046-v1.exit').read_text())
    report(out, plan, runs, rows, dict(report_source_sha256=sha256_file(snapshot),
                                      prior_wrapper_exit=failed_exit, seconds=None, report_only=True))


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    parser.add_argument('--finalize-observations', metavar='TRAINING_SNAPSHOT', type=Path)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    out = HERE/'experiments'/'E046'
    if (out/'done.json').exists():
        raise FileExistsError('E046 already completed')
    if args.finalize_observations:
        torch.set_num_threads(1)
        finalize_observations(out, args.snapshot, args.finalize_observations)
        return 0
    with numerical_slot(wait=args.wait_turn):
        start = time.monotonic()
        deadline = start+900
        verify_source(args.snapshot)
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E046 expects MPS, discovered {device}')
        swap, _ = mac_memory()
        assert_resources(deadline, swap)
        records = frozen_frames()
        cache, identity, provenance = registered_cache(records)
        fitting, dev = prepare(records, cache, identity)
        scratch = SCRATCH/'E046'
        scratch.mkdir(parents=True, exist_ok=True)
        plan = dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                    protocol_sha256=sha256_file(out/'protocol.md'), fits=provenance, tokens=TOKENS, modes=MODES,
                    seeds=list(SEEDS), steps=STEPS, device=str(device), precision='float32')
        path = out/'plan.json'
        if path.exists() and json.loads(path.read_text()) != plan:
            raise ValueError('E046 experiment plan differs')
        save(path, plan)
        runs, rows = [], []
        for seed in SEEDS:
            models = {}
            for arm in ('ordinary', 'candidate'):
                model, run = fit(arm, seed, 'E046', fitting, plan, scratch/f'{arm}-{seed}.pt',
                                 device, deadline, swap, make_model=OrthogonalReadout)
                models[arm] = model
                runs.append(run)
            if len({r['init'] for r in runs if r['seed'] == seed}) != 1 or len({r['params'] for r in runs}) != 1:
                raise ValueError('E046 control initialization differs')
            observations = evaluate(models, dev, seed, device, deadline, swap)
            rows.extend(observations)
            save(out/f'seed_{seed}.json', observations)
            del models
        report(out, plan, runs, rows, dict(seconds=time.monotonic()-start, **memory_report(device)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
