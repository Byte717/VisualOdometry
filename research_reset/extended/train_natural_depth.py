"""Run E028 only for an architecture that passes the verified synthetic gate."""

import argparse
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from depthModelMax.v5.backend import empty_cache, memory_report, select_device
from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s10.train import mac_memory
from research_reset.architecture_v1.s12.probe import SCRATCH as S12_SCRATCH, save
from research_reset.architecture_v1.s12.train import WEIGHT_SHA, numerical_slot
from research_reset.models import moge_adapter as ma
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from .architecture_decision import read_gates, verified_study
from .appearance_intervention import readout as reference_depth
from .distribution_queue import verify_source
from .natural_depth_readout import LOG_MAX, LOG_MIN, NaturalDepthDecoder
from .plane_charts import checkpoint, weights_hash
from .replay import score_case, summarize
from .train_relative_depth_graph import assert_resources


HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended'
FIT_FILE = HERE / 'experiments' / 'E026' / 'inputs.json'
TOKENS = 1200
SEEDS = (11117, 27311)
STEPS = 128
CAPTURE_ROOT = S12_SCRATCH / 'runs' / 'R158' / 'latest.pt'


def frozen_frames():
    reservation = json.loads(FIT_FILE.read_text())
    records = reservation['records']
    if (reservation['status'] != 'frozen_for_pilot' or reservation['tokens'] != TOKENS
            or len(records) != 40 or {r['role'] for r in records} != {'train', 'dev'}
            or sum(r['role'] == 'train' for r in records) != 32
            or len({(r['family'], r['group']) for r in records}) != 40
            or len({r['id'] for r in records}) != 40):
        raise ValueError('The input manifest is not the registered group-disjoint E026 pilot')
    for record in records:
        path = Path(record['path'])
        if sha256_file(path) != record['sha256']:
            raise ValueError(f'Frozen E026 input changed: {record["id"]}')
    return records


def frame_arrays(record):
    with np.load(record['path'], allow_pickle=False) as data:
        rgb, labels, camera = (data[key] for key in ('rgb', 'z', 'intrinsics'))
    if (rgb.dtype != np.uint8 or list(rgb.shape) != record['rgb_shape']
            or list(labels.shape) != record['label_shape']):
        raise ValueError(f'Unexpected stored raster: {record["id"]}')
    return rgb, labels.astype(np.float32), camera


@torch.inference_mode()
def cache_reference(records, cache, identity, device, deadline, swap):
    """Cache RGB encoder output and full official readouts only on admitted roles."""
    cache.mkdir(parents=True, exist_ok=True)
    initial_missing = [r for r in records if r['role'] == 'dev' and not (cache/f'initial_{r["id"]}.pt').exists()]
    adapted_missing = [r for r in records if not (cache/f'adapted_{r["id"]}.pt').exists()]
    if not initial_missing and not adapted_missing:
        return
    assert_resources(deadline, swap)
    model, _ = ma.load_moge2('moge2_vitl', str(device))
    for record in initial_missing:
        assert_resources(deadline, swap)
        rgb, labels, _ = frame_arrays(record)
        image = torch.from_numpy(rgb)[None].to(device, torch.float32) / 255.
        enc = ma.encode(model, image, TOKENS)
        enc['image_hw'] = labels.shape
        decoded = ma.decode(model, enc)
        baseline = torch.from_numpy(reference_depth(decoded['points'], decoded['mask'], decoded['log_scale'])[0])
        checkpoint(cache/f'initial_{record["id"]}.pt', identity=identity, sample=record['sha256'],
                   baseline=baseline)
    if adapted_missing:
        state = torch.load(CAPTURE_ROOT, map_location='cpu', weights_only=True, mmap=True)
        if state['step'] != 384 or model.load_state_dict(state['weights'], strict=False).unexpected_keys:
            raise ValueError('Unexpected R158 checkpoint schema or step')
        del state
        for index, record in enumerate(adapted_missing):
            assert_resources(deadline, swap)
            rgb, labels, _ = frame_arrays(record)
            image = torch.from_numpy(rgb)[None].to(device, torch.float32) / 255.
            enc = ma.encode(model, image, TOKENS)
            payload = dict(features=enc['features'].cpu(), identity=identity, sample=record['sha256'])
            if record['role'] == 'dev':
                enc['image_hw'] = labels.shape
                decoded = ma.decode(model, enc)
                payload['baseline'] = torch.from_numpy(reference_depth(
                    decoded['points'], decoded['mask'], decoded['log_scale'])[0])
            checkpoint(cache/f'adapted_{record["id"]}.pt', **payload)
            if (index + 1) % 8 == 0 or index + 1 == len(adapted_missing):
                print(f'E028 frozen RGB features: {index+1}/{len(adapted_missing)} in this attempt', flush=True)
    del model
    empty_cache(device)


def cached_tensor(path, record, identity):
    data = torch.load(path, map_location='cpu', weights_only=True)
    if data['identity'] != identity or data['sample'] != record['sha256']:
        raise ValueError(f'Refusing to reuse a different input or frozen checkpoint: {path}')
    return data


def prepare(records, cache, identity):
    fitting, dev = [], []
    for record in records:
        rgb, labels, camera = frame_arrays(record)
        rgb = F.interpolate(torch.from_numpy(rgb)[None].float()/255., labels.shape,
                            mode='bilinear', align_corners=False, antialias=True)
        adapted = cached_tensor(cache/f'adapted_{record["id"]}.pt', record, identity)
        features = adapted['features']
        valid = np.isfinite(labels) & (labels > 0)
        if int(valid.sum()) != record['eligible_pixels']:
            raise ValueError(f'Label eligibility changed: {record["id"]}')
        if record['role'] == 'train':
            rays = torch.from_numpy(np.flatnonzero(valid))
            fitting.append((features, rgb, rays, torch.from_numpy(np.log(labels[valid]))))
        else:
            initial = cached_tensor(cache/f'initial_{record["id"]}.pt', record, identity)
            baselines = {'initial': initial['baseline'].numpy(), 'R158': adapted['baseline'].numpy()}
            dev.append((record, features, rgb, labels, camera, baselines))
    return fitting, dev


def fit(arm, seed, mechanism, samples, plan, target, device, deadline, swap, *, make_model=NaturalDepthDecoder):
    torch.manual_seed(seed)
    model = make_model(samples[0][0].shape[1], mechanism)
    initial = weights_hash(model)
    count = sum(p.numel() for p in model.parameters())
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    sampler = torch.Generator().manual_seed(seed + 683)
    step, history = 0, []
    if target.exists():
        prior = torch.load(target, map_location='cpu', weights_only=True)
        if prior['plan'] != plan or prior['initial'] != initial:
            raise ValueError('Cannot resume E028 from mismatched run inputs')
        model.load_state_dict(prior['weights'])
        optimizer.load_state_dict(prior['optimizer'])
        sampler.set_state(prior['sampler'])
        step, history = prior['step'], prior['history']

    def preserve():
        checkpoint(target, plan=plan, initial=initial, step=step, history=history,
                   weights=model.state_dict(), optimizer=optimizer.state_dict(), sampler=sampler.get_state())

    limit = 32 if mechanism == 'E020' else 4096
    while step < STEPS:
        try:
            assert_resources(deadline, swap)
        except (TimeoutError, RuntimeError):
            preserve()
            raise
        features, rgb, ids, truth = samples[int(torch.randint(len(samples), (), generator=sampler))]
        selected = torch.randperm(len(ids), generator=sampler)[:limit]
        loss = model.training_loss(features.to(device), rgb.to(device), ids[selected].to(device),
                                   truth[selected].to(device), ordinary=arm == 'ordinary')
        if not torch.isfinite(loss):
            preserve()
            raise ArithmeticError(f'Nonfinite E028 objective: {arm}/{seed}/{step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        step += 1
        history.append(float(loss.detach()))
        if step % 64 == 0:
            preserve()
            print(f'E028 {mechanism} {arm} seed={seed}: update {step}, loss {history[-1]:.5f}', flush=True)
    return model.eval(), dict(seed=seed, arm=arm, init=initial, params=count, path=str(target),
                              sha256=sha256_file(target))


@torch.inference_mode()
def evaluate(models, dev, seed, mechanism, device, deadline, swap):
    rows = []
    for record, features, rgb, labels, camera, baselines in dev:
        assert_resources(deadline, swap)
        features, rgb = features.to(device), rgb.to(device)
        ordinary = models['ordinary'].predict(features, rgb, ordinary=True)['point']
        posterior = models['candidate'].predict(features, rgb, ordinary=False)
        predictions = dict(baselines, ordinary=ordinary, candidate=posterior['point'], mode=posterior['mode'])
        case = dict(panel=f'natural_development_seed_{seed}', family=record['family'], scene=record['group'],
                    id=record['id'], tokens=TOKENS, regime='U', role='development', mechanism=mechanism, seed=seed)
        valid = np.isfinite(labels) & (labels > 0)
        supported = {name: valid & np.isfinite(depth) & (depth > 0) for name, depth in predictions.items()}
        shared = np.logical_and.reduce(list(supported.values()))
        if shared.sum() < 10:
            rows.extend(dict(case, arm=name, pixels=int(shared.sum()), gt_pixels=int(valid.sum()),
                             coverage=float(mask.sum()/valid.sum()), common_coverage=float(shared.sum()/valid.sum()),
                             status='insufficient_common_support') for name, mask in supported.items())
            continue
        truth = np.log(labels[shared])
        low, high = (posterior[key][shared] for key in ('low', 'high'))
        for row in score_case(case, labels, camera, predictions, treated=None):
            if row['arm'] == 'candidate':
                row.update(interval_coverage=float(((truth >= low) & (truth <= high)).mean()),
                           interval_log_width=float((high-low).mean()))
                if mechanism == 'E021':
                    row.update(bin_saturation=float(((truth < LOG_MIN) | (truth > LOG_MAX)).mean()),
                               ray_entropy=float(np.mean(posterior['entropy'][shared])))
                else:
                    row.update(mode_probability=max(posterior['probability']))
            rows.append(row)
    return rows


def development_gate(summary, observations, *, arms=5, panel_prefix='natural_development_seed_'):
    """Apply the pre-registered E028 screen to the primary posterior point output."""
    expected = 2 * 8 * arms
    complete = len(observations) == expected and all(r['status'] == 'ok' for r in observations)
    groups = {(r['panel'], r['family'], r['arm']): r for r in summary}
    checks = []
    for seed in SEEDS:
        panel = f'{panel_prefix}{seed}'
        for family in ('ARKitScenes', 'Argoverse2'):
            candidate = groups[panel, family, 'candidate']
            for arm in ('ordinary', 'R158', 'initial'):
                reference = groups[panel, family, arm]
                tolerances = dict(abs_rel=0., aligned_abs_rel=.005, wide_error=.02)
                if family == 'ARKitScenes':
                    tolerances.update(edge_f1=.01, normal_mae_deg=1.)
                for metric, margin in tolerances.items():
                    enough = candidate.get(metric+'_groups') == 4 and reference.get(metric+'_groups') == 4
                    delta = float(candidate[metric]-reference[metric]) if enough else None
                    degradation = -delta if metric == 'edge_f1' and enough else delta
                    passed = enough and (degradation < 0 if metric == 'abs_rel' else degradation <= margin)
                    checks.append(dict(seed=seed, family=family, ref=arm, metric=metric, delta=delta,
                                       promotion_margin=margin, passed=bool(passed)))
    return dict(passed=complete and all(r['passed'] for r in checks), complete=complete, comparisons=checks)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mechanism', choices=('E020', 'E021'), required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--wait-turn', action='store_true')
    args = parser.parse_args(argv[1:])
    mechanism = args.mechanism
    parent, synthetic = verified_study(mechanism, SCRATCH/'sources')
    passes, deltas = read_gates(mechanism, parent)
    if not passes:
        raise ValueError(f'{mechanism} did not meet its preregistered transfer gate')
    verify_source(args.snapshot)
    out = HERE / 'experiments' / 'E028' / mechanism
    scratch = SCRATCH / 'E028' / mechanism
    if (out/'done.json').exists():
        raise FileExistsError(f'E028 already scored {mechanism}')
    with numerical_slot(wait=args.wait_turn):
        started = time.monotonic()
        deadline = started + 900
        verify_source(args.snapshot)
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        compat.install()
        device = select_device('mps')
        if device.type != 'mps':
            raise RuntimeError(f'E028 expects MPS, discovered {device}')
        swap, _ = mac_memory()
        assert_resources(deadline, swap)
        reserve = 1_000_000_000
        retained = sum(p.stat().st_size for p in SCRATCH.rglob('*') if p.is_file() and not p.is_symlink())
        if retained + reserve > 30_000_000_000 or shutil.disk_usage(SCRATCH).free < 20_000_000_000 + reserve:
            raise RuntimeError(f'Insufficient E028 cache headroom; campaign scratch currently {retained:,} bytes')
        recorded_anchor = json.loads((HERE/'experiments'/'E006'/'done.json').read_text())['anchor_sha256']
        weights = dict(initial=sha256_file(ma.CHECKPOINTS['moge2_vitl']), R158=sha256_file(CAPTURE_ROOT))
        if weights != {'initial': WEIGHT_SHA, 'R158': recorded_anchor}:
            raise ValueError('R158 or the untouched MoGe-2 asset differs from the examined checkpoints')
        identity = dict(weights=weights, inputs=sha256_file(FIT_FILE), tokens=TOKENS, torch=str(torch.__version__),
                        cache_source=sha256_file(Path(__file__)), adapter_source=sha256_file(Path(ma.__file__)))
        plan = dict(identity, source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                    protocol_sha256=sha256_file(out.parent/'protocol.md'), steps=STEPS, seeds=list(SEEDS),
                    synthetic_source=synthetic['source_sha256'], synthetic_deltas=deltas, device=str(device))
        records = frozen_frames()
        out.mkdir(parents=True, exist_ok=True)
        scratch.mkdir(parents=True, exist_ok=True)
        plan_path = out/'plan.json'
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError('Existing E028 plan differs')
        save(plan_path, plan)
        cache = SCRATCH/'E028'/'features'
        cache_reference(records, cache, identity, device, deadline, swap)
        fitting, dev = prepare(records, cache, identity)
        rows, runs = [], []
        for seed in SEEDS:
            models = {}
            for arm in ('ordinary', 'candidate'):
                models[arm], run = fit(arm, seed, mechanism, fitting, plan, scratch/f'{arm}-{seed}.pt',
                                       device, deadline, swap)
                runs.append(run)
            if len({r['init'] for r in runs if r['seed'] == seed}) != 1 or len({r['params'] for r in runs}) != 1:
                raise ValueError('Natural readouts are not matched by parameter count and initialization')
            observations = evaluate(models, dev, seed, mechanism, device, deadline, swap)
            rows.extend(observations)
            save(out/f'seed_{seed}.json', observations)
            del models
        summary, differences = summarize(rows, 'E028', extra_references=('ordinary',),
                                         extra_metrics=('interval_coverage', 'interval_log_width', 'bin_saturation',
                                                        'ray_entropy', 'mode_probability'),
                                         primary_reference='R158')
        for name, values in (('per_scene', rows), ('summary', summary), ('paired_changes', differences)):
            write_csv(out/f'{name}.csv', values)
        gate = development_gate(summary, rows)
        save(out/'development_gate.json', gate)
        save(out/'done.json', dict(plan, status='complete', runs=runs, rows=len(rows),
                                  cache_sha256={p.name: sha256_file(p) for p in cache.glob('*.pt')},
                                  successful_rows=sum(r['status'] == 'ok' for r in rows),
                                  gate_passed=gate['passed'], seconds=time.monotonic()-started,
                                  **memory_report(device)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
