"""Execute one V5 scheduler job under V4's process receipt and GPU ownership contract."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from ..v4 import gpu
from ..v4.common import (DataIntegrityError, EXIT_INTERRUPTED, append_line, classify_exception, now, read_json,
                         register_worker_launch, sha256_file, write_json)
from ..v4.train import Stopper, load_verified_checkpoint
from .config import (CONTROLLED_TOKENS, DEV_DOMAINS, HISTORICAL_DOMAINS, NATIVE_TOKENS, NOVEL_DOMAINS, STUDENTS,
                     TEACHER, Paths, Recipe, digest)


def teacher_job(paths, spec, frozen, device, stop, jd):
    import numpy as np
    import torch
    from ..v4 import teacher as cache
    from ..v4.storage import require_space
    from . import data, models

    shard = spec['shard']
    shards_for_slot = {name: shards[shard] for name, shards in frozen['teacher'].items()}
    streams = {s.name: s for s in data.training_splits(frozen)}
    results = {}
    estimator = None
    inference = 0.
    started = time.monotonic()
    class TimedTeacher:
        def predict(self, image, K):
            nonlocal inference
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            result = estimator.predict(image, K)
            torch.cuda.synchronize(device)
            inference += time.perf_counter() - start
            return result
    timed = TimedTeacher()
    try:
        for name, item in shards_for_slot.items():
            target, identity = Path(item['path']), item['identity']
            rows = np.asarray(identity['row_selection'], dtype=np.int64)
            if (target / 'COMPLETE').is_file():
                cache.verify_shard(target, identity)
                results[name] = {'status': 'reused', 'entries': len(rows), 'new_teacher_seconds': 0.}
                continue
            if target.resolve().is_relative_to((paths.runs / '_v4').resolve()):
                raise DataIntegrityError(f'source V4 teacher shard changed: {target}')
            if estimator is None:
                estimator = models.teacher_estimator(paths, device)
            h, w = identity['hw']
            require_space(paths.teacher_cache, len(rows) * h * w * 5)
            val_rows = [r['rows'] for r in frozen['splits']['dev'] if r['path'] == identity['split_path']]
            prior = inference
            run = cache.build_shard(timed, streams[name], rows, target, identity, device, log_every=50, stopper=stop,
                                    dev_rows=[row for group in val_rows for row in group])
            if run['status'] != 'ok':
                raise InterruptedError(f'teacher cache paused: {name} {run}')
            results[name] = {**run, 'new_teacher_seconds': inference - prior}
    finally:
        append_line(jd / 'metrics.jsonl', json.dumps({'kind': 'teacher_timing', 'predict_seconds': inference,
                                                     'other_seconds': time.monotonic() - started - inference}))
    return {'shard': shard, 'sets': results}


def _check_checkpoint(entry):
    path = Path(entry['checkpoint'])
    if not path.is_file() or sha256_file(path) != entry.get('sha256'):
        raise DataIntegrityError(f'{entry["id"]}: immutable checkpoint identity differs from the selection')
    return path


def load_entry(paths, entry, device, protocol):
    from . import adapters, models

    kind = entry['kind']
    if kind in ('frontier', 'pretrained', 'calibration'):
        name = entry['model']
        if entry.get('sha256') != models.SPECS[name].sha256:
            raise DataIntegrityError(f'{entry["id"]}: pretrained identity differs from the protocol')
        for name_extra, expected in entry.get('companions', {}).items():
            actual = models.checkpoint_path(paths, name).parent / name_extra
            if sha256_file(actual) != expected:
                raise DataIntegrityError(f'{entry["id"]}: changed checkpoint companion file {name_extra}')
        model = adapters.load_frontier(paths, name, device)
        adapters.set_resolution(model, protocol)
        if kind == 'calibration':
            # Apply the fixed calibration to the very same official base adapter used by A.
            return CalibratedEstimator(model, entry['calibration'])
        return model
    if kind == 'a1':
        from ..v4.predict import load_export
        estimator, _, cfg = load_export(Path(entry['directory']), str(device))
        if sha256_file(Path(entry['directory']) / cfg['weights']) != entry['sha256']:
            raise DataIntegrityError('A1 checkpoint identity changed')
        return estimator
    from .decomposition import StudentEstimator, install_lora, make_student, merge_lora
    from .train import checkpoint_weights

    recipe = Recipe(**entry['recipe'])
    blob, actual = load_verified_checkpoint(_check_checkpoint(entry), recipe.identity())
    if actual != Path(entry['checkpoint']):
        raise DataIntegrityError('frozen evaluation cannot switch to a previous checkpoint')
    base, _ = models.load_base(paths, recipe.capacity, device)
    model = make_student(base, asdict(recipe.model), recipe.arm)
    if recipe.tuning == 'lora':
        install_lora(model)
    checkpoint_weights(model, blob, recipe)
    del blob
    merge_lora(model)
    tokens = CONTROLLED_TOKENS if protocol == 'common' else NATIVE_TOKENS[recipe.capacity]
    return StudentEstimator(model, device, tokens)


def _resolution(estimator, entry, protocol):
    from .adapters import set_resolution

    if entry['kind'] == 'student':
        estimator.tokens = CONTROLLED_TOKENS if protocol == 'common' else NATIVE_TOKENS[entry['recipe']['capacity']]
    else:
        set_resolution(estimator, protocol)


class CalibratedEstimator:
    requires_intrinsics = False

    def __init__(self, base, fitted):
        self.base, self.fitted = base, fitted

    def modules(self):
        return self.base.modules()

    def set_resolution(self, protocol):
        self.base.set_resolution(protocol)

    def _apply(self, prediction):
        from ..v4.estimators import Prediction, finish
        a, b = self.fitted['a'], self.fitted['b']
        depth = prediction.depth * a if self.fitted['kind'] == 'scalar_depth' else (a / prediction.depth + b).reciprocal()
        depth, valid = finish(depth, prediction.valid, prediction.depth.shape)
        return Prediction(depth, valid, None, prediction.meta)

    def predict(self, rgb, intrinsics=None):
        return self._apply(self.base.predict(rgb, intrinsics))

    def predict_for_evaluation(self, rgb, intrinsics=None):
        return self._apply(self.base.predict_for_evaluation(rgb, intrinsics))


def fit_job(paths, spec, frozen, device, stop):
    import numpy as np
    from . import adapters, data
    from .calibration import fit
    from .models import SPECS

    capacity = spec['capacity']
    name = STUDENTS[capacity]
    estimator = adapters.load_frontier(paths, name, device)
    adapters.set_resolution(estimator, 'common')
    rng = np.random.default_rng(20261209)
    fits = {}
    # Both fixed calibrations get exactly the same observed training pixels.
    pairs = []
    rows_used = {}
    for split in data.training_splits(frozen):
        rgb, depth = split.open()
        chosen = split.indices[np.linspace(0, len(split.indices) - 1, min(96, len(split.indices)), dtype=int)]
        rows_used[split.name] = list(map(int, chosen))
        for row in chosen:
            if stop():
                raise InterruptedError('calibration fit paused')
            pred = estimator.predict_for_evaluation(rgb[row]).depth.cpu().numpy()
            gt = depth[row].astype(np.float32)
            lo, hi = split.depth_range(row)
            valid = np.flatnonzero((gt >= lo) & (gt <= hi) & np.isfinite(pred) & (pred > 0))
            if not len(valid):
                continue
            sampled = rng.choice(valid, min(512, len(valid)), replace=False)
            weight = 1. / (len(sampled) * len(chosen))
            pairs.extend(zip(pred.ravel()[sampled].astype(float), gt.ravel()[sampled].astype(float), [weight] * len(sampled)))
    for kind in ('scalar_depth', 'affine_inverse_depth'):
        try:
            fits[kind] = fit(pairs, kind, role='train', positive_everywhere=kind == 'affine_inverse_depth').to_dict()
        except ValueError as error:
            fits[kind] = {'kind': kind, 'error': str(error)}
    return {'checkpoint_sha256': SPECS[name].sha256, 'rows_used': rows_used, 'fits': fits}


def _preflight_images(paths, frozen):
    import cv2
    from . import benchmark as bench, data
    from ..v2.camera import resize_to

    nyu = next(s for s in data.eval_sets(paths, frozen, 'dev') if s.name == 'nyu')
    rgb, _, K = bench.sample(nyu)
    if K is None:
        raise DataIntegrityError('reference parity requires real NYU camera calibration')
    other = cv2.resize(rgb, (448, 288), interpolation=cv2.INTER_AREA)
    return [(rgb, K), (other, resize_to(K, rgb.shape[:2], other.shape[:2]))]




def parity_job(paths, spec, frozen, device, stop):
    import torch
    from . import adapters, models
    from .decomposition import make_student

    name = spec['model']
    model = adapters.load_frontier(paths, name, device)
    images = _preflight_images(paths, frozen)
    checks = adapters.verify_parity(model, images)
    if name in STUDENTS.values():
        # V5 uses a differentiable MoGe depth solve instead of calling infer().
        # At initialization its correction outputs must be exactly zero.
        capacity = next(key for key, value in STUDENTS.items() if value == name)
        recipe = Recipe('parity', 'G', capacity, 0, '', '')
        wrapped = make_student(model.model, asdict(recipe.model), recipe.arm).eval()
        from .decomposition import StudentEstimator
        est = StudentEstimator(wrapped, device, CONTROLLED_TOKENS)
        for rgb, camera in images:
            for K in (None, camera):
                reference = model.predict(rgb, K)
                result = est.predict(rgb, K)
                if not torch.equal(result.valid, reference.valid) or not bool(result.valid.any()):
                    raise RuntimeError(f'{name}: initialized V5 and upstream MoGe-2 have different masks')
                pred, ref = result.depth[result.valid], reference.depth[reference.valid]
                error = float(((pred - ref).abs() / ref.clamp_min(.001)).max())
                if error > .002:
                    raise RuntimeError(f'{name}: initialized V5 differs from reference by {error:.3g} relative')
                checks.append({'v5_identity_max_relative': error, 'camera': 'known' if K else 'unknown'})
    return {'model': name, 'checks': checks}


def eval_job(paths, kind, spec, frozen, device, stop, jd):
    import torch
    from . import benchmark as bench, data

    entry = spec['entry']
    if kind == 'final':
        selection = read_json(paths.state / 'selection.json')
        if not selection or selection['digest'] != spec['selection'] or digest(selection['selection']) != selection['digest']:
            raise DataIntegrityError('final evaluation requires an immutable selection')
        if entry != selection['selection']['roster'].get(entry['id']):
            raise DataIntegrityError('final evaluation candidate differs from the frozen roster')
        receipt = paths.state / 'final_results' / f'{entry["id"]}.json'
        prior = read_json(receipt)
        if prior:
            if prior.get('selection') != selection['digest'] or prior.get('entry') != entry:
                raise DataIntegrityError('existing final evaluation belongs to a different selection')
            return prior
    results = {}
    phases = ('dev',) if kind == 'dev' else ('historical', 'final')
    if kind == 'dev':
        modes = (('common', 'unknown'),)
    else:
        modes = tuple((p, c) for p in bench.RESOLUTIONS for c in bench.CAMERAS)
    estimator = None
    for protocol, camera in modes:
        # Durable mode receipts let interrupted jobs reuse completed evaluation.
        marker = jd / f'{protocol}-{camera}.json'
        saved = read_json(marker)
        identity = {'entry': entry, 'selection': spec.get('selection'), 'data_digest': spec['data_digest']}
        if saved:
            if saved['identity'] != identity:
                raise DataIntegrityError(f'{marker}: receipt identity changed')
            results[f'{protocol}/{camera}'] = saved['data']
            continue
        print(f'{entry["id"]}: {protocol}/{camera}', flush=True)
        if estimator is None:
            estimator = load_entry(paths, entry, device, protocol)
        else:
            _resolution(estimator, entry, protocol)
        measured = {}
        for role in phases:
            for eset in data.eval_sets(paths, frozen, role):
                preview = jd / 'qualitative' if kind == 'final' and protocol == 'common' and camera == 'unknown' else None
                measured[eset.name] = bench.evaluate(estimator, eset, protocol, camera, device, samples_dir=preview,
                                                      stopper=stop, diagnostics=kind == 'final' and protocol == 'native' and camera == 'unknown')
        write_json(marker, {'identity': identity, 'data': measured})
        results[f'{protocol}/{camera}'] = measured
    del estimator
    torch.cuda.empty_cache()
    out = {'status': 'ok', 'entry': entry, 'evaluation': results, 'selection': spec.get('selection'),
           'dev_score': bench.score(results.get('common/unknown', {}), DEV_DOMAINS) if kind == 'dev' else None,
           'novel_scores': {mode: bench.score(sets, NOVEL_DOMAINS) for mode, sets in results.items()} if kind == 'final' else {},
           'historical_scores': {mode: bench.score(sets, HISTORICAL_DOMAINS) for mode, sets in results.items()} if kind == 'final' else {},
           'qualitative': str(jd / 'qualitative') if kind == 'final' else None}
    if kind == 'final':
        write_json(receipt, out)
    return out


def profile_job(paths, spec, frozen, device, stop, jd, gpu_info):
    import torch
    from . import benchmark as bench, data

    items = spec['entries']
    # A1's verified loader checks that the teacher module is absent from the process.
    order = sorted(items, key=lambda entry: (items[entry]['kind'] != 'a1', entry))
    nyu = next(e for e in data.eval_sets(paths, frozen, 'dev') if e.name == 'nyu')
    rgb, _, K = bench.sample(nyu)
    out = {}
    for name in order:
        if stop():
            raise InterruptedError('profiling paused')
        entry = items[name]
        path = jd / f'{name}.json'
        saved = read_json(path)
        if saved and saved['entry'] == entry and saved['gpu']['uuid'] == gpu_info['uuid']:
            out[name] = saved['profiles']
            continue
        modes = {}
        try:
            est = load_entry(paths, entry, device, 'common')
            for protocol in ('common', 'native') if spec['final'] else ('common',):
                _resolution(est, entry, protocol)
                for camera in ('unknown', 'known') if spec['final'] else ('unknown',):
                    modes[f'{protocol}/{camera}'] = bench.profile(est, rgb, K if camera == 'known' else None, protocol, device,
                                                                  flops=spec['final'])
            del est
            torch.cuda.empty_cache()
        except Exception as error:
            if not entry.get('optional'):
                raise
            est = None
            modes['failure'] = f'{type(error).__name__}: {error}'
            torch.cuda.empty_cache()
        out[name] = modes
        write_json(path, {'entry': entry, 'gpu': gpu_info, 'profiles': modes})
    return {'profile_gpu': gpu_info, 'profiles': out, 'sample': {'dataset': nyu.name, 'row': int(nyu.rows[0]),
                                                               'identity': nyu.identity(), 'camera': K}}


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    args = parser.parse_args(argv[1:argc])
    if sys.platform != 'linux':
        parser.error('V5 workers run on the Linux campaign host')
    job = read_json(args.job)
    jd = args.job.parent
    token = os.environ.get('V4_LAUNCH_TOKEN')
    lock = None
    try:
        register_worker_launch()
        paths = Paths()
        spec = job['spec']
        kind = job['kind']
        stopper = Stopper(jd)
        stop = lambda: stopper() or time.time() >= job['deadline_ts']
        start = time.monotonic()
        if kind == 'paper':
            from .paper import build
            result = build(paths, spec, stop)
            gpu_info = None
        else:
            lock, gpu_info = gpu.acquire(paths)
            import torch
            from . import data
            if not torch.cuda.is_available():
                raise RuntimeError('no CUDA device for the assigned job')
            torch.set_num_threads(1)
            device = torch.device('cuda:0')
            frozen = data.load_frozen(paths, spec['data_digest'])
            if kind == 'teacher':
                result = teacher_job(paths, spec, frozen, device, stop, jd)
            elif kind == 'fit':
                result = fit_job(paths, spec, frozen, device, stop)
            elif kind == 'parity':
                result = parity_job(paths, spec, frozen, device, stop)
            elif kind in ('dev', 'final'):
                result = eval_job(paths, kind, spec, frozen, device, stop, jd)
            elif kind == 'profile':
                result = profile_job(paths, spec, frozen, device, stop, jd, gpu_info)
            elif kind == 'export':
                from .export import export_model
                result = export_model(paths, spec, frozen, device, stop)
            elif kind == 'probe_export':
                import tempfile
                from .export import publish
                with tempfile.TemporaryDirectory(prefix='v5-export-probe-', dir=jd) as staging:
                    info = publish(paths, spec['entry'], Path(staging) / 'standalone', spec['protocol'],
                                   'preflight', spec['deadline_ts'], frozen, device, stop)
                    result = {'entry': spec['entry'], 'verification': info['verification']}
            else:
                raise RuntimeError(f'unknown worker job kind {kind}')
        result.update(status='ok', seconds=time.monotonic() - start, gpu=gpu_info, finished_at=now(), launch_token=token)
        write_json(jd / 'result.json', result)
        return 0
    except Exception as error:
        code = EXIT_INTERRUPTED if isinstance(error, InterruptedError) else classify_exception(error)
        traceback.print_exc()
        write_json(jd / 'failure.json', {'message': str(error), 'type': type(error).__name__, 'exit_code': code, 'launch_token': token})
        return code
    finally:
        if lock:
            lock.release()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
