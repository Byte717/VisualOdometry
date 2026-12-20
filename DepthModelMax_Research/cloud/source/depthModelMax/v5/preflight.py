"""Detached V5 dependency, data and real CUDA validation."""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from ..v4 import config as v4_config, gpu, launch as v4_launch, scheduler
from ..v4.common import (DataIntegrityError, EXIT_GPU_BUSY, REPO, now, read_json, sha256_file, v2_claims, v3_claims, write_json)
from .config import (ACCURACY_MARGIN, CONTROLLED_SHORT, CONTROLLED_TOKENS, DOMAIN_MARGIN, EFFICIENCY_MARGIN,
                     HOURS, LATENCY_SPEEDUP, OPTIONAL_BASELINES, STUDENTS, TEACHER, Recipe, code_identity, digest)

SOURCE_DEPS = {
    'da3_metric_large': ('addict', 'omegaconf', 'evo', 'e3nn', 'imageio', 'plyfile', 'pillow-heif', 'moviepy==1.0.3',
                         'pycolmap', 'open3d', 'jaxtyping', 'scikit-image', 'rich'),
    'unidepth_v2_vitl14': ('einops', 'timm'),
    'metric3d_v2_vit_large': ('mmengine', 'timm', 'iopath', 'plyfile', 'tensorboardX'),
}


def phase(paths, state, message):
    v4_launch.bootstrap_status(paths, state, message, pid=os.getpid())
    print(message, flush=True)


def gpu_inventory(indices):
    devices = gpu.snapshot(indices)
    unknown = [row['reason'] for row in devices.values() if row['status'] == 'unknown']
    if unknown:
        raise RuntimeError(f'cannot discover requested GPUs {indices}: {unknown[0]}')
    return devices


def hardware_identity(indices):
    return {str(i): {'uuid': info['uuid'], 'name': info['name'], 'memory_mib': info['mem_total_mib']}
            for i, info in gpu_inventory(indices).items()}


def software_identity():
    import re
    distributions = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get('Name')
        if name and re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', name):
            distributions.setdefault(name.lower().replace('_', '-'), dist.version)
    return distributions


def ready(paths, indices, optional):
    record = read_json(paths.prepared)
    if not record or not record.get('passed') or record.get('optional_requested') != optional:
        return None
    if record['code_digest'] != code_identity() or record.get('hardware') != hardware_identity(indices):
        return None
    if record['software'] != software_identity():
        return None
    if not protocol_matches(paths, record):
        return None
    from . import data
    try:
        data.load_frozen(paths, record['data_digest'])
    except (OSError, ValueError, DataIntegrityError):
        return None
    # Check prepared files have not moved or changed. The model workers verify their full hashes on load.
    for info in record['checkpoints'].values():
        try:
            stat = Path(info['path']).stat()
        except OSError:
            return None
        if [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns] != info.get('stat'):
            return None
    return record


def protocol_matches(paths, record):
    frozen = read_json(paths.state / 'research_protocol.json')
    return bool(frozen and frozen.get('digest') == record.get('research_protocol_digest')
                and digest(frozen.get('protocol')) == frozen['digest'])


def _upstream(paths, name, spec):
    """Install only missing optional dependencies. Existing packages retain their versions."""
    dest = paths.state / 'upstream' / name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f'.{name}-', dir=dest.parent))
        subprocess.run(['git', '-C', str(stage), 'init', '-q'], check=True)
        env = {**os.environ, 'GIT_TERMINAL_PROMPT': '0'}
        subprocess.run(['git', '-C', str(stage), 'fetch', '-q', '--depth=1', spec.code_url, spec.code_commit],
                       check=True, env=env, timeout=300)
        subprocess.run(['git', '-C', str(stage), 'checkout', '-q', '--detach', 'FETCH_HEAD'], check=True)
        stage.rename(dest)
    head = subprocess.run(['git', '-C', str(dest), 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', str(dest), 'status', '--porcelain', '--untracked-files=no'],
                           check=True, capture_output=True, text=True).stdout
    if head != spec.code_commit or dirty.strip():
        raise DataIntegrityError(f'{dest}: existing official source differs from the pinned revision')
    installed = software_identity()
    missing = [x for x in SOURCE_DEPS[name] if x.split('=')[0].lower() not in installed]
    if missing:
        with tempfile.TemporaryDirectory(prefix='v5-constraints-') as directory:
            pins = Path(directory) / 'installed.txt'
            pins.write_text(''.join(f'{key}=={value}\n' for key, value in sorted(installed.items())))
            subprocess.run([scheduler.python_exe(paths), '-m', 'pip', 'install', '--disable-pip-version-check',
                            '--constraint', str(pins), *missing], check=True, timeout=900)
            importlib.invalidate_caches()
    return str(dest)


def _stop_requested(paths):
    if (paths.requests / 'stop').exists():
        raise InterruptedError('V5 stopped during preparation')


def _wait_for_gpu(paths, indices, prefer=None):
    while True:
        _stop_requested(paths)
        available = gpu_inventory(indices)
        claims = {**v2_claims(paths), **v3_claims(paths)}
        ordered = [prefer] + [i for i in indices if i != prefer] if prefer in indices else list(indices)
        for index in ordered:
            if index not in claims and available[index]['status'] == 'free' and not v4_launch.lock_is_held(paths.gpu_lock(index)):
                return index, available[index]['uuid']
        phase(paths, 'waiting for GPU', 'All configured GPUs are currently occupied. Waiting for a free device.')
        time.sleep(20)


def _invoke(paths, indices, label, directory, program, make_args, prefer=None, limit_seconds=7200):
    """Run a real worker with physical device isolation and a V4 launch receipt."""
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        idx, device_uuid = _wait_for_gpu(paths, indices, prefer)
        phase(paths, 'GPU preflight', f'{label} on GPU {idx}. Log: {directory / "probe.log"}')
        env = scheduler.child_env(paths, idx, device_uuid)
        token = uuid.uuid4().hex
        env.update(V4_LAUNCH_TOKEN=token, V4_LAUNCH_RECEIPT=str(directory / f'launch-{token}.json'))
        deadline = time.time() + limit_seconds
        cmd = [scheduler.python_exe(paths), '-m', program, *make_args(deadline)]
        started = time.monotonic()
        with (directory / 'probe.log').open('ab') as out:
            proc = subprocess.Popen(cmd, env=env, cwd=REPO, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while proc.poll() is None:
                    _stop_requested(paths)
                    if time.time() >= deadline:
                        raise TimeoutError(f'{label}: preflight time limit reached')
                    time.sleep(1)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
        if proc.returncode == EXIT_GPU_BUSY:
            time.sleep(5)
            continue
        result = read_json(directory / 'result.json') or {}
        if proc.returncode or result.get('launch_token') != token:
            fail = read_json(directory / 'failure.json') or {}
            detail = fail.get('message') if fail.get('launch_token') == token else None
            raise RuntimeError(f'{label} failed (exit {proc.returncode}): {detail or directory / "probe.log"}')
        return {**result, 'physical_gpu': idx, 'physical_gpu_uuid': device_uuid, 'wall_seconds': time.monotonic() - started}


def _parity(paths, indices, directory, name, data_digest, prefer=None):
    def arguments(deadline):
        job = directory / 'job.json'
        write_json(job, {'kind': 'parity', 'deadline_ts': deadline, 'spec': {'model': name, 'data_digest': data_digest}})
        return [str(job)]
    return _invoke(paths, indices, f'{name} official reference parity', directory, 'depthModelMax.v5.worker', arguments, prefer, 1200)


def _training_probe(paths, indices, directory, capacity, data_digest, code_digest, prefer, tuning='conventional'):
    recipe = Recipe(f'preflight-{capacity}', 'G', capacity, 0, data_digest, code_digest,
                    tuning=tuning, validation_steps=2, unfreeze_at=1, warmup=2)
    config_path = directory / 'config.json'
    write_json(config_path, recipe.to_dict())
    def execute(steps, gpu_id):
        def arguments(deadline):
            return ['--config', str(config_path), '--run-dir', str(directory), '--probe', '--probe-steps', str(steps),
                    '--deadline-ts', str(deadline), '--workers', '0']
        return _invoke(paths, indices, f'{capacity} {tuning}: optimizer, validation and checkpoint through step {steps}',
                       directory, 'depthModelMax.v5.train', arguments, gpu_id)
    first = execute(2, prefer)
    resume = execute(3, first['physical_gpu'])
    if (first['step'], resume['step']) != (2, 3) or not resume.get('resumed_from'):
        raise RuntimeError(f'{capacity}: the V5 optimizer/sampler resume probe failed')
    if resume['images'] != 3 * recipe.effective_batch or not resume.get('best'):
        raise RuntimeError(f'{capacity}: the GPU probe did not validate and checkpoint after adapting the backbone')
    return {**resume, 'average_step_s': max(first['average_step_s'], resume['average_step_s']),
            'probe_seconds': first['wall_seconds'] + resume['wall_seconds']}


def _export_probe(paths, indices, directory, trained, protocol, data_digest):
    checkpoint = Path(trained['best'])
    recipe = read_json(checkpoint.parents[1] / 'config.json')
    entry = {'id': recipe['id'], 'kind': 'student', 'checkpoint': str(checkpoint),
             'recipe': recipe, 'sha256': sha256_file(checkpoint)}

    def arguments(deadline):
        job = directory / 'job.json'
        write_json(job, {'kind': 'probe_export', 'deadline_ts': deadline, 'spec': {'entry': entry,
                    'deadline_ts': deadline, 'protocol': protocol, 'data_digest': data_digest}})
        return [str(job)]
    return _invoke(paths, indices, 'ViT-L LoRA clean-process standalone export verification',
                   directory, 'depthModelMax.v5.worker', arguments, trained['physical_gpu'], 1800)


def prepare(paths, indices, cap_gib, include_optional):
    from ..v4 import datasets as v4_data, storage
    from ..v4.preflight import verify_installed_source
    from . import ablations, data, models
    from .protocol import validate

    start = time.monotonic()
    from .tests.test_recovery_stdlib import paired_receipt_smoke
    paired_receipt_smoke()
    cap = int(cap_gib * 2**30)
    software_prepared_at = time.monotonic()
    required = v4_config.CampaignConfig()
    phase(paths, 'preparing dependencies', 'Checking the existing CUDA environment and pinned MoGe source.')
    for module in ('torch', 'torchvision'):
        if importlib.util.find_spec(module) is None:
            raise RuntimeError(f'{module} unavailable in the existing CUDA environment {paths.venv}')
    v4_launch.prepare_required_source(paths, required)
    v4_launch.prepare_runtime_imports(paths)
    for module in ('cv2', 'h5py', 'matplotlib', 'PIL', 'safetensors', 'huggingface_hub', 'requests', 'tqdm'):
        if importlib.util.find_spec(module) is None:
            v4_launch.install_missing_runtime(paths, module)
    verify_installed_source('moge', models.SPECS[TEACHER].code_commit)
    hardware = hardware_identity(indices)
    elapsed = {'dependency_wall_seconds': time.monotonic() - software_prepared_at}

    def remaining():
        return max(0, cap - int(v4_data.ledger_total_gb(paths) * 2**30))

    def downloaded(label, amount):
        if amount:
            v4_data.record_download(paths, label, amount / 2**30, source='V5 pinned download')

    checkpoints, adapters = {}, {}
    required_models = [*STUDENTS.values(), TEACHER]

    def prepare_models(names, optional):
        for name in names:
            _stop_requested(paths)
            if optional and not include_optional:
                adapters[name] = {'status': 'excluded', 'reason': 'optional adapters disabled at launch'}
                continue
            phase(paths, 'preparing checkpoints', f'Checking pinned {name} checkpoint and official code.')
            try:
                repo = _upstream(paths, name, models.SPECS[name]) if name in SOURCE_DEPS else None
                identity, charged = models.prepare_checkpoint(paths, name, remaining())
                downloaded(name, charged)
                stat = Path(identity['path']).stat()
                checkpoints[name] = {**identity, 'stat': [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns], 'local_source': repo}
            except InterruptedError:
                raise
            except Exception as error:
                if not optional:
                    raise
                adapters[name] = {'status': 'excluded', 'reason': f'{type(error).__name__}: {error}'}
                print(f'{name}: {adapters[name]["reason"]}', flush=True)

    prepare_models(required_models, optional=False)

    data_started = time.monotonic()
    phase(paths, 'preparing data', 'Reusing shared dataset caches and preparing missing training and reserved evaluation data.')
    storage.require_space(paths.runs, 0)
    _stop_requested(paths)
    data.prepare_shared_data(paths, remaining())
    _stop_requested(paths)
    extra, charged = data.prepare_tartan(paths, remaining())
    downloaded('TartanAir left RGB/depth subset', charged)
    final, charged = data.prepare_final_data(paths, remaining())
    downloaded('iBims-1/ETH3D held-out archives', charged)
    elapsed['dataset_download_and_preprocess_wall_seconds'] = time.monotonic() - data_started
    prepare_models(OPTIONAL_BASELINES, optional=True)
    phase(paths, 'freezing data', 'Checking training, development and final split identities and compatible teacher shards.')
    freeze_started = time.monotonic()
    frozen = data.freeze(paths, final, extra, elapsed)
    elapsed['manifest_and_leakage_wall_seconds'] = time.monotonic() - freeze_started
    manifests = frozen['manifest']['splits']
    # The generic declaration check also runs over actual content identities in the prepared plan.
    spec = {'duration_hours': 72, 'ablations': list('ABCDEFGH'), 'baselines': ['moge3', 'da3_metric', 'unidepthv2', 'metric3dv2'],
            'principal_seeds': [0, 1, 2], 'selection': {'metric': 'abs_rel', 'domain_weighting': 'equal',
            'domain_regression_limit_relative': .05, 'paired_bootstrap': True, 'efficiency_accuracy_margin_relative': .05,
            'latency_speedup_min': 2.}, 'splits': []}
    for role, rows in manifests.items():
        if role == 'historical':
            continue
        for subset in rows:
            spec['splits'].append({'name': subset['name'], 'role': 'development' if role == 'dev' else role,
                                   'previously_used_for_decisions': role != 'final', 'manifest_sha256': digest(subset),
                                   'depth_convention': subset['depth_convention'], 'pretraining_overlap_status': 'not established',
                                   'image_ids': [f'{subset["dataset"]}:{source}' for source in subset['image_ids']],
                                   'scene_ids': [f'{subset["dataset"]}:{scene}' for scene in subset['scenes']]})
    if problems := validate(spec):
        raise DataIntegrityError('; '.join(problems))

    code = code_identity()
    protocol = {
        'code_digest': code, 'data_digest': frozen['digest'], 'available_hours': list(HOURS),
        'checkpoints': checkpoints,
        'matched_arms': [arm.id for arm in ablations.MATCHED], 'principal_seeds': spec['principal_seeds'],
        'selection_domains': frozen['manifest']['selection_domains'], 'external_domains': frozen['manifest']['novel_domains'],
        'primary_mode': 'controlled input resolution, unknown camera, raw AbsRel',
        'controlled_image_short_side': CONTROLLED_SHORT, 'controlled_tokens_moge': CONTROLLED_TOKENS,
        'domain_regression_margin': DOMAIN_MARGIN, 'accuracy_margin': ACCURACY_MARGIN,
        'efficiency_margin': EFFICIENCY_MARGIN, 'latency_speedup': LATENCY_SPEEDUP,
    }
    protocol_digest = digest(protocol)
    write_json(paths.state / 'research_protocol.json', {'digest': protocol_digest, 'protocol': protocol})
    phase(paths, 'checking the method', 'Checking centered correction, separate teacher evidence and merged LoRA numerics.')
    subprocess.run([scheduler.python_exe(paths), '-B', '-m', 'unittest', 'depthModelMax.v5.tests.test_decomposition_gpu'],
                   cwd=REPO, check=True, timeout=180, env=scheduler.child_env(paths, None))
    probes = paths.state / 'preflight_runs' / uuid.uuid4().hex
    for name in (*required_models, *OPTIONAL_BASELINES):
        if name not in checkpoints:
            continue
        try:
            result = _parity(paths, indices, probes / f'parity-{name}', name, frozen['digest'])
            adapters[name] = {'status': 'ok', 'checks': result['checks'], 'gpu': result['physical_gpu'], 'wall_seconds': result['wall_seconds']}
        except InterruptedError:
            raise
        except Exception as error:
            if name not in OPTIONAL_BASELINES:
                raise
            adapters[name] = {'status': 'excluded', 'reason': str(error)}
            print(f'{name}: {error}', flush=True)
    training = {}
    for capacity, prefer in zip(STUDENTS, (list(indices) + list(indices))[:len(STUDENTS)]):
        training[capacity] = _training_probe(paths, indices, probes / f'train-{capacity}', capacity, frozen['digest'], code, prefer)
    lora = _training_probe(paths, indices, probes / 'train-vitl-lora', 'vitl', frozen['digest'], code, indices[-1], tuning='lora')
    export = _export_probe(paths, indices, probes / 'export-vitl-lora', lora, protocol_digest, frozen['digest'])
    a1_dir = paths.runs / '_v4' / 'exports' / 'accuracy_A1'
    a1 = None
    if a1_dir.is_dir():
        from ..v4.predict import validate_export
        from ..v4.integrity import export_file_hash
        try:
            validate_export(a1_dir)
            a1 = {'id': 'V4-A1', 'kind': 'a1', 'directory': str(a1_dir), 'sha256': export_file_hash(a1_dir / 'model.pt'), 'optional': True}
        except (OSError, ValueError) as error:
            adapters['V4-A1'] = {'status': 'excluded', 'reason': str(error)}
    record = {'passed': True, 'prepared': now(), 'data_digest': frozen['digest'], 'code_digest': code,
              'research_protocol_digest': protocol_digest,
              'checkpoints': checkpoints, 'training': training, 'adapters': adapters, 'hardware': hardware,
              'parameter_efficient_probe': lora,
              'standalone_export_probe': export,
              'software': software_identity(), 'teacher_shards': data.TEACHER_SHARDS, 'optional_requested': include_optional,
              'a1': a1, 'preparation': {**elapsed, 'total_wall_seconds': time.monotonic() - start}}
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True)
    record['repo_commit'] = commit.stdout.strip() if commit.returncode == 0 else None
    write_json(paths.prepared, record)
    return record
