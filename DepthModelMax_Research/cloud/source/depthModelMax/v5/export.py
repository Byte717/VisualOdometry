"""Publish a checksum-verified V5 standalone export using V4's artifact contract."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from ..v4.common import DataIntegrityError, read_json, write_json, write_text
from ..v4.export import V4, _versions
from ..v4.integrity import export_file_hash, export_is_verified
from ..v4.storage import require_space
from ..v4.train import atomic_save
from .config import CONTROLLED_TOKENS, NATIVE_TOKENS, Recipe, digest


def export_model(paths, spec, frozen, device, stop):
    entry = spec['entry']
    selection = read_json(paths.state / 'selection.json')
    if not selection or selection['digest'] != spec['selection'] or digest(selection['selection']) != selection['digest']:
        raise DataIntegrityError('missing or changed frozen export selection')
    if selection['selection'][spec['role']] != entry['id'] or selection['selection']['roster'].get(entry['id']) != entry:
        raise DataIntegrityError('export differs from frozen selected candidate')
    role = spec['role']
    destination = paths.exports / f'{role}_{entry["id"]}'
    return publish(paths, entry, destination, spec['selection'], role, spec['deadline_ts'], frozen, device, stop)


def publish(paths, entry, destination, selection_digest, role, deadline, frozen, device, stop):
    """Exercise exactly the same packaging and clean-process checks for a probe or a selected model."""
    import numpy as np
    import torch
    from . import benchmark, data, models
    from .worker import load_entry

    if destination.exists():
        old = read_json(destination / 'PROVENANCE.json')
        if old and old['selection'] == selection_digest and old['entry'] == entry and export_is_verified(destination):
            return {'path': str(destination), 'selection': selection_digest, 'reused': True}
        raise DataIntegrityError(f'preserving conflicting export: {destination}')
    require_space(destination.parent, 3 * 2**30)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f'.{role}-', dir=destination.parent))
    here = Path(__file__).resolve().parent
    for source, dest in ((here / 'standalone.py', 'inference.py'), (here / 'decomposition.py', 'decomposition.py'),
                         (V4 / 'gpsd.py', 'gpsd_model.py'), (V4 / 'estimators.py', 'estimators.py')):
        shutil.copyfile(source, staging / dest)
    recipe = Recipe(**entry['recipe'])
    tokens = {'native': NATIVE_TOKENS[recipe.capacity], 'common': CONTROLLED_TOKENS}
    config = {'kind': 'gpsd', 'name': entry['id'], 'version': 5, 'weights': 'model.pt', 'spec': asdict(recipe.model),
              'arm': recipe.arm, 'tokens': tokens}
    estimator = load_entry(paths, entry, device, 'native')
    checkpoint = models.verified_checkpoint(paths, recipe.model.student)
    # Only read the pinned constructor parameters. The standalone state is complete and has LoRA merged.
    base = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    atomic_save({'model': estimator.model.state_dict(), 'moge_model_config': base['model_config']}, staging / 'model.pt')
    del base
    write_json(staging / 'config.json', config)
    write_json(staging / 'units.json', {'depth': 'meters', 'kind': 'planar z', 'invalid': 0})
    write_json(staging / 'camera.json', {'unknown': 'default; no intrinsics', 'known': ['fx', 'fy', 'cx', 'cy'],
                                       'units': 'pixels of the input image'})
    write_json(staging / 'preprocessing.json', {'rgb': 'uint8 RGB; divided by 255', 'tokens': tokens,
                                               'depth_size': 'same as input, float32 meters'})
    provenance = {'entry': entry, 'selection': selection_digest, 'data_digest': recipe.data_digest, 'role': role,
                  'pretrained_model': models.SPECS[recipe.model.student].to_dict(), 'depends_on_teacher': False,
                  'software': _versions()}
    write_json(staging / 'PROVENANCE.json', provenance)
    write_json(staging / 'requirements.json', provenance['software'])
    write_text(staging / 'README.txt', 'Run python inference.py INPUT.jpg --output depth.npy --mask valid.npy.\n'
               'Use the pinned MoGe source and runtime versions in PROVENANCE.json.\n')
    nyu = next(x for x in data.eval_sets(paths, frozen, 'dev') if x.name == 'nyu')
    rgb, _, K = benchmark.sample(nyu)
    if K is None:
        raise DataIntegrityError('export parity requires the calibrated development sample')
    reference = []
    for intrinsics in (None, K):
        result = estimator.predict(rgb, intrinsics)
        reference.append((result.depth.cpu().numpy(), result.valid.cpu().numpy()))
    del estimator, result
    torch.cuda.empty_cache()
    checks = []
    with tempfile.TemporaryDirectory(dir=staging) as temp:
        temp = Path(temp)
        np.save(temp / 'rgb.npy', rgb)
        for (expected, valid), intrinsics in zip(reference, (None, K)):
            if stop():
                raise InterruptedError('export verification interrupted')
            cmd = [str(paths.python), '-I', '-B', str(staging / 'inference.py'), str(temp / 'rgb.npy'),
                   '--output', str(temp / 'depth.npy'), '--mask', str(temp / 'valid.npy'), '--device', str(device)]
            if intrinsics:
                cmd += ['--intrinsics', *map(str, intrinsics)]
            log = temp / 'verify.log'
            # Keep subprocess in the export worker group, so the V4 supervisor can reap it on interruption.
            with log.open('wb') as outlog:
                proc = subprocess.Popen(cmd, stdout=outlog, stderr=subprocess.STDOUT,
                                        env={**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})
                end = min(time.monotonic() + 900, time.monotonic() + max(0, deadline - time.time()))
                while proc.poll() is None and not stop() and time.monotonic() < end:
                    time.sleep(.5)
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    raise InterruptedError('standalone inference validation interrupted')
            text = log.read_text(errors='replace')
            if proc.returncode != 0:
                raise RuntimeError(f'standalone inference failed: {text[-4000:]}')
            details = json.loads(text.strip().splitlines()[-1])
            depth = np.load(temp / 'depth.npy', allow_pickle=False)
            mask = np.load(temp / 'valid.npy', allow_pickle=False)
            if (not valid.any() or depth.shape != rgb.shape[:2] or depth.dtype != np.float32 or mask.dtype != np.bool_
                    or not np.isfinite(depth).all() or not np.array_equal(valid, mask) or not np.array_equal(depth > 0, valid)
                    or not np.allclose(depth, expected, rtol=.002, atol=.001) or details['teacher_loaded']):
                raise RuntimeError(f'{entry["id"]}: standalone model failed reference parity')
            checks.append({'camera': 'known' if intrinsics else 'unknown', 'valid_pixels': int(valid.sum()),
                           'max_depth_difference_m': float(np.max(np.abs(depth - expected)))})
    verification = {'passed': True, 'clean_process': True, 'teacher_loaded': False, 'checks': checks}
    write_json(staging / 'verification.json', verification)
    write_json(staging / 'artifact_manifest.json', {'schema': 1, 'files': {p.name: export_file_hash(p) for p in staging.iterdir() if p.is_file()}})
    if not export_is_verified(staging):
        raise RuntimeError(f'standalone export manifest did not verify: {staging}')
    if destination.exists():
        raise DataIntegrityError(f'export destination appeared during verification: {destination}')
    staging.rename(destination)
    return {'path': str(destination), 'selection': selection_digest, 'verification': verification}
