"""Evaluate frozen V5 checkpoints and assemble separate recovery receipts on Lambda."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from ..v4 import gpu
from ..v4.common import FileLock, json_hash, norm_uuid, v2_claims, v3_claims, write_json
from ..v4.scheduler import child_env
from .config import Paths, code_identity, digest
from .recovery_inputs import (catalog, cell_path, cells, evidence, read, reusable, source_modes, validate_cell)


def worker(paths, out, name):
    import torch
    from . import adapters, benchmark, data, models
    from .worker import _preflight_images, _resolution, load_entry

    _, saved, frozen = evidence(paths)
    task = read(out / 'tasks' / (name + '.json'))
    entry = task['entry']
    if task['selection'] != saved['digest'] or (name in saved['selection']['roster']
            and entry != saved['selection']['roster'][name]):
        raise ValueError('recovery entry differs from frozen selection')
    data.load_frozen(paths, saved['selection']['data_digest'])
    lock, info = gpu.acquire(paths)
    if lock is None:
        raise ValueError('GPU assignment required')
    try:
        device = torch.device('cuda:0')
        if norm_uuid(str(torch.cuda.get_device_properties(device).uuid)) != info['uuid']:
            raise ValueError('visible CUDA device differs from locked GPU')
        torch.set_num_threads(1)
        if entry['kind'] == 'frontier':
            from .recovery_env import ADAPTER_DEPS
            if name in ADAPTER_DEPS:
                source = paths.state / 'upstream' / name
                commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
                if commit != models.SPECS[name].code_commit or subprocess.call(['git', '-C', str(source), 'diff', '--quiet', 'HEAD']):
                    raise ValueError('frontier adapter source differs from pinned commit')
        est = load_entry(paths, entry, device, 'common')
        if entry['kind'] == 'frontier':
            checks = adapters.verify_parity(est, _preflight_images(paths, frozen))
            write_json(out / 'parity' / (name + '.json'), {'checks': checks, 'entry': entry, 'gpu': info,
                       'parameters': sum(p.numel() for model in est.modules() for p in model.parameters())})
        est.inspect_validity = True
        domains = {}
        for role, mode, split in cells(frozen, task['dev']):
            domain = split['name']
            key = [role, mode, domain]
            if key not in task['pending']:
                continue
            print(name, role, mode, domain, flush=True)
            path = cell_path(out, name, role, mode, domain)
            previous = read(path, {})
            try:
                if role not in domains:
                    datasets = data.eval_sets(paths, frozen, 'dev' if role == 'development' else role)
                    domains[role] = {d.name:d for d in datasets}
                protocol, camera = mode.split('/')
                _resolution(est, entry, protocol)
                eset = domains[role][domain]
                # load_frozen verified the source file signatures. Use the content
                # IDs recorded at freeze and check each decoded RGB fingerprint.
                identity = None if role == 'final' else {
                    'name': eset.name, 'kind': eset.kind, 'dataset': eset.dataset, 'split': eset.split,
                    'count': len(eset.rows), 'rows_hash': json_hash(list(map(int, eset.rows))),
                    'official': eset.official, 'scenes': len({eset.scenes[int(r)] for r in eset.rows}),
                    'cache_content_sha256': {k: v['sha256'] for k, v in split['files'].items()}}
                result = benchmark.evaluate(est, eset, protocol, camera, device,
                                            reuse=reusable(previous.get('cell', {})), recovery=True,
                                            verified_identity=identity, rgb_hashes=dict(zip(split['rows'], split['rgb_sha256'])))
                data.load_frozen(paths, saved['selection']['data_digest'])
                validate_cell(result, split, frozen, role, mode, entry)
                write_json(path, {**previous, 'cell': result, 'source': 'Lambda recovery', 'gpu': info, 'recovery_error': None, 'traceback': None,
                                  'entry_digest': digest(entry), 'selection': saved['digest']})
            except Exception as error:
                write_json(path, {**previous, 'recovery_error': str(error), 'traceback': traceback.format_exc()})
                print(traceback.format_exc(), flush=True)
    finally:
        lock.release()


def ingest(paths, out, state, saved, frozen, entry, retry_incomplete=False):
    name = entry['id']
    dev = f'dev:{name}' in state['jobs']
    issues, pending, original_failures = [], [], []
    originals = source_modes(paths, state, saved, entry, dev, issues)
    for role, mode, split in cells(frozen, dev):
        domain = split['name']
        path = cell_path(out, name, role, mode, domain)
        source, group = originals.get(('dev' if role == 'development' else 'final', mode), (None, {}))
        original = group.get(domain)
        if original and original.get('status') == 'incomplete':
            sources = dict(zip(split['rows'], split['image_ids']))
            coverage = original.get('coverage', {})
            original_failures.append({'role': role, 'mode': mode, 'domain': domain, 'source': source,
                                      'coverage': coverage, 'image_sources': {i:sources[i] for i in coverage['missing_ids']}})
        prior = read(path)
        if prior and (prior.get('entry_digest') != digest(entry) or prior.get('selection') != saved['digest']):
            raise ValueError(f'{path}: recovery receipt identity mismatch')
        cell = (prior or {}).get('cell') or original
        if cell:
            try:
                validate_cell(cell, split, frozen, role, mode, entry)
            except (ValueError, KeyError, TypeError) as error:
                issues.append({'role': role, 'mode': mode, 'domain': domain, 'source': source, 'reason': str(error)})
                cell = None
        if not prior or not prior.get('cell') or cell is None:
            write_json(path, {'entry_digest': digest(entry), 'selection': saved['digest'], 'source': source, 'cell': cell or {}})
        already_retried = (prior or {}).get('source') == 'Lambda recovery' and not (prior or {}).get('recovery_error')
        if not cell or (cell['status'] not in ('ok', 'not_applicable') and (retry_incomplete or not already_retried)):
            pending.append([role, mode, domain])
    write_json(out / 'original_failures' / (name + '.json'), {'cells': original_failures, 'issues': issues})
    task = {'entry': entry, 'dev': dev, 'pending': pending, 'selection': saved['digest']}
    write_json(out / 'tasks' / (name + '.json'), task)
    return task


def recover(paths, out, indices, retry_incomplete=False):
    from .recovery_env import adapter_python

    state, saved, frozen = evidence(paths)
    version = {'selection': saved['digest'], 'code': code_identity()}
    prior = read(out / 'identity.json')
    if prior and prior['selection'] != version['selection']:
        raise ValueError('output belongs to another campaign')
    write_json(out / 'identity.json', version)
    entries, absent = catalog(paths, state, saved['selection'])
    write_json(out / 'catalog.json', {'entries': entries, 'unavailable': absent})
    pending = []
    for name, entry in entries.items():
        print('Checking saved evaluations', name, flush=True)
        if ingest(paths, out, state, saved, frozen, entry, retry_incomplete)['pending']:
            pending.append(name)
    # Schedule longer missing frontier jobs first. All selection roles remain frozen.
    pending.sort(key=lambda n: entries[n]['kind'] != 'frontier')
    mutex = Lock()

    def serve(index):
        while True:
            with mutex:
                if not pending:
                    return
                name = pending.pop(0)
            logfile = out / 'logs' / (name + '.log')
            logfile.parent.mkdir(exist_ok=True)
            try:
                python = adapter_python(paths, out, name)
                with logfile.open('a') as log:
                    while True:
                        row = gpu.snapshot([index])[index]
                        if row['status'] == 'unknown':
                            raise RuntimeError(row['reason'])
                        if row['status'] == 'busy' or index in {**v2_claims(paths), **v3_claims(paths)}:
                            print(f'{name} waiting for GPU {index}: {row["reason"]}', flush=True)
                            time.sleep(20)
                            continue
                        env = child_env(paths, index, row['uuid'])
                        env.update(PYTHONDONTWRITEBYTECODE='1', WANDB_MODE='disabled', CUDA_VISIBLE_DEVICES='GPU-' + row['uuid'])
                        print(f'Evaluating {name} on GPU {index}, log {logfile}', flush=True)
                        cmd = [str(python), '-m', 'depthModelMax.v5.recovery',
                               '--worker', name]
                        rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
                        if rc == 6:
                            time.sleep(15)
                            continue
                        if rc:
                            raise RuntimeError(f'worker exited {rc}, see {logfile}')
                        break
            except Exception as error:
                print(f'{name}: {error}', flush=True)
                write_json(out / 'worker_failures' / (name + '.json'), {'error': str(error), 'traceback': traceback.format_exc()})
    with ThreadPoolExecutor(max_workers=len(indices)) as pool:
        list(pool.map(serve, indices))
    print('Assembling corrected tables and paired intervals', flush=True)
    return subprocess.call([str(paths.python), '-m', 'depthModelMax.v5.recovery_report'])


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--retry-incomplete', action='store_true', help='retry previously reproduced per-image failures')
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    args = parser.parse_args(argv[1:argc])
    if sys.platform != 'linux':
        parser.error('recovery runs on Lambda')
    paths = Paths()
    out = paths.runs / '_v5_recovery'
    if out.resolve().is_relative_to(paths.state.resolve()):
        raise ValueError('output overlaps campaign')
    if args.worker:
        try:
            worker(paths, out, args.worker)
        except gpu.GpuBusy:
            return 6
        return 0
    indices = [int(i) for i in args.gpus.split(',')]
    if len(set(indices)) != len(indices) or min(indices) < 0:
        parser.error('expected distinct physical GPU indices')
    lock = FileLock(out / 'evaluation.lock')
    if not lock.acquire():
        raise RuntimeError('another recovery is running')
    try:
        return recover(paths, out, indices, args.retry_incomplete)
    finally:
        lock.release()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
