"""Evaluate one slow reserved frontier cell while the other camera mode runs elsewhere."""

import argparse
import os
import time
from pathlib import Path

from depthModelMax.v4 import gpu
from depthModelMax.v4.common import norm_uuid, v2_claims, v3_claims, write_json
from depthModelMax.v5.config import Paths, code_identity, digest
from depthModelMax.v5.recovery_inputs import read


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--model', required=True)
    parser.add_argument('--domain', required=True)
    parser.add_argument('--gpu', required=True, type=int)
    args = parser.parse_args(argv[1:argc])
    out = args.run.resolve()
    name, domain, mode = args.model, args.domain, 'known'
    protocol = read(out / 'protocol.json')
    frozen = read(out / 'selection.json')
    timeline = read(out / 'timeline.json')
    if (digest(protocol['plan']) != protocol['digest'] or protocol['plan']['code'] != code_identity()
            or digest(frozen['selection']) != frozen['digest'] or frozen['selection']['protocol'] != protocol['digest']):
        raise ValueError('reserved protocol or evaluator differs from its frozen identity')
    entry = frozen['selection']['roster'][name]
    asset = protocol['plan']['final'][domain]
    parity = read(out / 'parity' / f'{name}.json', {})
    if entry['kind'] != 'frontier' or parity.get('entry') != entry or not parity.get('checks'):
        raise ValueError('the frozen official frontier adapter has no parity receipt')
    primary = out / 'logs' / f'final-{name}.log'
    target = out / 'final' / name / mode / f'{domain}.json'
    started = f'{name} {mode} {domain}'
    deadline = timeline['finish_by'] - 600
    last_check = 0.
    canceled = False

    def stop():
        nonlocal last_check, canceled
        now = time.time()
        if now - last_check >= 5:
            canceled = target.exists() or started in primary.read_text().splitlines() or now >= deadline
            last_check = now
        return canceled

    paths = Paths()
    if stop() or args.gpu in (v2_claims(paths) | v3_claims(paths)):
        return 0
    info = gpu.snapshot([args.gpu])[args.gpu]
    if info['status'] != 'free':
        print(f'GPU {args.gpu} unavailable. The primary worker still owns the queued cell.', flush=True)
        return 0
    os.environ.update(MAX_GPU_IDS=str(args.gpu), MAX_GPU_UUIDS=info['uuid'], CUDA_VISIBLE_DEVICES='GPU-' + info['uuid'])
    try:
        lock, assignment = gpu.acquire(paths)
    except gpu.GpuBusy:
        return 0
    began = time.monotonic()
    try:
        import torch
        from depthModelMax.v5 import adapters, benchmark, data
        from depthModelMax.v5.followup_final import load

        device = torch.device('cuda:0')
        if norm_uuid(str(torch.cuda.get_device_properties(device).uuid)) != assignment['uuid']:
            raise RuntimeError('CUDA device differs from the physical lock')
        archive = asset['archive']
        if data._signature(Path(archive['path'])) != archive['stat']:
            raise ValueError('reserved archive fingerprint changed')
        torch.set_num_threads(1)
        estimator = load(paths, entry, device)
        adapters.set_resolution(estimator, 'common')
        dataset = data.ArchiveSet(asset['record'], asset)
        print(f'{name} {mode} {domain} on GPU {args.gpu}', flush=True)
        result = benchmark.evaluate(estimator, dataset, 'common', mode, device, stopper=stop, recovery=True,
                                    rgb_hashes=dict(zip(dataset.rows, asset['record']['rgb_sha256'])))
        last_check = 0.
        if not stop():
            write_json(out / 'accounting' / f'final-parallel-{name}-{domain}-{mode}.json', {
                'worker': name, 'kind': 'final', 'gpu': assignment, 'gpu_seconds': time.monotonic() - began,
                'domain': domain, 'mode': mode})
            write_json(target, {'selection': frozen['digest'], 'entry': entry, 'cell': result, 'gpu': assignment})
            print(f'Wrote {target.name} with status {result["status"]}', flush=True)
    except InterruptedError:
        print('The main evaluator reached this cell or the evaluation ceiling.', flush=True)
    finally:
        lock.release()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
