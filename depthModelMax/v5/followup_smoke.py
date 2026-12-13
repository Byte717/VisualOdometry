"""Run two real correction-head optimizer updates and verify their checkpoint on Lambda."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

from ..v4 import gpu
from ..v4.common import norm_uuid, sha256_file, write_json
from .config import Paths
from .followup_training import _loss, build, evaluate
from .recovery_inputs import evidence
from .train import atomic_save


def main(argc: int, *argv: str) -> int:
    if sys.platform != 'linux':
        raise RuntimeError('GPU smoke runs on Lambda')
    import copy
    import math
    import time

    import torch
    from . import data

    capacity, method, destination = argv[1:argc]
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=True)
    paths = Paths()
    _, saved, frozen = evidence(paths)
    data.load_frozen(paths, saved['selection']['data_digest'])
    lock, info = gpu.acquire(paths)
    if lock is None:
        raise RuntimeError('smoke needs an assigned physical GPU')
    try:
        device = torch.device('cuda:0')
        if norm_uuid(str(torch.cuda.get_device_properties(device).uuid)) != info['uuid']:
            raise RuntimeError('CUDA device differs from GPU lock')
        torch.manual_seed(0)
        torch.set_num_threads(1)
        est, spec, _ = build(paths, capacity, method, device)
        model = est.model
        params = tuple(model.heads.parameters())
        optimizer = torch.optim.AdamW(params, lr=3e-5)
        before = {k: v.detach().clone() for k, v in model.heads.state_dict().items()}
        training_split = next(r for r in frozen['splits']['train'] if r['name'] == 'nyu')
        training_view = {**frozen, 'splits': {**frozen['splits'], 'dev': [training_split]}}
        train, = data.eval_sets(paths, training_view, 'dev')
        reader = train.open()
        checks = []
        deadline = time.time() + 180
        for row in train.rows[:24]:
            loss = _loss(model, reader, train, int(row), False, device)
            if loss is None:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(params, .5))
            if not math.isfinite(norm) or norm <= 0 or any(p.grad is not None for p in model.base.parameters()):
                raise RuntimeError('invalid intended-head gradient or unfrozen geometry parameters')
            optimizer.step()
            checks.append({'row': int(row), 'loss': float(loss.detach()), 'preclip_norm': norm})
            print(capacity, method, checks[-1], flush=True)
            if len(checks) == 2:
                break
        if len(checks) != 2 or not any(not torch.equal(v, before[k]) for k, v in model.heads.state_dict().items()):
            raise RuntimeError('smoke did not update the intended correction-head tensors')
        checkpoint = out / 'checkpoint.pt'
        atomic_save({'heads': model.heads.state_dict(), 'optimizer': optimizer.state_dict(), 'spec': spec, 'step': 2}, checkpoint)
        if sha256_file(checkpoint) != checkpoint.with_suffix('.pt.sha256').read_text().strip():
            raise RuntimeError('smoke checkpoint checksum mismatch')
        recovered = torch.load(checkpoint, map_location=device, weights_only=True)
        heads = copy.deepcopy(model.heads)
        heads.load_state_dict(recovered['heads'], strict=True)
        optimizer_after = torch.optim.AdamW(heads.parameters(), lr=3e-5)
        optimizer_after.load_state_dict(recovered['optimizer'])
        if recovered['step'] != 2 or not optimizer_after.state or not all(
                torch.equal(v, model.heads.state_dict()[k]) for k, v in heads.state_dict().items()):
            raise RuntimeError('smoke checkpoint round trip failed')
        dev = next(ds for ds in data.eval_sets(paths, frozen, 'dev') if ds.name == 'nyu')
        dev = replace(dev, rows=dev.rows[:2])
        identity = {'name': 'nyu', 'cohort': 'smoke development', 'count': len(dev.rows)}
        measurements = evaluate(est, [(dev, identity)], device, lambda: time.time() >= deadline)
        if measurements['nyu']['status'] != 'ok':
            raise RuntimeError('smoke development evaluation has incomplete coverage')
        write_json(out / 'result.json', {'gpu': info, 'capacity': capacity, 'method': method, 'optimizer_steps': 2,
                   'frozen_base_parameters': sum(p.numel() for p in model.base.parameters()),
                   'trainable_head_parameters': sum(p.numel() for p in params), 'checks': checks,
                   'checkpoint': str(checkpoint), 'sha256': sha256_file(checkpoint), 'checkpoint_reloaded': True,
                   'development': measurements})
        return 0
    finally:
        lock.release()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
