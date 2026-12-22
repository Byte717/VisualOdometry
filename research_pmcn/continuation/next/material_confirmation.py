"""H55: fixed two-camera, depth-matched replay on transparent or reflective material."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, quality, save
from .decoder_adapt import guard
from .metric_replay import fixed_heads
from .replay_decoder import METRICS, image_tensor
from .scale_confirmation import checkpoints
from .scale_votes import TOKENS
from .transcg import GROUPS, OUT
from .virtual_camera import fov, model_cpu, recover, samples

DEPTH_EDGES = tuple(np.linspace(.3, 1.5, 41).tolist())
PIXELS = 24000


@torch.inference_mode()
def predictions(model, rgb, K, heads):
    image = image_tensor(rgb)
    enc = ma.encode(model, image, TOKENS)
    raw = ma.decode(model, enc)
    native = torch.from_numpy(recover(raw)[0]).clamp_min(.01)[None].log()
    high = recover(ma.decode(model, ma.encode(model, image, 576)))[0]
    known = recover(raw, fov(K[0, 0] / rgb.shape[1]))[0]
    methods = [('frozen', 'frozen', native[0].exp().numpy(), 0.),
               ('frozen_576', 'frozen_576', high, 0.), ('known_focal', 'known_focal', known, 0.)]
    for model_stage, entries in heads.items():
        for tag, arm, head, _ in entries:
            edit = float(head(enc, native, 'global' if model_stage == 'H51' else arm)[0][0])
            methods.append((f'{model_stage}_{arm}', tag, (native[0]+edit).exp().numpy(), edit))
    return methods


def supports(depth, material, rng):
    labelled = np.flatnonzero(np.isfinite(depth) & (depth >= .3) & (depth <= 1.5))
    foreground = material.ravel()[labelled]
    levels = np.searchsorted(DEPTH_EDGES[1:-1], depth.ravel()[labelled])
    matched, complement = [], []
    for index in range(len(DEPTH_EDGES)-1):
        same = levels == index
        a, b = labelled[same & foreground], labelled[same & ~foreground]
        size = min(len(a), len(b), PIXELS // (len(DEPTH_EDGES)-1))
        if size:
            matched.append(rng.choice(a, size, replace=False))
            complement.append(rng.choice(b, size, replace=False))
    if not len(labelled) or not matched:
        raise ValueError('There are no paired depth strata across material annotations')
    full = rng.choice(labelled, min(len(labelled), PIXELS), replace=False)
    return {'full': full, 'material_matched': np.concatenate(matched),
            'complement_matched': np.concatenate(complement)}


def score(model, row, heads):
    path = OUT / f'{row["id"]}.npz'
    if sha256(path.read_bytes()).hexdigest() != row['sha256']:
        raise ValueError(f'Frozen TransCG data changed: {row["id"]}')
    with np.load(path, allow_pickle=False) as data:
        rgb, depth, material, K = (data[key] for key in ('rgb', 'gt', 'material', 'K'))
    if sha256(rgb.tobytes()).hexdigest() != row['rgb_sha256']:
        raise ValueError(f'RGB data changed: {row["id"]}')
    maps = predictions(model, rgb, K, heads)
    rng = np.random.default_rng(int(sha256(row['id'].encode()).hexdigest()[:8], 16))
    result = []
    for region, index in supports(depth, material, rng).items():
        yy, xx = np.unravel_index(index, depth.shape)
        truth = depth[yy, xx]
        for arm, seed, prediction, adjustment in maps:
            values = samples(prediction, xx, yy, depth.shape)
            if not np.isfinite(values).all():
                raise FloatingPointError(f'Nonfinite model output: {row["id"]}/{arm}')
            metrics = dict(zip(METRICS, quality(truth, np.maximum(.01, values), 0.)))
            for split in (region, f'{row["sensor"]}_{region}'):
                result.append(dict(split=split, id=row['id'], family='TransCG', group=row['group'],
                                   arm=arm, seed=seed, n=len(index), nonpositive=float((values<=0).mean()),
                                   mean_truth_m=float(truth.mean()), adjustment=adjustment, **metrics))
    return result


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    deadline = start + 1800
    stage = 'H55'
    digests = {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
               for name in ('material_confirmation.py', 'metric_replay.py', 'scale_confirmation.py', 'transcg.py')}
    source = sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()[:16]
    manifest = OUT/'manifest.json'
    rows = json.loads(manifest.read_text())['rows']
    if len(rows) != 2*GROUPS or len({r['group'] for r in rows}) != GROUPS:
        raise ValueError('Expected a complete paired material panel')
    out = RUNS / f'{stage}-{source}'
    cache = out / 'frames'
    cache.mkdir(parents=True, exist_ok=True)
    todo = [row for row in rows if not (cache / f'{row["id"]}.json').is_file()]
    if todo:
        device = torch.device('cpu')
        guard(device, deadline, preflight=True)
        model, base = model_cpu('b')
        with torch.inference_mode():
            enc = ma.encode(model, torch.zeros(1, 3, 108, 192), TOKENS)
        dims = (enc['features'].shape[1], enc['cls'].shape[1])
        heads = {'H43': checkpoints(dims), 'H51': fixed_heads(dims)}
        endpoints = {key: {tag: digest for tag, _, _, digest in arm} for key, arm in heads.items()}
        save(out/'protocol.json', dict(source=source, files=digests, v5_code=code_identity(), native=base,
                                      checkpoints=endpoints, manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                                      tokens=TOKENS, depth_edges=DEPTH_EDGES, pixels=PIXELS,
                                      policy='Paired across two sensors within scenes. Material masks and refined depth are used only for scoring.'))
        for row in todo[:6]:
            values = score(model, row, heads)
            save(cache/f'{row["id"]}.json', values)
            print(f'{stage} {row["id"]} frozen raw={values[0]["raw_absrel"]:.5f}', flush=True)
            try:
                guard(device, deadline)
            except MemoryError:
                return 75
        if len(todo) > 6:
            return 75
    frame_scores = [v for row in rows for v in json.loads((cache/f'{row["id"]}.json').read_text())]
    with (out/'per_frame.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=frame_scores[0].keys())
        writer.writeheader()
        writer.writerows(frame_scores)
    done = dict(stage=stage, status='completed', source=source, wall_s=time.monotonic()-start,
                epoch_s=time.time(), frames=len(rows), command=list(argv))
    save(out/'done.json', done)
    append_event(done)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
