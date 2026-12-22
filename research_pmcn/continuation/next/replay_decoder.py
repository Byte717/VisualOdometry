"""H27: fixed external evaluation of every H23 seed and objective."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, quality, save
from .decoder_adapt import ARMS, MODULES, RESOLUTION, SEEDS, TOKENS, guard
from .fresh import read_frames
from .tum import read_tum
from .virtual_camera import model_cpu, samples

METRICS = ('raw_absrel', 'aligned_absrel', 'delta1', 'log_bias')


def protocol():
    all_items = []
    sources = {}
    for title, read in (('DSEC', read_frames), ('TUM', read_tum)):
        items, load = read()
        if len(items) != 9 or len({r.group for r in items}) != 3:
            raise ValueError(f'{title} does not match the preregistered nine-frame, three-group plan')
        sources[title] = load
        all_items.extend((title, r) for r in items)
    return all_items, sources


def checkpoints():
    done = list(RUNS.glob('H23-*/done.json'))
    if len(done) != 1:
        raise ValueError('H27 expects one completed, unambiguous H23 endpoint')
    parent = done[0].parent
    protocol = json.loads((parent / 'protocol.json').read_text())
    if protocol['steps'] != 720 or tuple(protocol['seeds']) != SEEDS or tuple(protocol['arms']) != ARMS:
        raise ValueError('H23 arms, seeds or update budget changed')
    for seed in SEEDS:
        for arm in ARMS:
            tag = f'{seed}-{arm}'
            card = json.loads((parent / f'{tag}.json').read_text())
            path = parent / f'{tag}.pt'
            if ma.sha256_file(path) != card['checkpoint_sha256']:
                raise ValueError(f'Endpoint digest changed: {tag}')
            yield tag, path, card['checkpoint_sha256']


def image_tensor(rgb):
    h, w = rgb.shape[:2]
    target = (round(h * RESOLUTION / max(h, w)), round(w * RESOLUTION / max(h, w)))
    rgb = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))[None].float() / 255.
    return F.interpolate(rgb, size=target, mode='bilinear', align_corners=False, antialias=True)


def frame_score(model, image, labelled, tokens, key):
    with torch.inference_mode():
        raw = ma.decode(model, ma.encode(model, image_tensor(image), tokens))
        pred = ma.recover_depth(raw['points'], raw['mask'], raw['log_scale'])
    h, w = labelled.shape
    good = np.isfinite(labelled) & (labelled >= .25) & (labelled <= 120.)
    y, x = np.where(good)
    phase = int(sha256(key.encode()).hexdigest()[:8], 16)
    if len(x) > 24000:
        chosen = np.random.default_rng(phase).choice(len(x), 24000, replace=False)
        y, x = y[chosen], x[chosen]
    depth = samples(pred['depth'][0].numpy(), x, y, (h, w))
    valid = samples(pred['valid'][0].numpy().astype(np.float32), x, y, (h, w)) > .999
    if not np.isfinite(depth).all() or not len(y):
        raise FloatingPointError(f'Invalid depth score for {key}')
    return dict(n=len(x), label_count=int(good.sum()), coverage=float(valid.mean()),
                nonpositive=float((depth <= 0).mean()),
                **dict(zip(METRICS, quality(labelled[y, x], np.maximum(depth, .01), 0.))))


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    deadline = start + 2100
    source = sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out = RUNS / f'H27-{source}'
    out.mkdir(exist_ok=True)
    cache = out / 'frames'
    cache.mkdir(exist_ok=True)
    items, sources = protocol()
    all_models = [('frozen', None, None), ('frozen_576', None, None), *checkpoints()]
    save(out / 'protocol.json', dict(source=source, model_tags=[name for name, _, _ in all_models],
                                     model_hashes={name: digest for name, _, digest in all_models},
                                     items=[dict(dataset=k, **vars(r)) for k, r in items],
                                     readout='RGB only. Official focal/shift. Long edge 196, all label pixels eligible.',
                                     rule='All four fixed 720-update endpoints. No selection or external fitting.'))
    for name, weights, weight_sha in all_models:
        todo = [(key, row) for key, row in items if not (cache / f'{name}-{row.sample_id}.json').is_file()]
        if not todo:
            continue
        device = torch.device('cpu')
        guard(device, deadline, preflight=True)
        model, base_sha = model_cpu('b')
        if weights is not None:
            state = torch.load(weights, weights_only=True, map_location='cpu', mmap=True)
            for submodule in MODULES:
                getattr(model, submodule).load_state_dict(state['weights'][submodule], assign=True)
            del state
        for key, row in todo:
            image, z, _ = sources[key](row)
            arm = name if weights is None else name.split('-')[1]
            record = frame_score(model, image, z, 576 if name == 'frozen_576' else TOKENS, row.sample_id)
            save(cache / f'{name}-{row.sample_id}.json',
                 dict(split=key, arm=arm, tag=name, id=row.sample_id, family=row.family,
                      group=row.group, weights_sha=weight_sha or base_sha, **record))
            print(f'H27 {name} {row.sample_id} AbsRel={record["raw_absrel"]:.5f}', flush=True)
            try:
                guard(device, deadline)
            except MemoryError:
                return 75
        del model
        # Release mappings and compute buffers before opening the next model.
        return 75
    with (out / 'per_frame.csv').open('w', newline='') as stream:
        for i, file in enumerate(sorted(cache.glob('*.json'))):
            row = json.loads(file.read_text())
            writer = csv.DictWriter(stream, fieldnames=row.keys())
            if i == 0:
                writer.writeheader()
            writer.writerow(row)
    record = dict(stage='H27', status='completed', source=source, wall_s=time.monotonic()-start,
                  epoch_s=time.time(), scenes=len(items), bytes_downloaded=0, command=list(argv))
    save(out / 'done.json', record)
    append_event(record)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
