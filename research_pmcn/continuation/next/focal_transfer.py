"""H26: use an independently estimated RGB focal length in MoGe-2's metric readout."""

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from research_pmcn import data
from research_reset.models import moge_adapter as ma
from ..geometry import positive
from ..run import RUNS, append_event, quality, save
from .decoder_adapt import guard
from .fresh import read_frames
from .projective import metric_only_response
from .tum import read_tum
from .virtual_camera import decode, discovery_rows, fov, model_cpu, norm_focal, recover, resize, samples

S9 = data.RESEARCH / '.scratch' / 'research_reset_s9'
PRO_WEIGHTS = data.RESEARCH / '.scratch' / 'research_reset_s6' / 'weights' / 'pro'
PRO_SHA = '3eb35ca68168ad3d14cb150f8947a4edf85589941661fdb2686259c80685c0ce'
TOKENS = 576
ARMS = ('baseline', 'depth_pro', 'pro_full', 'pro_metric', 'pro_half_metric', 'known_metric')


def candidates():
    by_family = defaultdict(list)
    for row in discovery_rows():
        by_family[row.family].append(row)
    dev = []
    for rows in by_family.values():
        chosen = sorted(rows, key=lambda r: sha256(('H26-development:' + r.sample_id).encode()).digest())[:3]
        dev.extend(('development', r.sample_id, r.family, r.sample_id, r) for r in chosen)
    loaders = {}
    for split, reader in (('reserved_dsec', read_frames), ('reserved_tum', read_tum)):
        names, loaders[split] = reader()
        dev.extend((split, r.sample_id, r.family, r.group, r) for r in names)
    return dev, loaders


def load(item, cohort, load_ext):
    split, identity, _, _, view = item
    if split == 'development':
        frame = cohort.load(view.domain, view.index)
        if sha256(frame.rgb.tobytes()).hexdigest() != view.rgb_sha:
            raise ValueError(f'Changed development RGB asset {identity}')
        return frame.rgb, frame.depth, frame.K
    return load_ext[split](view)


def depth_pro():
    if ma.sha256_file(PRO_WEIGHTS) != PRO_SHA:
        raise ValueError('Depth Pro checkpoint identity changed')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    src = S9 / 'pro_source'
    manifest = json.loads((src / 'manifest.json').read_text())
    for row in manifest:
        if sha256((src / 'depth_pro' / row['path']).read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Changed archived Depth Pro source {row["path"]}')
    sys.path[:0] = [str(src), str(S9 / 'pro_lib')]
    from depth_pro import create_model_and_transforms
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT

    config = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=None)
    model, _ = create_model_and_transforms(config=config, device=torch.device('cpu'))
    blob = torch.load(PRO_WEIGHTS, map_location='cpu', weights_only=True, mmap=True)
    dtype = blob['encoder.patch_encoder.patch_embed.proj.weight'].dtype
    model.load_state_dict(blob, assign=True, strict=True)
    del blob
    return model.eval().requires_grad_(False).to(device='mps', dtype=dtype)


def cache_pro(out, cases, cohort, load_ext, deadline, limit):
    todo = [item for item in cases if not (out / f'{item[1]}-pro.npz').exists()]
    if not todo:
        return None
    device = torch.device('mps')
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable for native Depth Pro')
    guard(device, deadline, preflight=True)
    model = depth_pro()
    for item in todo[:limit]:
        guard(device, deadline)
        rgb, _, _ = load(item, cohort, load_ext)
        rgb = resize(rgb)
        tensor = torch.as_tensor(np.ascontiguousarray(rgb.transpose(2, 0, 1)), device=device)
        tensor = (tensor.float() / 127.5 - 1.).to(dtype=next(model.parameters()).dtype)
        with torch.inference_mode():
            pred = model.infer(tensor)
            focal = float(pred['focallength_px'].cpu()) / rgb.shape[1]
            depth = pred['depth'].float().cpu().numpy()
        if not np.isfinite(focal) or focal <= 0. or not np.isfinite(depth).all():
            raise FloatingPointError(f'Depth Pro produced an invalid estimate for {item[1]}')
        file = out / f'{item[1]}-pro.npz'
        with file.with_suffix('.part').open('wb') as stream:
            np.savez_compressed(stream, depth=depth, normalized_focal=focal)
        file.with_suffix('.part').replace(file)
        print(f'H26 Depth Pro {item[1]} focal/W={focal:.3f}', flush=True)
        try:
            guard(device, deadline)
        except MemoryError:
            return 75
    return 75


def score(model, item, cohort, load_ext, cache):
    split, identity, family, group, view = item
    rgb, labels, camera = load(item, cohort, load_ext)
    rgb_small = resize(rgb)
    h, w = rgb_small.shape[:2]
    known_f = float(camera[0, 0] if np.ndim(camera) == 2 else camera[0]) / rgb.shape[1]
    with np.load(cache / f'{identity}-pro.npz', allow_pickle=False) as file:
        pro_depth, pro_f = file['depth'], float(file['normalized_focal'])
    with torch.inference_mode():
        raw = decode(model, rgb_small, TOKENS)
        native, mask_native, focal = recover(raw)
        prompted, mask_pro, _ = recover(raw, fov(pro_f))
        calibrated, mask_k, _ = recover(raw, fov(known_f))
    # Form the RGB-only correction before reading any label-dependent mask.
    support = mask_native & mask_pro & positive(native) & positive(prompted)
    pro_shift = metric_only_response(native, prompted, support)
    known_shift = metric_only_response(native, calibrated, mask_native & mask_k)
    predictions = (native, pro_depth, prompted, native*np.exp(pro_shift),
                   native*np.exp(.5*pro_shift), native*np.exp(known_shift))
    gt_mask = np.isfinite(labels) & (labels > .25) & (labels < 120.)
    y, x = np.where(gt_mask)
    if len(y) > 24000:
        ids = np.linspace(0, len(y)-1, 24000, dtype=int)
        y, x = y[ids], x[ids]
    if not len(x):
        raise ValueError(f'No labelled support for {identity}')
    fields = ('raw_absrel','aligned_absrel','delta1','log_bias')
    result = []
    for arm, depth in zip(ARMS, predictions):
        p = samples(depth,x,y,labels.shape)
        result.append(dict(split=split, arm=arm, id=identity, family=family, group=group, n=len(x),
                           nonpositive=float((p <= 0).mean()), rgb_support=float(support.mean()),
                           f_gt=known_f, f_moge=norm_focal(focal,h,w), f_pro=pro_f,
                           **dict(zip(fields, quality(labels[y,x],np.maximum(.01,p),0.)))))
    return result


def main(argc: int, *argv: str) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frame-limit', type=int, default=6)
    p.add_argument('--seconds', type=int, default=1500)
    args = p.parse_args(argv[1:])
    start = time.monotonic()
    deadline = start + args.seconds
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    digest = sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out = RUNS / f'H26-{digest}'
    out.mkdir(exist_ok=True)
    cache = out / 'frames'
    cache.mkdir(exist_ok=True)
    all_cases, load_ext = candidates()
    if not (out / 'protocol.json').exists():
        save(out / 'protocol.json', dict(ids=[(part,key,ds,scene) for part,key,ds,scene,_ in all_cases],
                                        source=digest, weights=PRO_SHA, tokens=TOKENS, predeclared_arm='pro_metric',
                                        policy='No fitting or ranking on either reserved external replay.'))
    cohort = data.V5Cohort()
    phase = cache_pro(cache, all_cases, cohort, load_ext, deadline, args.frame_limit)
    if phase is not None:
        return phase
    todo = [item for item in all_cases if not (cache / f'{item[1]}-score.json').exists()]
    if todo:
        model, _ = model_cpu('b')
        for item in todo[:args.frame_limit]:
            guard(torch.device('cpu'), deadline)
            save(cache / f'{item[1]}-score.json', score(model,item,cohort,load_ext,cache))
            print(f'H26 paired metric {item[1]}', flush=True)
        if len(todo) > args.frame_limit:
            return 75
    with (out / 'per_frame.csv').open('w', newline='') as stream:
        for i, item in enumerate(all_cases):
            rows = json.loads((cache / f'{item[1]}-score.json').read_text())
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            if i == 0:
                writer.writeheader()
            writer.writerows(rows)
    record = dict(stage='H26', status='completed', source=digest, wall_s=time.monotonic()-start,
                  epoch_s=time.time(), scenes=len(all_cases), bytes_downloaded=0, command=list(argv))
    save(out / 'done.json', record)
    append_event(record)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
