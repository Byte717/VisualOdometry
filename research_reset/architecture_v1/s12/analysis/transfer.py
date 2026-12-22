"""Replay the frozen S12 readouts on the already-exposed DSEC and TUM assets."""

from collections import defaultdict
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from depthModelMax.v5.backend import select_device
from depthModelMax.v5.config import code_identity
from research_pmcn.continuation.next.replay_decoder import protocol
from research_reset.architecture_v1.s10.score import measure, write_csv
from research_reset.architecture_v1.s10.train import resource_check, write_npz
from research_reset.architecture_v1.s12.evaluate import REGIMES, TOKENS, predict, summarize
from research_reset.architecture_v1.s12.probe import HERE, SCRATCH, save, scratch_headroom
from research_reset.architecture_v1.s12.train import WEIGHT_SHA, mac_memory, numerical_slot
from research_reset.models import moge_adapter as ma
from research_reset.training import compat
from research_reset.training.moge_format import normalized_intrinsics

OUT = SCRATCH / 'evaluation' / 'exposed_replay'


def predict_panel(selection, items, loaders, output, device):
    if ma.sha256_file(ma.CHECKPOINTS['moge2_vitl']) != WEIGHT_SHA:
        raise ValueError('Initial weights changed')
    start = time.monotonic()
    initial_swap, free = mac_memory()
    if free < 25:
        raise RuntimeError('Insufficient memory for the diagnostic replay')
    variants = dict(initial=dict(sha256=WEIGHT_SHA, overlay=None))
    variants.update({name: selection['arms'][name] for name in (selection['control'], selection['candidate'])})
    with torch.inference_mode():
        for arm, source in variants.items():
            directory = output / arm
            directory.mkdir(exist_ok=True)
            model, _ = ma.load_moge2('moge2_vitl', str(device))
            if source['overlay']:
                path = Path(source['overlay'])
                if ma.sha256_file(path) != source['sha256']:
                    raise ValueError(f'Frozen overlay changed: {arm}')
                state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
                if state['step'] != source['step'] or model.load_state_dict(
                        state['weights'], strict=False).unexpected_keys:
                    raise ValueError(f'Unexpected overlay schema: {path}')
                del state
            for family, row in items:
                scratch_headroom(50_000_000)
                rgb, gt, k = loaders[family](row)
                h, w = gt.shape
                if rgb.shape != (h, w, 3):
                    raise ValueError(f'RGB and depth raster mismatch: {row.sample_id}')
                k = normalized_intrinsics(k, h, w)
                size = (round(w * 384 / min(h, w)), round(h * 384 / min(h, w)))
                rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
                image = torch.from_numpy(rgb.transpose(2, 0, 1))[None].to(device).float() / 255.
                for tokens in TOKENS:
                    dest = directory / f'{row.sample_id}_{tokens}.npz'
                    marker = dest.with_suffix('.json')
                    identity = dict(sample_sha256=row.sha256, weights_sha256=source['sha256'], tokens=tokens)
                    if marker.exists():
                        cached = json.loads(marker.read_text())
                        if any(cached[k] != v for k, v in identity.items()) or cached['sha256'] != ma.sha256_file(dest):
                            raise ValueError(f'Diagnostic predictions changed: {dest}')
                        continue
                    pred, ratio = predict(model, image, k, tokens, gt.shape)
                    write_npz(dest, **pred)
                    save(marker, dict(identity, sha256=ma.sha256_file(dest), camera_log_response=ratio))
                    resource_check(start, 900, device)
                swap, free = mac_memory()
                if free < 20 or swap - initial_swap > 768:
                    raise RuntimeError('Diagnostic replay exceeded the memory envelope')
            del model
            torch.mps.empty_cache()
            print(json.dumps(dict(arm=arm, frames=len(items), elapsed_seconds=time.monotonic()-start)), flush=True)
    return list(variants), time.monotonic()-start


def score_panel(items, loaders, variants, output):
    rows = []
    for family, item in items:
        _, gt, _ = loaders[family](item)
        targets = np.isfinite(gt) & (gt > 0)
        depth = {}
        for arm in variants:
            for tokens in TOKENS:
                with np.load(output / arm / f'{item.sample_id}_{tokens}.npz', allow_pickle=False) as data:
                    for regime in REGIMES:
                        depth[arm, tokens, regime] = data[regime]
        masks = {key: targets & np.isfinite(z) & (z > 0) for key, z in depth.items()}
        common = np.logical_and.reduce(list(masks.values()))
        paired_pixels, gt_pixels = int(common.sum()), int(targets.sum())
        for (arm, tokens, regime), z in depth.items():
            native = int(masks[arm, tokens, regime].sum())
            row = dict(family=family, group=item.group, id=item.sample_id, role='project_exposed',
                       label='measured' if family == 'TUM' else 'stereo_disparity', arm=arm, tokens=tokens,
                       regime=regime, support='paired', rgb_protocol='common_short_384',
                       status='ok' if paired_pixels >= 10 else 'insufficient_support',
                       pixels=paired_pixels, native_pixels=native, gt_pixels=gt_pixels,
                       coverage=native / max(gt_pixels, 1), common_coverage=paired_pixels / max(gt_pixels, 1))
            if paired_pixels >= 10:
                row.update(measure(z, gt, common, family == 'TUM'))
            rows.append(row)
    write_csv(output / 'per_image.csv', rows)
    summarize(rows, output)
    group = defaultdict(list)
    for row in rows:
        group[tuple(row[k] for k in ('family', 'group', 'tokens', 'arm', 'regime'))].append(row)
    by_group = []
    for key, part in sorted(group.items()):
        result = dict(zip(('family', 'group', 'tokens', 'arm', 'regime'), key), images=len(part), support='paired')
        for field in ('abs_rel', 'aligned_abs_rel', 'rmse_m', 'edge_f1', 'delta1', 'wide_error', 'common_coverage'):
            values = [r[field] for r in part if r.get(field) is not None]
            result[field] = float(np.mean(values)) if values else None
        by_group.append(result)
    write_csv(output / 'by_group.csv', by_group)


def main(argc: int, *argv: str) -> int:
    selection_path = HERE / 'selection.json'
    selection = json.loads(selection_path.read_text())
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    compat.install()
    device = select_device('auto')
    if device.type != 'mps':
        raise RuntimeError('This bounded replay expects local MPS')
    OUT.mkdir(exist_ok=True)
    with numerical_slot():
        items, loaders = protocol()
        trace = dict(code_identity=code_identity(), script_sha256=ma.sha256_file(Path(__file__)),
                     selection_sha256=ma.sha256_file(selection_path), device=str(device),
                     torch=str(torch.__version__), role='project_exposed', tokens=list(TOKENS),
                     cases={r.sample_id: r.sha256 for _, r in items})
        variants, seconds = predict_panel(selection, items, loaders, OUT, device)
        score_panel(items, loaders, variants, OUT)
        save(OUT / 'done.json', dict(trace, variants=variants, frames=len(items), elapsed_seconds=seconds))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
