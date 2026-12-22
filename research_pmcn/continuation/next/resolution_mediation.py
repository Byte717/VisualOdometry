"""H54: test whether scene scale and shape benefit from different token grids."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from depthModelMax.v5.config import code_identity
from research_pmcn import data
from research_reset.models import moge_adapter as ma
from ..confirm_camera import resources, rows as reserved_camera_rows
from ..run import RUNS, append_event, quality, save
from .compute_actions import development
from .metric_objectives import datasets
from .registered_mediation import tensor
from .rotation_replay import split_depth
from .virtual_camera import model_cpu, resize, samples

SMALL, LARGE, EQUAL = 288, 864, 1152
ARMS = ('small', 'large', 'equal', 'scale_transplant', 'cls_transfer', 'depth_coarse',
        'latent_coarse', 'latent_cls', 'log_average')
COLUMNS = ('raw_absrel', 'aligned_absrel', 'delta1', 'log_bias')


def coarse_difference(coarse, fine):
    """Lift the coarse-grid residual in aligned image coordinates."""
    reduced = F.interpolate(fine, size=coarse.shape[-2:], mode='bilinear',
                            align_corners=False, antialias=True)
    return F.interpolate(coarse - reduced, size=fine.shape[-2:], mode='bilinear',
                         align_corners=False)


def recover(decoded, log_scale=None):
    log_scale = decoded['log_scale'] if log_scale is None else log_scale
    result = ma.recover_depth(decoded['points'], decoded['mask'], log_scale)
    return result['depth'][0].numpy(), float(result['focal'][0])


def images(model, rgb):
    """Construct every prediction from the same RGB image."""
    img = tensor(resize(rgb))
    enc_small = ma.encode(model, img, SMALL)
    enc_large = ma.encode(model, img, LARGE)
    enc_equal = ma.encode(model, img, EQUAL)
    tok_small, tok_large, tok_equal = [e['base_h'] * e['base_w']
                                      for e in (enc_small, enc_large, enc_equal)]
    out_small = ma.decode(model, enc_small)
    out_large = ma.decode(model, enc_large)
    small, f_small = recover(out_small)
    large, f_large = recover(out_large)
    equal, f_equal = recover(ma.decode(model, enc_equal))
    avg_tokens = tok_small + tok_large
    gauge_small, shape_small = split_depth(small)
    gauge_large, shape_large = split_depth(large)
    cls_gap = float(out_small['log_scale'][0] - out_large['log_scale'][0])
    cls_depth, _ = recover(out_large, out_small['log_scale'])
    _, cls_shape = split_depth(cls_depth)
    small_tensor = torch.from_numpy(shape_small)[None, None].float()
    large_tensor = torch.from_numpy(shape_large)[None, None].float()
    coarse_shape = F.interpolate(small_tensor, size=(enc_small['base_h'], enc_small['base_w']),
                                 mode='bilinear', align_corners=False, antialias=True)
    log_depth_coarse = large_tensor + .5 * coarse_difference(coarse_shape, large_tensor)
    coarse_depth = np.exp(log_depth_coarse[0, 0].numpy()).astype(np.float32)
    coarse_depth = np.exp(gauge_large + split_depth(coarse_depth)[1]).astype(np.float32)
    fine = enc_large['features']
    mix = fine + .5 * coarse_difference(enc_small['features'], fine)
    out_mix = ma.decode(model, enc_large, features=mix)
    mixed, f_mix = recover(out_mix)
    _, shape_mix = split_depth(mixed)
    latent_coarse = np.exp(gauge_large + shape_mix).astype(np.float32)
    latent_cls = latent_coarse * np.float32(np.exp(cls_gap))
    info = dict(cls_gap=cls_gap, gauge_gap=gauge_small-gauge_large,
                residual_gauge_gap=(gauge_small-gauge_large)-cls_gap,
                log_shape_gap=float(np.mean(np.abs(shape_small - shape_large))),
                cls_aligned_log_gap=float(np.abs(cls_shape - shape_large).mean()),
                focal_small=f_small, focal_large=f_large, focal_equal=f_equal, focal_mixed=f_mix)
    return info, {
        'small': (small, tok_small), 'large': (large, tok_large), 'equal': (equal, tok_equal),
        'scale_transplant': (np.exp(gauge_small + shape_large), avg_tokens),
        'cls_transfer': (cls_depth, avg_tokens),
        'depth_coarse': (coarse_depth, avg_tokens),
        'latent_coarse': (latent_coarse, avg_tokens), 'latent_cls': (latent_cls, avg_tokens),
        'log_average': (np.sqrt(np.maximum(.01, small)*np.maximum(.01, large)), avg_tokens),
    }


def cases():
    legacy = development()
    _, internal = datasets()
    reserved = reserved_camera_rows()
    forbidden_rgb = {row['rgb_sha256'] for row in reserved}
    legacy_ids = {row.sample_id for row in legacy}
    legacy_rgb = {row.rgb_sha for row in legacy}
    internal_rgb = {row['rgb_sha256'] for row in internal}
    if legacy_rgb & (internal_rgb | forbidden_rgb) or legacy_ids & {r['sample_id'] for r in reserved}:
        raise ValueError('Resolution analysis overlaps a reserved or internal RGB study')
    return ([dict(split='legacy_development', id=r.sample_id, group=r.group, family=r.family,
                  digest=r.rgb_sha, domain=r.domain, index=r.index) for r in legacy] +
            [dict(split='archive_development', id=r['id'], group=r['scene'], family=r['source'],
                  digest=r['rgb_sha256'], directory=r['directory'], staged_sha256=r['staged_sha256'])
             for r in internal])


def load(row, cohort):
    if row['split'] == 'legacy_development':
        frame = cohort.load(row['domain'], row['index'])
        rgb, gt = frame.rgb, frame.depth
        if sha256(rgb.tobytes()).hexdigest() != row['digest']:
            raise ValueError(f'Changed RGB in {row["id"]}')
        return rgb, gt
    path = Path(row['directory']) / f'{row["id"]}.npz'
    if ma.sha256_file(path) != row['staged_sha256']:
        raise ValueError(f'Changed archive frame {row["id"]}')
    with np.load(path, allow_pickle=False) as entry:
        rgb, labels = entry['rgb'].transpose(1, 2, 0), entry['z']
    image_aspect = rgb.shape[1] / rgb.shape[0]
    label_aspect = labels.shape[1] / labels.shape[0]
    if rgb.shape[2] != 3 or abs(image_aspect / label_aspect - 1.) > .004:
        raise ValueError(f'Archive image and label grids disagree: {row["id"]}')
    return rgb, labels


def assess(model, row, rgb, labels):
    with torch.inference_mode():
        info, predictions = images(model, rgb)
    yy, xx = np.where(np.isfinite(labels) & (labels >= .15) & (labels <= 120.))
    if not len(xx):
        raise ValueError(f'No evaluation pixels in {row["id"]}')
    full = len(xx)
    if full > 16000:
        rng = np.random.default_rng(int(sha256(row['id'].encode()).hexdigest()[:8], 16))
        selected = rng.choice(full, 16000, replace=False)
        yy, xx = yy[selected], xx[selected]
    metrics = []
    frame = {key: row[key] for key in ('split', 'id', 'group', 'family')}
    for arm, (depth, tokens) in predictions.items():
        z = samples(np.asarray(depth, np.float32), xx, yy, labels.shape)
        if not np.isfinite(z).all():
            raise FloatingPointError(f'Nonfinite {arm} in {row["id"]}')
        values = quality(labels[yy, xx], np.maximum(.01, z), 0.)
        metrics.append(dict(frame, arm=arm, pixels=len(xx), labels_available=full,
                            nonpositive=float((z<=0).mean()), tokens=tokens, **dict(zip(COLUMNS, values))))
    return dict(mediation=dict(frame, **info), scores=metrics)


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tick = time.monotonic()
    deadline = tick + 3400
    modules = ('metric_objectives.py', 'compute_actions.py', 'virtual_camera.py',
               'registered_mediation.py', 'rotation_replay.py')
    code = (Path(__file__), Path(ma.__file__), *(Path(__file__).with_name(name) for name in modules))
    digests = {path.name: sha256(path.read_bytes()).hexdigest() for path in code}
    source = sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()[:16]
    out = RUNS / f'H54-{source}'
    cache = out / 'frames'
    cache.mkdir(parents=True, exist_ok=True)
    rows = cases()
    todo = [r for r in rows if not (cache / f'{r["id"]}.json').is_file()]
    if todo:
        resources(deadline, preflight=True)
        model, weight = model_cpu('b')
        cohort = data.V5Cohort()
        protocol = dict(source=source, files=digests, v5_code=code_identity(), weight=weight,
                        cases=rows, arms=list(ARMS), tokens=[SMALL, LARGE, EQUAL],
                        rule='Fixed half-coarse residual, full CLS transfer, shared RGB and scoring pixels. Development only.')
        path = out / 'protocol.json'
        if path.is_file() and json.loads(path.read_text()) != protocol:
            raise ValueError('Frozen H54 protocol changed between frame batches')
        if not path.is_file():
            save(path, protocol)
        for row in todo[:7]:
            report = assess(model, row, *load(row, cohort))
            save(cache / f'{row["id"]}.json', report)
            print(f'H54 {row["id"]} CLS gap={report["mediation"]["cls_gap"]:+.4f}', flush=True)
            try:
                resources(deadline)
            except MemoryError:
                return 75
        if len(todo) > 7:
            return 75
    records = [json.loads((cache / f'{row["id"]}.json').read_text()) for row in rows]
    for key, name in (('scores', 'per_frame.csv'), ('mediation', 'mediation.csv')):
        values = [value for r in records for value in (r[key] if key == 'scores' else [r[key]])]
        with (out / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=values[0].keys())
            writer.writeheader()
            writer.writerows(values)
    done = dict(stage='H54', status='completed', source=source, wall_s=time.monotonic()-tick,
                epoch_s=time.time(), frames=len(rows), command=list(argv))
    save(out / 'done.json', done)
    append_event(done)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
