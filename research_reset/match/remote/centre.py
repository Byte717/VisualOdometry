"""Centre a finished run: two constants fitted on training photos, then every split scored again.

    python -m research_reset.match.remote.centre --run detail12_moge5_blur_all_centred_s3__long --source detail12_moge5_blur_all_s3__long

A trained model predicts scenes a little too big everywhere, by an amount that differs from run to run (PREREG stage 8).
On PER_ROOM photos of every training room, as they are (no zoom, no blur):
  size   mean of median log(predicted / true depth): camera given for our design, guessed for the MoGe-2 copy
  focal  mean log(guessed / true focal length), our design only (the copy solves its focal from its points)
Rooms count equally within a source and the two sources equally.  Depth is divided by exp(size), and by exp(focal) as
well where the camera is guessed.  Development and confirmation photos are never read for the constants.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math

import numpy as np
import torch

from research_reset.match import bench, data, train, variants, variants_arch, variants_loss, variants_moge, variants_scale, variants_twelve
from research_reset.match.check import build

PER_ROOM = 2
for _module in (variants_loss, variants_arch, variants_scale, variants_twelve, variants_moge):
    variants.BUILD.update(_module.BUILDERS)


def photos(source: str) -> list:
    """PER_ROOM photos of each training room, chosen by a hash of their names."""
    rooms: dict = {}
    for row in data.rows(source, 'train'):
        rooms.setdefault(row['group'], []).append(row)
    chosen = []
    for room in sorted(rooms):
        chosen += sorted(rooms[room], key=lambda r: hashlib.sha256(('centre' + r['id']).encode()).hexdigest())[:PER_ROOM]
    return chosen


@torch.no_grad()
def constants(model, device, has_focal_head: bool) -> dict:
    out: dict = {'per_room': PER_ROOM}
    for source in ('arkit', 'hypersim'):
        size, focal = {}, {}
        for row in photos(source):
            image, depth, K = data.load(row)
            x = torch.from_numpy(image).permute(2, 0, 1)[None].contiguous().to(device)
            given = torch.from_numpy(K)[None].to(device)
            pred = model.predict(x, given if has_focal_head else None)['depth'][0].float().cpu().numpy()
            seen = (depth >= bench.MIN_DEPTH) & (depth <= bench.MAX_DEPTH)
            if seen.sum() < 100:
                continue
            size.setdefault(row['group'], []).append(float(np.median(np.log(np.maximum(pred[seen], 1e-6) / depth[seen]))))
            if has_focal_head:
                guessed = float(model.predict(x, None)['K'][0, 0, 0])
                focal.setdefault(row['group'], []).append(math.log(guessed / float(K[0, 0])))
        out[source] = {'rooms': len(size), 'photos': sum(map(len, size.values())),
                       'size': float(np.mean([np.mean(v) for v in size.values()])),
                       'focal': float(np.mean([np.mean(v) for v in focal.values()])) if focal else 0.0}
    for key in ('size', 'focal'):
        out[key] = (out['arkit'][key] + out['hypersim'][key]) / 2
    return out


def centred(predict, size: float, focal: float):
    """bench's predict(image, K) with the constants taken out."""
    def wrapped(image, K):
        return predict(image, K) * math.exp(-(size + (focal if K is None else 0.0)))
    return wrapped


def load(source: str, readout: str, device):
    """The trained weights of a finished run; readout 'fitted' reads the MoGe-2 copy through reference_fit's camera."""
    saved = torch.load(train.RUNS / source / 'last.pt', map_location='cpu', weights_only=True)
    name = saved['config']['model']
    model = variants_loss.ReferenceFit() if readout == 'fitted' else build(name)
    model.load_state_dict(saved['model'])
    return model.to(device).eval(), saved['config']


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True)
    ap.add_argument('--source', required=True, help='the finished run whose weights are centred')
    ap.add_argument('--readout', choices=('own', 'fitted'), default='own')
    ap.add_argument('--device', default=None)
    a = ap.parse_args(argv[1:])
    device = bench.pick_device(a.device)
    from research_reset.match.remote import train_more
    data.SOURCES.update({s: train_more.MERGED / s for s in ('arkit', 'hypersim')})
    model, config = load(a.source, a.readout, device)
    found = constants(model, device, has_focal_head=not config['model'].startswith('moge'))
    print(a.run, 'constants', json.dumps(found), flush=True)
    result = {'status': 'scoring', 'config': {**config, 'run': a.run, 'centred_from': a.source, 'readout': a.readout},
              'constants': found, 'code_sha256': train.code_digest(), 'params': sum(p.numel() for p in model.parameters()),
              'splits': {}}
    out = train.CAMPAIGN / 'experiments' / a.run
    predict = centred(train.predictor(model, device), found['size'], found['focal'])
    for split in train.SPLITS:
        for protocol in ('U', 'K'):
            if split == 'diode_in' and protocol == 'K':
                continue
            summary, _ = bench.score(predict, split, protocol, csv_path=out / ('per_image_%s_%s.csv' % (split, protocol)))
            result['splits']['%s_%s' % (split, protocol)] = summary
            train.write(out / 'result.json', result)
            print(a.run, split, protocol, {k: round(summary[k], 4) for k in ('absrel', 'absrel_si', 'size')}, flush=True)
    result['status'] = 'complete'
    train.write(out / 'result.json', result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
