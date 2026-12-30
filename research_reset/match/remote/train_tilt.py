"""The merged training photos plus the tilted-lens rooms of tilt_data.py (PREREG stage 11).

    python -m research_reset.match.remote.train_tilt --make             # write the lists once, after tilt_data
    python -m research_reset.match.remote.train_tilt --run NAME ...     # train.py's own arguments

ARKit's list is the merged one unchanged.  Hypersim's gains the new rooms; the development photos and the held-out
confirmation set stay as they are, and no new room shares a building with either.
"""
from __future__ import annotations

import hashlib
import json

from research_reset.match import bench, data
from research_reset.match.remote import train_more

SCRATCH = bench.REPO / 'DepthModelMax_Research/.scratch'
BASE = train_more.MERGED                                  # the lists of the runs so far
ROOMS = SCRATCH / 'tilt_data_20261230/hypersim_vga'
MERGED = SCRATCH / 'merged_train_20261230'


def volume(scene: str) -> str:
    return scene.rsplit('_', 1)[0]


def make() -> int:
    status = json.loads((ROOMS.parent / 'status.json').read_text())
    assert status['finished'], 'tilt_data has not finished'
    base = json.loads((BASE / 'summary.json').read_text())
    old = train_more.read(data.SOURCES['hypersim'] / 'frames.jsonl')
    barred = {volume(r['group']) for r in old if r['split'] != 'train'} | {volume(g) for g in base['hypersim']['held_out_scenes']}
    summary = {}
    for source in ('arkit', 'hypersim'):
        rows = train_more.read(BASE / source / 'frames.jsonl')
        if source == 'hypersim':
            seen = {r['group'] for r in rows}
            for r in train_more.read(ROOMS / 'frames.jsonl'):
                assert r['split'] == 'train' and r['group'] not in seen and volume(r['group']) not in barred, r['id']
                image, depth = ROOMS / r['image'], ROOMS / r['depth']
                if not (image.is_file() and depth.is_file()):
                    raise SystemExit('missing file for %s' % r['id'])
                rows.append({**r, 'image': str(image), 'depth': str(depth)})
        ids = [r['id'] for r in rows]
        assert len(ids) == len(set(ids)), 'a photo is listed twice'
        out = MERGED / source
        out.mkdir(parents=True, exist_ok=True)
        (out / 'frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        (out / 'holdout.jsonl').write_text((BASE / source / 'holdout.jsonl').read_text())
        summary[source] = {**base[source], 'photos': len(rows), 'scenes': len({r['group'] for r in rows}),
                           'ids_sha256': hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()}
    (MERGED / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: {'photos': v['photos'], 'scenes': v['scenes']} for k, v in summary.items()}))
    return 0


def main(argc: int, *argv: str) -> int:
    if list(argv[1:]) == ['--make']:
        return make()
    train_more.MERGED = MERGED
    return train_more.main(argc, *argv)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
