"""Train on the first photos and the new downloads together (on the GPU machine).

    python -m research_reset.match.remote.train_more --make                     # write the merged photo lists, once
    python -m research_reset.match.remote.train_more --run NAME --model M ...   # train.py's own arguments

The development photos stay as they are.  HOLDOUT new Hypersim scenes are kept out of training, to be extra test scenes
(the development set has only 5 rendered scenes).  The photo list's digest is recorded with every run by train.py.
"""
from __future__ import annotations

import hashlib
import json

from research_reset.match import bench, data, train, variants, variants_arch, variants_loss, variants_scale, variants_twelve

SCRATCH = bench.REPO / 'DepthModelMax_Research/.scratch'
MERGED = SCRATCH / 'merged_train_20261229'
NEW = {'arkit': SCRATCH / 'more_data_20261228/arkit_vga',
       'hypersim': SCRATCH / 'more_data_20261228/hypersim_work/hypersim_vga'}
HOLDOUT, SALT = 20, 'holdout20261229'


def read(path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines()]


def make() -> int:
    summary = {}
    for source in ('arkit', 'hypersim'):
        old_root, new_root = data.SOURCES[source], NEW[source]
        old = read(old_root / 'frames.jsonl')
        frozen = new_root / 'frames.jsonl.frozen'
        new = read(frozen if frozen.exists() else new_root / 'frames.jsonl')
        dev_groups = {r['group'] for r in old if r['split'] != 'train'}
        clash = dev_groups & {r['group'] for r in new}
        assert not clash, ('new photos share scenes with the development set', sorted(clash)[:5])
        held = []
        if source == 'hypersim':
            scenes = sorted({r['group'] for r in new}, key=lambda g: hashlib.sha256((SALT + g).encode()).hexdigest())
            held = scenes[:HOLDOUT]
        rows, aside = [], []
        for root, part in ((old_root, [r for r in old if r['split'] == 'train']), (new_root, new)):
            for r in part:
                image, depth = root / r['image'], root / r['depth']
                if not (image.is_file() and depth.is_file()):
                    raise SystemExit('missing file for %s %s' % (source, r['id']))
                row = {**r, 'split': 'train', 'image': str(image), 'depth': str(depth)}
                (aside if r['group'] in held else rows).append(row)
        ids = [r['id'] for r in rows]
        assert len(ids) == len(set(ids)), 'a photo is listed twice'
        out = MERGED / source
        out.mkdir(parents=True, exist_ok=True)
        (out / 'frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        if aside:
            (out / 'holdout.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in aside))
        summary[source] = {'photos': len(rows), 'scenes': len({r['group'] for r in rows}), 'held_out_photos': len(aside),
                           'held_out_scenes': held, 'ids_sha256': hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()}
    (MERGED / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: {m: v[m] for m in ('photos', 'scenes', 'held_out_photos')} for k, v in summary.items()}))
    return 0


def main(argc: int, *argv: str) -> int:
    args = list(argv[1:])
    if args == ['--make']:
        return make()
    assert (MERGED / 'summary.json').exists(), 'run --make first'
    data.SOURCES.update({source: MERGED / source for source in ('arkit', 'hypersim')})
    for module in (variants_loss, variants_arch, variants_scale, variants_twelve):
        variants.BUILD.update(module.BUILDERS)
    return train.main(args)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
