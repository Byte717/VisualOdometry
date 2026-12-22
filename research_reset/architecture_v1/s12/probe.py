"""Audit official sources without opening evaluation RGB or depth."""

import json
from pathlib import Path
import shutil
import time

from depthModelMax.v5.config import code_identity
from research_reset.prep.net import RemoteZip
from .stream import SelectiveStore

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCRATCH = ROOT / 'DepthModelMax_Research' / '.scratch' / 'research_reset_s12'
SPACE_LIMIT = 18_000_000_000
METADATA_CAP = 8_000_000
BOOSTER = 'https://amsacta.unibo.it/id/eprint/6876/1/booster_gt.zip'
HABI = 'https://huggingface.co/datasets/Inception3D/HABI-12K/resolve/bfbfe627a68cf4f4a7d4e509f867ab70d1625ad6/'
HABI_SAMPLE = '1K/education-classroom-3e7d3b3d589f5f2fb5aa952b2a113e26'
URBAN = 'https://huggingface.co/datasets/UrbanSyn/UrbanSyn/resolve/main/'
TASKONOMY = 'https://datasets.epfl.ch/taskonomy/'


def scratch_headroom(reserve=0):
    used = sum(p.stat().st_size for p in SCRATCH.rglob('*') if p.is_file() and not p.is_symlink())
    if used + reserve > SPACE_LIMIT or shutil.disk_usage(SCRATCH).free < 20_000_000_000 + reserve:
        raise RuntimeError(f'Insufficient local storage: {used} bytes in Session 12, {reserve} bytes needed next')
    return used


def save(path, result):
    pending = path.with_suffix('.part')
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def probe(store, url):
    try:
        return dict(url=url, range=True, object_bytes=store.size_of(url))
    except Exception as exc:
        return dict(url=url, range=False, error=f'{type(exc).__name__}: {exc}')


def main(argc: int, *argv: str) -> int:
    directory = SCRATCH / 'metadata'
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    store = SelectiveStore(directory, METADATA_CAP)
    booster = probe(store, BOOSTER)
    if booster['range']:
        try:
            archive = RemoteZip(store, BOOSTER)
            files = archive.z.infolist()
            # Archive metadata only; do not open image, calibration or label members.
            booster.update(members=len(files), member_names=[row.filename for row in files[:30]],
                           largest_member_bytes=max(row.file_size for row in files))
            save(directory / 'booster_index.json',
                 [[row.filename, row.compress_size, row.file_size] for row in files if not row.is_dir()])
        except Exception as exc:
            booster['index_error'] = f'{type(exc).__name__}: {exc}'
    groups = {
        'Booster': [booster],
        'HABI-12K': [probe(store, HABI + HABI_SAMPLE + '/' + kind)
                     for kind in ('transforms.json', 'rgb.mkv', 'depth.h5')],
        'UrbanSyn': [probe(store, URBAN + name) for name in ('rgb/rgb_0001.png', 'depth/depth_0001.exr')],
        'Taskonomy': [probe(store, TASKONOMY + 'lovilia_' + kind + '.tar')
                      for kind in ('rgb', 'depth_zbuffer', 'point_info')],
    }
    result = dict(cap_bytes=METADATA_CAP, charged_bytes=store.state['bytes'], seconds=time.monotonic()-started,
                  code_identity=code_identity(), sources=groups)
    save(HERE/'source_probe.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
