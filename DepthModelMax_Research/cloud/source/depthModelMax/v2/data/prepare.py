"""Prepare datasets idempotently. Safe to rerun after any interruption.

  python -m depthModelMax.v2.data.prepare --data-root DATA --datasets nyu,diode
  python -m depthModelMax.v2.data.prepare --datasets diode --diode-train --max-download-gb 100
  python -m depthModelMax.v2.data.prepare --datasets hypersim --hypersim-scenes 40 --hypersim-frames 60
  python -m depthModelMax.v2.data.prepare --report

Each dataset is attempted independently: a network failure is reported and the
remaining datasets (and any already-verified caches) are still usable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from . import nyu
from .common import free_bytes, log, read_meta, validate_split


def report(root: Path) -> dict:
    out = {'data_root': str(root), 'free_gib': round(free_bytes(root) / 2**30, 1), 'nyu_recovery': nyu.report(root), 'splits': {}}
    for meta_path in sorted(Path(root).glob('*/*/meta.json')):
        split = meta_path.parent
        ok, why = validate_split(split)
        meta = read_meta(split)
        out['splits'][f'{split.parent.name}/{split.name}'] = {
            'status': why, 'count': meta['count'], 'size': f'{meta["height"]}x{meta["width"]}', 'domain': meta['domain'],
            'depth_range_m': [meta['min_depth'], meta['max_depth']], 'official_eval': meta.get('official_eval', False)}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', type=Path, default=Path(os.environ.get('MAX_DATA', Path.home() / 'vo_max' / 'data')))
    p.add_argument('--datasets', default='nyu,diode', help='comma list of nyu, diode, hypersim, vkitti2')
    p.add_argument('--max-download-gb', type=float, default=20.0, help='refuse any single download larger than this')
    p.add_argument('--diode-train', action='store_true', help='also fetch the 81 GiB DIODE training archive')
    p.add_argument('--hypersim-scenes', type=int, default=0, help='train scenes to sample (0 = skip)')
    p.add_argument('--hypersim-frames', type=int, default=50, help='frames per sampled scene')
    p.add_argument('--vkitti-stride', type=int, default=5)
    p.add_argument('--repair-legacy', action='store_true', help='regenerate invalid 128x128 caches used by the older trainers')
    p.add_argument('--report', action='store_true')
    a = p.parse_args(argv)
    os.umask(0o077)
    a.data_root.mkdir(parents=True, exist_ok=True)
    if a.report:
        print(json.dumps(report(a.data_root), indent=2))
        return 0
    failures = {}
    for name in [d.strip() for d in a.datasets.split(',') if d.strip()]:
        try:
            if name == 'nyu':
                nyu.prepare(a.data_root, max_gb=a.max_download_gb)
                if a.repair_legacy:
                    for root in nyu.LEGACY_ROOTS:
                        nyu.repair_legacy(root, a.data_root, a.max_download_gb)
            elif name == 'diode':
                from . import diode
                diode.prepare(a.data_root, include_train=a.diode_train, max_gb=a.max_download_gb)
            elif name == 'hypersim':
                from . import hypersim
                hypersim.prepare(a.data_root, a.hypersim_scenes, a.hypersim_frames, max_gb=a.max_download_gb)
            elif name == 'vkitti2':
                from . import vkitti2
                vkitti2.prepare(a.data_root, a.vkitti_stride, max_gb=a.max_download_gb)
            else:
                raise ValueError(f'unknown dataset {name}')
        except Exception as error:  # report and continue with the other datasets
            failures[name] = f'{type(error).__name__}: {error}'
            log(f'{name} FAILED: {failures[name]}')
            traceback.print_exc()
    print(json.dumps(report(a.data_root), indent=2))
    if failures:
        log(f'failures: {json.dumps(failures)} (verified caches above remain usable)')
    return 1 if failures and 'nyu' in failures else 0


if __name__ == '__main__':
    sys.exit(main())
