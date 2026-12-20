"""Archive-compatible A1 and pinned ViT-B comparison for future allocated Linux CUDA machines."""
from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'cloud/source'))
MANIFEST = ROOT / 'cloud/configurations/archives.json'


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--domain', required=True)
    parser.add_argument('--mode', choices=('unknown', 'known'), default='unknown')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--a1-export', type=Path, default=ROOT / 'models/v4_a1/export')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv[1:argc])
    manifest = json.loads(args.manifest.read_text())
    asset = manifest['domains'][args.domain]
    archive = (args.archive_dir / asset['archive']['filename']).resolve()
    if not args.execute:
        print(json.dumps({'archive': str(archive), 'url': asset['archive']['url'],
                          'sha256': asset['archive']['sha256'], 'role': manifest['role'],
                          'rows': len(asset['record']['rows']), 'camera': args.mode}, indent=2))
        return 0
    if sys.platform != 'linux':
        raise RuntimeError('benchmark on a Linux CUDA server')
    if args.output.exists():
        raise FileExistsError(args.output)
    from depthModelMax.v4.common import sha256_file, write_json
    from depthModelMax.v4.integrity import export_is_verified
    from depthModelMax.v5.config import Paths
    from depthModelMax.v5.models import SPECS

    if sha256_file(archive) != asset['archive']['sha256']:
        raise ValueError('archive SHA-256 differs from the frozen data manifest')
    if not export_is_verified(args.a1_export):
        raise ValueError('the calibration export is not checksum-verified')
    config = json.loads((args.a1_export / 'config.json').read_text())
    spec = config.get('gpsd_spec', {})
    if (config.get('kind'), spec.get('student'), spec.get('global_calib'), spec.get('local')) != (
            'gpsd', 'moge2_vitb_normal', True, 'none'):
        raise ValueError('the comparison requires a global-calibration ViT-B export')
    name = 'moge2_vitb_normal'
    entries = (
        {'id': 'A.vitb', 'kind': 'pretrained', 'model': name, 'sha256': SPECS[name].sha256},
        {'id': 'V4-A1' if config['name'] == 'A1' else config['name'], 'kind': 'gpsd_export', 'directory': str(args.a1_export),
         'sha256': sha256_file(args.a1_export / config['weights'])},
    )
    import torch
    from depthModelMax.v5 import adapters, benchmark, data
    from depthModelMax.v5.statistics import paired
    from depthModelMax.v5.worker import load_entry

    device = torch.device('cuda:0')
    if not torch.cuda.is_available():
        raise RuntimeError('no allocated CUDA GPU is visible')
    dataset = data.ArchiveSet({**asset['record'], 'path': str(archive)}, asset)
    hashes = dict(zip(dataset.rows, asset['record']['rgb_sha256']))
    if len(hashes) != len(dataset.rows):
        raise ValueError('manifest lacks an RGB checksum for every intended row')
    cells = {}
    for entry in entries:
        if entry['kind'] == 'gpsd_export':
            previous_bytecode = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
            sys.path.insert(0, str(args.a1_export.resolve()))
            try:
                model = runpy.run_path(str(args.a1_export / 'inference.py'))['load'](device=str(device))
            finally:
                sys.path.pop(0)
                sys.dont_write_bytecode = previous_bytecode
        else:
            model = load_entry(Paths(), entry, device, 'common')
        adapters.set_resolution(model, 'common')
        cell = benchmark.evaluate(model, dataset, 'common', args.mode, device, recovery=True, rgb_hashes=hashes)
        image, _, camera = benchmark.sample(dataset)
        profile = benchmark.profile(model, image, camera if args.mode == 'known' else None, 'common', device, flops=False)
        cells[entry['id']] = {'entry': entry, 'cell': cell, 'profile': profile}
        del model
        torch.cuda.empty_cache()
    calibrated = entries[1]['id']
    write_json(args.output, {'domain': args.domain, 'mode': args.mode, 'role': manifest['role'], 'cells': cells,
                             'profile_scope': 'first image of this archive, same GPU for both candidates',
                             'pairs': {metric: paired({args.domain: cells[calibrated]['cell']}, {args.domain: cells['A.vitb']['cell']},
                                                      (args.domain,), metric=metric)
                                       for metric in ('abs_rel', 'aligned_abs_rel', 'rmse', 'd1')}})
    return int(any(item['cell']['status'] != 'ok' for item in cells.values()))


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
