"""Resume a preserved V5 optimizer checkpoint explicitly on a future GPU server."""

import argparse
import json
import shutil
import time
from pathlib import Path

from depthModelMax.v4.common import sha256_file
from depthModelMax.v5.config import Paths, code_identity
from depthModelMax.v5.recovery_inputs import read


def bind_datasets(root, manifest, metadata_dir):
    for record in manifest['splits']['train']:
        directory = root / record['dataset'] / record['split']
        record['path'] = str(directory)
        for name, info in record['files'].items():
            target = directory / name
            print(f'Verifying {record["name"]}/{name}', flush=True)
            if sha256_file(target) == info['sha256']:
                continue
            if name == 'meta.json':
                original = metadata_dir / f'{record["name"]}.json'
                if original.is_file() and sha256_file(original) == info['sha256']:
                    old, new = read(original), read(target)
                    old.pop('created', None)
                    new.pop('created', None)
                    if old == new:
                        continue
            raise ValueError(f'dataset content mismatch for {target}')
    return manifest


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', default=Path(__file__).resolve().parent, type=Path)
    parser.add_argument('--cache-dir', required=True, type=Path)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--checkpoint', choices=('best', 'latest'), default='latest')
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--additional-steps', type=int, default=128)
    parser.add_argument('--hours', type=float, default=1)
    args = parser.parse_args(argv[1:argc])
    root = args.package.resolve()
    output = args.output.resolve()
    if output.is_relative_to(root) or root.is_relative_to(output) or output.exists():
        parser.error('choose a new output directory outside the portable package')
    spec = read(root / 'resume.json')
    candidate = spec['candidates'].get(args.candidate)
    if not candidate or not candidate.get(args.checkpoint):
        parser.error('candidate was not packaged with the requested optimizer checkpoint')
    if code_identity() != spec['code_digest']:
        raise ValueError('the preserved training implementation does not match')
    files = {kind: root / path for kind, path in candidate.items() if kind in ('latest', 'best') and path}
    for file in files.values():
        if sha256_file(file) != file.with_suffix('.pt.sha256').read_text().strip():
            raise ValueError(f'corrupt checkpoint {file.name}')
    frozen = bind_datasets(args.cache_dir.resolve(), read(root / 'manifests' / 'continuation_data.json'),
                           root / 'manifests' / 'cache_metadata')
    if args.validate_only:
        print('Checkpoint, code and dataset identities passed.', flush=True)
        return 0
    window = candidate['window']
    if window is None:
        parser.error('use a window-based decoder, LoRA, or joint checkpoint to extend this campaign')
    if args.hours <= 0 or args.additional_steps < 1:
        parser.error('training hours and additional optimizer steps must be positive')

    import torch
    from depthModelMax.v5.followup_data import internal_sets
    from depthModelMax.v5.followup_training import train_variant
    from depthModelMax.v5.models import verified_checkpoint

    paths = Paths()
    paths.hf = root / 'hf_cache'
    baseline = candidate['baseline']
    verified_checkpoint(paths, baseline)
    state = torch.load(files[args.checkpoint], map_location='cpu', weights_only=True)
    if args.additional_steps % window['interval']:
        parser.error(f'additional steps must be a multiple of {window["interval"]}')
    if args.checkpoint == 'best':
        window['steps'] = args.additional_steps
        parent = str(files['best'])
    else:
        window['steps'] = state['step'] - state.get('origin_step', 0) + args.additional_steps
        parent = str(files['latest']) if window.get('parent') else None
    window.update(calibration=None, parent=parent)
    seed, step = state['seed'], state['step']
    del state
    reference = read(root / 'history' / 'development' / f'{candidate["capacity"]}.json')
    policy = {'internal': spec['internal']}
    cohorts = {role: list(internal_sets(frozen, policy, role)) for role in ('train', 'pilot', 'confirmation')}
    if not torch.cuda.is_available():
        raise RuntimeError('continuation requires CUDA on the new server')
    output.mkdir(parents=True)
    if args.checkpoint == 'latest':
        for kind, file in files.items():
            shutil.copy2(file, output / f'{kind}.pt')
            shutil.copy2(file.with_suffix('.pt.sha256'), output / f'{kind}.pt.sha256')
    if development := candidate.get('best_development'):
        shutil.copy2(root / development, output / 'best_development.json')
    (output / 'continuation.json').write_text(json.dumps({'from': args.candidate, 'state': args.checkpoint, 'step': step, 'seed': seed,
                                                        'window': window}, indent=2) + '\n')
    result = train_variant(paths, output, candidate['capacity'], candidate['method'], seed,
                           cohorts['train'], cohorts['pilot'], reference['pilot'], torch.device('cuda:0'),
                           time.time() + args.hours * 3600, confirm=(cohorts['confirmation'], reference['confirmation']),
                           parent=parent, window=window)
    return int(result['termination'] in ('too many invalid training predictions', 'nonfinite or zero gradient'))


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
