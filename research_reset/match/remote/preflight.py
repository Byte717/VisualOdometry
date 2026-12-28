"""Checks before the study starts on an NVIDIA machine; the study is not started if one fails.

    python -m research_reset.match.remote.preflight          # run.sh does this; MATCH_CAMPAIGN names the folder

Checks the chip and disk, that the copied data is the Mac's, that every model trains a few steps, and a short real run
of one model (data loading, training, scoring) and of the pretraining; prints the time per step it measured.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys


def fail(why: str) -> int:
    print('CHECK FAILED:', why, flush=True)
    return 1


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--steps', type=int, default=41)
    ap.add_argument('--models', default=None, help='default: every model in the job list')
    a = ap.parse_args(argv[1:argc])
    try:
        import torch
        from research_reset.match import bench, check, data, jepa_pretrain, train
    except ImportError as error:
        return fail(f'a package is missing: {error}')
    if a.device == 'cuda':
        if not torch.cuda.is_available():
            return fail(f'torch {torch.__version__} finds no NVIDIA chip (a CPU-only build, or a driver problem)')
        chip = torch.cuda.get_device_properties(0)
        print(f'{chip.name}, {chip.total_memory / 1e9:.1f} GB, torch {torch.__version__}', flush=True)
        if chip.total_memory < 10e9:
            return fail('less than 10 GB of graphics memory')
    free = shutil.disk_usage(bench.REPO).free / 1e9
    if free < 15:
        return fail(f'only {free:.0f} GB of disk free; 15 are needed')

    jobs = json.loads((train.CAMPAIGN / 'manifests/jobs.json').read_text())
    want = json.loads((train.CAMPAIGN / 'manifests/data.json').read_text())
    stream = data.Stream(['arkit', 'hypersim'], 8, 0)
    got = stream.manifest()
    if got['sha256'] != want['sha256']:
        return fail(f'the training frames differ from the Mac\'s: {got["frames"]} here, {want["frames"]} there')
    missing = [str(r['root'] / r[k]) for pool in stream.pools.values() for r in pool for k in ('image', 'depth')
               if not (r['root'] / r[k]).exists()]
    if missing:
        return fail(f'{len(missing)} frame files are missing, e.g. {missing[0]}')
    absent = [n for n in ('NYUv2.zip', 'iBims-1.zip', 'DIODE.zip') if not (bench.SCRATCH / 'bench' / n).exists()]
    if absent or not train.DINO.exists():
        return fail(f'missing: {absent or train.DINO}')
    print('data matches the Mac\'s', flush=True)

    models = a.models.split(',') if a.models else sorted({j['args'][j['args'].index('--model') + 1]
                                                          for j in jobs if '--model' in j['args']})
    for name in models:
        try:
            tried = check.run(name, 2, 2, torch.device(a.device))
        except Exception as error:
            return fail(f'{name}: {error!r}'[:600])
        print(json.dumps(tried), flush=True)
        if not (tried['finite'] and tried['depth_positive']):
            return fail(f'{name}: the loss or the depth is not a number')

    name = 'zz_preflight'
    shutil.rmtree(train.RUNS / name, ignore_errors=True)
    shutil.rmtree(train.CAMPAIGN / 'experiments' / name, ignore_errors=True)
    model = 'detail_shared' if 'detail_shared' in models else models[0]
    train.main(['--model', model, '--run', name, '--sources', 'arkit,hypersim', '--steps', str(a.steps), '--device', a.device])
    lines = [json.loads(x) for x in (train.CAMPAIGN / 'experiments' / name / 'train.jsonl').read_text().splitlines()]
    result = json.loads((train.CAMPAIGN / 'experiments' / name / 'result.json').read_text())
    unscored = sum(s.get('failed', 0) for s in result.get('splits', {}).values())
    if result.get('status') != 'complete' or unscored:
        return fail(f'the short run did not complete cleanly: {result.get("status")}, {unscored} photos failed')
    jepa = 'zz_preflight_jepa'
    shutil.rmtree(train.RUNS / jepa, ignore_errors=True)
    if a.device == 'cuda':
        args = ['--run', jepa, '--steps', '4', '--visible-weight', '0.25', '--inter']
        jepa_pretrain.main(len(args) + 1, 'preflight', *args)
    for folder in (train.RUNS / name, train.RUNS / jepa):
        shutil.rmtree(folder, ignore_errors=True)          # our own scratch files from the lines above

    if len(lines) >= 3:
        x, y = lines[-2], lines[-1]
        rate = (y['seconds'] - x['seconds']) / (y['step'] - x['step'])
        steps = sum(int(j['args'][j['args'].index('--steps') + 1]) for j in jobs if '--steps' in j['args'])
        print(f'{rate:.3f} s per step of {model}; the {len(jobs)} jobs ({steps} steps) come to very roughly '
              f'{steps * rate / 3600:.0f} h', flush=True)
    print('all checks passed', flush=True)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    raise SystemExit(main(len(argv), *argv))
