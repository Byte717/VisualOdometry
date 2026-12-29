"""PREREG stage 8b: are still training views adopted?  Write the verdict, then queue what follows.

    python -m research_reset.match.remote.gate_still --run gate_still

Still seeds 0-2 against the same seeds without --still: a 3-pixel grey margin on every third development photo, then raw,
shape and camera-given raw from the saved scores.  The queue holds the two 16,000-step runs of the old recipe behind this
job.  If still views are adopted they are replaced by the MoGe-2 copy with the same photos, then by 16,000-step runs with
them.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from research_reset.match import bench, data, train
from research_reset.match.remote import centre

OURS, COPY = 'detail12_moge5_blur_all', 'moge_s_blur_all'


def name(base: str, seed: int) -> str:
    return '%s%s__long' % (base, '_s%d' % seed if seed else '')


def training(run: str, model: str, steps: int, seed: int, ema: str, still: bool) -> dict:
    args = ['--model', model, '--sources', 'arkit,hypersim', '--steps', str(steps), '--seed', str(seed), '--ema-run', ema]
    return {'run': run, 'module': 'remote.train_more', 'args': args + (['--still', '0.5'] if still else [])}


def centred(run: str, source: str, readout: str = 'own') -> dict:
    return {'run': run, 'module': 'remote.centre', 'args': ['--source', source, '--readout', readout]}


def long_runs(still: bool) -> list:
    """Ours at 16,000 steps, seeds 0 and 1, each centred afterwards."""
    base = OURS + ('_still16k' if still else '16k')
    jobs = []
    for seed in (0, 1):
        run = name(base, seed)
        jobs += [training(run, 'detail12_moge5_blur', 16000, seed, name(base + '_ema', seed), still),
                 centred(name(base + '_centred', seed), run)]
    return jobs


def copy_runs() -> list:
    """The MoGe-2 copy with the same still views, seeds 0-2, with both readouts and their centred versions."""
    jobs = []
    for seed in (0, 1, 2):
        run = name(COPY + '_still', seed)
        jobs.append(training(run, 'moge_s_blur', 8000, seed, name(COPY + '_still_ema', seed), True))
        for label in ('reference_fit_blur_all_still', 'reference_fit_blur_all_still_ema'):
            source = run if label.endswith('still') else name(COPY + '_still_ema', seed)
            jobs.append({'run': name(label, seed), 'module': 'remote.rescore_fit', 'args': ['--source', source]})
        jobs += [centred(name(COPY + '_still_centred', seed), run),
                 centred(name('reference_fit_blur_all_still_centred', seed), run, 'fitted')]
    return jobs


def decide(base: list, still: list, jumps: list) -> dict:
    """base and still: one {'arkit', 'hypersim', 'shape', 'known'} per seed; jumps: size change under the margin."""
    mean = lambda rows, key: float(np.mean([r[key] for r in rows]))
    raw = lambda rows: (mean(rows, 'arkit') + mean(rows, 'hypersim')) / 2
    checks = {'margin_under_0.02_every_seed': all(abs(j) < 0.02 for j in jumps),
              'raw_5_percent_lower': raw(still) <= 0.95 * raw(base),
              'both_sets_lower': all(mean(still, k) < mean(base, k) for k in ('arkit', 'hypersim')),
              'shape_within_2_percent': mean(still, 'shape') <= 1.02 * mean(base, 'shape'),
              'camera_given_within_2_percent': mean(still, 'known') <= 1.02 * mean(base, 'known')}
    return {'adopted': all(checks.values()), 'checks': checks, 'margin_size_change': jumps,
            'raw': {'without': raw(base), 'with': raw(still)},
            'shape': {'without': mean(base, 'shape'), 'with': mean(still, 'shape')},
            'camera_given': {'without': mean(base, 'known'), 'with': mean(still, 'known')}}


def saved_scores(run: str) -> dict:
    result = json.loads((train.CAMPAIGN / 'experiments' / run / 'result.json').read_text())
    assert result['status'] == 'complete', run
    s = result['splits']
    return {'arkit': s['arkit_dev_U']['absrel'], 'hypersim': s['hypersim_dev_U']['absrel'],
            'shape': (s['arkit_dev_U']['absrel_si'] + s['hypersim_dev_U']['absrel_si']) / 2,
            'known': (s['arkit_dev_K']['absrel'] + s['hypersim_dev_K']['absrel']) / 2}


def margin_change(run: str, device) -> float:
    """Mean change in log size when the outer 3 pixels of a development photo are painted the training grey."""
    model, _ = centre.load(run, 'own', device)
    predict = train.predictor(model, device)
    grey = (data.MEAN * 255).round().astype(np.uint8)
    changes = []
    for split in ('arkit_dev', 'hypersim_dev'):
        for i, item in enumerate(bench.items(split)):
            seen = (item['depth'] >= bench.MIN_DEPTH) & (item['depth'] <= bench.MAX_DEPTH)
            if i % 3 or seen.sum() < 100:
                continue
            framed = item['image'].copy()
            framed[:3], framed[-3:], framed[:, :3], framed[:, -3:] = grey, grey, grey, grey
            size = [float(np.median(np.log(np.maximum(predict(x, None)[seen], 1e-6) / item['depth'][seen])))
                    for x in (item['image'], framed)]
            changes.append(size[1] - size[0])
    return float(np.mean(changes))


def follow_up(jobs: list, here: str, adopted: bool) -> list:
    """The queue after the verdict: unchanged if not adopted, else the still follow-ups in place of the old 16k runs."""
    if not adopted:
        return jobs
    dropped = {j['run'] for j in long_runs(False)}
    kept = [j for j in jobs if j['run'] not in dropped]
    at = next(i for i, j in enumerate(kept) if j['run'] == here) + 1
    return kept[:at] + copy_runs() + long_runs(True) + kept[at:]


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True)
    a = ap.parse_args(argv[1:])
    device = bench.pick_device('cuda')
    found = decide([saved_scores(name(OURS, s)) for s in (0, 1, 2)],
                   [saved_scores(name(OURS + '_still', s)) for s in (0, 1, 2)],
                   [margin_change(name(OURS + '_still', s), device) for s in (0, 1, 2)])
    found['margin_size_change_without'] = [margin_change(name(OURS, s), device) for s in (0, 1, 2)]
    print(json.dumps(found, indent=1), flush=True)
    path = train.CAMPAIGN / 'manifests/jobs.json'
    jobs = follow_up(json.loads(path.read_text()), a.run, found['adopted'])
    tmp = path.with_suffix('.tmp')
    tmp.write_text('[\n' + ',\n'.join(' ' + json.dumps(j) for j in jobs) + '\n]\n')
    os.replace(tmp, path)
    train.write(train.CAMPAIGN / 'experiments' / a.run / 'result.json', {'status': 'complete', **found})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
