"""Build compact session results, paired intervals, and reproducible learning curves."""

import argparse
from collections import defaultdict
import csv
import json
import re
import subprocess

import numpy as np

from research_reset.models.moge_adapter import sha256_file
from .score import write_csv
from .train import HERE, ROOT, SCRATCH, manifest, save_json


OUT = HERE/'results'
METRICS = ('abs_rel', 'aligned_abs_rel', 'wide_error', 'edge_f1', 'coverage')


def records(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def variant(row):
    return row['run'], int(row['step']), int(row['tokens'])


def comparisons(path):
    data = defaultdict(dict)
    for row in records(path):
        if row['role'] != 'train' and row['status'] == 'ok':
            data[row['role'], row['dataset']][variant(row), row['scene']] = row
    result = []
    rng = np.random.default_rng(10117)
    for (role, dataset), rows in data.items():
        variants = sorted({v for v, _ in rows})
        base = [v for v in variants if v[1] == 0]
        for test in variants:
            # Untouched -> train, matched budget across arms, or identical weights at different token counts.
            untouched = next((v for v in base if v[2] == test[2]), None)
            references = [v for v in variants if v != test and (
                v == untouched or v[0] == test[0] and v[1] == test[1] and v[2] < test[2]
                or v[0] < test[0] and v[1:] == test[1:] and v[1] > 0)]
            scenes = sorted({s for v, s in rows if v == test})
            for control in references:
                for metric in METRICS:
                    delta = [float(rows[test, s][metric]) - float(rows[control, s][metric])
                             for s in scenes if (control, s) in rows and rows[test, s].get(metric)
                             and rows[control, s].get(metric)]
                    if not delta:
                        continue
                    boot = rng.choice(delta, size=(4000, len(delta)), replace=True).mean(axis=1)
                    lo, hi = np.quantile(boot, [.025, .975])
                    result.append(dict(role=role, dataset=dataset, test=':'.join(map(str, test)),
                                       control=':'.join(map(str, control)), metric=metric, scenes=len(delta),
                                       difference=np.mean(delta), lower=lo, upper=hi,
                                       positive=sum(d > 0 for d in delta), negative=sum(d < 0 for d in delta)))
    return result


def ledger():
    by_id = {row['id']: row['dataset'] for row in manifest()}
    total = [json.loads(s) for s in (SCRATCH/'downloads.jsonl').read_text().splitlines()]
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=ROOT).strip()
    result = dict(revision=revision, charged_data_bytes=sum(r['charged_bytes'] for r in total),
                  retained_scratch_bytes=sum(p.stat().st_size for p in SCRATCH.rglob('*')
                                             if p.is_file() and not p.is_symlink()),
                  source_snapshots={str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(SCRATCH.glob('*source*.tar'))},
                  dataset_manifest_sha256=sha256_file(HERE/'dataset_manifest.json'), runs=[])
    updates = []
    for run in sorted((SCRATCH/'runs').glob('*')):
        cfg = run/'config.json'
        done = run/'done.json'
        log = run/'updates.jsonl'
        output = SCRATCH/f'{run.name}.log'
        if not cfg.exists() and not output.exists():
            continue
        rows = [json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
        metadata = json.loads(cfg.read_text()) if cfg.exists() else None
        if done.exists():
            status = 'complete'
        elif output.exists() and ('Traceback' in output.read_text() or 'killed' in output.read_text()):
            status = 'failed'
        else:
            status = 'partial'
        result['runs'].append(dict(run=run.name, status=status, config=metadata, updates=len(rows),
                                  final=json.loads(done.read_text()) if done.exists() else None,
                                  stdout=str(output.relative_to(ROOT)) if output.exists() else None,
                                  checkpoints={p.name: sha256_file(p) for p in sorted(run.glob('weights_*.pt'))},
                                  median_step_seconds=float(np.median([r['step_seconds'] for r in rows[-64:]])) if rows else None,
                                  max_rss=max((r['rss'] for r in rows), default=None),
                                  max_driver=max((r['driver'] for r in rows), default=None)))
        for row in rows:
            updates.append(dict(run=run.name, dataset=by_id.get(row['id'], 'synthetic'), **row))
    save_json(OUT/'replay.json', result)
    write_csv(OUT/'updates.csv', updates)
    return updates, result


def plot(updates, runs, name='learning_curves'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    curves = [r for r in records(OUT/'curve.csv') if r['run'] in runs]
    names = {'ARKitScenes': 'ARKitScenes', 'Argoverse2': 'Argoverse 2'}
    figure, axes = plt.subplots(3, 2, figsize=(10.8, 9.0), sharex=True)
    for col, (dataset, label) in enumerate(names.items()):
        axes[0, col].set_title(label)
        for run in runs:
            dev = sorted((r for r in curves if r['dataset'] == dataset and r['role'] == 'dev'
                          and r['run'] == run), key=lambda r: int(r['step']))
            if not dev:
                continue
            x = [int(r['step']) for r in dev]
            for i, metric in enumerate(('abs_rel', 'aligned_abs_rel')):
                axes[i, col].plot(x, [float(r[metric]) for r in dev], marker='o', label=run)
            selected = [r for r in updates if r['run'] == run and r['dataset'] == dataset]
            bins = sorted({(r['step'] - 1)//32 for r in selected})
            if bins:
                interval = [[r for r in selected if (r['step'] - 1)//32 == b] for b in bins]
                axes[2, col].plot([max(r['step'] for r in block) for block in interval],
                                 [np.mean([r['loss/global'] for r in block]) for block in interval], label=run)
        axes[2, col].set_xlabel('Completed optimizer updates')
    for i, label in enumerate(('Dev raw AbsRel', 'Dev aligned AbsRel', 'Training global point loss')):
        axes[i, 0].set_ylabel(label)
    for ax in axes.ravel():
        ax.grid(alpha=.24)
    axes[0, 0].legend(fontsize=8)
    figure.suptitle('MoGe-2 ViT-L adaptation on Apple MPS · U regime, paired development support')
    figure.tight_layout()
    directory = HERE/'figures'
    directory.mkdir(exist_ok=True)
    figure.savefig(directory/f'{name}.png', dpi=175)
    plt.close(figure)


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='*')
    parser.add_argument('--plot-name', default='learning_curves')
    args = parser.parse_args(argv[1:])
    for path in sorted(OUT.glob('*_per_frame.csv')):
        prefix = path.stem.removesuffix('_per_frame')
        if not re.fullmatch('[a-z_]+', prefix):
            continue
        rows = comparisons(path)
        if rows:
            write_csv(OUT/f'{prefix}_paired.csv', rows)
    updates, _ = ledger()
    if args.runs:
        plot(updates, args.runs, args.plot_name)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
