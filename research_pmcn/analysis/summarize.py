"""Group-balanced PMCN results, paired uncertainty and learning curves."""

from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'results'
METRICS = ('absrel', 'nll', 'abs_log', 'signed_log', 'coverage', 'width', 'overflow', 'estimate', 'fallback')
SELECTED = {
    'synthetic': ('prior', 'geom_rgb', 'ruler', 'pmcn', 'scalar', 'no_transport', 'spectral_only'),
    'oracle': ('prior', 'native_rgb', 'geom_rgb', 'ruler', 'pmcn', 'scalar', 'no_transport'),
    'predicted': ('base_raw', 'baseline_only', 'recal', 'ruler', 'pmcn_residual',
                  'shuffle_residual', 'no_transport'),
}
PAIRS = {
    'synthetic': [('pmcn', 'geom_rgb'), ('pmcn', 'ruler'), ('pmcn', 'scalar'), ('pmcn', 'no_transport')],
    'oracle': [('pmcn', 'geom_rgb'), ('pmcn', 'ruler'), ('pmcn', 'no_transport'), ('pmcn', 'scalar'),
               ('pmcn', 'shuffle'), ('pmcn', 'shuffle_metric'), ('pmcn', 'transport_reg')],
    'predicted': [('pmcn_residual', 'base_raw'), ('pmcn_residual', 'baseline_only'), ('pmcn_residual', 'recal'),
                  ('pmcn_residual', 'shuffle_residual'), ('pmcn_residual', 'ruler')],
    'synthetic_robust': [('pmcn_robust', 'pmcn')],
    'oracle_robust': [('pmcn_robust', 'pmcn')],
    'predicted_robust': [('pmcn_residual_robust', 'pmcn_residual')],
}
COLORS = ('#555555', '#3a6ea5', '#b05e31', '#547f43', '#7d4698', '#d18a29', '#008984')


def read(mode):
    with (OUT / f'{mode}_per_image.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    return rows


def regime(row):
    run = row['run'].split('-', 1)[1]
    return run.split('-', 1)[0] if run.startswith(('scene-', 'family-')) else run


def panels(rows):
    by_panel = defaultdict(list)
    for row in rows:
        by_panel[(regime(row), row['panel'])].append(row)
    return by_panel


def values_for(rows, method):
    values = defaultdict(list)
    for row in rows:
        if row['model'] == method:
            values[row['family'], row['group'], row['sample_id']].append(
                [float(row[key]) for key in METRICS])
    return {key: np.mean(a, axis=0) for key, a in values.items()}


def group_values(values):
    groups = defaultdict(list)
    for (family, group, _), value in values.items():
        groups[family, group].append(value)
    return {key: np.mean(a, axis=0) for key, a in groups.items()}


def family_means(values):
    families = defaultdict(list)
    for (family, _), value in values.items():
        families[family].append(value)
    return {key: np.stack(a).mean(0) for key, a in families.items()}


def summarize(rows):
    out = {}
    for (split, panel), subgroup in sorted(panels(rows).items()):
        methods = defaultdict(dict)
        for method in sorted(set(row['model'] for row in subgroup)):
            values = values_for(subgroup, method)
            groups = group_values(values)
            families = family_means(groups)
            score = np.stack(list(families.values())).mean(0)
            aa = {row['sample_id']: row for row in subgroup if row['model'] == method}
            methods[method] = dict(
                macro=dict(zip(METRICS, score.tolist())),
                families={k: dict(zip(METRICS, v.tolist())) for k, v in families.items()},
                frames=len(values), groups=len(groups), family_groups={
                    k: sum(1 for a, b in groups if a == k) for k in families},
                pixels=sum(int(row['pixels']) for row in aa.values()),
                gt_pixels=sum(int(row['gt_pixels']) for row in aa.values()),
                seed_count=len({row['seed'] for row in subgroup if row['model'] == method}),
                params=int(next(iter(aa.values()))['params']),
            )
        out[f'{split}/{panel}'] = methods
    return out


def paired(rows, pair):
    left, right = (values_for(rows, arm) for arm in pair)
    if not left or set(left) != set(right):
        return None
    diff = group_values({k: left[k] - right[k] for k in left})
    families = sorted(set(k[0] for k in diff))
    rng = np.random.default_rng(74)
    boot = []
    avg = []
    for family in families:
        values = np.stack([v for (f, _), v in diff.items() if f == family])
        boot.append(values[rng.integers(len(values), size=(4000, len(values)))].mean(axis=1))
        avg.append(values.mean(axis=0))
    ci = np.quantile(np.stack(boot).mean(0), [.025, .975], axis=0).T
    return {metric: [float(avg), float(lo), float(hi)] for metric, avg, (lo, hi) in
            zip(METRICS, np.stack(avg).mean(0), ci)}


def ambiguity(rows):
    out = {}
    for method in {r['model'] for r in rows}:
        a, b = {}, {}
        for row in rows:
            if row['model'] == method and row['panel'].startswith('ambiguity_'):
                dst = a if row['panel'].endswith('near') else b
                dst[row['seed'], row['group']] = row
        if not a or set(a) != set(b):
            continue
        width = [float(a[key]['width']) for key in a]
        both = [float(a[key]['coverage']) * float(b[key]['coverage']) for key in a]
        error = [abs(float(a[key]['estimate']) - float(b[key]['estimate'])) for key in a]
        worst = [max(float(a[key]['absrel']), float(b[key]['absrel'])) for key in a]
        out[method] = {'max_estimate_difference': max(error), 'both_covered': float(np.mean(both)),
                       'mean_90_width': float(np.mean(width)), 'mean_pair_worst_absrel': float(np.mean(worst)),
                       'examples': len(a)}
    return out


def plot_curves(modes):
    fig, axes = plt.subplots(len(modes), 2, figsize=(10, 2.7 * len(modes)), squeeze=False,
                            layout='constrained')
    for (mode, rows), (left, right) in zip(modes.items(), axes):
        with (OUT / f'{mode}_curves.csv').open(newline='') as stream:
            curves = list(csv.DictReader(stream))
        tag = 'planes' if mode == 'synthetic' else 'scene'
        for method, colour in zip(SELECTED[mode], COLORS):
            for panel in ('train', 'held'):
                values = defaultdict(list)
                for row in curves:
                    if row['model'] == method and row['split'] == panel and tag in row['run']:
                        values[int(row['epoch'])].append(float(row['nll']))
                x = sorted(values)
                if not x:
                    continue
                ax = left if panel == 'train' else right
                ax.plot(x, [np.mean(values[ep]) for ep in x], color=colour, lw=1.6,
                        label=method.replace('_', ' '))
        for ax, description in ((left, 'Fitting groups'), (right, 'Held groups/panels')):
            ax.set(title=f'{mode.title()} · {description}', ylabel='Discrete NLL (nats)', xlabel='Epoch')
            ax.grid(alpha=.2)
        right.legend(frameon=False, fontsize=7, ncol=2)
    fig.savefig(OUT / 'learning_curves.png', dpi=165)
    plt.close(fig)


def main(argc: int, *argv: str) -> int:
    modes = {mode: read(mode) for mode in ('synthetic', 'oracle', 'predicted')
             if (OUT / f'{mode}_run.json').exists()}
    result = {mode: summarize(rows) for mode, rows in modes.items()}
    result['paired'] = {}
    for mode, rows in modes.items():
        for case, same_panel in panels(rows).items():
            if case[1] == 'clean' or mode == 'synthetic':
                result['paired'][f'{mode}/{case[0]}/{case[1]}'] = {
                    f'{a} - {b}': paired(same_panel, (a, b)) for a, b in PAIRS[mode]
                }
        extra = f'{mode}_robust'
        if (OUT / f'{extra}_run.json').exists():
            refined = read(extra)
            for row in refined:
                if row['model'] != 'recal':
                    row['model'] += '_robust'
            result[extra] = summarize(refined)
            for case, same_panel in panels(rows + refined).items():
                result['paired'][f'{extra}/{case[0]}/{case[1]}'] = {
                    f'{a} - {b}': paired(same_panel, (a, b)) for a, b in PAIRS[extra]
                }
    if 'synthetic' in modes:
        result['ambiguity'] = ambiguity(modes['synthetic'])
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    if modes:
        plot_curves(modes)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
