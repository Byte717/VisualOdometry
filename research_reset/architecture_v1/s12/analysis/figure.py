"""Plot the matched learning curves and the two distinct held tradeoffs."""

import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from research_reset.architecture_v1.s12.probe import HERE

RESULTS = Path(__file__).resolve().parent / 'results'


def rows(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def main(argc: int, *argv: str) -> int:
    frozen = json.loads((HERE / 'selection.json').read_text())
    candidate, control = frozen['candidate'], frozen['control']
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout='constrained')
    colors = {'initial': '#525d65', 'R50': '#007d91', 'R130': '#7d5ea7', 'R158': '#b65729', 'S164': '#367047'}

    curves = defaultdict(dict)
    for r in rows(HERE / 'development_curves.csv'):
        curves[r['arm']][int(r['step'])] = float(r['composite'])
    for arm, steps in curves.items():
        x = sorted(steps)
        color = colors[arm]
        axes[0].plot(x, [steps[s] for s in x], marker='o', markersize=4, color=color, label=arm)
        best = frozen['arms'][arm]['step']
        axes[0].scatter(best, steps[best], color=color, marker='D', s=55, zorder=3)
    axes[0].set(title='Development composite', xlabel='Optimizer updates', ylabel='Composite error')
    axes[0].legend(loc='upper right', frameon=False, fontsize=9)

    edges = defaultdict(list)
    for r in rows(RESULTS / 'edges.csv'):
        if r['role'] == 'final' and r['tokens'] == '1728':
            edges[r['arm'], float(r['threshold'])].append(r)
    for arm in ('initial', control, candidate):
        thresholds = sorted(t for name, t in edges if name == arm)
        recall, precision = ([fmean(float(r[m]) for r in edges[arm, t]) for t in thresholds]
                             for m in ('recall', 'precision'))
        axes[1].plot(recall, precision, marker='o', markersize=4, color=colors[arm], label=arm)
        index = thresholds.index(.1)
        axes[1].scatter(recall[index], precision[index], color=colors[arm], marker='D', s=55)
    axes[1].set(title='Booster: depth discontinuities', xlabel='Recall', ylabel='Precision', ylim=(.32, .92))
    axes[1].legend(loc='lower right', frameon=False, fontsize=9)

    wanted = {(r['group'], r['regime'], r['reference_regime']): r for r in rows(RESULTS / 'routes.csv')
              if r['tokens'] == '1728' and r['metric'] == 'abs_rel' and r['arm'] == r['reference'] == candidate}
    groups = ['autumn_corridor', 'summer_city']
    x = np.arange(len(groups))
    for j, (mode, col) in enumerate(zip(('U', 'K', 'K_metric'), ('#525d65', '#007d91', '#b65729'))):
        vals = [float(wanted[g, 'K', 'U']['reference_value']) if mode == 'U' else
                float(wanted[g, mode, 'U' if mode == 'K' else 'K']['value']) for g in groups]
        axes[2].bar(x + (j - 1)*.23, vals, width=.22, label=mode, color=col)
    axes[2].set(title='SPECTRA: camera readouts', ylabel='Measured raw AbsRel', ylim=(0., .40))
    axes[2].set_xticks(x, ('Autumn corridor', 'Summer city'))
    axes[2].legend(loc='upper left', frameon=False, fontsize=9)
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Session 12 · Common RGB, 1,728 inference tokens', fontsize=15)
    fig.savefig(RESULTS / 'coverage_tradeoffs.png', dpi=150)
    plt.close(fig)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
