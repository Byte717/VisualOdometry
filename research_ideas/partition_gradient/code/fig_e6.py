"""Figure: post-hoc compression of 5 x [64] MLPs (E6a, E6d, E6f). Writes figures/e6_compression.{png,csv}."""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import common as C

OUT = os.path.join(C.ROOT, 'figures')
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'


def main(argc: int, *argv: str) -> int:
    a = [r for r in C.read_jsonl('e6_lead_a') if r.get('kind') == 'compressed']
    full = defaultdict(list)
    for r in C.read_jsonl('e6_lead_a'):
        if r.get('kind') == 'full':
            full[r['task']].append(r['test'])
    d = [r for r in C.read_jsonl('e6d_alloc') if r['arm'] == 'kfac-greedy']
    f = [r for r in C.read_jsonl('e6f_scratch') if r.get('kind') == 'final' and r['arm'] == 'small-dense']
    series = defaultdict(lambda: defaultdict(list))
    for r in a:
        if r['arm'] in ('lr-W', 'seed+lr-dW'):
            series[(r['task'], r['arm'])][r['rho']].append(r['test'])
    for r in d:
        series[(r['task'], 'kfac-greedy')][r['rho']].append(r['test'])
    small = defaultdict(list)
    for r in f:
        small[r['task']].append(r['test'])
    rows = []
    names = {'lr-W': 'low-rank W (plain SVD)', 'seed+lr-dW': 'seed + low-rank update',
             'kfac-greedy': 'seed + update, gradient metric'}
    colors = {'lr-W': BLUE, 'seed+lr-dW': ORANGE, 'kfac-greedy': AQUA}
    titles = {'digits10': 'digits, 10 classes', 'planted': 'planted (4 sub-populations)', 'global': 'global (one curved rule)'}
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2,
                         'ytick.color': TEXT2})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, task in zip(axes, ['digits10', 'planted', 'global']):
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        fm = float(np.mean(full[task]))
        ax.axhline(fm, color=TEXT2, lw=1, ls='--')
        rows.append([task, 'uncompressed', '', fm, len(full[task])])
        sm = float(np.mean(small[task]))
        ax.plot([0.1], [sm], marker='D', ms=8, color=TEXT, mec='white', mew=1.5, ls='none', zorder=5)
        ty = {'digits10': 0.62, 'planted': 0.30, 'global': 0.45}[task]
        ax.annotate(f'small net trained from\nscratch, same storage: {sm:.3f}', (0.1, sm), xytext=(0.16, ty), fontsize=9,
                    color=TEXT, arrowprops=dict(arrowstyle='-', color=TEXT2, lw=0.8))
        rows.append([task, 'small dense net from scratch (equal stored values to rho 0.1)', 0.1, sm, len(small[task])])
        for arm in ['lr-W', 'seed+lr-dW', 'kfac-greedy']:
            xs = sorted(series[(task, arm)])
            ys = [float(np.mean(series[(task, arm)][x])) for x in xs]
            ax.plot(xs, ys, color=colors[arm], lw=2, marker='o', ms=8, mec='white', mew=2, zorder=4)
            for x, y in zip(xs, ys):
                rows.append([task, names[arm], x, y, len(series[(task, arm)][x])])
        ax.set_title(f'{titles[task]}\nuncompressed net: {fm:.3f} (dashed)', color=TEXT, fontsize=10.5, loc='left')
        ax.set_xticks([0.05, 0.1, 0.2, 0.3])
        ax.set_xlabel('rank kept per layer (fraction of full rank)')
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel('test accuracy (mean of 10 seeds)')
    handles = [plt.Line2D([], [], color=colors[k], lw=2, marker='o', ms=7, mec='white', mew=1.5, label=names[k])
               for k in ['lr-W', 'seed+lr-dW', 'kfac-greedy']]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.text(0.5, -0.04, 'All layers compressed at once, no fine-tuning, equal stored values within each rank fraction '
             '(rho 0.1 keeps about 19% of the weight values). Data: figures/e6_compression.csv.',
             ha='center', color=TEXT2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT, 'e6_compression.png'), dpi=150, bbox_inches='tight', facecolor='white')
    with open(os.path.join(OUT, 'e6_compression.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['task', 'arm', 'rho', 'mean_test_accuracy', 'n_seeds'])
        w.writerows(rows)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
