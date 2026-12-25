"""Figure: idea 1 in one picture (E1 picks vs data-parallel, plus E1y). Writes figures/e1_summary.{png,csv}.
Arms are the pre-registered val picks reported in RESULT_E1.md section 6.1 (not chosen here)."""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import common as C

BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
PICKS = {  # cell: (H1.1 one-model pick, H1.3 route pick)
    'planted/under': ('random|avg|R1', 'kmeans-x|route|R1'),
    'planted/cap': ('svm-diff|avg|R1', 'kmeans-x|route|R1'),
    'global/under': ('random|avg|R5', 'tree-err|route|R1'),
    'global/cap': ('random|fisher|R1', 'weightclust|route|R1'),
    'digits2/under': ('tree-err|avg|R5', 'kmeans-x|route|R1'),
    'digits2/cap': ('random|lam|R1', 'kmeans-x|route|R1'),
}


def main(argc: int, *argv: str) -> int:
    S = json.load(open(os.path.join(C.RESULTS, 'e1_summary.json')))
    wide = {json.loads(l)['task']: json.loads(l) for l in open(os.path.join(C.RESULTS, 'e1y_wide.jsonl'))
            if json.loads(l)['kind'] == 'summary'}
    rows = []
    cells = list(PICKS)
    for i, cell in enumerate(cells):
        merge, route = PICKS[cell]
        a = S[cell]['arms']
        rows.append([cell, 'best one-model merge (same size)', merge, *[a[merge]['vs_dp'][k] for k in ('mean', 'lo', 'hi')]])
        rows.append([cell, 'routed specialists (4 x parameters)', route, *[a[route]['vs_dp'][k] for k in ('mean', 'lo', 'hi')]])
        task, regime = cell.split('/')
        if regime == 'cap':
            w = wide[task]['wide_minus_small_dp']
            rows.append([cell, 'one dense model (4 x parameters)', f"width {wide[task]['wide_width']}", w['mean'], w['lo'], w['hi']])
    series = ['best one-model merge (same size)', 'routed specialists (4 x parameters)', 'one dense model (4 x parameters)']
    colors = dict(zip(series, [BLUE, ORANGE, AQUA]))
    off = dict(zip(series, [-0.22, 0.0, 0.22]))
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': TEXT2, 'xtick.color': TEXT2, 'ytick.color': TEXT})
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.axvline(0, color=TEXT2, lw=1)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    for cell, name, arm, m, lo, hi in rows:
        y = cells.index(cell) + off[name]
        ax.plot([lo, hi], [y, y], color=colors[name], lw=2, solid_capstyle='round')
        ax.plot([m], [y], 'o', color=colors[name], ms=8, mec='white', mew=2, zorder=3)
    labels = {'planted/under': 'planted, weak base (80%)', 'planted/cap': 'planted, small net',
              'global/under': 'global, weak base (80%)', 'global/cap': 'global, small net',
              'digits2/under': 'digits 0-4 vs 5-9, weak base', 'digits2/cap': 'digits 0-4 vs 5-9, small net'}
    ax.set_yticks(range(len(cells)))
    ax.set_yticklabels([labels[c] for c in cells])
    ax.invert_yaxis()
    ax.set_xlabel('test accuracy minus data-parallel training (points; dot = mean of 10 seeds, line = 95% CI)')
    handles = [plt.Line2D([], [], color=colors[s], lw=2, marker='o', ms=7, mec='white', mew=1.5, label=s) for s in series]
    ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=9)
    ax.set_title('Idea 1: split by a probe, train 4 nodes, merge back (E1, E1y)', loc='left', color=TEXT, fontsize=11, pad=28)
    fig.text(0.01, -0.04, 'Merge and routing arms: pre-registered validation picks, same total training examples as data-parallel\n'
             '(RESULT_E1.md 6.1). Dense 4 x model: exploratory E1y, small-net cells only, trained from scratch with the base recipe\n'
             'plus the data-parallel budget (more compute than the others). Data: figures/e1_summary.csv.', color=TEXT2, fontsize=8.5)
    fig.tight_layout()
    out = os.path.join(C.ROOT, 'figures')
    fig.savefig(os.path.join(out, 'e1_summary.png'), dpi=150, bbox_inches='tight', facecolor='white')
    with open(os.path.join(out, 'e1_summary.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['cell', 'series', 'arm', 'mean_diff_vs_dp_points', 'ci_lo', 'ci_hi'])
        w.writerows(rows)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
