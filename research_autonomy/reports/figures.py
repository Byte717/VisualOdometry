"""Figures for FINAL_REPORT.md, drawn only from result files in this repository.
usage: python reports/figures.py   (from research_autonomy/) -> reports/fig_main_results.png, reports/fig_scale_sources.png"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLUE, ORANGE, INK, SOFT, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e4e4e4'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK, 'axes.edgecolor': GRID, 'xtick.color': SOFT, 'ytick.color': INK, 'axes.labelcolor': SOFT})


def js(p):
    return json.load(open(f'{ROOT}/{p}'))


def bare(ax):
    [ax.spines[s].set_visible(False) for s in ('top', 'right', 'left')]; ax.tick_params(length=0)


def fixed_ensemble():
    """Block A gain: point value from the full sample; the file's own first number is the middle of the resampled gains."""
    d = js('experiments/R2/a_dimed.json'); return [100*(1-d['table']['ensemble']['macro']/d['table']['metricanything_pointmap']['macro']), *d['gain_vs_MA']['ensemble'][1:]]


def main_results():
    a, g, p, d = js('experiments/R1/r10_dimed.json')['gain_vs_best_single_pct']['equal5'], fixed_ensemble(), js('experiments/R2/gate1.json')['table']['ensemble/U']['ALL abs_e']['gain'], js('experiments/R2/gate1_post.json')
    g2 = {f: js(f'experiments/R2/gate2_{f}.json')['table']['L3'] for f in ('eth3d', 'arkv', 'av2')}; bd = js('experiments/R2/block_d.json')['macro']['gain']
    R = [('Five-model average vs best single model of our list*', [a['point'], a['lo'], a['hi']], 0, 1), ('Frozen four-model ensemble vs MetricAnything', g, 0, 1), ('Frozen ensemble vs MetricAnything', p, 1, 1), ('Frozen ensemble vs UniK3D', d['ensemble vs unik3d']['ALL abs_e'], 1, 0),
         ('Multi-view labels vs ensemble, ETH3D indoor', g2['eth3d']['ETH3D-indoor']['gain'], 0, 1), ('Multi-view labels vs ensemble, ETH3D outdoor', g2['eth3d']['ETH3D-outdoor']['gain'], 0, 1), ('Multi-view labels vs ensemble, ARKit video', g2['arkv']['ARKitScenes-video']['gain'], 0, 1),
         ('Multi-view labels vs ensemble, Argoverse 2', g2['av2']['Argoverse2']['gain'], 0, 1), ('Small separate scale branch vs MoGe-2', bd, 0, 1)]
    f, ax = plt.subplots(figsize=(9.6, 4.9)); lo = -72
    for i, (n, v, fresh, reg) in enumerate(R):
        y, c = -i, (ORANGE if fresh else BLUE); t = f'{v[0]:+.1f}  [{v[1]:.1f}, {v[2]:.1f}]'
        if v[0] < lo:
            ax.annotate('', (lo, y), (lo+16, y), arrowprops=dict(arrowstyle='-|>', color=c, lw=2)); t = f'{v[0]:+.0f}  [{v[1]:.0f}, {v[2]:.0f}], off the chart'
        else:
            ax.plot(v[1:], [y, y], color=c, lw=2, solid_capstyle='round', zorder=2); ax.plot(v[0], y, 'o', ms=9, mfc=c if reg else 'white', mec=c, mew=2, zorder=3)
        ax.text(67, y, t, va='center', fontsize=9.5)
    ax.axvline(0, color=SOFT, lw=1, zorder=1); ax.set_xlim(lo, 66); ax.set_ylim(-len(R)+.4, .6); ax.set_yticks([-i for i in range(len(R))], [r[0] for r in R]); ax.set_xticks(range(-60, 61, 20)); ax.grid(axis='x', color=GRID, lw=.8); ax.set_axisbelow(True); bare(ax)
    ax.set_xlabel('Cut in scale error, % (right of 0 is better), with 95% interval'); h = [plt.Line2D([], [], marker='o', ls='', ms=9, mfc=c, mec=k, mew=2, label=l) for c, k, l in ((ORANGE, ORANGE, 'fresh data'), (BLUE, BLUE, 'exposed data'), ('white', SOFT, 'hollow: comparison chosen after scoring'))]
    f.legend(handles=h, loc='upper left', bbox_to_anchor=(.01, .93), ncol=3, frameon=False, fontsize=9.5); f.suptitle('Main comparisons: unknown camera, raw metric scale', x=.015, ha='left', fontsize=12.5, y=.985); f.text(.015, -.015, '* Best of eight listed models, chosen on the other data sets. Over one fixed model: 15.6% (MetricAnything), 12.8% (Depth Pro 2 H).', fontsize=9, color=SOFT); f.tight_layout(rect=(0, 0, 1, .9)); f.savefig(f'{ROOT}/reports/fig_main_results.png', dpi=170, bbox_inches='tight', facecolor='white'); plt.close(f)


def scale_sources():
    S = [('Inserted person or door', 'b1_stage1', (15, -22)), ('Photo comparisons, Molmo3-4B', 'b2_stage1', (-8, -17)), ('Photo comparisons, Qwen3.5-9B', 'b2_qwen_stage1', (8, -17)), ('Real objects with size ranges', 'b3_stage1', (10, 8))]
    f, ax = plt.subplots(figsize=(7.6, 4.5)); ax.add_patch(plt.Rectangle((.6, -.6), .9, .9, fc='#f0f0f0', ec='none', zorder=0)); ax.text(.66, -.53, 'would continue', color=SOFT, fontsize=9.5)
    ax.axvline(1.5, color=SOFT, lw=1, ls=(0, (4, 3))); ax.axhline(.3, color=SOFT, lw=1, ls=(0, (4, 3)))
    for n, k, off in S:
        r = js(f'results/r4_B/score/{k}.json'); x, y, a, b = r['ratio'], r['corr'], r['ratio_ci'], r['corr_ci']; ax.plot(a, [y, y], color=BLUE, lw=1.6, alpha=.55); ax.plot([x, x], b, color=BLUE, lw=1.6, alpha=.55); ax.plot(x, y, 'o', ms=9, mfc=BLUE, mec='white', mew=2, zorder=3); ax.annotate(n, (x, y), off, textcoords='offset points', fontsize=9.5, ha='left' if off[0] > 0 else 'right')
    ax.set_xlim(.6, 6.1); ax.set_ylim(-.6, 1); ax.set_xlabel("Spread of the source's errors, as a multiple of the ensemble's (limit 1.5)"); ax.set_ylabel("Correlation with the ensemble's errors (limit .3)"); ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True); bare(ax); f.suptitle('No tested source landed in the allowed corner', x=.02, ha='left', fontsize=12.5); f.tight_layout(); f.savefig(f'{ROOT}/reports/fig_scale_sources.png', dpi=170, facecolor='white'); plt.close(f)


def main(argc: int, *argv: str) -> int:
    main_results(); scale_sources(); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
