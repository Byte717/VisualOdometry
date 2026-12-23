"""Figure and data for section 6.8 of FINAL_REPORT.md: the larger size branch (C1) on each benchmark set, beside MoGe-2 moved by one constant.
usage: python reports/c1_sets.py   (from research_autonomy/) -> reports/figures/c1_sets.json (the data), reports/figures/c1_sets.png
C1's numbers are copied from results/r4_C1/verdict.json. That file has the constant alone only for the seven sets together, so its value per set is worked out here
from the stored per-photo errors with the project's own scorer (code/c1_score.py). 'other_readings' are readings of the third condition that the protocol does NOT allow."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f'{ROOT}/reports/figures/c1_sets'
sys.path.insert(0, f'{ROOT}/code')
BLUE, ORANGE, INK, SOFT, GRID = '#257de0', '#f47230', '#191919', '#666666', '#e4e4e4'


def data():
    import c1_score as c
    v = json.load(open(f'{ROOT}/results/r4_C1/verdict.json')); runs = [f'{ROOT}/results/r4_C1/runs/b{i}' for i in range(3)]
    B = {s: c.rows([f'{d}/panel/{s}.jsonl' for d in runs], lambda r: True)[s] for s in c.SETS}; old, new = (lambda r: r['old']), (lambda r: r['new']); plus = lambda k: (lambda r: r['old']+k); k1, k2 = v['shift'], v['shift_refitted']
    alone = lambda D: c.compare(D, old, plus(k1))['gain']; both = lambda D: {'over_constant': c.compare(D, plus(k1), new)['gain'], 'over_refitted_constant': c.compare(D, plus(k2), new)['gain']}; drop = lambda s: {q: R for q, R in B.items() if q != s}
    assert abs(alone(B)[0]-v['shift_alone']['gain'][0]) < 1e-9 and abs(both(B)['over_constant'][0]-v['over_shift']['gain'][0]) < 1e-9
    nk = c.compare(drop('KITTI'), old, new); photo = {s: [{**r, 'site': i} for i, r in enumerate(R)] for s, R in B.items()}
    return {'source': 'reports/c1_sets.py from results/r4_C1/verdict.json and results/r4_C1/runs. Gains in %, against MoGe-2 unless the name says otherwise: [value, low, high]', 'constant': k1, 'refitted_constant': k2,
            'sets': {s: {'sites': v['bench'][s]['sites'], 'images': len(B[s]), 'c1': v['bench'][s]['gain'], 'constant_alone': alone({s: B[s]})} for s in c.SETS},
            'averages': {'All seven': {'old': v['macro']['old'], 'new': v['macro']['new'], 'c1': v['macro']['gain'], 'constant_alone': v['shift_alone']['gain']}, 'Without KITTI': {'old': nk['old'], 'new': nk['new'], 'c1': v['macro_without']['KITTI'], 'constant_alone': alone(drop('KITTI')), **both(drop('KITTI'))}},
            'other_readings': {'every photo as its own site': both(photo), 'without HAMMER': both(drop('HAMMER'))}}


def draw(d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK, 'axes.edgecolor': GRID, 'xtick.color': SOFT, 'ytick.color': INK, 'axes.labelcolor': SOFT})
    S = sorted(d['sets'].items(), key=lambda a: -a[1]['c1'][0]); R = [(f"{s} ({q['sites']} sites)", q, -i) for i, (s, q) in enumerate(S)]+[(n, q, -len(S)-.6-i) for i, (n, q) in enumerate(d['averages'].items())]
    f, ax = plt.subplots(figsize=(9.6, 4.9)); ax.axvline(0, color=SOFT, lw=1, zorder=1); ax.axhline(-len(S)+.2, color=GRID, lw=1)
    for n, q, y in R:
        g, lo, hi = q['c1']; k = q['constant_alone'][0]
        ax.plot([lo, hi], [y+.14]*2, color=BLUE, lw=2, solid_capstyle='round', zorder=2); ax.plot(g, y+.14, 'o', ms=9, mfc=BLUE, mec='white', mew=1.5, zorder=3); ax.plot(k, y-.22, 'D', ms=7, mfc='white', mec=ORANGE, mew=2, zorder=3)
        ax.text(57, y, f'{g:+.1f}  [{lo:.1f}, {hi:.1f}]', va='center', fontsize=9.5); ax.text(99, y, f'{k:+.1f}', va='center', ha='right', fontsize=9.5)
    ax.text(57, .75, 'Larger branch', fontsize=9.5, color=SOFT, va='center'); ax.text(99, .75, 'Constant', fontsize=9.5, color=SOFT, va='center', ha='right')
    ax.set_xlim(-38, 54); ax.set_ylim(R[-1][2]-.6, .6); ax.set_yticks([r[2] for r in R], [r[0] for r in R]); ax.set_xticks(range(-30, 51, 10)); ax.grid(axis='x', color=GRID, lw=.8); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ('top', 'right', 'left')]; ax.tick_params(length=0)
    ax.set_xlabel('Cut in size error against MoGe-2, % (right of 0 is better)')
    h = [plt.Line2D([], [], marker='o', color=BLUE, lw=2, ms=9, mec='white', label='larger size branch, with 95% interval'), plt.Line2D([], [], marker='D', ls='', ms=7, mfc='white', mec=ORANGE, mew=2, label='MoGe-2 with every scene moved 4% farther')]
    f.suptitle('The gain sits mostly in KITTI, and one constant gives much of it', x=.015, ha='left', fontsize=12.5, y=.985); f.legend(handles=h, loc='upper left', bbox_to_anchor=(.005, .945), ncol=2, frameon=False, fontsize=9.5)
    f.tight_layout(rect=(0, 0, 1, .95)); f.savefig(f'{OUT}.png', dpi=170, bbox_inches='tight', facecolor='white'); plt.close(f)


def main(argc: int, *argv: str) -> int:
    d = data(); json.dump(d, open(f'{OUT}.json', 'w'), indent=1); draw(d); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
