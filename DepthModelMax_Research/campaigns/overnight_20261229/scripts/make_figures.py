"""Figures of the 12-31 brief, with the numbers behind each one saved next to it (CSV).  Missing runs are skipped, so this can be rerun as results arrive.

    python make_figures.py            # reads ../rtx4080/experiments, ../architecture_components.json, ../rtx4080/analysis/geometry_stage18/decision_S.json
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'rtx4080/experiments'
OUT = ROOT / 'figures'
INK, OURS, THEIRS, MUTED = '#222222', '#1f6f8b', '#c1553a', '#8a8f98'
SEEDS = ('', '_s1', '_s2')


def result(run: str):
    p = EXP / run / 'result.json'
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    return r if r.get('status') == 'complete' else None


def dev(r: dict, key: str) -> float:
    return float(np.mean([r['splits'][s][key] for s in ('arkit_dev_U', 'hypersim_dev_U')]))


def save(name: str, rows: list, fig) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / (name + '.png'), dpi=140, bbox_inches='tight')
    plt.close(fig)
    if rows:
        with (OUT / (name + '.csv')).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def architecture() -> None:
    a = json.loads((ROOT / 'architecture_components.json').read_text())
    designs = [('detail12_moge5_blur', 'ours, ViT-S'), ('moge_s_blur', 'MoGe-2 copy, ViT-S'),
               ('detail12_moge5_blur_vitb', 'ours, ViT-B'), ('moge_b_blur', 'MoGe-2 copy, ViT-B')]
    rows = []
    for key, label in designs:
        enc = sum(c['params'] for c in a[key]['components'] if c['component'].startswith('encoder'))
        encf = sum(c['inference_GFLOP'] for c in a[key]['components'] if c['component'].startswith('encoder'))
        rows.append({'design': label, 'encoder_params_M': enc / 1e6, 'rest_params_M': (a[key]['params'] - enc) / 1e6,
                     'encoder_GFLOP': encf, 'rest_GFLOP': a[key]['inference_GFLOP'] - encf})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    y = np.arange(len(rows))[::-1]
    for k, (e, r, unit) in enumerate((('encoder_params_M', 'rest_params_M', 'parameters (millions)'),
                                      ('encoder_GFLOP', 'rest_GFLOP', 'inference GFLOP, 640 x 480'))):
        ax[k].barh(y, [x[e] for x in rows], color=MUTED)
        ax[k].barh(y, [x[r] for x in rows], left=[x[e] for x in rows], color=[OURS if 'ours' in x['design'] else THEIRS for x in rows])
        for yi, x in zip(y, rows):
            ax[k].text(x[e] + x[r], yi, ' %.1f' % (x[e] + x[r]), va='center', fontsize=8, color=INK)
        ax[k].set_yticks(y)
        ax[k].set_yticklabels([x['design'] for x in rows] if k == 0 else [])
        ax[k].set_xlabel(unit)
        ax[k].spines[['top', 'right']].set_visible(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=MUTED, label='ViT encoder (same in both)'), Patch(color=OURS, label='after the encoder: ours'),
                        Patch(color=THEIRS, label='after the encoder: MoGe-2 copy')], frameon=False, fontsize=8, ncol=3, loc='lower center', bbox_to_anchor=(0.5, -0.08))
    fig.suptitle('Where the parameters and FLOPs are (measured, `architecture_components.json`)', fontsize=10)
    save('fig_architecture_cost', rows, fig)


def scores() -> None:
    pairs = [('ViT-S, 8,000 steps', 'detail12_moge5_blur_all_still_rooms%s__long', ('moge_s_blur_all_still_rooms%s__long', 'reference_fit_blur_all_still_rooms%s__long')),
             ('ViT-B, 8,000 steps', 'detail12_moge5_blur_vitb_all_still_rooms%s__long', ('moge_b_blur_all_still_rooms%s__long', 'reference_fit_b_blur_all_still_rooms%s__long')),
             ('ViT-S, larger room list', 'detail12_moge5_blur_all_still_rooms2%s__long', ('moge_s_blur_all_still_rooms2%s__long', 'reference_fit_blur_all_still_rooms2%s__long'))]
    rows = []
    for label, ours, copies in pairs:
        for seed in SEEDS:
            o = result(ours % seed)
            cs = [r for r in (result(c % seed) for c in copies) if r]
            if o:
                rows.append({'group': label, 'model': 'ours', 'seed': seed or '_s0', 'raw': dev(o, 'absrel'), 'shape': dev(o, 'absrel_si'), 'size': dev(o, 'size')})
            if cs:
                best = min(cs, key=lambda r: dev(r, 'absrel'))
                rows.append({'group': label, 'model': 'MoGe-2 copy', 'seed': seed or '_s0', 'raw': dev(best, 'absrel'), 'shape': dev(best, 'absrel_si'), 'size': dev(best, 'size')})
    groups = [g for g, _, _ in pairs if any(r['group'] == g for r in rows)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for k, (metric, title) in enumerate((('raw', 'raw AbsRel (size included), lower is better'), ('shape', 'scale-aligned AbsRel (shape), lower is better'))):
        for gi, g in enumerate(groups):
            for mi, (model, colour) in enumerate((('ours', OURS), ('MoGe-2 copy', THEIRS))):
                v = [r[metric] for r in rows if r['group'] == g and r['model'] == model]
                x = gi + (mi - 0.5) * 0.3
                ax[k].scatter([x] * len(v), v, color=colour, s=22, zorder=3, label=model if gi == 0 else None)
                if v:
                    ax[k].hlines(np.mean(v), x - 0.1, x + 0.1, color=colour, lw=2)
        ax[k].set_xticks(range(len(groups)))
        ax[k].set_xticklabels(groups, fontsize=8)
        ax[k].set_title(title, fontsize=9)
        ax[k].spines[['top', 'right']].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle('Development photos, camera guessed; mean of the real-room and rendered sets; dots = seeds, bars = means', fontsize=9)
    save('fig_dev_scores', rows, fig)


def bands() -> None:
    p = ROOT / 'rtx4080/analysis/geometry_stage18/decision_S.json'
    if not p.exists():
        return
    d = json.loads(p.read_text())['compare']
    names = ('e2_global', 'e2_coarse', 'e2_mid', 'e2_fine', 'e2_shape')
    labels = ('whole-scene size', 'coarse (80 px cells)', 'mid (20 px cells)', 'fine (< 20 px)', 'shape = coarse + mid + fine')
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for k, (s, title) in enumerate((('arkit_dev/U', 'real rooms (development)'), ('hypersim_dev/U', 'rendered rooms (development)'))):
        y = np.arange(len(names))[::-1]
        for yi, n in zip(y, names):
            v = d[s][n]
            colour = INK if n == 'e2_shape' else (OURS if v['high'] < 0 else THEIRS if v['low'] > 0 else MUTED)
            ax[k].plot([v['low'] * 1e3, v['high'] * 1e3], [yi, yi], color=colour, lw=2)
            ax[k].plot([v['difference'] * 1e3], [yi], 'o', color=colour)
            rows.append({'set': s, 'band': n, 'ours': v['mean_ours'], 'copy': v['mean_theirs'], 'difference': v['difference'], 'low': v['low'], 'high': v['high']})
        ax[k].axvline(0, color=INK, lw=0.8)
        ax[k].set_yticks(y)
        ax[k].set_yticklabels(['%s\n%.4f / %.4f' % (lab, d[s][n]['mean_ours'], d[s][n]['mean_theirs']) for lab, n in zip(labels, names)], fontsize=7)
        ax[k].set_xlabel('ours minus copy (x 1000); right of 0 = ours worse', fontsize=8)
        ax[k].set_title(title, fontsize=9)
        ax[k].spines[['top', 'right']].set_visible(False)
    fig.subplots_adjust(wspace=0.6)
    fig.suptitle('Stage 18: the squared log error by band, 95 % intervals over scenes; three seeds averaged per photo', fontsize=9)
    save('fig_geometry_bands', rows, fig)


def curves() -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    rows = []
    for k, (label, run, colour) in enumerate((('ours (own loss terms)', 'detail12_moge5_blur_all_still_rooms%s__long', OURS),
                                              ('MoGe-2 copy (its own loss terms)', 'moge_s_blur_all_still_rooms%s__long', THEIRS))):
        for seed in SEEDS:
            p = EXP / (run % seed) / 'train.jsonl'
            if not p.exists():
                continue
            recs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            steps = np.array([r['step'] for r in recs])
            loss = np.array([r['loss'] for r in recs])
            smooth = np.convolve(loss, np.ones(15) / 15, mode='valid')
            ax[k].plot(steps[14:], smooth, color=colour, lw=1, alpha=0.8)
            rows += [{'model': label, 'seed': seed or '_s0', 'step': int(s), 'loss': float(v)} for s, v in zip(steps, loss)]
        ax[k].set_title(label + ', 3 seeds, 15-point average', fontsize=9)
        ax[k].set_xlabel('step')
        ax[k].set_ylabel('training loss (own units)')
        ax[k].set_yscale('log')
        ax[k].spines[['top', 'right']].set_visible(False)
    save('fig_training_curves', rows, fig)


def main(argc: int, *argv: str) -> int:
    for fn in (architecture, scores, bands, curves):
        fn()
        print('made', fn.__name__)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
