"""Render the research figures solely from saved metrics and model predictions."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from consolidate import DATASETS, MODELS, OUT, RAW, ROOT, csv_rows, number, read, table


FIGURES = ROOT / 'paper/figures'
TABLES = ROOT / 'paper/tables'
FIGDATA = ROOT / 'paper/figure_data'
SHORT = {'MoGe-2 ViT-B': 'MoGe-2 B', 'MoGe-2 ViT-L': 'MoGe-2 L', 'MoGe-3 ViT-L': 'MoGe-3 L',
         'MoGe-3 ViT-G': 'MoGe-3 G', 'V5 calibration reference': 'V5 calibration',
         'UniDepthV2 ViT-L': 'UniDepthV2 L'}


def export(fig, name):
    for suffix in ('png', 'pdf'):
        fig.savefig(FIGURES / f'{name}.{suffix}', dpi=300, bbox_inches='tight')


def forest(plt):
    selected = {'NYU Depth V2': ('V4 test', 'abs_rel'), 'DIODE indoor': ('V4 test', 'abs_rel'),
                'DIODE outdoor': ('V4 test', 'abs_rel'), 'iBims-1': ('Original V5', 'abs_rel'),
                'ETH3D': ('Original V5', 'abs_rel'), 'HAMMER': ('V5 calibration follow-up', 'abs_rel'),
                'DDAD': ('V5 calibration follow-up', 'abs_rel'), 'KITTI': ('V5 adaptation follow-up', 'abs_rel'),
                'GSO': ('V5 adaptation follow-up', 'aligned_abs_rel')}
    rows = []
    for row in csv_rows(OUT / 'paired_comparisons.csv'):
        domain = row['dataset']
        if (row['candidate'] == 'V4-A1' and row['reference'] == 'A.vitb' and row['mode'] == 'common/unknown'
                and (row['campaign'], row['metric']) == selected.get(domain)
                and (row['campaign'] != 'Original V5' or row['split'] == 'final')):
            rows.append(row)
    rows.sort(key=lambda item: list(selected).index(item['dataset']))
    table(FIGDATA / 'a1_cross_domain.csv', rows)
    fig, ax = plt.subplots(figsize=(8.2, 4.3), layout='constrained')
    ax.axvline(0, color='#8795a1', lw=1)
    for y, row in enumerate(rows):
        x = number(row['point'])
        if x is None:
            ax.text(0, y, 'Unavailable', fontsize=8)
            continue
        color = '#3c657d' if row['dataset'] == 'GSO' else '#087e78'
        if row['ci95']:
            low, high = map(lambda t: 100 * t, json.loads(row['ci95']))
            ax.hlines(y, low, high, color=color, lw=2)
        ax.scatter(100 * x, y, color=color, s=34, zorder=3)
    ax.set(yticks=range(len(rows)), yticklabels=[r['dataset'] + (' · aligned' if r['dataset'] == 'GSO' else '') for r in rows],
           xlabel='A1 error change relative to its matched ViT-B initialization (%)')
    ax.invert_yaxis()
    export(fig, 'a1_cross_domain')
    plt.close(fig)


def frontier(plt, np):
    focus = 'V5 adaptation follow-up'
    models = {'A.vitb', 'A.vitl', 'V4-A1', 'V5-calibration-reference', 'vitl.decoder.w0411',
              'moge3_vitl', 'moge3_vitg', 'unidepth_v2_vitl14'}
    speed = {r['checkpoint_id']: r for r in csv_rows(OUT / 'inference.csv')
             if r['campaign'] == focus and r['mode'] == 'common/unknown' and r['status'] == 'ok'}
    accuracy = [r for r in csv_rows(OUT / 'accuracy.csv') if r['campaign'] == focus and r['mode'] == 'common/unknown'
                and r['dataset'] == 'KITTI' and r['checkpoint_id'] in models and r['status'] == 'ok']
    rows = [{**row, **{key: speed[row['checkpoint_id']][key]
                       for key in ('parameters', 'latency_ms_median', 'throughput_samples_per_s', 'peak_vram_gib', 'internal_hw')}}
            for row in accuracy if row['checkpoint_id'] in speed]
    table(FIGDATA / 'kitti_accuracy_cost.csv', rows)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), layout='constrained')
    for ax, key, label, div in zip(axes, ('latency_ms_median', 'parameters'),
                                  ('Batch-one median latency (ms)', 'Parameters (millions)'), (1, 1e6)):
        for row in rows:
            x, y = float(row[key]) / div, float(row['metric_absrel'])
            color = '#087e78' if row['model'] == 'V4 A1' else '#658195'
            ax.scatter(x, y, color=color, s=40)
            alignment = 'right' if row['checkpoint_id'] == 'moge3_vitg' else 'left'
            offset = ((-6, 6) if alignment == 'right' else (5, 5))
            if row['checkpoint_id'] == 'unidepth_v2_vitl14':
                offset = (5, -12)
            ax.annotate(SHORT.get(row['model'], row['model']), (x, y), xytext=offset, textcoords='offset points',
                        ha=alignment, fontsize=8)
        ax.set(xscale='log', xlabel=label, ylabel='KITTI metric AbsRel')
        ax.set_ylim(.090, .155)
    export(fig, 'accuracy_latency_parameters')
    plt.close(fig)
    named = ['A.vitb', 'V4-A1', 'A.vitl', 'vitl.decoder.w0411', 'moge3_vitl', 'moge3_vitg', 'unidepth_v2_vitl14']
    row_by_id = {row['checkpoint_id']: row for row in rows}
    raw_aligned = [row_by_id[name] for name in named if name in row_by_id]
    table(FIGDATA / 'kitti_raw_aligned.csv', raw_aligned)
    fig, ax = plt.subplots(figsize=(8.8, 4.4), layout='constrained')
    x = np.arange(len(raw_aligned))
    ax.bar(x - .19, [float(row['metric_absrel']) for row in raw_aligned], .38, color='#087e78', label='Metric AbsRel')
    ax.bar(x + .19, [float(row['aligned_absrel']) for row in raw_aligned], .38, color='#9ab0bc', label='Scale-aligned AbsRel')
    ax.set(xticks=x, xticklabels=[SHORT.get(row['model'], row['model']) for row in raw_aligned], ylabel='KITTI AbsRel')
    ax.tick_params(axis='x', labelrotation=18)
    ax.legend(frameon=False)
    export(fig, 'kitti_raw_aligned')
    plt.close(fig)


def scale(plt):
    rows = []
    archive = RAW / '_v5_followup_vitl_fullwindow/final'
    for model in ('A.vitb', 'V4-A1', 'A.vitl', 'V5-calibration-reference', 'vitl.decoder.w0411'):
        records = read(archive / model / 'unknown/kitti_reserved.json')['cell']['per_image']
        rows.extend({'case': 'KITTI', 'model': MODELS[model], 'id': r['id'], 'scene': r['scene'],
                     'log_scale': r['log_scale']} for r in records)
    for model, name in (('A0', 'A.vitb'), ('A1', 'V4-A1')):
        sets = read(RAW / f'_v4/jobs/test_{model}/per_image.json')
        for domain in ('nyu', 'diode_indoor', 'diode_outdoor'):
            rows.extend({'case': DATASETS[domain], 'model': MODELS[name], 'id': r['id'],
                         'scene': r['scene'], 'log_scale': r['log_scale']} for r in sets[domain]['records'])
    table(FIGDATA / 'metric_scale_bias.csv', rows)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.1), layout='constrained')
    for ax, case in zip(axes.flat, ('KITTI', 'NYU Depth V2', 'DIODE indoor', 'DIODE outdoor')):
        choices = {r['model']: [] for r in rows if r['case'] == case}
        for row in rows:
            if row['case'] == case:
                choices[row['model']].append(row['log_scale'])
        ax.axhline(0, color='#8795a1', lw=1)
        boxes = ax.boxplot(choices.values(), widths=.62, patch_artist=True, showfliers=False)
        for patch, label in zip(boxes['boxes'], choices):
            patch.set_facecolor('#087e78' if label == 'V4 A1' else '#afc0c9')
        ax.set(xticks=range(1, len(choices) + 1), xticklabels=[SHORT.get(m, m) for m in choices],
               ylabel='Log median depth ratio', title=case)
        ax.tick_params(axis='x', labelrotation=17)
    export(fig, 'metric_scale_bias')
    plt.close(fig)


def convergence(plt):
    rows = []
    source = RAW / '_v4/jobs/train_A1/metrics.jsonl'
    for text in source.read_text().splitlines():
        r = json.loads(text)
        if r['kind'] == 'val':
            rows.append(dict(campaign='V4 A1', model='A1', step=r['step'], metric='Development score', value=r['score']))
    for r in csv_rows(RAW / '_v5_recovery/training_curves.csv'):
        if r['candidate'] in ('G.vitl.s0', 'G.vitl.s0.lora', 'B.vitl.s0') and r.get('score') and r.get('step') and r['kind'] in ('val', 'validation'):
            rows.append(dict(campaign='Original V5', model=r['candidate'], step=int(r['step']),
                             metric='Development score', value=float(r['score'])))
    for name in ('vitl.decoder.w0411', 'vitl.joint.w0415', 'vitl.lora.w0267'):
        file = RAW / '_v5_followup_vitl_fullwindow/sustained' / name / 'training.jsonl'
        for text in file.read_text().splitlines() if file.is_file() else []:
            r = json.loads(text)
            if r['kind'] == 'validation' and r['gate'].get('point') is not None:
                rows.append(dict(campaign='V5 adaptation follow-up', model=name, step=r['step'],
                                 metric='Development error vs pretrained (%)', value=100 * r['gate']['point']))
    table(FIGDATA / 'training_convergence.csv', rows)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout='constrained')
    for ax, title in zip(axes, ('V4 A1', 'Original V5', 'V5 adaptation follow-up')):
        group = [r for r in rows if r['campaign'] == title]
        for model in dict.fromkeys(r['model'] for r in group):
            curve = sorted((r for r in group if r['model'] == model), key=lambda r: r['step'])
            ax.plot([r['step'] for r in curve], [r['value'] for r in curve], marker='o', ms=3, label=model)
        if group:
            ax.legend(frameon=False, fontsize=7)
            ax.set_ylabel(group[0]['metric'])
        ax.set(title=title, xlabel='Optimizer step')
    export(fig, 'training_convergence')
    plt.close(fig)


def case_study(plt, np):
    cases = (('reproducible-eth3d_final-39.npz', 'Saved typical case'), ('failure-eth3d_final-321.npz', 'Saved failure case'))
    data = FIGDATA / 'qualitative'
    if not all((data / name).is_file() for name, _ in cases):
        return
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.3), layout='constrained')
    plots = []
    for i, (name, label) in enumerate(cases):
        with np.load(data / name, allow_pickle=False) as values:
            models = [n for n in ('A.vitb', 'G.vitl.s0.lora', 'moge3_vitl') if n in values]
            rendered = []
            for model in models:
                depth = values[model][::4, ::4]
                valid = values[f'{model}_valid'][::4, ::4].astype(bool)
                rendered.append(np.where(valid & np.isfinite(depth) & (depth > 0), depth, np.nan))
            lo, hi = np.nanpercentile(np.concatenate([array.ravel() for array in rendered]), [2, 98])
            for j, (model, array) in enumerate(zip(models, rendered)):
                axis = axes[i, j]
                image = axis.imshow(array, cmap='viridis', vmin=lo, vmax=hi)
                axis.set_title(f'{label}\n{model}' if j == 0 else model, fontsize=9)
                axis.set_axis_off()
                plots.append({'underlying_archive': name, 'case': label, 'model': model,
                              'color_min_m': lo, 'color_max_m': hi, 'display_stride': 4})
            fig.colorbar(image, ax=axes[i, :], shrink=.72, label='Predicted depth (m)')
    table(FIGDATA / 'qualitative_plot_index.csv', plots)
    export(fig, 'saved_qualitative_and_failure')
    plt.close(fig)


def main(argc: int, *argv: str) -> int:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    for path in (FIGURES, TABLES, FIGDATA):
        path.mkdir(parents=True, exist_ok=True)
    forest(plt)
    frontier(plt, np)
    scale(plt)
    convergence(plt)
    case_study(plt, np)
    for name in ('accuracy', 'inference', 'training_jobs', 'paired_comparisons', 'campaign_compute',
                 'campaign_job_status', 'benchmark_coverage_matrix', 'kitti_clone_exposure',
                 'kitti_clone_sensitivity', 'original_v5_image_failures'):
        shutil.copy2(OUT / (name + '.csv'), TABLES / (name + '.csv'))
    for stock, names in ((RAW / '_v5/paper_artifacts/figures', ('architecture', 'architecture.csv')),
                         (RAW / '_v5_followup_vitl_fullwindow/publication',
                          ('adaptation_family_comparison', 'kitti_reserved_qualitative', 'gso_reserved_qualitative')),
                         (RAW / '_v5_recovery', ('paired_comparisons.csv',))):
        for name in names:
            candidates = (stock / name,) if Path(name).suffix else tuple(stock.glob(name + '.*'))
            for file in candidates:
                if file.is_file():
                    destination = FIGURES if file.suffix != '.csv' else FIGDATA
                    copy_name = 'original_v5_paired_comparisons.csv' if file.name == 'paired_comparisons.csv' else file.name
                    shutil.copy2(file, destination / copy_name)
    for name in ('adaptation_ablations.csv', 'coverage.csv'):
        src = RAW / '_v5_followup_vitl_fullwindow/publication' / name
        shutil.copy2(src, TABLES / name)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
