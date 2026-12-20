"""Assemble the measured campaign, standalone models, tables and figures."""
from __future__ import annotations

import csv
import json
import math
import shutil
import tempfile
from pathlib import Path

from ..v4.common import read_json, sha256_file, write_json, write_text
from ..v4.export import copy_checkpoint
from ..v4.integrity import export_is_verified
from .config import (ACCURACY_MARGIN, DEV_DOMAINS, DOMAIN_MARGIN, EFFICIENCY_MARGIN, HISTORICAL_DOMAINS,
                     LATENCY_SPEEDUP, NOVEL_DOMAINS, TEACHER)


def _jsonl(path):
    rows = []
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except (ValueError, TypeError):
                continue  # a process may have stopped between log writes
    return rows


def _job_result(paths, jid):
    return read_json(paths.job(jid.replace(':', '_')) / 'result.json') or {}


def _table(path, rows):
    if rows:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        with path.open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    else:
        path.write_text('status\nno measured rows\n')


def _regression(a, b, domains):
    return {d: a[d]['abs_rel'] / max(1e-12, b[d]['abs_rel']) - 1 for d in domains
            if a.get(d, {}).get('status') == b.get(d, {}).get('status') == 'ok'}


def _comparable_grid(a, b):
    if a.get('input_hw') != b.get('input_hw') or a.get('source_hw') != b.get('source_hw'):
        return False
    hw_a, hw_b = a.get('internal_hw'), b.get('internal_hw')
    return bool(hw_a and hw_b and all(.8 <= x / y <= 1.25 for x, y in zip(hw_a, hw_b)))


def conclusions(final, profiles, selection, state):
    from .statistics import paired, score

    mode = 'common/unknown'
    domains = NOVEL_DOMAINS
    data = {name: result.get('evaluation', {}).get(mode, {}) for name, result in final.items()}
    scores = {name: score(measures, domains) for name, measures in data.items()}
    roster = selection.get('roster', {})
    front = sorted((name for name, value in scores.items() if value is not None and roster[name]['kind'] == 'frontier'),
                   key=lambda name: (scores[name], name))
    claims = {'accuracy': {'outcome': 'undetermined'}, 'efficiency': {'outcome': 'undetermined'}, 'ablations': {},
              'benchmarked_frontier': front}
    if front:
        candidate = selection.get('accuracy')
        ref = front[0]
        if scores.get(candidate) is not None:
            diff = paired(data[candidate], data[ref], domains)
            regression = _regression(data[candidate], data[ref], domains)
            upper = diff['ci95'][1] if diff.get('ok') else None
            outcome = 'undetermined'
            if upper is not None:
                gap = scores[candidate] / scores[ref] - 1
                if gap > ACCURACY_MARGIN or max(regression.values()) > DOMAIN_MARGIN:
                    outcome = 'target missed'
                elif upper <= ACCURACY_MARGIN:
                    outcome = 'superior to this comparator' if upper < 0 else 'within accuracy margin'
                else:
                    outcome = 'inconclusive'
            claims['accuracy'] = {'outcome': outcome, 'candidate': candidate, 'comparator': ref,
                                  'paired_interval': diff, 'domain_relative_changes': regression,
                                  'relative_gap': scores[candidate] / scores[ref] - 1}
        candidate = selection.get('efficiency')
        target = profiles.get(candidate, {}).get(mode, {})
        if scores.get(candidate) is not None and target.get('status') == 'ok':
            refs = [name for name in front if profiles.get(name, {}).get(mode, {}).get('status') == 'ok'
                    and _comparable_grid(target, profiles[name][mode])]
            if refs:
                ref = refs[0]
                speedup = profiles[ref][mode]['latency_ms_median'] / target['latency_ms_median']
                gap = scores[candidate] / scores[ref] - 1
                relative = _regression(data[candidate], data[ref], domains)
                diff = paired(data[candidate], data[ref], domains)
                outcome = 'inconclusive'
                if speedup < LATENCY_SPEEDUP or gap > EFFICIENCY_MARGIN or max(relative.values()) > DOMAIN_MARGIN:
                    outcome = 'target missed'
                elif diff.get('ok') and diff['ci95'][1] <= EFFICIENCY_MARGIN:
                    outcome = 'met against this comparator'
                claims['efficiency'] = {'outcome': outcome, 'candidate': candidate, 'comparator': ref,
                                       'relative_gap': gap, 'latency_speedup': speedup, 'domain_relative_changes': relative,
                                       'paired_interval': diff, 'same_physical_gpu': True}
    # Matched effects only use fixed-step arms with comparable exposure. A near tie or missing arm is inconclusive.
    pairs = [('F', 'E', 'independent supervision'), ('G', 'F', 'reliability and preservation together'),
             ('G', 'Gshared', 'separate versus shared teacher evidence'), ('E', 'Eraw', 'centering'),
             ('G', 'B', 'method versus conventional fine-tuning')]
    for a, b, label in pairs:
        entries = []
        for capacity in ('vitb', 'vitl'):
            for seed in (0, 1, 2):
                left, right = f'{a}.{capacity}.s{seed}', f'{b}.{capacity}.s{seed}'
                if left not in data or right not in data or left not in roster or right not in roster:
                    continue
                if roster[left]['recipe']['steps'] != roster[right]['recipe']['steps']:
                    continue
                external = paired(data[left], data[right], domains)
                entries.append({'left': left, 'right': right, 'capacity': capacity, 'seed': seed,
                                'external': external,
                                'historical': paired(data[left], data[right], HISTORICAL_DOMAINS),
                                'relative_gap': external.get('point')})
        claims['ablations'][label] = entries
    left, right = 'G.vitl.s0.lora', 'G.vitl.s0'
    if scores.get(left) is not None and scores.get(right) is not None:
        claims['ablations']['LoRA versus conventional backbone adaptation'] = [{
            'left': left, 'right': right, 'external': paired(data[left], data[right], domains),
            'historical': paired(data[left], data[right], HISTORICAL_DOMAINS),
            'relative_gap': scores[left] / scores[right] - 1}]
    claims['principal_independent_seeds'] = sum(row['capacity'] == 'vitb' and row['external']['ok']
                                                for row in claims['ablations']['independent supervision'])
    return claims


def _figure_tools(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .17,
                         'figure.dpi': 140, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    def save(fig, name, rows):
        _table(out / f'{name}.csv', rows)
        fig.savefig(out / f'{name}.png', dpi=300, bbox_inches='tight')
        fig.savefig(out / f'{name}.pdf', bbox_inches='tight')
        plt.close(fig)
    return plt, save


def figures(out, metrics, profiles, final, training, selection, claims, stop):
    from matplotlib.patches import FancyBboxPatch
    import numpy as np

    plt, save = _figure_tools(out)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis('off')
    architecture = [
        (0.15, 1.23, 1.32, 'RGB image'), (1.85, 1.23, 1.85, 'MoGe-2 encoder\nand decoder'),
        (4.15, 2.32, 2.25, 'Base log depth'), (4.15, 1.23, 2.25, 'Global correction'),
        (4.15, .15, 2.25, 'Local correction\nand spatial centering'), (7.12, 1.23, 2.47, 'Add in log space\nthen exponentiate'),
    ]
    chosen = selection.get('roster', {}).get(selection.get('accuracy'), {}).get('recipe', {})
    arm = chosen.get('arm')
    enabled = [node for node in architecture if not (arm == 'B' and 'correction' in node[3].lower()) and not (
        (arm == 'C' and 'Local' in node[3]) or (arm == 'D' and 'Global' in node[3]))]
    for x, y, width, label in enabled:
        ax.add_patch(FancyBboxPatch((x, y), width, .65, boxstyle='round,pad=0.04', linewidth=.8,
                                   facecolor='#e9f2f4', edgecolor='#246a75'))
        ax.text(x + width / 2, y + .325, label, ha='center', va='center')
    def arrow(x, y, a, b):
        ax.annotate('', (a, b), (x, y), arrowprops={'arrowstyle': '->', 'color': '#334c55', 'linewidth': 1})
    arrow(1.47, 1.55, 1.85, 1.55)
    for x, y, w, label in enabled[2:-1]:
        arrow(3.7, 1.55, x, y + .325)
        arrow(x + w, y + .325, 7.12, 1.55)
    ax.set_title(f'V5 metric depth · {chosen.get("capacity", "ViT-B / ViT-L")} · {arm or "decomposition configuration"}')
    save(fig, 'architecture', [{'component': x[3].replace('\n', ' '), 'arm': arm, 'capacity': chosen.get('capacity')} for x in enabled])
    if stop():
        raise InterruptedError('paper figure deadline')
    chosen_jobs = [k for k in training if k.startswith('main.')] or list(training)[:8]
    convergence = [r for run in chosen_jobs for r in training[run] if r.get('kind') in ('train', 'val')]
    if convergence:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for name in chosen_jobs:
            rows = [row for row in convergence if row['model'] == name]
            for ax, kind, key, title in zip(axes, ('train', 'val'), ('metric', 'score'), ('Training log-depth error', 'Development AbsRel')):
                x, y = [], []
                for row in rows:
                    value = row.get('losses', {}).get(key) if kind == 'train' else row.get(key)
                    if row['kind'] == kind and value is not None:
                        x.append(row['step'])
                        y.append(value)
                if x:
                    ax.plot(x, y, label=name)
                ax.set(title=title, xlabel='Optimizer step')
        handles, labels = axes[1].get_legend_handles_labels()
        if handles:
            axes[1].legend(fontsize=8)
        save(fig, 'convergence', [{'model': r['model'], 'step': r['step'], 'kind': r['kind'],
                                   'gpu_seconds': r.get('gpu_seconds'), 'loss': r.get('losses', {}).get('metric'),
                                   'score': r.get('score')} for r in convergence])
    mode = 'common/unknown'
    shown = list(dict.fromkeys([selection.get('accuracy'), selection.get('efficiency'), *claims['benchmarked_frontier'],
                                'A.vitb', 'A.vitl', 'V4-A1']))
    shown = [x for x in shown if x is not None]
    main = [r for r in metrics if r['model'] in shown and r['mode'] == mode]
    if main:
        fig, ax = plt.subplots(figsize=(max(8, len(shown) * 1.1), 4.2))
        domains = list(dict.fromkeys(r['domain'] for r in main))
        width = .8 / len(shown)
        for i, name in enumerate(shown):
            by_domain = {r['domain']: r['abs_rel'] for r in main if r['model'] == name}
            x, y = zip(*[(j + i * width, by_domain[d]) for j, d in enumerate(domains) if d in by_domain]) if by_domain else ([], [])
            ax.bar(x, y, width=width, label=name)
        ax.set_xticks(np.arange(len(domains)) + width * (len(shown) - 1) / 2, domains, rotation=20)
        ax.set(ylabel='Raw AbsRel ↓')
        ax.legend(ncols=3, fontsize=8)
        save(fig, 'cross_domain_accuracy', main)
        fig, ax = plt.subplots(figsize=(5.4, 4.5))
        for name in shown:
            group = [r for r in main if r['model'] == name and r['median_aligned_abs_rel'] is not None]
            if group:
                ax.scatter([x['abs_rel'] for x in group], [x['median_aligned_abs_rel'] for x in group], label=name)
        limit = max(max(r['abs_rel'], r['median_aligned_abs_rel'] or 0) for r in main) * 1.05
        ax.plot([0, limit], [0, limit], linestyle=':', color='grey')
        ax.set(xlabel='Raw metric AbsRel', ylabel='Median-aligned AbsRel', xlim=(0, limit), ylim=(0, limit))
        ax.legend(fontsize=8)
        save(fig, 'raw_vs_scale_aligned', main)
    efficiency = []
    for name in shown:
        score = final.get(name, {}).get('novel_scores', {}).get(mode)
        stat = profiles.get(name, {}).get(mode, {})
        if score is not None and stat.get('status') == 'ok':
            efficiency.append({'model': name, 'score': score, 'latency_ms': stat['latency_ms_median'], 'parameters': stat['parameters']})
    for key, filename, xlabel in (('latency_ms', 'accuracy_vs_latency', 'Inference time (ms)'),
                                   ('parameters', 'accuracy_vs_parameters', 'Parameters')):
        if efficiency:
            fig, ax = plt.subplots(figsize=(6, 4))
            for r in efficiency:
                ax.scatter(r[key], r['score'], label=r['model'])
            ax.set(xlabel=xlabel, ylabel='External-domain raw AbsRel ↓', xscale='log')
            ax.legend(fontsize=8)
            save(fig, filename, efficiency)
    distance, bias, reliability = [], [], []
    for name in shown:
        for domain, row in final.get(name, {}).get('evaluation', {}).get(mode, {}).items():
            if row.get('status') != 'ok':
                continue
            for band, error in row['abs_rel_by_distance'].items():
                distance.append({'model': name, 'domain': domain, 'distance_m': band, 'abs_rel': error})
            bias.extend({'model': name, 'domain': domain, 'id': item['id'], 'log_scale': item['log_scale'],
                         'metric_scale_bias': math.expm1(item['log_scale'])} for item in row['per_image'])
        for domain, row in final.get(name, {}).get('evaluation', {}).get('native/unknown', {}).items():
            reliability.extend({'model': name, 'domain': domain, **bin} for bin in row.get('reliability', []))
    if distance:
        fig, ax = plt.subplots(figsize=(7, 4))
        order = list(dict.fromkeys(r['distance_m'] for r in distance))
        for name in shown:
            # Equal-domain means; CSV preserves every contributing domain and band.
            points = [[r['abs_rel'] for r in distance if r['model'] == name and r['distance_m'] == band] for band in order]
            ax.plot(order, [np.mean(x) if x else np.nan for x in points], marker='o', label=name)
        ax.set(xlabel='Ground-truth depth band (m)', ylabel='AbsRel ↓')
        ax.legend(fontsize=8)
        save(fig, 'error_vs_distance', distance)
    if bias:
        fig, ax = plt.subplots(figsize=(7, 4))
        values = [[r['log_scale'] for r in bias if r['model'] == name] for name in shown]
        ax.boxplot([x for x in values if x], showfliers=True)
        labels = [x for x, values_for_model in zip(shown, values) if values_for_model]
        ax.set_xticks(range(1, len(labels) + 1), labels, rotation=20)
        ax.axhline(0., color='grey', linewidth=1)
        ax.set(ylabel='Log predicted-to-GT median scale')
        save(fig, 'scale_bias_distribution', bias)
    ablations = [r for r in metrics if r['mode'] == mode and r['model'].endswith('.vitb.s0')]
    if ablations:
        fig, ax = plt.subplots(figsize=(8, 4))
        tasks = list(dict.fromkeys(r['domain'] for r in ablations))
        names = sorted({r['model'] for r in ablations})
        matrix = np.full((len(names), len(tasks)), np.nan)
        for r in ablations:
            matrix[names.index(r['model']), tasks.index(r['domain'])] = r['abs_rel']
        pictured = ax.imshow(matrix, cmap='cividis', aspect='auto')
        ax.set_yticks(range(len(names)), names)
        ax.set_xticks(range(len(tasks)), tasks, rotation=25)
        ax.grid(False)
        fig.colorbar(pictured, ax=ax, label='AbsRel ↓')
        save(fig, 'ablations_by_domain', ablations)
    if reliability:
        fig, ax = plt.subplots(figsize=(5.5, 4.3))
        ax.plot([0, 1], [0, 1], color='grey', ls=':')
        for name in sorted({r['model'] for r in reliability}):
            rows = [r for r in reliability if r['model'] == name]
            ax.scatter([r['mean_probability'] for r in rows], [r['observed_benefit'] for r in rows],
                       s=[8 + math.log1p(r['count']) for r in rows], alpha=.65, label=name)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Gate probability', ylabel='Observed correction benefit')
        ax.legend(fontsize=8)
        save(fig, 'reliability_calibration', reliability)


def qualitative(paths, out, final, selection, claims, stop):
    import numpy as np
    from . import benchmark as bench, data

    focus = selection.get('accuracy')
    if not focus or focus not in final:
        return
    mode = 'common/unknown'
    peers = list(dict.fromkeys([focus, *claims['benchmarked_frontier'][:3], 'A.vitb']))
    peers = [name for name in peers if name in final and final[name].get('qualitative')]
    frozen = data.load_frozen(paths, selection['data_digest'])
    datasets = data.eval_sets(paths, frozen, 'historical') + data.eval_sets(paths, frozen, 'final')
    fig_dir = out / 'figures'
    plt, save = _figure_tools(fig_dir)
    for case_type in ('reproducible', 'failure'):
        matches = []
        for eset in datasets:
            if stop():
                raise InterruptedError('qualitative figure deadline')
            page = final[focus]['evaluation'][mode].get(eset.name, {})
            allowed = set(page.get('qualitative_ids', []))
            rows = [x for x in page.get('per_image', []) if x['id'] in allowed]
            if rows:
                chosen = max(rows, key=lambda x: (x['abs_rel'], -x['id'])) if case_type == 'failure' else min(rows, key=lambda x: x['id'])
                matches.append((eset, chosen))
        if not matches:
            continue
        fig, axes = plt.subplots(len(matches), len(peers) + 2, squeeze=False, figsize=(2.6 * (len(peers) + 2), 2.4 * len(matches)))
        collected = []
        for i, (eset, row) in enumerate(matches):
            row_id = row['id']
            rgb, gt, _ = bench.sample(eset, row_id)
            lo, hi = eset.depth_range
            mask = (gt >= lo) & (gt <= hi) & np.isfinite(gt)
            display = np.percentile(gt[mask], [5, 95])
            axes[i, 0].imshow(rgb)
            axes[i, 0].set_title(f'{eset.name} #{row_id}\nRGB', fontsize=8)
            axes[i, 1].imshow(np.ma.masked_where(~mask, gt), vmin=display[0], vmax=display[1], cmap='viridis')
            axes[i, 1].set_title('Ground-truth depth', fontsize=8)
            arrays = {'rgb': rgb, 'gt_m': gt, 'gt_mask': mask}
            depth_plot = None
            for j, name in enumerate(peers, 2):
                result = final[name]
                source = Path(result['qualitative']) / f'{eset.name}-{row_id}.npz'
                ax = axes[i, j]
                if source.is_file():
                    with np.load(source, allow_pickle=False) as predicted:
                        depth, valid = predicted['depth'], predicted['valid']
                        depth_plot = ax.imshow(np.ma.masked_where(~valid, depth), vmin=display[0], vmax=display[1], cmap='viridis')
                        arrays[name] = depth
                        arrays[f'{name}_valid'] = valid
                    match = next((r for r in result['evaluation'][mode][eset.name]['per_image'] if r['id'] == row_id), None)
                    if match:
                        ax.set_title(f'{name}\nAbsRel {match["abs_rel"]:.3f}', fontsize=8)
                        collected.append({'model': name, 'domain': eset.name, 'row': row_id, 'abs_rel': match['abs_rel'],
                                          'display_min_m': display[0], 'display_max_m': display[1],
                                          'criterion': 'highest selected V5 AbsRel in frozen visual sample' if case_type == 'failure'
                                          else 'lowest row index in frozen visual sample'})
                else:
                    ax.set_title(f'{name}\nUnavailable', fontsize=8)
            for ax in axes[i]:
                ax.axis('off')
            if depth_plot:
                fig.colorbar(depth_plot, ax=list(axes[i, 1:]), fraction=.025, label='m')
            np.savez_compressed(fig_dir / f'{case_type}-{eset.name}-{row_id}.npz', **arrays)
        save(fig, f'qualitative_{case_type}', collected)


def build(paths, spec, stop):
    state = read_json(Path(spec['state_path']))
    if state is None:
        raise RuntimeError('cannot assemble paper artifacts without campaign state')
    receipt = read_json(paths.paper / 'package.json')
    if receipt:
        if receipt.get('plan_digest') != state['plan_digest']:
            raise RuntimeError('a different paper package already exists')
        return receipt
    if paths.paper.exists():
        raise RuntimeError(f'preserving incomplete/conflicting paper directory {paths.paper}')
    out = Path(tempfile.mkdtemp(prefix='.paper_artifacts-', dir=paths.state))
    for folder in ('figures', 'benchmarks', 'logs', 'training_configs', 'architecture', 'exports'):
        (out / folder).mkdir()
    for name in ('research_protocol.json', 'campaign_plan.json', 'selection.json', 'data_manifest.json', 'preflight.json', 'bootstrap.log'):
        path = paths.state / name
        if path.is_file():
            shutil.copyfile(path, out / name)
    write_json(out / 'campaign_jobs.json', state)
    shutil.copyfile(Path(__file__).with_name('RELATED_WORK.md'), out / 'RELATED_WORK.md')
    for path in paths.configs.glob('*.json'):
        shutil.copyfile(path, out / 'training_configs' / path.name)
    for name in ('decomposition.py', 'config.py', 'train.py', 'ablations.py', 'standalone.py'):
        shutil.copyfile(Path(__file__).with_name(name), out / 'architecture' / name)
    shutil.copyfile(Path(__file__).parents[1] / 'v4' / 'gpsd.py', out / 'architecture' / 'gpsd.py')

    selection = (state.get('selection') or {}).get('selection', {})
    final = {}
    training = {}
    costs = []
    for jid, job in state['jobs'].items():
        if stop():
            raise InterruptedError('paper assembly interrupted')
        job_name = jid.replace(':', '_')
        directory = paths.job(job_name)
        raw = directory / 'result.json'
        if raw.is_file():
            result = read_json(raw) or {}
            if result.get('launch_token') == job['launch_token']:
                shutil.copyfile(raw, out / 'benchmarks' / f'{job_name}.json')
                if job['kind'] == 'final' and job['state'] == 'done':
                    final[job['name']] = result
        for log in [*directory.glob('attempt*.log'), *directory.glob('failure.json'),
                    *directory.glob('status.json'), *directory.glob('metrics.jsonl')]:
            shutil.copyfile(log, out / 'logs' / f'{job_name}-{log.name}')
        if job['kind'] == 'train':
            training[job['name']] = [{'model': job['name'], **r} for r in _jsonl(directory / 'metrics.jsonl')]
        if job['kind'] in ('teacher', 'train', 'fit'):
            item = state['candidates'].get(job['name'], {}).get('training', {})
            teacher = [r for r in _jsonl(directory / 'metrics.jsonl') if r.get('kind') == 'teacher_timing']
            costs.append({'name': job['name'], 'kind': job['kind'], 'status': job['state'], 'gpu_hours': job['gpu_seconds'] / 3600,
                          'optimizer_steps': item.get('step'), 'images': item.get('images'), 'teacher_images': item.get('teacher_images'),
                          'effective_batch': item.get('effective_batch'), 'trainable_parameters': item.get('trainable_parameters'),
                          'new_teacher_pipeline_gpu_hours': sum(value['predict_seconds'] for value in teacher) / 3600 if teacher else None,
                          'teacher_cache_other_wall_hours': sum(value['other_seconds'] for value in teacher) / 3600 if teacher else None})
    profile_result = _job_result(paths, 'profile:final')
    profiles = profile_result.get('profiles', {})
    measured_efficiency = []
    for name, modes in profiles.items():
        for mode, stat in modes.items():
            if isinstance(stat, dict) and stat.get('status') == 'ok':
                measured_efficiency.append({'model': name, 'mode': mode, 'gpu': profile_result['profile_gpu']['name'],
                                            'gpu_uuid': profile_result['profile_gpu']['uuid'], 'inference_ms_median': stat['latency_ms_median'],
                                            'inference_ms_p90': stat['latency_ms_p90'], 'vram_peak_gib': stat['peak_vram_gib'],
                                            'parameters': stat['parameters'], 'partial_flops': stat.get('partial_flops'),
                                            'input_hw': stat['input_hw'], 'internal_hw': stat['internal_hw']})
    metrics = []
    for name, result in final.items():
        for mode, measures in result['evaluation'].items():
            for domain, row in measures.items():
                if row.get('status') != 'ok':
                    continue
                metrics.append({'model': name, 'mode': mode, 'domain': domain, 'images': row['images'],
                                'camera_excluded_images': len(row.get('missing_camera_ids', [])),
                                'abs_rel': row['abs_rel'], 'rmse_m': row['rmse'], 'delta1': row['d1'],
                                'median_aligned_abs_rel': row.get('aligned_abs_rel'), 'metric_scale_bias': row.get('scale_bias'),
                                'edge_abs_rel': row.get('edge_abs_rel'), 'edge_f1': row.get('edge_f1'),
                                'normal_mean_error_deg': row.get('normal_err_deg'), 'normal_below_11_25_deg': row.get('normal_11'),
                                'model_mask_valid_fraction': row.get('model_mask_valid_fraction')})
    _table(out / 'accuracy.csv', metrics)
    _table(out / 'efficiency.csv', measured_efficiency)
    _table(out / 'adaptation_and_teacher_cost.csv', costs)
    claims = conclusions(final, profiles, selection, state)
    write_json(out / 'paired_comparisons.json', claims)
    figures(out / 'figures', metrics, profiles, final, training, selection, claims, stop)
    qualitative(paths, out, final, selection, claims, stop)
    limitations = []
    exported = {}
    for role in ('accuracy', 'efficiency'):
        info = _job_result(paths, f'export:{role}')
        if info.get('path') and state['jobs'][f'export:{role}']['state'] == 'done' and export_is_verified(Path(info['path'])):
            artifact = Path(info['path'])
            shutil.copytree(artifact, out / 'exports' / artifact.name, copy_function=copy_checkpoint)
            exported[role] = artifact.name
        else:
            limitations.append(f'{role} standalone export is missing')
    mandatory = {'A.vitb', 'A.vitl', TEACHER, 'B.vitb.s0', 'C.vitb.s0', 'D.vitb.s0', 'E.vitb.s0',
                 'F.vitb.s0', 'G.vitb.s0', 'H.vitb.scalar_depth', 'H.vitb.affine_inverse_depth',
                 'B.vitl.s0', 'G.vitl.s0'} | {v for v in (selection.get('accuracy'), selection.get('efficiency')) if v}
    missing_core = {name for name in mandatory if final.get(name, {}).get('novel_scores', {}).get('common/unknown') is None}
    if missing_core:
        limitations.append('Required matched measurements unavailable: ' + ', '.join(sorted(missing_core)))
    if claims['principal_independent_seeds'] < 3:
        limitations.append(f"Principal ViT-B comparison has {claims['principal_independent_seeds']} of 3 planned seeds.")
    for name, why in selection.get('excluded', {}).items():
        limitations.append(f'{name} excluded: {why}')
    for name, result in final.items():
        for mode, rows in result['evaluation'].items():
            for domain, res in rows.items():
                if res.get('status') == 'incomplete':
                    limitations.append(f'{name} {mode} {domain}: incomplete GT-defined coverage.')
    complete = len(exported) == 2 and not missing_core and bool(measured_efficiency)
    lines = ['# V5 metric monocular depth', '', f'Campaign budget: {state["plan"]["duration_hours"]} wall-clock hours.',
             f'Accuracy export: {exported.get("accuracy", "unavailable")}. Efficiency export: {exported.get("efficiency", "unavailable")}.',
             '', '## Evidence', '', f'Accuracy objective: **{claims["accuracy"]["outcome"]}**.',
             f'Efficiency objective: **{claims["efficiency"]["outcome"]}**.',
             'Objectives refer to the recorded checkpoints, held-out domains, and hardware. NYU and DIODE are historical evaluations. '
             'iBims-1 and ETH3D were withheld from V5 training and selection. Pretraining overlap remains uncertain.',
             'Archive images with unsupported calibration remain eligible for unknown-camera depth metrics. '
             'Known-camera scoring and depth-derived normals use images with supported calibration. '
             'The benchmark JSON records the rows excluded in known-camera mode.',
             '', '| Model | Mode | Domain | Raw AbsRel | RMSE (m) | δ1 | Aligned AbsRel |',
             '|---|---|---|---:|---:|---:|---:|']
    for row in metrics:
        aligned = row['median_aligned_abs_rel']
        lines.append(f"| {row['model']} | {row['mode']} | {row['domain']} | {row['abs_rel']:.4f} | {row['rmse_m']:.3f} | "
                     f"{row['delta1']:.4f} | {f'{aligned:.4f}' if aligned is not None else '—'} |")
    lines += ['', '| Model | Mode | Median ms | Peak GiB | Parameters |', '|---|---|---:|---:|---:|']
    for row in measured_efficiency:
        lines.append(f"| {row['model']} | {row['mode']} | {row['inference_ms_median']:.2f} | {row['vram_peak_gib']:.2f} | {row['parameters']} |")
    lines += ['', '## Interpretation', '', 'The candidate mechanism separates mean scale from local log-depth correction. '
              'The controlled comparisons test independent supervision, local preservation and teacher evidence. '
              'Differences outside these matched contrasts are exploratory. Scene bootstrap intervals quantify sampling variation '
              'on the fixed evaluated scenes. Variation across random seeds is reported separately.',
              '', '## Limitations and unsuccessful experiments', '', *[f'- {x}' for x in limitations],
              '', 'Partial FLOP counts omit unregistered kernels and are not used in efficiency decisions. '
              'Inference time includes processing from decoded RGB to a host depth and validity map. '
              'Training and teacher cost are measured allocations. Costs from the creation of reused V4 caches are not attributed to V5.',
              '', 'The CSV files contain measured values, benchmark JSON holds raw per-image results, and the figures have numerical data alongside them.']
    write_text(out / 'REPORT.md', '\n'.join(lines) + '\n')
    payload = {'path': str(paths.paper), 'plan_digest': state['plan_digest'], 'complete': complete,
               'claims': claims, 'limitations': limitations, 'exports': exported}
    write_json(out / 'package.json', payload)
    hashes = {str(path.relative_to(out)): sha256_file(path) for path in sorted(out.rglob('*')) if path.is_file()}
    write_json(out / 'artifact_manifest.json', {'schema': 1, 'files': hashes})
    if stop():
        raise InterruptedError('paper assembly interrupted before publication')
    out.rename(paths.paper)
    return payload
