"""Generate the final V5 follow-up report from frozen, per-image Lambda receipts."""

import argparse
import csv
import json
from math import exp
from pathlib import Path
from statistics import mean, median

from depthModelMax.v4.common import write_json, write_text
from depthModelMax.v5.config import digest
from depthModelMax.v5.paper import _table
from depthModelMax.v5.recovery_inputs import read
from depthModelMax.v5.statistics import canonical, paired

METRICS = ('abs_rel', 'aligned_abs_rel')
MODES = ('unknown', 'known')
GSO_CONFIG = 'https://raw.githubusercontent.com/microsoft/MoGe/74fbce054ebed49800de42d0ad0e83495065719a/configs/eval/moge2.json'
MOGE_EVAL = 'https://github.com/microsoft/MoGe/blob/main/docs/eval.md#configuration'


def accuracy_data(out, frozen, protocol):
    data, failures, verification = {}, [], []
    for name, entry in frozen['selection']['roster'].items():
        for mode in MODES:
            data[name, mode] = {}
            for domain, asset in protocol['plan']['final'].items():
                path = out / 'final' / name / mode / f'{domain}.json'
                receipt = read(path, {})
                result = receipt.get('cell', {'status': 'missing'})
                intended = set(asset['record']['rows'])
                problem = None
                if receipt and (receipt['selection'] != frozen['digest'] or receipt['entry'] != entry):
                    problem = 'receipt differs from frozen checkpoint or selection'
                elif result['status'] in ('ok', 'incomplete'):
                    expected, excluded, no_camera = (set(result.get(field, [])) for field in
                                                      ('expected_ids', 'gt_excluded_ids', 'missing_camera_ids'))
                    if (expected | excluded | no_camera != intended or expected & excluded or expected & no_camera
                            or excluded & no_camera or (mode == 'unknown' and no_camera)
                            or result.get('identity', {}).get('archive_sha256') != asset['archive']['sha256']):
                        problem = 'archive checksum or intended row partition differs'
                    elif result['status'] == 'ok':
                        try:
                            canonical(result)
                        except ValueError as error:
                            problem = str(error)
                if problem:
                    result = {**result, 'status': 'invalid_receipt', 'verification_error': problem}
                data[name, mode][domain] = result
                coverage = result.get('coverage', {})
                verification.append({'model': name, 'mode': mode, 'domain': domain, 'status': result['status'],
                                     'archive_rows': len(intended), 'intended_to_score': coverage.get('expected'),
                                     'scored': result.get('images'), 'no_gt': len(result.get('gt_excluded_ids', [])),
                                     'no_camera': len(result.get('missing_camera_ids', [])), 'problem': problem,
                                     'reason': result.get('reason')})
                for item in coverage.get('failures', []):
                    row = item['id']
                    image = asset['record']['image_ids'][row] if row in intended else None
                    failures.append({'model': name, 'mode': mode, 'domain': domain, 'source_image': image, **item})
    return data, verification, failures


def comparisons(data, selection, domains):
    winner = selection['accuracy']
    efficiency = selection['efficiency']
    adapted = selection['pretrained_weight_adaptation']
    reference = 'V5-calibration-reference'
    rows = []
    pairs = {(left, right): 'frozen model vs comparator' for left in {winner, efficiency, adapted} if left
             for right in selection['roster'] if left != right}
    for left, entry in selection['roster'].items():
        if entry.get('method') in ('decoder', 'lora', 'joint'):
            for right in ('A.vitl', reference):
                pairs[left, right] = 'selected adaptation family vs reference, unequal recipe exposure'
    pairs[reference, 'A.vitl'] = 'calibration-only vs unmodified initialization'
    for (left, right), scope in sorted(pairs.items()):
        for mode in MODES:
            for group in [domains, *((domain,) for domain in domains)]:
                for metric in METRICS:
                    a, b = data[left, mode], data[right, mode]
                    unavailable = [(domain, name, result[domain].get('reason', 'camera mode is inapplicable'))
                                   for domain in group for name, result in ((left, a), (right, b))
                                   if result[domain]['status'] == 'not_applicable']
                    if unavailable:
                        domain, name, reason = unavailable[0]
                        outcome = {'ok': False, 'why': f'{domain} / {name}: {reason}'}
                    else:
                        outcome = paired(a, b, group, metric=metric)
                    key = {'candidate': left, 'reference': right, 'camera': mode,
                           'domain': 'equal_weight' if group == domains else group[0], 'metric': metric, 'scope': scope,
                           'scale_interpretation': ('archive-scale diagnostic' if metric == 'abs_rel' and 'gso_reserved' in group
                                                    else 'metric depth' if metric == 'abs_rel' else 'scale-aligned depth')}
                    rows.append({**key, 'analysis': 'strict', **outcome})
                    if (not outcome['ok'] and metric == 'abs_rel' and any(
                            result[domain]['status'] == 'incomplete' for result in (a, b) for domain in group)):
                        for cost in (.5, 1., 2.):
                            rows.append({**key, 'analysis': 'retrospective invalid-pixel sensitivity',
                                         **paired(a, b, group, invalid_pixel_cost=cost)})
    return rows


def performance(out, selection, frozen):
    rows = []
    for name in selection['roster']:
        receipt = read(out / 'profiles' / (name + '.json'), {})
        for mode in MODES:
            profile = receipt.get('profiles', {}).get(mode, {}) if receipt.get('selection') == frozen['digest'] else {}
            values = {key: profile.get(key) for key in ('parameters', 'latency_ms_median', 'latency_ms_p90',
                      'peak_vram_gib', 'peak_reserved_gib', 'input_hw', 'internal_hw', 'gpu', 'gpu_uuid', 'torch', 'cuda')}
            samples = profile.get('latency_ms_samples', [])
            rows.append({'model': name, 'camera': mode, 'status': profile.get('status', 'missing'), **values,
                         'throughput_images_s_batch1': 1000. / mean(samples) if samples else None,
                         'reason': profile.get('reason')})
    return rows


def final_report(summary, timeline, protocol, selection, data, domains, pairs, profiles, coverage, selected_training):
    winner, efficiency = selection['accuracy'], selection['efficiency']
    adapted = selection['pretrained_weight_adaptation']
    decoder = next((n for n, entry in selection['roster'].items() if entry.get('method') == 'decoder'), None)
    tests = [('Selected ViT-L adaptation vs pretrained ViT-L', adapted, 'A.vitl', 'abs_rel'),
             ('Decoder vs calibration only', decoder, 'V5-calibration-reference', 'abs_rel'),
             ('Decoder vs pretrained geometry', decoder, 'A.vitl', 'aligned_abs_rel'),
             ('Decoder vs calibration geometry', decoder, 'V5-calibration-reference', 'aligned_abs_rel')]
    index = {(r['candidate'], r['reference'], r['camera'], r['domain'], r['metric']): r for r in pairs
             if r['analysis'] == 'strict'}

    def interpretation(row):
        if not row or not row['ok']:
            return 'Unavailable under the matched full-coverage protocol.'
        value, (lo, hi) = row['point'], row['ci95']
        direction = 'lower error' if hi < 0 else 'higher error' if lo > 0 else 'interval spans zero'
        return f'{value:+.2%} (95% CI {lo:+.2%} to {hi:+.2%}, {direction}).'

    text = ['# V5 follow-up final report', '', f'Frozen accuracy model **{winner}**. Frozen efficiency model **{efficiency}**.',
            f'Best eligible pretrained-weight adaptation **{adapted}**.', '', '## Held-out comparisons', '',
            'The primary analysis uses common input and unknown camera. KITTI is resampled by scene. GSO contains one archived image per named object and is resampled by paired image, conditional on this archive. Lower error is better. The held-out archives were screened for exact image overlap against campaign data. Overlap with original model pretraining is unknown.', '',
            f'The publisher configures KITTI as metric and leaves GSO without a metric depth unit. GSO scale-aligned errors support shape comparisons. Its raw errors and the frozen equal-domain raw aggregate are retained as archive-scale diagnostics. [Pinned MoGe config]({GSO_CONFIG}) · [Official evaluation documentation]({MOGE_EVAL})', '']
    for label, left, right, metric in tests:
        for domain in (*domains, 'equal_weight'):
            suffix = ' (archive-scale)' if metric == 'abs_rel' and domain != 'kitti_reserved' else ''
            text.append(f'- {label}, {domain.replace("_", " ")}{suffix}. {interpretation(index.get((left, right, "unknown", domain, metric)))}')
    for domain in domains:
        bas = data['A.vitl', 'unknown'][domain]
        aft = data[decoder, 'unknown'][domain] if decoder else {}
        if bas.get('status') == aft.get('status') == 'ok':
            ratios = [exp(median(r['log_scale'] for r in cell['per_image'])) for cell in (bas, aft)]
            text.append(f'- {domain.replace("_", " ")} median predicted-to-reference scale ratio changed from {ratios[0]:.3f} to {ratios[1]:.3f} after decoder adaptation.')
    if selected_training:
        point = selected_training['confirmation']['point']
        weights = selected_training['pretrained_parameters_updated']
        step = selected_training['selected_step']
        virtual = selected_training['confirmation']['per_domain_raw'].get('vkitti2')
        text.extend(['', f'The selected run updated {weights:,} pretrained parameters and retained step {step}. Its confirmation AbsRel changed by {point:+.2%} against pretrained ViT-L.'])
        if virtual is not None:
            text.append(f'Confirmation on Virtual KITTI 2 changed by {virtual:+.2%}. The KITTI result above measures transfer to real held-out driving imagery.')
    text.extend(['', '## Frontier and efficiency', '', '| Model | KITTI AbsRel | KITTI aligned | GSO aligned | GSO raw archive scale | Batch-one median ms | Images/s | Peak GiB | Parameters (M) |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for profile in (item for item in profiles if item['camera'] == 'unknown'):
        name = profile['model']
        cells = data[name, 'unknown']
        metrics = ['%.4f' % cells[d][metric] if cells[d]['status'] == 'ok' else cells[d]['status'] for d, metric in
                   (('kitti_reserved', 'abs_rel'), ('kitti_reserved', 'aligned_abs_rel'),
                    ('gso_reserved', 'aligned_abs_rel'), ('gso_reserved', 'abs_rel'))]
        profile_values = [profile.get(k) for k in ('latency_ms_median', 'throughput_images_s_batch1', 'peak_vram_gib')]
        profile_values.append((profile['parameters'] / 1e6) if profile.get('parameters') else None)
        numbers = [f'{v:.2f}' if v is not None else '—' for v in profile_values]
        text.append('| ' + ' | '.join([name, *metrics, *numbers]) + ' |')
    text.extend(['', 'The throughput column uses elapsed time for synchronized batch-one predictions on a common NYU input, including preprocessing and host outputs. Independent profiles ran on RTX 3090s. Same-card speed ratios require matching GPU UUID and comparable internal grids. Known-camera results and model-specific grids are reported in the companion tables.', ''])
    for name, entry in selection['roster'].items():
        if entry['kind'] == 'frontier':
            for mode in MODES:
                kitti = interpretation(index.get((winner, name, mode, 'kitti_reserved', 'abs_rel')))
                gso = interpretation(index.get((winner, name, mode, 'gso_reserved', 'aligned_abs_rel')))
                text.append(f'- {winner} vs {name}, {mode} camera. KITTI metric {kitti} GSO aligned {gso}')
    missing = [r for r in coverage if r['status'] not in ('ok', 'not_applicable')]
    counts = {state: sum(item['status'] == state for item in coverage) for state in sorted({r['status'] for r in coverage})}
    text.extend(['', '## Coverage and ablations', '', f'Reserved receipt counts by status are `{counts}`.',
                 'Invalid predictions are recorded against the full intended set. Strict comparisons require identical coverage. Invalid-pixel cost calculations are retrospective sensitivity analyses. The confidence intervals are marginal. Selected decoder, LoRA and joint variants differ in recipe and exposure, so the family comparisons are descriptive.', ''])
    for row in missing:
        text.append(f'- {row["model"]} / {row["mode"]} / {row["domain"]} had {row["status"]} coverage. Scored {row["scored"]} of {row["intended_to_score"]} intended images.')
    datasets = {role: {key: len(value['rows'].get(role, [])) for key, value in protocol['plan']['internal'].items()}
                for role in ('train', 'pilot', 'confirmation')}
    hours = {kind: sum(worker['gpu_seconds'] for worker in summary['workers'] if worker['kind'] in kinds) / 3600
             for kind, kinds in {'training': ('adapt', 'pilot', 'sustain'), 'development profiling': ('profile',),
                                 'final evaluation': ('final',)}.items()}
    training_wall = (timeline['training_stopped'] - timeline['training_started']) / 3600
    success = [f'{key.replace("_", " ")} {summary.get(key)}' for key in
               ('export_verified', 'efficiency_export_verified', 'adapted_export_verified')]
    text.extend(['', '## Training and exports', '',
                 f'{summary["total_wall_hours"]:.2f} hours elapsed, including {training_wall:.2f} elapsed hours in the training phase. GPU workers used {summary["total_worker_gpu_hours"]:.2f} GPU-hours across training, profiling and final evaluation.',
                 f'Training workers used {hours["training"]:.2f} GPU-hours including their development and confirmation inference. Development profiling used {hours["development profiling"]:.2f} GPU-hours and final workers used {hours["final evaluation"]:.2f} GPU-hours including export parity. There were {summary["optimizer_steps"]:,} optimizer updates and {summary["training_draws"]:,} sampled training-image draws.',
                 f'Cohort sizes are `{datasets}`.', f'Standalone parity receipts report {", ".join(success)}.', '',
                 '## Scope of the scientific claims', '',
                 'Use the reserved paired intervals above for claims about these specific archives. The aligned metric measures relative depth after a global rescale. The frontier comparisons apply to the fixed masks, camera inputs and effective grids in this report. Confirmation results were used to select among hundreds of trials and are descriptive of the selection process.', '',
                 'The original V5 recovery measured substantial raw and aligned degradation for its conventional fine-tuning control on iBims-1 and ETH3D. That result comes from a different experiment and different reserves. The archived original V5 tables accompany this report for historical context.', '',
                 'Additional compute is most informative for a predeclared equal-exposure decoder-versus-calibration replication across seeds, followed by scene-disjoint validation on new indoor and outdoor datasets and a common effective-resolution efficiency study.', ''])
    return '\n'.join(text)


def plot(out, target, data, pairs, profiles, selection, domains):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})

    def save(figure, filename):
        for suffix in ('pdf', 'svg', 'png'):
            figure.savefig(target / f'{filename}.{suffix}', dpi=220, bbox_inches='tight')
        plt.close(figure)

    chosen = selection['accuracy']
    fig, axes = plt.subplots(1, len(domains), figsize=(11, 5), layout='constrained')
    for ax, domain in zip(axes, domains):
        metric = 'aligned_abs_rel' if domain == 'gso_reserved' else 'abs_rel'
        ranked = sorted((d[domain][metric], name) for (name, mode), d in data.items()
                        if mode == 'unknown' and d[domain]['status'] == 'ok')
        ax.barh([name for _, name in ranked], [value for value, _ in ranked],
                color=['#006d77' if name == chosen else '#9db4c0' for _, name in ranked])
        ax.invert_yaxis()
        label = 'Scale-aligned AbsRel ↓' if metric == 'aligned_abs_rel' else 'Metric AbsRel ↓'
        ax.set(title=domain.replace('_reserved', '').upper(), xlabel=label)
    save(fig, 'reserved_accuracy')

    fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
    for row in profiles:
        name, mode = row['model'], row['camera']
        value = data[name, mode]['kitti_reserved']
        if mode == 'unknown' and value['status'] == 'ok' and row['status'] == 'ok':
            x = row['latency_ms_median']
            ax.scatter(x, value['abs_rel'], color='#006d77' if name == chosen else '#638594', zorder=2)
            ax.annotate(name, (x, value['abs_rel']), xytext=(4, 4), textcoords='offset points', fontsize=8)
    ax.set(xscale='log', xlabel='Median batch-one latency on RTX 3090 (ms) ↓', ylabel='KITTI metric AbsRel ↓')
    save(fig, 'accuracy_latency')

    labels, selected = [], []
    adapted = selection['pretrained_weight_adaptation']
    for row in pairs:
        if (row['candidate'] == adapted and row['reference'] in ('A.vitl', 'V5-calibration-reference')
                and row['camera'] == 'unknown' and row['analysis'] == 'strict' and row['ok']):
            selected.append(row)
            metric_label = 'archive abs rel' if row['scale_interpretation'] == 'archive-scale diagnostic' else row['metric']
            labels.append(f"{row['reference']} · {row['domain'].replace('_reserved', '')} · {metric_label}")
    if selected:
        fig, ax = plt.subplots(figsize=(9, 5.5), layout='constrained')
        for y, (row, label) in enumerate(zip(selected, labels)):
            lo, hi = row['ci95']
            ax.hlines(y, 100 * lo, 100 * hi, color='#006d77', linewidth=2)
            ax.scatter(100 * row['point'], y, color='#006d77', s=26)
        ax.axvline(0, color='0.55', linestyle=':')
        ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel='Relative change in error (%)')
        ax.invert_yaxis()
        save(fig, 'paired_confidence_intervals')

    representatives = [name for name, entry in selection['roster'].items()
                       if entry.get('method') in ('decoder', 'lora', 'joint')]
    if representatives:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
        for name in representatives:
            log = out / 'sustained' / name / 'training.jsonl'
            records = [json.loads(line) for line in log.read_text().splitlines()]
            validation = [row for row in records if row['kind'] == 'validation' and row['gate'].get('point') is not None]
            method = selection['roster'][name]['method']
            if validation:
                axes[0].plot([r['step'] for r in validation], [100 * r['gate']['point'] for r in validation], 'o-', label=method)
            training = [row for row in records if row['kind'] == 'train']
            if training:
                axes[1].plot([r['step'] for r in training], [r['preclip_norm'] for r in training], alpha=.8, label=method)
            axes[0].axvline(selection['roster'][name]['step'], color='0.65', alpha=.4, lw=.7)
        axes[0].set(xlabel='Optimizer step', ylabel='Development metric AbsRel change (%)')
        axes[1].set(xlabel='Optimizer step', ylabel='Gradient norm before clipping', yscale='log')
        for ax in axes:
            ax.legend(frameon=False)
        save(fig, 'selected_family_training')

        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout='constrained')
        for ax, (domain, metric) in zip(axes, (('kitti_reserved', 'abs_rel'), ('gso_reserved', 'aligned_abs_rel'))):
            for i, name in enumerate(representatives):
                row = next((p for p in pairs if p['candidate'] == name and p['reference'] == 'V5-calibration-reference'
                            and p['domain'] == domain and p['metric'] == metric and p['camera'] == 'unknown'
                            and p['analysis'] == 'strict' and p['ok']), None)
                if row:
                    lo, hi = row['ci95']
                    ax.hlines(i, 100 * lo, 100 * hi, color='#638594', linewidth=2)
                    ax.scatter(100 * row['point'], i, color='#006d77')
            ax.axvline(0, color='0.55', linestyle=':')
            labels = [selection['roster'][name]['method'] for name in representatives]
            ax.set(yticks=range(len(representatives)), yticklabels=labels, xlabel='Change vs calibration only (%)',
                   title='KITTI metric AbsRel' if domain == 'kitti_reserved' else 'GSO scale-aligned AbsRel')
            ax.invert_yaxis()
        save(fig, 'adaptation_family_comparison')

    qualitative = out / 'qualitative'
    for domain in domains:
        sample_ids = data[chosen, 'unknown'][domain].get('qualitative_ids', [])
        baseline = 'A.vitl'
        shared = [i for i in sample_ids if (qualitative / baseline / f'{domain}-{i}.npz').is_file()]
        if not shared:
            continue
        sample_ids = shared[:4]
        fig, axes = plt.subplots(2, len(sample_ids), squeeze=False, figsize=(11, 5), layout='constrained')
        for j, sample in enumerate(sample_ids):
            inputs = []
            for name in (baseline, chosen):
                with np.load(qualitative / name / f'{domain}-{sample}.npz', allow_pickle=False) as item:
                    inputs.append(np.where(item['valid'], item['depth'], np.nan))
            limits = np.nanpercentile(np.concatenate([a.ravel() for a in inputs]), [2, 98])
            for ax, name, image in zip(axes[:, j], (baseline, chosen), inputs):
                mappable = ax.imshow(image, cmap='viridis', vmin=limits[0], vmax=limits[1])
                ax.set_title(f'{name} · {sample}', fontsize=8)
                ax.set_axis_off()
            fig.colorbar(mappable, ax=axes[:, j], shrink=.65, label='m')
        save(fig, f'{domain}_qualitative')


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--historical', type=Path, help='Verified original V5 recovery tables')
    args = parser.parse_args(argv[1:argc])
    out, target = args.run.resolve(), args.run.resolve() / 'publication'
    target.mkdir(exist_ok=True)
    protocol, frozen = (read(out / name) for name in ('protocol.json', 'selection.json'))
    if digest(frozen['selection']) != frozen['digest'] or digest(protocol['plan']) != protocol['digest']:
        raise ValueError('cannot generate a report from changed protocol or selection')
    selection, summary = frozen['selection'], read(out / 'summary.json')
    domains = tuple(protocol['plan']['final'])
    data, coverage, failures = accuracy_data(out, frozen, protocol)
    pairs = comparisons(data, selection, domains)
    profiles = performance(out, selection, frozen)
    for filename, rows in [('coverage', coverage), ('image_failures', failures), ('paired_intervals', pairs), ('inference', profiles),
                           ('adaptation_ablations', [r for r in pairs if r['scope'].startswith(('selected adaptation', 'calibration-only'))])]:
        _table(target / (filename + '.csv'), rows)
    write_json(target / 'statistics.json', {'selection_digest': frozen['digest'], 'intervals': pairs})
    if args.historical:
        for filename in ('accuracy.csv', 'paired_comparisons.csv', 'failure_sensitivity.csv'):
            source = args.historical / filename
            if source.is_file():
                with source.open(newline='') as stream:
                    rows = list(csv.DictReader(stream))
                if rows:
                    _table(target / ('original_v5_verified_' + filename), rows)
    timeline = read(out / 'timeline.json')
    selected_training = read(out / 'sustained' / (selection['pretrained_weight_adaptation'] or '') / 'result.json')
    report = final_report(summary, timeline, protocol, selection, data, domains, pairs, profiles, coverage, selected_training)
    write_text(target / 'FINAL_REPORT.md', report)
    if (out / 'gpu_work_finished.json').is_file() and (out / 'REPORT.md').is_file():
        automatic = out / 'closeout' / 'automatic_summary.md'
        if not automatic.exists():
            write_text(automatic, (out / 'REPORT.md').read_text())
        write_text(out / 'REPORT.md', report)
    plot(out, target, data, pairs, profiles, selection, domains)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
