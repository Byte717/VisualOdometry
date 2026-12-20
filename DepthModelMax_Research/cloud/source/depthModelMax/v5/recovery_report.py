"""Assemble corrected V5 tables from the separately written recovery receipts."""
from __future__ import annotations

from collections import Counter

from ..v4.common import write_json, write_text
from .ablations import MATCHED
from .config import DEV_DOMAINS, FRONTIER, HISTORICAL_DOMAINS, NOVEL_DOMAINS, Paths
from .paper import _table, conclusions
from .recovery_audit import audit
from .recovery_inputs import MODES, cell_path, cells, evidence, read
from .statistics import measurements, paired

METRICS = ('abs_rel', 'aligned_abs_rel', 'rmse', 'mae', 'sq_rel', 'log_rmse', 'silog', 'd1', 'd2', 'd3',
           'scale_bias', 'scale_spread_log', 'scale_err_abs_log', 'edge_abs_rel', 'edge_f1', 'normal_err_deg',
           'normal_11', 'pred_valid_fraction', 'model_mask_valid_fraction')


def requested_pairs(selection, entries):
    result = {}

    def add(left, right, label, exploratory=True):
        if left and right and left != right:
            result[left, right, label] = (left, right, label, exploratory or
                                         not {left, right}.issubset(selection['roster']))

    for name in (selection['accuracy'], selection['efficiency']):
        if name:
            capacity = entries[name]['recipe']['capacity']
            add(name, f'A.{capacity}', 'frozen winner vs own initialization')
            add(name, f'B.{capacity}.s0', 'frozen winner vs conventional fine-tuning')
            add(name, 'V4-A1', 'frozen winner vs V4 A1')
            for ref in FRONTIER:
                add(name, ref, 'frozen winner vs frontier')
    add(selection['accuracy'], selection['efficiency'], 'frozen accuracy vs efficiency')
    for name, entry in entries.items():
        if entry['kind'] == 'student':
            add(name, f'A.{entry["recipe"]["capacity"]}', 'adaptation vs capacity-matched initialization')
    for arm in MATCHED:
        name, cap, seed = arm.id, arm.capacity, arm.seed
        for left, right, label in [('F', 'E', 'independent supervision'), ('G', 'F', 'reliability and preservation'),
                                   ('G', 'Gshared', 'separate teacher evidence'), ('E', 'Eraw', 'centered correction'),
                                   ('G', 'B', 'method vs conventional fine-tuning')]:
            if arm.arm == left and arm.tuning != 'lora':
                add(name, f'{right}.{cap}.s{seed}', label, exploratory=False)
    add('G.vitl.s0.lora', 'G.vitl.s0', 'LoRA vs conventional backbone adaptation', exploratory=False)
    return list(result.values())


def collect(out, state, saved, frozen, entries):
    selection = saved['selection']
    final, development, table, failures = {}, {}, [], []
    for name in entries:
        final[name], development[name] = {}, {}
        source = read(out / 'original_failures' / f'{name}.json', {})
        live_failure = read(out / 'worker_failures' / f'{name}.json', {})
        scope = 'frozen roster' if name in selection['roster'] else 'retrospective'
        for role, mode, split in cells(frozen, f'dev:{name}' in state['jobs']):
            domain = split['name']
            receipt = read(cell_path(out, name, role, mode, domain), {})
            row = receipt.get('cell', {})
            status = row.get('status', 'missing')
            target = development[name] if role == 'development' else final[name].setdefault(mode, {})
            target[domain] = row
            table.append({'model': name, 'scope': scope, 'role': role, 'mode': mode, 'domain': domain,
                          'status': status, 'source': receipt.get('source'), 'frozen_rows': len(split['rows']),
                          'expected': len(row['expected_ids']) if 'expected_ids' in row else None,
                          'scored': len(measurements(row)), 'missing': len(row.get('coverage', {}).get('missing_ids', [])),
                          'camera_excluded': len(row.get('missing_camera_ids', [])),
                          'gt_excluded': len(row.get('gt_excluded_ids', [])),
                          'reason': receipt.get('recovery_error') or row.get('reason') or
                                    (live_failure.get('error') if status == 'missing' else None),
                          **{key: row.get(key) for key in METRICS if status == 'ok'}})
            sources = dict(zip(split['rows'], split['image_ids']))
            originals = [f for old in source.get('cells', [])
                         if (old['role'], old['mode'], old['domain']) == (role, mode, domain)
                         for f in old['coverage']['failures']]
            retries = row.get('coverage', {}).get('failures', []) if receipt.get('source') == 'Lambda recovery' else []
            for phase, records in [('original', originals), ('recovery', retries)]:
                failures.extend({'model': name, 'role': role, 'mode': mode, 'domain': domain, 'phase': phase,
                                 'image_source': sources.get(f['id']), **f} for f in records)
            if receipt.get('recovery_error') or not row:
                failures.append({'model': name, 'role': role, 'mode': mode, 'domain': domain, 'phase': 'recovery',
                                 'reason': receipt.get('recovery_error') or live_failure.get('error') or 'no receipt',
                                 'traceback': receipt.get('traceback') or live_failure.get('traceback')})
    return final, development, table, failures


def compare(final, dev, selection, entries):
    rows = []
    for left, right, label, exploratory in requested_pairs(selection, entries):
        base = {'left': left, 'right': right, 'label': label,
                'scope': 'retrospective' if exploratory else 'frozen-roster comparison'}
        groups = [('historical', HISTORICAL_DOMAINS), ('reserved', NOVEL_DOMAINS),
                  *((d, (d,)) for d in (*HISTORICAL_DOMAINS, *NOVEL_DOMAINS))]
        for mode in MODES:
            a, b = (final.get(n, {}).get(mode, {}) for n in (left, right))
            for group, domains in groups:
                for metric in ('abs_rel', 'aligned_abs_rel'):
                    comparison = {**base, 'mode': mode, 'domains': group, 'metric': metric}
                    interval = paired(a, b, domains, metric=metric)
                    rows.append({**comparison, **interval})
                    if not interval['ok'] and metric == 'abs_rel' and any(
                            results.get(d, {}).get('status') == 'incomplete' for results in (a, b) for d in domains):
                        sensitivity = paired(a, b, domains, invalid_pixel_cost=1.0)
                        if sensitivity['ok']:
                            rows.append({**comparison, **sensitivity,
                                         'scope': 'retrospective with unit AbsRel per invalid pixel'})
        rows.append({**base, 'mode': MODES[0], 'domains': 'development', 'scope': 'development',
                     'metric': 'abs_rel', **paired(dev.get(left, {}), dev.get(right, {}), DEV_DOMAINS)})
    return rows


def plot_adaptation(out, logs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    names = ('G.vitl.s0', 'G.vitl.s0.lora', 'main.vitl')
    for name in names:
        val = [r for r in logs if r['candidate'] == name and r['kind'] == 'val']
        train = [r for r in logs if r['candidate'] == name and r['kind'] == 'train']
        if not val or not train:
            continue
        axes[0].plot([r['step'] for r in val], [r['score'] for r in val], 'o-', label=name)
        axes[1].plot([r['step'] for r in train], [r['losses']['metric'] for r in train], alpha=.75)
        axes[2].plot([r['step'] for r in train], [r['gradient_norm'] for r in train], alpha=.75)
    for ax, label in zip(axes, ('Validation AbsRel (composite)', 'Training metric loss', 'Unclipped gradient norm')):
        ax.set(xlabel='Optimizer step', ylabel=label, yscale='log')
    axes[0].legend(fontsize=7)
    axes[2].axhline(1, linestyle=':', color='black')
    fig.savefig(out / 'vitl_adaptation.png', dpi=160)
    plt.close(fig)


def failure_sensitivity(final):
    """Compute a second, retrospective outcome that charges an error of 1 for each invalid pixel."""
    results = []
    for model, modes in final.items():
        for mode, domains in modes.items():
            for domain, cell in domains.items():
                if cell.get('status') != 'incomplete':
                    continue
                failed = cell['coverage']['failures']
                records = measurements(cell)
                if (not failed or set(cell['coverage']['missing_ids']) != {f['id'] for f in failed}
                        or len(records) + len(failed) != len(cell['expected_ids'])
                        or any('valid_absrel_sum' not in f for f in failed)):
                    continue
                scored_sum = sum(r['abs_rel'] for r in records)
                supported = sum(f['valid_absrel_sum'] / f['gt_pixels'] for f in failed)
                penalty = sum(f['invalid_pixels'] / f['gt_pixels'] for f in failed)
                count = len(cell['expected_ids'])
                results.append({'model': model, 'mode': mode, 'domain': domain, 'expected_images': count,
                                'incomplete_images': len(failed), 'abs_rel_lower_bound': (scored_sum + supported) / count,
                                'retrospective_abs_rel_with_unit_invalid_pixel_cost': (scored_sum + supported + penalty) / count})
    return results


def report(paths, out, state, saved, frozen, entries, absent):
    selection = saved['selection']
    final, dev, table, failures = collect(out, state, saved, frozen, entries)
    _table(out / 'accuracy.csv', table)
    _table(out / 'image_failures.csv', failures)
    _table(out / 'failure_sensitivity.csv', failure_sensitivity(final))
    _table(out / 'unavailable_models.csv', [{'model': k, **v} for k, v in absent.items()])
    comparisons = compare(final, dev, selection, entries)
    profiles = read(paths.job('profile_final') / 'result.json', {}).get('profiles', {})
    frozen_final = {n: {'evaluation': final[n]} for n in selection['roster']}
    frozen_claims = conclusions(frozen_final, profiles, selection, state)
    write_json(out / 'paired_comparisons.json', {'frozen_claims': frozen_claims, 'comparisons': comparisons})
    _table(out / 'paired_comparisons.csv', comparisons)
    info = audit(paths, state, saved, frozen, final)
    write_json(out / 'training_and_selection.json', info)
    parity = {name: read(out / 'parity' / f'{name}.json') for name in FRONTIER}
    write_json(out / 'adapter_validation.json', {
        'original': info['original_adapter_status'],
        'recovery': {name: p for name, p in parity.items() if p},
        'isolated_dependency_freezes': {name: str(out / 'envs' / name / 'installed.txt')
                                        for name in FRONTIER if (out / 'envs' / name / 'installed.txt').is_file()}})
    _table(out / 'original_job_failures.csv', info['original_job_failures'])
    _table(out / 'training.csv', info['training'])
    _table(out / 'training_curves.csv', info['curves'])
    plot_adaptation(out, info['curves'])
    counts = dict(Counter(row['status'] for row in table))
    write_json(out / 'recovery_status.json', {'counts': counts, 'unavailable': sorted(absent), 'roster': saved['digest'],
                                            'strict_incomplete': [r for r in table if r['status'] in ('missing', 'incomplete')]})
    lines = ['# V5 evaluation recovery', '', f'Frozen accuracy selection **{selection["accuracy"]}**.',
             f'Frozen efficiency selection **{selection["efficiency"]}**.', '',
             'Paired intervals give each domain equal weight. iBims-1 intervals are conditional on the archive '
             'because scene grouping is unavailable. Upstream pretraining overlap is undetermined.', '']
    focus = selection['accuracy']
    headline = [r for r in comparisons if r['left'] == focus and r['mode'] == MODES[0] and r['ok']
                and r['domains'] in ('historical', 'reserved') and r['label'].startswith('frozen winner')]
    if headline:
        lines += ['## Paired comparisons for the frozen accuracy winner', '',
                  'Negative values favor the V5 winner. CI is the paired 95% interval.', '',
                  '| Reference | Split | Metric | Relative change | CI |',
                  '|---|---|---|---:|---:|']
        for r in headline:
            lo, hi = r['ci95']
            lines.append(f"| {r['right']} | {r['domains']} | {r['metric']} | {r['point']:+.1%} | [{lo:+.1%}, {hi:+.1%}] |")
        lines.append('')
    for mode in MODES:
        lines += [f'## {mode}', '',
                  'Raw AbsRel averaged over each domain. N/A indicates unsupported camera mode or calibration.',
                  '', '| Model | NYU | DIODE indoor | DIODE outdoor | iBims-1 | ETH3D | Scope |',
                  '|---|---:|---:|---:|---:|---:|---|']
        for name, modes in final.items():
            domains = modes.get(mode, {})
            values = []
            for d in (*HISTORICAL_DOMAINS, *NOVEL_DOMAINS):
                row = domains.get(d, {})
                status = row.get('status', 'missing')
                values.append(f'{row["abs_rel"]:.5f}' if status == 'ok' else
                              'N/A' if status == 'not_applicable' else status)
            scope = 'Frozen' if name in selection['roster'] else 'Retrospective'
            lines.append('| ' + ' | '.join([name, *values, scope]) + ' |')
        lines.append('')
    timing = info['timing']
    lines += ['', '## Campaign accounting', '',
              f'The scheduler ran for {timing["wall_hours"]:.2f} wall-clock hours and recorded '
              f'{timing["worker_gpu_hours_total"]:.2f} worker GPU-hours. '
              f'Logged training totals include {timing["optimizer_steps_added"]:,} optimizer updates '
              f'and {timing["images_added"]:,} training image draws after subtracting inherited continuation exposure.',
              '', '## Evidence files', '',
              '- accuracy.csv contains every evaluated model, camera mode, resolution, metric, and coverage count.',
              '- paired_comparisons.csv contains raw and median-aligned contrasts and reasons for unavailable comparisons.',
              '- image_failures.csv identifies source images, original failures, retry exceptions, and invalid pixel counts.',
              '- training_and_selection.json and training_curves.csv contain optimizer, validation, and checkpoint evidence.']
    write_text(out / 'REPORT.md', '\n'.join(lines) + '\n')
    return int(bool(counts.get('missing') or counts.get('incomplete') or absent))


def main(argc: int, *argv: str) -> int:
    paths = Paths()
    out = paths.runs / '_v5_recovery'
    state, saved, frozen = evidence(paths)
    item = read(out / 'catalog.json')
    return report(paths, out, state, saved, frozen, item['entries'], item['unavailable'])


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
