"""Consolidate saved measurements without executing models."""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'benchmarks/raw'
OUT = ROOT / 'benchmarks/consolidated'
PROJECT = ROOT.parent
SOURCE = ROOT / 'cloud/source'
sys.path.insert(0, str(SOURCE if SOURCE.is_dir() else PROJECT))

from depthModelMax.v4.integrity import paired_manifest
from depthModelMax.v5.config import digest
from depthModelMax.v5.statistics import canonical, paired


CAMPAIGNS = {
    '_v5_followup_20261213': 'V5 calibration follow-up',
    '_v5_followup_vitl_fullwindow': 'V5 adaptation follow-up',
}
DATASETS = {
    'nyu': 'NYU Depth V2', 'diode_indoor': 'DIODE indoor', 'diode_outdoor': 'DIODE outdoor',
    'ibims': 'iBims-1', 'eth3d': 'ETH3D', 'hammer': 'HAMMER', 'ddad': 'DDAD',
    'kitti': 'KITTI', 'gso': 'GSO',
}
MODELS = {'A0': 'MoGe-2 ViT-B', 'A.vitb': 'MoGe-2 ViT-B', 'moge2_vitb_normal': 'MoGe-2 ViT-B',
          'A.vitl': 'MoGe-2 ViT-L', 'moge2_vitl_normal': 'MoGe-2 ViT-L', 'V4-A1': 'V4 A1', 'A1': 'V4 A1',
          'moge3_vitl': 'MoGe-3 ViT-L', 'moge3_vitg': 'MoGe-3 ViT-G',
          'unidepth_v2_vitl14': 'UniDepthV2 ViT-L', 'metric3d_v2_vit_large': 'Metric3D v2 ViT-L',
          'da3_metric_large': 'DA3 Metric Large', 'vitl.decoder.w0411': 'V5 decoder',
          'V5-calibration-reference': 'V5 calibration reference'}
PAIR_METRICS = ('abs_rel', 'aligned_abs_rel', 'rmse', 'd1')


def read(file, fallback=None):
    return json.loads(file.read_text()) if file.is_file() else fallback


def csv_rows(file):
    if file.is_file():
        with file.open(newline='') as stream:
            yield from csv.DictReader(stream)


def table(file, rows):
    rows = list(rows)
    cols = list(dict.fromkeys(k for row in rows for k in row))
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=cols, restval='')
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                          for key, value in row.items()} for row in rows)
    temporary.replace(file)


def dataset(domain):
    normalized = domain.removesuffix('_reserved').removesuffix('_test').removesuffix('_final')
    normalized = {'nyu/test': 'nyu', 'diode/val_indoor': 'diode_indoor', 'diode/val_outdoor': 'diode_outdoor'}.get(normalized, normalized)
    return DATASETS.get(normalized, normalized)


def source(path):
    return str(path.relative_to(ROOT))


def number(x):
    if x in (None, ''):
        return None
    return float(x)


def row(campaign, model, domain, split, mode, c, src, protocol, status=None):
    scale = 'archive units only' if dataset(domain) == 'GSO' else 'metric'
    records = c.get('per_image', [])
    values = [image['log_scale'] for image in records if 'log_scale' in image]
    recorded_bias = number(c.get('scale_bias'))
    bias = recorded_bias if recorded_bias is not None else math.expm1(mean(values)) if values else None
    coverage = c.get('coverage', {})
    metrics = {k: number(c.get(k)) for k in ('abs_rel', 'rmse', 'd1', 'aligned_abs_rel')}
    return dict(campaign=campaign, checkpoint_id=model, model=MODELS.get(model, model), dataset=dataset(domain),
                source_domain=domain, split=split, mode=mode, protocol=protocol, depth_units=scale,
                status=status or c.get('status', 'ok'), reason=c.get('reason'),
                expected=c.get('expected', coverage.get('expected')), scored=c.get('images', c.get('scored')),
                metric_absrel=metrics['abs_rel'] if scale == 'metric' else None,
                rmse_m=metrics['rmse'] if scale == 'metric' else None,
                metric_delta1=metrics['d1'] if scale == 'metric' else None,
                aligned_absrel=metrics['aligned_abs_rel'], metric_scale_bias=bias if scale == 'metric' else None,
                archive_raw_absrel=metrics['abs_rel'] if scale != 'metric' else None,
                archive_raw_rmse=metrics['rmse'] if scale != 'metric' else None,
                archive_raw_delta1=metrics['d1'] if scale != 'metric' else None,
                archive_scale_bias=bias if scale != 'metric' else None,
                median_prediction_to_gt_scale=math.exp(median(values)) if values else None,
                archive_sha256=c.get('identity', {}).get('archive_sha256'),
                depth_range=c.get('depth_range_m'), record_source=src)


def profile(campaign, model, mode, c, src, device=None, scope='common evaluation profile'):
    samples = c.get('latency_ms_samples') or c.get('times_ms') or []
    sec = mean(samples) / 1000 if samples else None
    latency = c.get('latency_ms_median')
    return dict(campaign=campaign, checkpoint_id=model, model=MODELS.get(model, model), mode=mode,
                profile_scope=scope, latency_ms_median=latency, latency_ms_p90=c.get('latency_ms_p90'),
                throughput_samples_per_s=(1 / sec if sec and c.get('batch', 1) == 1 else None),
                reciprocal_median_fps=(1000 / latency if latency and c.get('batch', 1) == 1 else None),
                parameters=c.get('parameters'), peak_vram_gib=c.get('peak_vram_gib', c.get('peak_inference_gib')),
                input_hw=c.get('input_hw'), internal_hw=c.get('internal_hw'),
                gpu=c.get('gpu', device), gpu_uuid=c.get('gpu_uuid'), status=c.get('status', 'ok'),
                reason=c.get('reason'), record_source=src)


def v3(accuracy, speed):
    for file in sorted(RAW.glob('v3_*/eval/official_eval.json')):
        data = read(file)
        name = file.parents[1].name
        for domain, c in data['splits'].items():
            for protocol, metrics in (('native GT range', c.get('metric_native')), ('ZoeDepth range', c.get('metric_zoedepth'))):
                if not metrics:
                    continue
                aligned = (c.get('scale_aligned_DIAGNOSTIC_ONLY') or {}).get('abs_rel') if protocol == 'native GT range' else None
                accuracy.append(row('V3', name, domain, 'official test', 'native/unknown',
                                    {**metrics, 'aligned_abs_rel': aligned, 'scale_bias': c.get('scale_bias') if aligned is not None else None},
                                    source(file), 'V3 official / ' + protocol))
            speed.append(profile('V3', name, 'native/unknown', c, source(file), scope=f'per-domain timing / {domain}'))


def v3_training(jobs):
    for status in sorted(RAW.glob('v3_*/status.json')):
        result = read(status, {})
        state = read(status.with_name('run_state.json'), {})
        devices = state.get('gpu_ids')
        jobs.append(dict(campaign='V3', candidate=status.parent.name, status=state.get('state', result.get('state')),
                         optimizer_steps=result.get('step'), best_step=result.get('best', {}).get('step')
                         if isinstance(result.get('best'), dict) else None, elapsed_wall_hours=result.get('elapsed_h'),
                         devices=devices, gpu_hours_note='actual worker GPU-hours unavailable in this receipt',
                         source=source(status)))


def v4(accuracy, speed, jobs):
    for file in sorted((RAW / '_v4/jobs').glob('*/result.json')):
        result = read(file)
        task, _, name = file.parent.name.partition('_')
        if task == 'train':
            jobs.append(dict(campaign='V4', candidate=name, status=result.get('status'), gpu_hours=gpu_hours(result),
                             optimizer_steps=result.get('step'), best_step=result.get('best_step'), source=source(file)))
        for mode, value in result.get('evals', {}).items():
            sets = value.get('sets', [])
            for key, cell in (sets.items() if isinstance(sets, dict) else enumerate(sets)):
                domain = cell.get('identity', {}).get('name', str(key))
                split = 'official test' if task == 'test' else 'development'
                item = row('V4', name, domain, split, mode, cell, source(file), 'V4 cache / native GT range')
                accuracy.append(item)
                if any(cell.get(k) is not None for k in ('abs_rel_zoe_cap', 'rmse_zoe_cap', 'd1_zoe_cap')):
                    zoe = {k: cell.get(k + '_zoe_cap') for k in ('abs_rel', 'rmse', 'd1')}
                    accuracy.append(row('V4', name, domain, split, mode, {**cell, **zoe, 'aligned_abs_rel': None, 'scale_bias': None},
                                        source(file), 'V4 cache / ZoeDepth range'))
        if isinstance(result.get('profile'), dict):
            speed.append(profile('V4', name, 'job profile', result['profile'], source(file), result.get('gpu'),
                                 scope=f'{task} job profile / see original timing settings'))


def archived_v5(accuracy, speed, jobs):
    base = RAW / '_v5_recovery'
    f = base / 'accuracy.csv'
    if not f.is_file():
        f = PROJECT / 'reports/v5_recovery/accuracy.csv'
    for c in csv_rows(f):
        src = 'Lambda original V5 recovery accuracy.csv'
        item = row('Original V5', c['model'], c['domain'], c['role'], c['mode'], c, src, 'Original V5 frozen cache or archive')
        item['origin_in_campaign'] = c.get('source')
        item['roster_scope'] = c.get('scope')
        accuracy.append(item)
    for file in sorted((RAW / '_v5/jobs/profile_final').glob('*.json')):
        if file.stem in ('result', 'job') or file.stem.startswith('launch-'):
            continue
        result = read(file)
        for mode, p in result.get('profiles', {}).items():
            if isinstance(p, dict):
                speed.append(profile('Original V5', file.stem, mode, p, source(file), result.get('gpu')))
    for c in csv_rows(base / 'training.csv'):
        jobs.append({'campaign': 'Original V5', **c})


def gpu_hours(row):
    return row.get('gpu_seconds') / 3600 if isinstance(row.get('gpu_seconds'), (int, float)) else None


def followups(accuracy, speed, jobs):
    cells = {}
    protocol_by_campaign = {}
    for folder, campaign in CAMPAIGNS.items():
        base = RAW / folder
        frozen, protocol = read(base / 'selection.json'), read(base / 'protocol.json')
        if not frozen or not protocol:
            continue
        assert digest(frozen['selection']) == frozen['digest'], base
        assert digest(protocol['plan']) == protocol['digest'], base
        protocol_by_campaign[campaign] = protocol
        for file in sorted((base / 'final').glob('*/*/*.json')):
            name, mode, domain = file.parents[1].name, file.parent.name, file.stem
            envelope = read(file)
            assert envelope['selection'] == frozen['digest'] and envelope['entry'] == frozen['selection']['roster'][name], file
            c = envelope['cell']
            cells[campaign, name, mode, domain] = c
            data = protocol['plan']['final'][domain]
            if c.get('status') == 'ok':
                assert c['identity']['archive_sha256'] == data['archive']['sha256'], file
            accuracy.append(row(campaign, name, domain, 'reserved final', f'common/{mode}', c, source(file),
                                f'Frozen follow-up archive / {domain}'))
        for file in sorted((base / 'profiles').glob('*.json')):
            item = read(file)
            assert item['selection'] == frozen['digest'], file
            for mode, p in item['profiles'].items():
                speed.append(profile(campaign, file.stem, f'common/{mode}', p, source(file), item.get('gpu')))
        for area in ('pilots', 'sustained'):
            for file in sorted((base / area).glob('*/result.json')):
                result = read(file)
                jobs.append(dict(campaign=campaign, candidate=file.parent.name, status=result.get('termination'),
                                 gpu_hours=gpu_hours(result), optimizer_steps=result.get('new_optimizer_steps'),
                                 best_step=result.get('selected_step'), source=source(file)))
    return cells, protocol_by_campaign


def archived_pairs(cells):
    rows = []
    groups = sorted({(campaign, mode, domain) for campaign, _, mode, domain in cells})
    comparisons = [('V4-A1', n) for n in ('A.vitb', 'A.vitl', 'moge3_vitl', 'moge3_vitg', 'da3_metric_large',
                                          'unidepth_v2_vitl14', 'metric3d_v2_vit_large')]
    comparisons += [('vitl.decoder.w0411', n) for n in ('A.vitl', 'V5-calibration-reference', 'V4-A1')]
    for campaign, mode, domain in groups:
        for candidate, reference in comparisons:
            a = cells.get((campaign, candidate, mode, domain))
            b = cells.get((campaign, reference, mode, domain))
            for metric in PAIR_METRICS:
                if not a or not b:
                    result = dict(ok=False, why='matched saved receipt unavailable')
                elif a.get('status') == 'not_applicable' or b.get('status') == 'not_applicable':
                    result = dict(ok=False, why='official adapter camera mode inapplicable')
                else:
                    result = paired({domain: a}, {domain: b}, (domain,), metric=metric)
                    if result.get('why') == f'{domain}: insufficient independently grouped scenes':
                        check = paired_manifest(canonical(a), canonical(b), metric)
                        if check['ok'] and b.get(metric, 0) > 0:
                            result.update(point=a[metric] / b[metric] - 1, matched_images=len(check['ids']))
                rows.append(dict(campaign=campaign, mode=f'common/{mode}', dataset=dataset(domain), candidate=candidate,
                                 reference=reference, metric=metric, a=a.get(metric) if a else None, b=b.get(metric) if b else None,
                                 interpretation='archive-scale only' if dataset(domain) == 'GSO' and metric != 'aligned_abs_rel' else metric,
                                 **{k: v for k, v in result.items() if k != 'metric'}))
    return rows


def legacy_v4_pairs():
    import numpy as np

    rows = []
    for task in ('eval', 'test'):
        files = [RAW / f'_v4/jobs/{task}_{name}/per_image.json' for name in ('A1', 'A0')]
        a, b = (read(file, {}) for file in files)
        for domain in sorted(set(a) | set(b)):
            for metric in PAIR_METRICS:
                check = paired_manifest(a.get(domain, {}), b.get(domain, {}), metric)
                result = dict(ok=check['ok'], why=check.get('why'))
                if check['ok']:
                    ids, ca, cb = check['ids'], check['a'], check['b']
                    scenes, clusters = np.unique([ca[i]['scene'] for i in ids], return_inverse=True)
                    sums = [np.bincount(clusters, weights=[c[i][metric] for i in ids]) for c in (ca, cb)]
                    totals = [sum(s) / len(ids) for s in sums]
                    result.update(a=totals[0], b=totals[1], point=totals[0] / totals[1] - 1,
                                  matched_images=len(ids), scenes=len(scenes))
                    if len(scenes) > 1:
                        draw = np.random.default_rng(2026).integers(len(scenes), size=(4000, len(scenes)))
                        deltas = sums[0][draw].sum(1) / sums[1][draw].sum(1) - 1
                        result['ci95'] = np.quantile(deltas, [0.025, 0.975]).tolist()
                    else:
                        result['why'] = 'paired point available; no confidence interval for one scene cluster'
                rows.append(dict(campaign=f'V4 {task}', mode='common/unknown', dataset=dataset(domain),
                                 candidate='V4-A1', reference='A.vitb', metric=metric, **result))
    return rows


def original_v5_pairs():
    base = RAW / '_v5_recovery'
    identity = read(base / 'identity.json', {})
    if not identity.get('selection'):
        return []
    rows = []
    receipts = base / 'measurements'
    roster = ('A.vitb', 'A.vitl', 'moge3_vitl', 'moge3_vitg', 'da3_metric_large',
              'unidepth_v2_vitl14', 'metric3d_v2_vit_large')
    for file in sorted((receipts / 'V4-A1').glob('*/*/*.json')):
        role, mode, domain = file.parts[-3], file.parent.name, file.stem
        a = read(file)
        for name in roster:
            b = read(receipts / name / role / mode / file.name, {})
            for metric in PAIR_METRICS:
                left, right = a.get('cell', {}), b.get('cell', {})
                if role != 'development' and any(r.get('selection') != identity['selection'] for r in (a, b)):
                    outcome = {'ok': False, 'why': 'matched frozen original V5 receipt unavailable'}
                elif not b:
                    outcome = {'ok': False, 'why': 'saved receipt unavailable'}
                elif any(c.get('status') == 'not_applicable' for c in (left, right)):
                    outcome = {'ok': False, 'why': 'official adapter camera mode inapplicable'}
                else:
                    outcome = paired({domain: left}, {domain: right}, (domain,), metric=metric)
                rows.append(dict(campaign='Original V5', split=role, mode=mode.replace('-', '/'), dataset=dataset(domain),
                                 candidate='V4-A1', reference=name, metric=metric,
                                 a=left.get(metric), b=right.get(metric), source=source(file),
                                 **{key: value for key, value in outcome.items() if key != 'metric'}))
    return rows


def totals():
    rows = []
    campaign = read(RAW / '_v4/campaign.json', {})
    v4_train = [read(file) for file in (RAW / '_v4/jobs').glob('train_*/result.json')]
    if campaign:
        rows.append(dict(campaign='V4', wall_hours=(campaign['finished'] - campaign['started_ts']) / 3600
                         if type(campaign.get('finished')) in (int, float) and campaign.get('started_ts') else None,
                         training_gpu_hours=sum(gpu_hours(row) or 0 for row in v4_train),
                         optimizer_steps=sum(row.get('step') or 0 for row in v4_train),
                         note='sum of available training worker receipts; failed bootstrap/preflight time excluded',
                         source='_v4/campaign.json and jobs/train_*/result.json'))
    old = read(RAW / '_v5_recovery/training_and_selection.json', {}).get('timing', {})
    if old:
        hours = old['worker_gpu_hours_by_kind']
        rows.append(dict(campaign='Original V5', wall_hours=old['wall_hours'],
                         worker_gpu_hours=old['worker_gpu_hours_total'], training_gpu_hours=hours.get('train'),
                         optimizer_steps=old['optimizer_steps_added'], source='_v5_recovery/training_and_selection.json'))
    for folder, campaign in CAMPAIGNS.items():
        path = RAW / folder / 'summary.json'
        s = read(path, {})
        if s:
            rows.append(dict(campaign=campaign, wall_hours=s['total_wall_hours'], worker_gpu_hours=s['total_worker_gpu_hours'],
                             training_gpu_hours=sum(w['gpu_seconds'] for w in s['workers']
                                                    if w['kind'] in ('adapt', 'pilot', 'sustain')) / 3600,
                             optimizer_steps=s['optimizer_steps'], source=source(path)))
    return rows


def all_attempts():
    for folder, title in (('_v4', 'V4'), ('_v5', 'Original V5')):
        file = RAW / folder / 'campaign.json'
        data = read(file, {})
        for name, job in data.get('jobs', {}).items():
            if isinstance(job, dict):
                yield dict(campaign=title, job=name, kind=job.get('kind'), status=job.get('status', job.get('state')),
                           note=job.get('note', job.get('reason')), attempts=job.get('attempts'), record_source=source(file))
    for folder, title in CAMPAIGNS.items():
        for file in sorted((RAW / folder / 'attempts').glob('*.json')):
            job = read(file, {})
            yield dict(campaign=title, job=file.stem, status='succeeded' if job.get('succeeded') else 'no success receipt',
                       attempts=job.get('runs'), record_source=source(file))


def matrix(accuracy):
    families = {'NYU Depth V2': 'Original V5', 'DIODE indoor': 'Original V5', 'DIODE outdoor': 'Original V5',
                'iBims-1': 'Original V5', 'ETH3D': 'Original V5', 'HAMMER': 'V5 calibration follow-up',
                'DDAD': 'V5 calibration follow-up', 'KITTI': 'V5 adaptation follow-up', 'GSO': 'V5 adaptation follow-up'}
    references = {'MoGe-2 ViT-B', 'MoGe-2 ViT-L', 'V4 A1', 'MoGe-3 ViT-L', 'MoGe-3 ViT-G', 'DA3 Metric Large',
                  'UniDepthV2 ViT-L', 'Metric3D v2 ViT-L', 'V5 decoder', 'V5 calibration reference'}
    for domain, campaign in families.items():
        for mode in ('common/unknown', 'common/known'):
            compatible = {r['model']: r for r in accuracy if r['dataset'] == domain and r['campaign'] == campaign
                          and r['mode'] == mode and r['split'] in ('historical', 'final', 'reserved final')}
            for name in sorted(references | compatible.keys()):
                saved = compatible.get(name)
                if saved:
                    yield saved
                else:
                    yield dict(campaign=campaign, model=name, dataset=domain, mode=mode, status='missing',
                               reason='no compatible receipt in this campaign and protocol')


def main(argc: int, *argv: str) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    accuracy, speed, jobs = [], [], []
    v3(accuracy, speed)
    v3_training(jobs)
    v4(accuracy, speed, jobs)
    archived_v5(accuracy, speed, jobs)
    cells, _ = followups(accuracy, speed, jobs)
    pairs = archived_pairs(cells) + legacy_v4_pairs() + original_v5_pairs()
    table(OUT / 'accuracy.csv', accuracy)
    table(OUT / 'inference.csv', speed)
    table(OUT / 'training_jobs.csv', jobs)
    table(OUT / 'campaign_compute.csv', totals())
    table(OUT / 'campaign_job_status.csv', all_attempts())
    table(OUT / 'benchmark_coverage_matrix.csv', matrix(accuracy))
    table(OUT / 'paired_comparisons.csv', pairs)
    failures = [x for x in csv_rows(RAW / '_v5_recovery/image_failures.csv')]
    table(OUT / 'original_v5_image_failures.csv', failures)
    receipt = dict(accuracy_rows=len(accuracy), inference_rows=len(speed), training_rows=len(jobs),
                   paired_rows=len(pairs), archived_cells=len(cells), original_v5_failed_image_rows=len(failures))
    (OUT / 'inventory.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
