"""Refresh the campaign's matched scoreboard and ranking."""

from collections import defaultdict
import csv
import json
import re

import numpy as np

from .run import HERE, RUNS, save

FIELDS = ('raw_absrel', 'aligned_absrel', 'delta1', 'log_bias')
BASELINES = {'H08': ('base_B', 'base_L', 'real_only'),
             'H13': ('known_K', 'baseline'), 'H14': ('known_K', 'baseline'),
             'H17': ('ordinary',), 'H18': ('known_K', 'baseline'),
             'H22': ('known_K', 'baseline'), 'H23': ('ordinary', 'frozen'),
             'H27': ('ordinary', 'frozen', 'frozen_576'),
             'H29': ('ordinary', 'paired', 'frozen'),
             'H31': ('ordinary', 'paired', 'frozen', 'frozen_576'),
             'H32': ('baseline', 'center_fixed', 'known_focal'),
             'H33': ('baseline', 'center_fixed', 'known_focal'),
             'H35': ('baseline_native_geometry', 'scalar_native_geometry'),
             'H36': ('baseline', 'frozen_576', 'scalar_metric'),
             'H37': ('equal_reference', 'high_pass'),
             'H38': ('equal_reference', 'high_pass', 'expected_loss'),
             'H39': ('baseline', 'known_focal'),
             'H40': ('baseline', 'known_focal', 'known_full_z'),
             'H41': ('baseline', 'frozen_576', 'scalar_metric'),
             'H43': ('frozen', 'global', 'votes'),
             'H44': ('baseline', 'higher_token_reference', 'known_focal'),
             'H45': ('frozen', 'frozen_576', 'global', 'votes'),
             'H46': ('equal_reference', 'high_pass'),
             'H49': ('baseline', 'frozen_1152', 'ray_metric'),
             'H51': ('frozen', 'log_fit', 'raw_fit'),
             'H52': ('frozen', 'frozen_576', 'log_fit', 'raw_fit'),
             'H53': ('baseline', 'known_focal', 'higher_token_reference', 'frozen_576'),
             'H54': ('equal', 'large', 'depth_coarse'),
             'H55': ('frozen', 'frozen_576', 'H43_global', 'H51_log_fit'),
             'H56': ('baseline', 'supplied_focal', 'oracle_scale'),
             'H57': ('frozen', 'log_fit'),
             'H59': ('frozen', 'scale', 'affine'),
             'H60': ('frozen', 'frozen_576', 'scale', 'affine', 'H51_raw_paired'),
             'H61': ('baseline', 'known_K', 'only_metric_response'),
             'H62': ('baseline', 'L2376', 'B576', 'known_focal'),
             'H64': ('frozen', 'dense_raw', 'dense_shape'),
             'H65': ('frozen', 'frozen_576', 'dense_raw', 'dense_shape', 'H59_scale'),
             'H66': ('baseline', 'L2376', 'B576'),
             'H68': ('baseline', 'transfer', 'half', 'constant')}


def frames(path):
    with path.open(newline='') as file:
        yield from csv.DictReader(file)


def measured_queue_span(stage, status):
    log=RUNS/f'{stage}.queue.log'
    if not log.is_file():
        return None
    matching=re.findall(rf'^{stage} attempt 1 at ([0-9.]+)$',log.read_text(),flags=re.MULTILINE)
    starts=[float(x) for x in matching if float(x)<=status['epoch_s']]
    return status['epoch_s']-max(starts) if starts else None


def camera_scores(stage, path):
    rows = list(frames(path))
    if not rows or 'focal_error' not in rows[0]:
        return []
    grouped_errors=defaultdict(list)
    for row in rows:
        centre=row.get('center_error') or row.get('centre_error') or None
        errors=(float(row['focal_error']),np.nan if centre is None else float(centre))
        grouped_errors[row['split'],row['arm'],row['family'],row['group']].append(errors)
    panel=defaultdict(list)
    for (split,arm,family,_), errors in grouped_errors.items():
        panel[split,arm,family].append(np.mean(errors,axis=0))
    return [dict(stage=stage,split=split,arm=arm,family=family,groups=len(values),
                 log_focal_mae=float(np.mean(values,axis=0)[0]),
                 centre_mae=None if np.isnan(values[0][1]) else float(np.mean(values,axis=0)[1]))
            for (split,arm,family),values in sorted(panel.items())]


def grouped(rows):
    levels = defaultdict(list)
    for row in rows:
        key = (row['split'].split('-')[0], row['arm'], row['family'], row['group'], row['id'])
        levels[key].append([float(row[k]) for k in FIELDS])
    group = defaultdict(list)
    for (split, arm, family, scene, _), v in levels.items():
        group[split, arm, family, scene].append(np.mean(v, axis=0))
    return {key: np.mean(v, axis=0) for key, v in group.items()}


def interval(values):
    rng = np.random.default_rng(7555)
    boot = []
    for ds in sorted(values):
        x = np.stack(values[ds])
        boot.append(x[rng.integers(0,len(x),size=(3000,len(x)))].mean(axis=1))
    return np.quantile(np.mean(boot,axis=0),[.025,.975],axis=0)


def stage_scores(stage, path):
    group = grouped(frames(path))
    out = []
    for split,arm in sorted({(s,a) for s,a,f,g in group}):
        partition = defaultdict(list)
        for (s,a,f,g), value in group.items():
            if (split,arm) == (s,a):
                partition[f].append(value)
        metrics = dict(zip(FIELDS,np.mean([np.mean(v,axis=0) for v in partition.values()],axis=0).tolist()))
        result = dict(stage=stage,split=split,arm=arm,groups=sum(len(v) for v in partition.values()),**metrics)
        for base in BASELINES.get(stage,('baseline',)):
            pairing = defaultdict(list)
            for (s,a,f,g),v in group.items():
                if (split,arm)==(s,a) and (s,base,f,g) in group:
                    pairing[f].append(v-group[s,base,f,g])
            if pairing:
                lo,hi = interval(pairing)
                result['vs_'+base] = dict(raw_lo=float(lo[0]),raw_hi=float(hi[0]),
                                          aligned_lo=float(lo[1]),aligned_hi=float(hi[1]))
        out.append(result)
    return out


def rank(rows):
    idx = {(r['stage'],r['split'],r['arm']):r for r in rows}
    report = []
    for (stage,split,action),row in idx.items():
        baselines = BASELINES.get(stage,('baseline',))
        if split != 'family' or action in baselines:
            continue
        refs = [b for b in baselines if b != 'base_L']
        if any('vs_'+base not in row for base in refs):
            continue
        base = refs[0]
        ref = idx[stage,'family',base]
        rollback = idx.get((stage,'external',action))
        if rollback is None:
            continue
        ext_ref = idx[stage,'external',base]
        delta = row['raw_absrel']-ref['raw_absrel']
        ext = rollback['raw_absrel']-ext_ref['raw_absrel']
        accepted = (all(row['vs_'+b]['raw_hi'] < 0 for b in refs) and ext < 0
                    and row['aligned_absrel'] <= ref['aligned_absrel']+.0005)
        report.append(dict(stage=stage,arm=action,family_raw_delta=delta,external_raw_delta=ext,
                           status='validation_candidate' if accepted else 'screen_only'))
    return sorted(report,key=lambda v:(v['status']!='validation_candidate',v['family_raw_delta']))


def decoder_ranking(rows):
    index = {(m['stage'], m['split'], m['arm']): m for m in rows}
    trials = (
        ('H23', ('real_development',), ('paired',), ('ordinary', 'frozen')),
        ('H29', ('real_native', 'real_rotated'), ('paired', 'failure_driven'), ('ordinary', 'frozen')),
        ('H43', ('real_development','near_render'), ('votes','counterfactual'), ('global','frozen')),
        ('H51', ('real_development',), ('raw_fit','raw_conservative','raw_paired'), ('log_fit','frozen')),
        ('H54', ('legacy_development','archive_development'),
         ('cls_transfer','latent_coarse','latent_cls'), ('equal','large','depth_coarse')),
        ('H59', ('real_development_native','real_development_crop'),
         ('camera_metric','camera_joint'), ('scale','affine','frozen')),
        ('H64', ('real_development_native','real_development_stress'),
         ('failure_driven',), ('dense_raw','dense_shape','frozen')),
        ('H68', ('family_disjoint','group_disjoint'),
         ('cue_gate','conservative'), ('baseline','transfer','half','constant')),
    )
    ranking = []
    for stage, splits, arms, refs in trials:
        for arm in arms:
            comparisons = []
            for split in splits:
                row = index.get((stage, split, arm))
                if row is None:
                    continue
                for ref in refs:
                    baseline = index[(stage, split, ref)]
                    comparisons.append(dict(split=split, reference=ref, **row['vs_'+ref],
                                            raw_change=row['raw_absrel']-baseline['raw_absrel'],
                                            aligned_change=row['aligned_absrel']-baseline['aligned_absrel']))
            if comparisons:
                robust = all(c['raw_hi'] < 0 and c['aligned_change'] <= .0005 for c in comparisons)
                ranking.append(dict(stage=stage, arm=arm, comparisons=comparisons,
                                    status='development_candidate' if robust else 'screen_only'))
    return sorted(ranking, key=lambda r: (r['status'] != 'development_candidate',
                                           max(c['raw_change'] for c in r['comparisons'])))


def render_scores(directory):
    path = directory/'per_render.csv'
    granular = path.is_file()
    if not granular:
        path = directory/'per_cell.csv'
    if not path.is_file():
        return {}
    raw = list(frames(path))
    keys = [key for key in ('raw','aligned','delta1','warp_rate','worst_quartile') if key in raw[0]]
    entries = defaultdict(list)
    for row in raw:
        entries[row['arm'],row['cell'],row.get('scene','cell')].append([float(row[k]) for k in keys])
    estimates = {k:np.mean(v,axis=0) for k,v in entries.items()}
    measures = {}
    for arm in sorted({row['arm'] for row in raw}):
        cell = defaultdict(list)
        for (model, name, _), value in estimates.items():
            if arm == model:
                cell[name].append(value)
        by_cell = {k:np.mean(v,axis=0) for k,v in cell.items()}
        measures[arm] = {'combined':dict(zip(keys,np.mean(list(by_cell.values()),axis=0).tolist())),
                         'cells':{k:dict(zip(keys,v.tolist())) for k,v in by_cell.items()}}
        if granular:
            names = {row['arm'] for row in raw}
            comp = next((name for name in ('uniform','ordinary','baseline') if name in names),None)
            diff = defaultdict(list)
            for (model,name,idx),value in estimates.items():
                if model == arm and (comp,name,idx) in estimates:
                    diff[name].append(value-estimates[comp,name,idx])
            if diff:
                lo,hi = interval(diff)
                measures[arm][f'vs_{comp}'] = {
                    k:[float(a),float(b)] for k,a,b in zip(keys,lo,hi)}
    return measures


def checkpoints_overview(table, statuses):
    index = {(row['stage'],row['split'],row['arm']):row for row in table}
    comparisons = (
        ('H61','DrivingStereoNew_full_true_label','Frozen gate with supplied focal on the two new DrivingStereo routes',
         'known_K','factorized_gate'),
        ('H62','DrivingStereoNew','RGB-only metric focal transfer on the two new DrivingStereo routes',
         'L2376','B576_metric'),
        ('H62','TransCG','RGB-only metric focal transfer on TransCG','baseline','B576_metric'),
        ('H64','real_development_native','Failure-driven dense training on native development views',
         'dense_shape','failure_driven'),
        ('H64','real_development_stress','Failure-driven dense training on transformed development views',
         'dense_shape','failure_driven'),
        ('H65','DrivingStereoNew','Failure-driven dense training on the two new DrivingStereo routes',
         'frozen_576','failure_driven'),
        ('H65','TransCG_material_matched','Failure-driven dense training on depth-matched TransCG material pixels',
         'frozen_576','failure_driven'),
        ('H68','family_disjoint','Focal reliability on development families held out of fitting',
         'constant','cue_gate'),
        ('H68','group_disjoint','Focal reliability on development groups held out of fitting',
         'constant','cue_gate'),
    )
    lines = []
    for stage,split,label,first,second in comparisons:
        a,b = (index.get((stage,split,arm)) for arm in (first,second))
        if a is None or b is None:
            continue
        folder = statuses[stage][0].parent.relative_to(HERE)
        lines.append(f'- {label} changed from {a["raw_absrel"]:.5f} to {b["raw_absrel"]:.5f} raw AbsRel across '
                     f'{b["groups"]} groups. [Paired frame results]({folder}/per_frame.csv).')
    if 'H66' in statuses:
        folder = statuses['H66'][0].parent
        timing = json.loads((folder/'measurements.json').read_text())['timing']
        med = {r['arm']:r for r in timing if r['split']=='DrivingStereoNew'}
        a,b = med['L2376'],med['B576_metric']
        lines.append(f'- On the new road views, median MPS time changed from {1000*a["p50_s"]:.1f} ms to '
                     f'{1000*b["p50_s"]:.1f} ms with metric focal transfer. '
                     f'[Timing and numerical agreement]({folder.relative_to(HERE)}/measurements.json).')
    return lines


def main(argc: int,*argv: str)->int:
    statuses = {}
    table = []
    renders = {}
    optics = []
    for m in sorted(RUNS.glob('H*/done.json'),key=lambda p:p.stat().st_mtime):
        record = json.loads(m.read_text())
        statuses[record['stage']] = (m,record)
    for stage,(path,_) in sorted(statuses.items()):
        csv_path = path.with_name('per_frame.csv')
        if stage == 'H23' and not csv_path.exists():
            from .next.report_decoder import summarize

            summarize(path.parent)
        if stage == 'H29' and not path.with_name('rotation_curves.png').exists():
            from .next.report_decoder import rotation_curves

            rotation_curves(path.parent)
        if stage == 'H35' and not path.with_name('camera_curves.png').exists():
            from .next.report_decoder import camera_curves

            camera_curves(path.parent)
        if stage == 'H43' and not path.with_name('scale_curves.png').exists():
            from .next.report_decoder import scale_curves

            scale_curves(path.parent)
        if stage in ('H51','H59','H64') and not path.with_name('metric_curves.png').exists():
            from .next.report_decoder import metric_curves

            metric_curves(path.parent,stage)
        if stage=='H64' and not path.with_name('curriculum_curves.png').exists():
            from .next.report_decoder import difficulty_curves

            difficulty_curves(path.parent)
        if stage=='H62' and not path.with_name('route_tradeoff.png').exists():
            from .next.report_decoder import route_tradeoff

            route_tradeoff(path.parent)
        if csv_path.exists():
            table.extend(stage_scores(stage,csv_path))
            if stage in ('H35','H36','H39','H41','H44','H53','H59','H60','H62'):
                optics.extend(camera_scores(stage,csv_path))
        statistics = render_scores(path.parent)
        if statistics:
            renders[stage] = statistics
    ranking = rank(table)
    decoder = decoder_ranking(table)
    spans={stage:measured_queue_span(stage,status) for stage,(_,status) in statuses.items()}
    save(RUNS/'summary.json',dict(stages={s:v for s,(_,v) in statuses.items()},results=table,ranking=ranking,
                                  synthetic=renders, decoder_development_ranking=decoder, optics=optics,
                                  queue_wall_s=spans))
    keys = ['stage','split','arm','groups']+list(FIELDS)
    with (HERE/'results.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(table)
    lines = ['# Automated campaign scoreboard','','Completed stages use the fixed paired splits. Intervals are in runs/summary.json.','']
    headline = checkpoints_overview(table,statuses)
    if headline:
        lines += ['## Recent paired results','',*headline,'','## Completed stages','']
    for stage,(path,status) in sorted(statuses.items()):
        span=spans[stage]
        runtime=f' Last queue span {span:.1f}s.' if span is not None else ''
        lines.append(f'- **{stage}** completed.{runtime} [{path.parent.name}]({path.relative_to(HERE)}).')
    candidates = [r for r in ranking if r['status']=='validation_candidate']
    lines += ['','## Development ranking','']
    if not candidates:
        lines.append('No real-data arm cleared the fixed family and external replay screen.')
    for r in candidates:
        lines.append(f'- {r["stage"]} {r["arm"]} — raw AbsRel change {r["family_raw_delta"]:+.5f} on family holdout and {r["external_raw_delta"]:+.5f} on external replay.')
    for r in decoder:
        lines.append(f'- {r["stage"]} {r["arm"]} — {r["status"].replace("_"," ")} based on internal development scenes.')
    (HERE/'MEASURED_STATUS.md').write_text('\n'.join(lines)+'\n')
    return 0


if __name__ == '__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
