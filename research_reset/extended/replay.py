"""Reproduce E001 and E002 from frozen non-locked prediction caches."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import resource
import subprocess
import time

import cv2
import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s9 import external, fresh
from research_reset.architecture_v1.s10.score import measure, write_csv
from research_reset.architecture_v1.s11.data import SCRATCH as S11, normal_from_depth
from research_reset.architecture_v1.s12.analysis.diagnostics import masked_jumps
from research_reset.architecture_v1.s12.data import read_rows
from research_reset.architecture_v1.s12.probe import HERE as S12_CODE, SCRATCH as S12, save
from research_reset.prep.net import sha256_file
from research_reset.training import compat
from research_reset.training.moge_format import normalized_intrinsics
from .reconstruct import JUMP, adjacent, positive, reconstructions


HERE = Path(__file__).resolve().parent
BOOTSTRAP_SEED = 71117
METRICS = ('abs_rel', 'aligned_abs_rel', 'rmse_m', 'edge_precision', 'edge_recall', 'edge_f1',
           'recall_at_0', 'recall_at_5', 'recall_at_10', 'tight_given_loose', 'signed_gt_jump',
           'signed_pred_jump', 'signed_jump_mae', 'jump_sign_agreement', 'normal_mae_deg',
           'normal_within_11_25', 'wide_error', 'wide_order_error', 'coverage', 'common_coverage')


def depth_file(path, sources):
    sources[str(path)] = sha256_file(path)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def dev_cases(sources, all_arms):
    selection_file = S12_CODE / 'selection.json'
    sources[str(selection_file)] = sha256_file(selection_file)
    selection = json.loads(selection_file.read_text())
    arms = selection['arms'] if all_arms else {'R158': selection['arms']['R158']}
    base = S12 / 'runs'
    predictions = {'initial': depth_file(base / 'R158' / 'pred_0000.npz', sources)}
    for arm, record in arms.items():
        predictions[arm] = depth_file(base / arm / f'pred_{record["step"]:04}.npz', sources)
    cases = [(row, root) for row, root in read_rows('R50') if row['role'] == 'dev']
    ids = {row['id'] for row, _ in cases}
    if len(cases) != 8 or any(set(values) != ids for values in predictions.values()):
        raise ValueError('Saved development rasters do not match the fixed eight scenes')
    for row, root in cases:
        sid = row['id']
        path = root / f'{sid}.npz'
        data = depth_file(path, sources)
        if sources[str(path)] != row['staged_sha256']:
            raise ValueError(f'Prepared sample digest changed: {sid}')
        case = dict(panel='s12_development', family=row['dataset'], scene=row['scene'], id=sid,
                    tokens=1728, rgb='s12_frozen_dev_rgb', regime='U', role='development')
        yield case, data['z'], data['intrinsics'], {arm: pred[sid] for arm, pred in predictions.items()}


def external_cases(sources):
    cache = S11 / 'evaluations' / 'selected' / 'external'
    predictions = {arm: depth_file(cache / name, sources) for arm, name in
                   [('initial', 'untouched_latest_3600.npz'), ('R50L11', 'R50L11_best_3600.npz')]}
    cases = external.scenes()
    if len(cases) != 12 or any(set(values) != set(cases) for values in predictions.values()):
        raise ValueError('Saved external rasters do not match the S9 diagnostic groups')
    for sid, row in cases.items():
        _, gt, (fx, fy, cx, cy) = external.load_frame(row)
        sources[str(fresh.FRESH / f'{sid}.npz') + ':z'] = row['z_sha256']
        camera = normalized_intrinsics(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]]), *gt.shape)
        case = dict(panel='s11_diagnostic', family=row['family'], scene=row['scene'], id=sid, tokens=3600,
                    rgb='common_short_384', regime='U', role='project_exposed')
        yield case, gt, camera, {arm: pred[sid] for arm, pred in predictions.items()}


def within(edge, radius):
    return cv2.dilate(edge.astype(np.uint8), np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)).astype(bool)


def edge_scores(pred, gt, valid, gt_edge, standard_f1):
    if not gt_edge.any():
        return {}
    edge = masked_jumps(pred, valid) > JUMP
    recall = {r: float(within(edge, r)[gt_edge].mean()) for r in (0, 2, 5, 10)}
    precision = float(within(gt_edge, 2)[edge].mean()) if edge.any() else 0.
    f1 = 2 * precision * recall[2] / max(precision + recall[2], 1e-9)
    if standard_f1 is not None and not np.isclose(f1, standard_f1, atol=1e-6):
        raise ValueError('Boundary scorer differs from the historical tolerance-2 protocol')
    scores = dict(gt_edges=int(gt_edge.sum()), pred_edges=int(edge.sum()), edge_precision=precision,
                  edge_recall=recall[2], edge_f1=f1, recall_at_0=recall[0], recall_at_5=recall[5],
                  recall_at_10=recall[10], tight_given_loose=recall[2] / recall[10] if recall[10] else None)
    g = adjacent(np.log(np.where(valid, gt, 1.).clip(1e-6)), valid)
    p = adjacent(np.log(np.where(valid, pred, 1.).clip(1e-6)), valid)
    reference, aligned = [], []
    for (truth, pair), (estimate, _) in zip(g, p):
        select = pair & (abs(truth) > JUMP)
        reference.append(abs(truth[select]))
        aligned.append(estimate[select] * np.sign(truth[select]))
    ref, direction = np.concatenate(reference), np.concatenate(aligned)
    if ref.size:
        scores.update(signed_gt_jump=float(ref.mean()), signed_pred_jump=float(direction.mean()),
                      signed_jump_mae=float(abs(direction - ref).mean()),
                      jump_sign_agreement=float((direction > 0).mean()))
    return scores


def score_case(case, gt, camera, predictions, treated):
    dense = case['family'] in ('ARKitScenes', 'middlebury2021')
    if any(p.shape != gt.shape for p in predictions.values()):
        raise ValueError(f'Raster mismatch: {case["id"]}')
    if treated:
        alternatives, treatment = reconstructions(predictions['initial'], predictions[treated])
        predictions.update(alternatives)
    gt_valid = positive(gt)
    native = {name: positive(p) & gt_valid for name, p in predictions.items()}
    common = np.logical_and.reduce(list(native.values()))
    gt_pixels, paired = int(gt_valid.sum()), int(common.sum())
    if paired < 10:
        raise ValueError(f'Insufficient paired support: {case["id"]}')
    gt_edge = masked_jumps(gt, common) > JUMP if dense else None
    if dense:
        gt_normal = normal_from_depth(np.where(common, gt, 0), camera).numpy()
        normal_fields = {name: normal_from_depth(np.where(common, p, 0), camera).numpy()
                         for name, p in predictions.items()}
        normal_support = common & ~within(gt_edge, 2) & np.isfinite(gt_normal).all(-1)
        for values in normal_fields.values():
            normal_support &= np.isfinite(values).all(-1)
    for name, depth in predictions.items():
        record = dict(case, arm=name, pixels=paired, gt_pixels=gt_pixels, status='ok',
                      coverage=int(native[name].sum()) / gt_pixels, common_coverage=paired / gt_pixels,
                      **measure(depth, gt, common, dense))
        if dense:
            record.update(edge_scores(depth, gt, common, gt_edge, record['edge_f1']))
            record['normal_pixels'] = int(normal_support.sum())
            if normal_support.any():
                a, b = gt_normal[normal_support], normal_fields[name][normal_support]
                cos_angle = np.sum(a*b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
                degrees = np.degrees(np.arccos(np.clip(cos_angle, -1., 1.)))
                record.update(normal_mae_deg=float(degrees.mean()),
                              normal_within_11_25=float((degrees < 11.25).mean()))
        if treated:
            record.update(student=treated, **treatment)
            if name in alternatives and treatment['overlap_pixels']:
                p0 = predictions[treated]
                shared = positive(predictions['initial']) & positive(p0)
                log_ratio = np.log(depth[shared].astype(np.float64) / p0[shared])
                record.update(log_gauge_change=float(log_ratio.mean()), changed_rms_log=float(np.linalg.norm(
                    log_ratio) / np.sqrt(log_ratio.size)))
        yield record


def summarize(rows, stage, extra_references=(), extra_metrics=(), primary_reference=None):
    groups = defaultdict(dict)
    for row in rows:
        groups[row['panel'], row['family'], row['tokens'], row['arm']][row['scene']] = row
    summary, changes = [], []
    for (panel, family, tokens, arm), entries in sorted(groups.items()):
        row = dict(panel=panel, family=family, tokens=tokens, regime='U', arm=arm, groups=len(entries),
                   pixels=sum(r['pixels'] for r in entries.values()), gt_pixels=sum(r['gt_pixels'] for r in entries.values()))
        reference = primary_reference
        if reference is None:
            reference = 'initial' if stage == 'E001' else ('R158' if panel == 's12_development' else 'R50L11')
        comparisons = {name: groups[panel, family, tokens, name]
                       for name in dict.fromkeys((reference, 'initial', *extra_references))
                       if name != arm}
        for metric in (*METRICS, *extra_metrics):
            available = {s: r[metric] for s, r in entries.items() if r.get(metric) is not None}
            if not available:
                continue
            row[metric] = float(np.mean(list(available.values())))
            row[metric + '_groups'] = len(available)
            for ref, values in comparisons.items():
                d = np.array([v - values[s][metric] for s, v in sorted(available.items())
                              if values[s].get(metric) is not None])
                if not d.size:
                    continue
                rng = np.random.default_rng(BOOTSTRAP_SEED)
                draw = rng.integers(d.size, size=(4000, d.size))
                lo, hi = np.quantile(d[draw].mean(axis=1), [.025, .975])
                changes.append(dict(panel=panel, family=family, tokens=tokens, regime='U', arm=arm, ref=ref,
                                    metric=metric, groups=d.size, delta=float(d.mean()), low=float(lo), high=float(hi)))
        summary.append(row)
    return summary, changes


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('E001', 'E002'))
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    snapshot_sha = sha256_file(args.snapshot)
    output = HERE / 'experiments' / args.stage
    if (output / 'done.json').exists():
        raise FileExistsError(f'Output is already complete: {output}')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    compat.install()
    start = time.monotonic()
    sources, rows = {}, []
    cases = dev_cases(sources, all_arms=args.stage == 'E001')
    for case, gt, camera, models in cases:
        treated = 'R158' if args.stage == 'E002' else None
        rows.extend(score_case(case, gt, camera, models, treated))
    if args.stage == 'E002':
        for case, gt, camera, models in external_cases(sources):
            rows.extend(score_case(case, gt, camera, models, 'R50L11'))
    summary, changes = summarize(rows, args.stage)
    for name, data in (('per_scene', rows), ('summary', summary), ('paired_changes', changes)):
        write_csv(output / f'{name}.csv', data)
    save(output / 'done.json', dict(experiment=args.stage, status='complete', device='cpu', numpy=np.__version__,
                                   torch=torch.__version__, precision='FP32 depths, jumps and normals; FP64 depth errors',
                                   revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                                   code_identity=code_identity(), source_sha256=snapshot_sha,
                                   command=list(argv), training_seeds=[11117], bootstrap_seed=BOOTSTRAP_SEED,
                                   inputs=sources, rows=len(rows), seconds=time.monotonic() - start,
                                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(f'{args.stage}: {len(rows)} rows, {len(summary)} summaries', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
