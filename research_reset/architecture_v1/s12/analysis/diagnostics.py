"""Post-hoc depth, route and edge diagnostics on the frozen S12 predictions."""

import csv
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s12.data import read_rows
from research_reset.architecture_v1.s12.evaluate import REGIMES, TOKENS, panel
from research_reset.architecture_v1.s12.probe import HERE, SCRATCH, save, scratch_headroom
from research_reset.architecture_v1.s12.train import STEPS, numerical_slot, schedule
from research_reset.prep.net import sha256_file

OUT = Path(__file__).resolve().parent / 'results'
THRESHOLDS = (.04, .06, .08, .10, .12, .15, .20)
KERNEL = np.ones((5, 5), np.uint8)


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def masked_jumps(depth, valid):
    log_depth = np.log(np.where(valid, depth, 1.).clip(1e-6))
    x = np.zeros_like(log_depth)
    y = np.zeros_like(log_depth)
    x[:, 1:] = np.abs(np.diff(log_depth, axis=1)) * (valid[:, 1:] & valid[:, :-1])
    y[1:, :] = np.abs(np.diff(log_depth, axis=0)) * (valid[1:, :] & valid[:-1, :])
    return np.maximum(x, y)


def edges_by_threshold(pred, gt_jumps, common, summary):
    gt_edges = gt_jumps > .1
    jumps = masked_jumps(pred, common)
    gt_band = cv2.dilate(gt_edges.astype(np.uint8), KERNEL).astype(bool)
    for threshold in THRESHOLDS:
        pred_edges = jumps > threshold
        pred_band = cv2.dilate(pred_edges.astype(np.uint8), KERNEL).astype(bool)
        recall = int((pred_band & gt_edges).sum()) / max(int(gt_edges.sum()), 1)
        precision = int((gt_band & pred_edges).sum()) / max(int(pred_edges.sum()), 1)
        f1 = 2 * recall * precision / max(recall + precision, 1e-9)
        if threshold == .1 and summary['edge_f1']:
            if not np.isclose(f1, float(summary['edge_f1']), atol=1e-6):
                raise ValueError(f'Edge diagnostic does not reproduce primary F1: {summary["id"]}')
        yield dict(threshold=threshold, precision=precision, recall=recall, edge_f1=f1,
                   gt_edges=int(gt_edges.sum()), predicted_edges=int(pred_edges.sum()))


def booster_diagnostics(role, arms, scores):
    out = SCRATCH / 'evaluation' / role
    primary = {(r['id'], r['arm'], int(r['tokens']), r['regime']): r for r in scores
               if r['family'] == 'Booster' and r['support'] == 'paired' and r['status'] == 'ok'}
    for family, sid, _, path in panel(role):
        if family != 'Booster':
            continue
        with np.load(path, allow_pickle=False) as raw:
            gt, material = raw['z'], raw['material']
        allowed = np.isin(material, (0, 1, 2, 3))
        groups = {'other': allowed & (material < 2), 'transparent_or_mirror': allowed & (material >= 2)}
        predictions = {}
        common = np.isfinite(gt) & (gt > 0)
        for arm in arms:
            for tokens in TOKENS:
                path = out / arm / f'{sid}_{tokens}.npz'
                prior = json.loads(path.with_suffix('.json').read_text())
                if prior['prediction_sha256'] != sha256_file(path):
                    raise ValueError(f'Frozen prediction file changed: {path}')
                with np.load(path, allow_pickle=False) as data:
                    for regime in REGIMES:
                        p = data[regime]
                        common &= np.isfinite(p) & (p > 0)
                        predictions[arm, tokens, regime] = p
        jumps = masked_jumps(gt, common)
        for (arm, tokens, regime), pred in predictions.items():
            row = primary[sid, arm, tokens, regime]
            if int(common.sum()) != int(row['pixels']):
                raise ValueError(f'Common support differs from primary score: {sid}')
            identity = dict(role=role, id=sid, arm=arm, tokens=tokens, regime=regime, support='paired')
            if regime == 'U' and row['edge_f1']:
                for edge in edges_by_threshold(pred, jumps, common, row):
                    yield 'edges', dict(identity, **edge)
            scalar = np.exp(-float(row['median_log_scale']))
            for category, belongs in groups.items():
                mask = common & belongs
                if int(mask.sum()) >= 24:
                    ratio = pred[mask].astype(np.float64) / gt[mask]
                    yield 'materials', dict(identity, category=category, pixels=len(ratio),
                                            abs_rel=float(np.abs(ratio - 1.).mean()),
                                            aligned_abs_rel=float(np.abs(ratio * scalar - 1.).mean()))


def route_contrasts(scores, candidate, control):
    index = {(r['id'], r['arm'], r['tokens'], r['regime']): r for r in scores if
             r['family'] == 'SPECTRA' and r['support'] == 'paired' and r['label'] == 'measured'
             and r['status'] == 'ok'}
    by_route = defaultdict(list)
    contrasts = ((candidate, 'U', control, 'U'), (candidate, 'U', 'initial', 'U'),
                 (candidate, 'K', candidate, 'U'), (candidate, 'K_metric', candidate, 'K'))
    for sid, tokens in sorted({(key[0], key[2]) for key in index}):
        for a, a_regime, b, b_regime in contrasts:
            first, second = index[sid, a, tokens, a_regime], index[sid, b, tokens, b_regime]
            key = (first['group'], tokens, a, a_regime, b, b_regime)
            by_route[key].append((first, second))
    names = ('group', 'tokens', 'arm', 'regime', 'reference', 'reference_regime')
    for key, pairs in sorted(by_route.items()):
        for metric in ('abs_rel', 'aligned_abs_rel', 'rmse_m', 'delta1', 'wide_error', 'median_log_scale'):
            subset = [(float(a[metric]), float(b[metric])) for a, b in pairs if a[metric] and b[metric]]
            if subset:
                a, b = np.mean(subset, axis=0).tolist()
                yield dict(zip(names, key), label='measured', support='paired', metric=metric,
                           images=len(subset), value=a, reference_value=b, delta=a-b)


def depth_summary(rows):
    groups = defaultdict(lambda: defaultdict(list))
    fields = ('family', 'tokens', 'arm', 'regime', 'min_m', 'max_m')
    for row in rows:
        if row['label'] == 'measured' and int(row['pixels']) >= 24:
            groups[tuple(row[k] for k in fields)][row['group']].append(row)
    for key, by_group in sorted(groups.items()):
        frames = [row for group in by_group.values() for row in group]
        values = {}
        for metric in ('raw_abs_rel', 'aligned_abs_rel'):
            values[metric] = float(np.mean([np.mean([float(r[metric]) for r in group])
                                            for group in by_group.values()]))
        yield dict(zip(fields, key), label='measured', support='paired', groups=len(by_group),
                   images=len(frames), pixels=sum(int(r['pixels']) for r in frames), **values)


def audit_training(frozen):
    statistics = []
    snapshots = {}
    for arm, selected in frozen['arms'].items():
        path = SCRATCH / 'runs' / arm
        samples = {row['id']: row['stream'] for row, _ in read_rows(arm)}
        updates = {}
        with (path / 'updates.jsonl').open() as handle:
            for line in handle:
                row = json.loads(line)
                updates[row['step']] = row
        if sorted(updates) != list(range(1, STEPS + 1)):
            raise ValueError(f'Missing optimizer updates for {arm}')
        expected = {(r['stream'], r['view'], r['tokens']): r['images'] for r in schedule(arm)}
        counts = Counter()
        grouped = defaultdict(list)
        for step, row in updates.items():
            (image,) = row['images']
            stream = samples[image['id']]
            tokens = image['tokens']
            counts[stream, image['view'], tokens] += 1
            grouped[stream, row['scope'], tokens].append(row)
        if dict(counts) != expected:
            raise ValueError(f'Actual token allocation does not match {arm}')
        for (stream, scope, tokens), rows in sorted(grouped.items()):
            gradients = np.array([r['grad_norm'] for r in rows])
            scales = [r['loss']['loss/metric_scale'] for r in rows if 'loss/metric_scale' in r['loss']]
            statistics.append(dict(
                arm=arm, stream=stream, scope=scope, tokens=tokens, images=len(rows),
                gradient_norm_q50=float(np.median(gradients)), gradient_norm_q95=float(np.quantile(gradients, .95)),
                clipped_fraction=float(np.mean(gradients > 1.)), metric_scale_loss_q50=float(np.median(scales)),
                metric_scale_loss_q95=float(np.quantile(scales, .95))))
        best = selected['sha256']
        if selected['overlay'] and sha256_file(Path(selected['overlay'])) != best:
            raise ValueError(f'Frozen development-overlay checksum changed: {arm}')
        done = json.loads((path / 'done.json').read_text())
        snapshots[arm] = dict(
            best=best, selected_step=selected['step'], final_step=done['updates'],
            latest_sha256=sha256_file(path / 'latest.pt'), updates_sha256=sha256_file(path / 'updates.jsonl'),
            distinct_images=len({r['images'][0]['id'] for r in updates.values()}),
            peak_driver_bytes=max(r['driver'] for r in updates.values()), peak_rss_bytes=done['rss'],
            wall_seconds=done['seconds'], optimizer_seconds=sum(r['step_seconds'] for r in updates.values()))
    return statistics, snapshots


def main(argc: int, *argv: str) -> int:
    cv2.setNumThreads(1)
    frozen = json.loads((HERE / 'selection.json').read_text())
    candidate, control = frozen['candidate'], frozen['control']
    arms = list(dict.fromkeys(('initial', control, candidate)))
    baseline = SCRATCH / 'evaluation'
    OUT.mkdir(exist_ok=True)
    metrics = defaultdict(list)
    sources = {}
    with numerical_slot():
        scratch_headroom(40_000_000)
        for role in ('confirm', 'final'):
            path = baseline / role / 'per_image.csv'
            scores = read_csv(path)
            sources[f'{role}_per_image'] = sha256_file(path)
            for label, row in booster_diagnostics(role, arms, scores):
                metrics[label].append(row)
            if role == 'final':
                metrics['routes'] = list(route_contrasts(scores, candidate, control))
        path = baseline / 'final' / 'paired_depth_bands.csv'
        sources['final_depth_bands'] = sha256_file(path)
        metrics['depth'] = list(depth_summary(read_csv(path)))
        metrics['training'], checkpoints = audit_training(frozen)
    for label, rows in metrics.items():
        write_csv(OUT / f'{label}.csv', rows)
    save(OUT / 'identity.json', dict(code_identity=code_identity(), script_sha256=sha256_file(Path(__file__)),
                                   selection_sha256=sha256_file(HERE / 'selection.json'), sources=sources,
                                   checkpoints=checkpoints, rows={name: len(rows) for name, rows in metrics.items()},
                                   role='post-hoc diagnostic'))
    print(json.dumps({name: len(rows) for name, rows in metrics.items()}), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
