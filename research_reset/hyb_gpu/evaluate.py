"""Reads of MoGe-type models with the scoring code of the Mac campaign (research_reset/vodepth/teacher_eval.py).

One row per frame: U = raw AbsRel with unknown camera, K = raw AbsRel with the true field of view, oracle and K_oracle
= AbsRel after the best single scale (diagnostic). Ground truth only scores the output; in K the true field of view is
an input by definition. Values are AbsRel fractions; comparisons are in lp = 100 x log ratio (negative: a is better).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from research_reset.hyb_gpu import config as C
from research_reset.vodepth import teacher_eval as TE

METRICS = ('U', 'K', 'oracle', 'K_oracle')
GATE_METRICS = ('U', 'K', 'oracle')
FIELDS = ('id', 'family', 'group', 'split', 'status', 'reason', *METRICS, 'n_gt', 'n', 'n_excluded', 'mask',
          'masked_out', 'focal_log_err', 'log_metric_scale', 'dump')
_TEXT = {'id', 'family', 'group', 'split', 'status', 'reason', 'mask', 'dump'}


def dev_frames(native_dir=None) -> List[dict]:
    """The dev_select frames of a cohort folder; every split label is recomputed from the group id."""
    root = Path(native_dir or C.NATIVE)
    frames = [f for f in TE.read_frames(root / 'frames.jsonl') if f['split'] == 'dev_select']
    return [dict(f, npz=str(root / f['npz'])) for f in frames]


def moge_frames(root, rel_list: Sequence[str], split: str = 'holdout') -> List[dict]:
    """Frames in MoGe's training format; rel = '<dataset>/<path to the folder of image.jpg>'."""
    out = []
    for rel in rel_list:
        folder = Path(root) / rel
        meta = json.loads((folder / 'meta.json').read_text())
        if meta['dataset'] != Path(rel).parts[0]:
            raise ValueError(f'{rel}: meta.json names dataset {meta["dataset"]}')
        out.append(dict(id=str(rel), family=meta['dataset'], group=str(meta['scene']), split=split, bucket=None,
                        folder=str(folder)))
    return out


def _load(rec: dict):
    if 'folder' not in rec:
        return TE.load_frame(rec, Path('/'))
    from moge.utils.io import read_depth, read_image
    folder = Path(rec['folder'])
    rgb = read_image(folder / 'image.jpg').transpose(2, 0, 1).astype(np.float32) / 255.0
    depth = read_depth(folder / 'depth.png').astype(np.float64)
    k = np.asarray(json.loads((folder / 'meta.json').read_text())['intrinsics'], np.float64)
    return rgb, np.where(np.isfinite(depth), depth, np.nan), k


@contextlib.contextmanager
def _no_tf32():
    flags = (torch.backends.cuda.matmul, torch.backends.cudnn)
    old = [f.allow_tf32 for f in flags]
    for f in flags:
        f.allow_tf32 = False
    try:
        yield
    finally:
        for f, value in zip(flags, old):
            f.allow_tf32 = value


def _wide(long_rows: Dict[str, dict], rec: dict) -> dict:
    """One row from the U and K rows of teacher_eval."""
    u, k = long_rows['U'], long_rows['K']
    row = {f: rec[f] for f in ('id', 'family', 'group', 'split')}
    bad = [f'{m}: {r["reason"]}' for m, r in (('U', u), ('K', k)) if r['status'] != 'ok']
    if bad:
        counts = dict(n_gt=u.get('n_gt'), n=min(u.get('n', 0), k.get('n', 0)),
                      n_excluded=max(u.get('n_excluded', 0), k.get('n_excluded', 0)))
        known = all(v is not None and math.isfinite(v) for v in counts.values())
        return dict(row, status='fail', reason='; '.join(bad), **(counts if known else {}))
    return dict(row, status='ok', reason='', U=u['raw_absrel'], K=k['raw_absrel'], oracle=u['oracle_absrel'],
                K_oracle=k['oracle_absrel'], n_gt=u['n_gt'], n=min(u['n'], k['n']),
                n_excluded=max(u['n_excluded'], k['n_excluded']), mask='own', masked_out=1 - u['coverage_masked'],
                focal_log_err=u['focal_log_err'], log_metric_scale=u['log_metric_scale'])


def read(model, frames: Sequence[dict], device, tokens: int = C.TOKENS, dump_dir=None) -> List[dict]:
    """Score `model` on `frames` in fp32. A frame that fails gives a row with status 'fail', never a missing row.
    A runtime, CUDA or memory error, or a dump that cannot be written, says nothing about the frame: it ends the read
    (Amendment 39 item 1).

    dump_dir: keep per-pixel log ratios there, which `common` needs for frames where a model leaves pixels without a
    positive depth. Use a separate folder per read that is still to be compared."""
    from research_reset.training import compat
    compat.install()
    if model.encoder._forward_pre_hooks:
        raise ValueError('reads need a plain fp32 copy: this model has autocast hooks (enable_mixed_precision)')
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('reads need fp32 weights')
    device = torch.device(device)
    was_training = model.training
    model.to(device).eval()
    teacher, args, rows = TE.MoGeTeacher(model), argparse.Namespace(model='read', tokens=tokens), []
    if dump_dir is not None:
        Path(dump_dir).mkdir(parents=True, exist_ok=True)
    try:
        with torch.inference_mode(), _no_tf32():
            for i, rec in enumerate(frames):
                try:
                    x, gt, k, grid = TE.prepare_frame(*_load(rec), TE.MAX_AREA)
                    out = teacher(torch.from_numpy(x)[None].to(device), tokens, gt.shape)
                    ro = {'U': TE.readout(out, None), 'K': TE.readout(out, TE.fov_x_from_normalized(float(k[0, 0])))}
                    scored, _, dump = TE.frame_rows(rec, args, k, gt, ro, dict(score_grid=grid), 1, TE.MIN_PIXELS)
                    row = _wide({r['mode']: r for r in scored}, rec)
                except (RuntimeError, MemoryError):
                    raise
                except Exception as e:  # noqa: BLE001  (recorded in the row)
                    row = {f: rec[f] for f in ('id', 'family', 'group', 'split')}
                    row.update(status='fail', reason=f'{type(e).__name__}: {e}'[:300])
                if dump_dir is not None and row['status'] == 'ok':
                    path = Path(dump_dir) / f'{hashlib.sha256(rec["id"].encode()).hexdigest()[:16]}.npz'
                    np.savez(path, **{m: dump[m].astype(np.float32) for m in ('U', 'K')})
                    row['dump'] = str(path)
                rows.append(row)
                if device.type == 'mps' and i % 16 == 15:
                    torch.mps.empty_cache()
    finally:
        model.train(was_training)
    return rows


def _by_id(rows: Sequence[dict]) -> Dict[str, dict]:
    out = {r['id']: r for r in rows}
    if len(out) != len(rows):
        raise ValueError('duplicate frame ids')
    return out


def common(*tables: Sequence[dict]) -> List[List[dict]]:
    """The tables re-scored on the common mask: pixels where every table has a finite positive depth in U and in K.

    Only frames that are ok in every table stay. A frame whose pixels cannot be intersected because a dump is missing
    keeps its own masks and says so (mask = 'own'); `compare` counts those frames."""
    maps = [_by_id(t) for t in tables]
    ids = [i for i, r in maps[0].items() if all(i in m and m[i]['status'] == 'ok' for m in maps)]
    out = [[] for _ in tables]
    for i in ids:
        rows = [dict(m[i]) for m in maps]
        if len({(r['family'], r['group'], r['n_gt']) for r in rows}) != 1:
            raise ValueError(f'{i}: the tables disagree on family, group or labels')
        if all(r['n_excluded'] == 0 for r in rows):
            for r in rows:
                r['mask'] = 'common'
        elif all(r.get('dump') and Path(r['dump']).is_file() for r in rows):
            ratios = []
            for r in rows:
                with np.load(r['dump'], allow_pickle=False) as z:
                    ratios.append({m: z[m].astype(np.float64) for m in ('U', 'K')})
            valid = np.logical_and.reduce([np.isfinite(v) for d in ratios for v in d.values()])
            n = int(valid.sum())
            if n < TE.MIN_PIXELS:
                continue
            for r, d in zip(rows, ratios):
                u, k = (TE.ratio_metrics(np.sort(np.exp(d[m][valid]))) for m in ('U', 'K'))
                r.update(U=u['raw_absrel'], K=k['raw_absrel'], oracle=u['oracle_absrel'], K_oracle=k['oracle_absrel'],
                         n=n, n_excluded=len(valid) - n, mask='common')
        for table, r in zip(out, rows):
            table.append(r)
    return out


def summarise(rows: Sequence[dict], expected: Sequence[str] = ()) -> dict:
    """Frame means per family and their equal-weight mean, with the counts of scored and failed frames.

    expected: families that must be there; one without a scored frame makes the mean NaN."""
    families = {}
    for fam in sorted({r['family'] for r in rows} | set(expected)):
        ok = [r for r in rows if r['family'] == fam and r['status'] == 'ok']
        families[fam] = dict(frames=len(ok), groups=len({r['group'] for r in ok}),
                             **{m: float(np.mean([r[m] for r in ok])) if ok else float('nan') for m in METRICS},
                             masked_out=float(np.mean([r['masked_out'] for r in ok])) if ok else float('nan'))
    return dict(**{m: float(np.mean([f[m] for f in families.values()])) if families else float('nan') for m in METRICS},
                frames=len(rows), ok=sum(r['status'] == 'ok' for r in rows), families=families)


def losses(rows: Sequence[dict], families: Sequence[str]) -> dict:
    """Per family of one raw table: frames asked for, failed frames, and the labelled pixels that the model itself left
    without a usable depth out of n_gt. A frame that failed before scoring has no pixel counts."""
    out = {}
    for fam in families:
        mine = [r for r in rows if r['family'] == fam]
        out[fam] = dict(frames=len(mine), failed=sum(r['status'] != 'ok' for r in mine),
                        excluded_px=int(sum(r.get('n_excluded', 0) for r in mine)), n_gt=int(sum(r.get('n_gt', 0) for r in mine)))
    return out


def compare(rows_a: Sequence[dict], rows_b: Sequence[dict], seed: int = C.SEED, draws: int = C.DRAWS,
            expected: Sequence[str] = ()) -> dict:
    """Mean over families of 100 x log(AbsRel_a / AbsRel_b), paired frames on the common mask, with one-sided 95 %
    bounds from a bootstrap of the groups within each family. Same draws for every metric. Bounds are NaN when a
    family has fewer than two groups. expected: families that must be there; one without a pair makes everything NaN
    (tables already cut by `common` do not show that they lost a family)."""
    if any(r.get('mask') != 'common' for r in (*rows_a, *rows_b) if r['status'] == 'ok'):
        a, b = common(rows_a, rows_b)
    else:                                   # tables already cut to one common mask, perhaps with further models
        a, b = common([dict(r, n_excluded=0) if r['status'] == 'ok' else r for r in rows_a],
                      [dict(r, n_excluded=0) if r['status'] == 'ok' else r for r in rows_b])
        if any(x['n'] != y['n'] for x, y in zip(a, b)):
            raise ValueError('the tables were cut to different common masks')
    ids = {r['id'] for r in (*rows_a, *rows_b)}
    out = dict(frames=len(a), dropped=len(ids) - len(a), own_mask_frames=sum(r['mask'] != 'common' for r in a),
               seed=seed, draws=draws, unit='lp')
    fams, boots = {m: {} for m in METRICS}, {m: [] for m in METRICS}
    for fam in sorted({r['family'] for r in (*rows_a, *rows_b)} | set(expected)):
        pairs = [(x, y) for x, y in zip(a, b) if x['family'] == fam]
        groups = [x['group'] for x, _ in pairs]
        w = TE.group_counts(groups, draws, TE.stable_seed(seed, fam)) if len(set(groups)) >= 2 else None
        for m in METRICS:
            xa, xb = (np.array([p[s][m] for p in pairs], np.float64) for s in (0, 1))
            point = 100 * math.log(xa.mean() / xb.mean()) if pairs else float('nan')
            boot = np.full(draws, np.nan) if w is None else 100 * np.log(TE.mm(w, xa) / TE.mm(w, xb))
            fams[m][fam] = dict(_bounds(point, boot), frames=len(pairs), groups=len(set(groups)))
            boots[m].append(boot)
    for m in METRICS:
        points = [f['point'] for f in fams[m].values()]
        out[m] = (dict(_bounds(float(np.mean(points)), np.mean(boots[m], axis=0)), families=fams[m]) if points else
                  dict(point=float('nan'), lb95=float('nan'), ub95=float('nan'), se=float('nan'), families={}))
    return out


def _bounds(point: float, boot: np.ndarray) -> dict:
    return dict(point=point, lb95=float(np.quantile(boot, 0.05)), ub95=float(np.quantile(boot, 0.95)),
                se=float(np.std(boot, ddof=1)))


def gate_g38a(student_rows: Sequence[dict], teacher_rows: Sequence[dict]) -> Tuple[bool, dict]:
    """G38a: untrained HYB221 and ViT-L on this machine against the recorded Mac reads of the 104 dev_select frames."""
    details, ok = {}, True
    for name, rows in (('hyb221', student_rows), ('vitl', teacher_rows)):
        ref = _by_id([r for r in read_rows(C.REF_CSV[name]) if r['split'] == 'dev_select'])
        got = _by_id(rows)
        n_ok = sum(r['status'] == 'ok' for r in rows)
        d = dict(ok_frames=n_ok, expected_frames=len(ref), same_ids=set(got) == set(ref), metrics={})
        passed = d['same_ids'] and n_ok == len(ref) == 104
        if passed:
            here, mac = summarise(rows), summarise(list(ref.values()))
            for m in GATE_METRICS:
                rel = abs(here[m] / mac[m] - 1)
                frame = [abs(got[i][m] / ref[i][m] - 1) for i in ref]
                fine = bool(rel <= 0.005 and np.median(frame) <= 1e-3)
                d['metrics'][m] = dict(here=here[m], mac=mac[m], relative_difference=rel,
                                       median_frame_difference=float(np.median(frame)),
                                       max_frame_difference=float(np.max(frame)), ok=fine)
                passed = passed and fine
        d['ok'] = passed
        d['failed'] = {r['id']: r['reason'] for r in rows if r['status'] != 'ok'}
        details[name] = d
        ok = ok and passed
    return ok, details


def write_rows(path, rows: Sequence[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    with part.open('w', newline='') as f:
        w = csv.DictWriter(f, FIELDS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    os.replace(part, path)


def read_rows(path) -> List[dict]:
    """Rows of write_rows, or of a teacher_eval per_image.csv (one line per mode) in the same shape."""
    with Path(path).open(newline='') as f:
        lines = list(csv.DictReader(f))
    if lines and 'mode' in lines[0]:
        frames: Dict[str, dict] = {}
        for r in lines:
            frames.setdefault(r['id'], {})[r['mode']] = {
                k: float(v or 'nan') if k in TE.NUMERIC else v for k, v in r.items()}
        return [_wide(modes, modes['U']) for modes in frames.values()]
    return [{k: v if k in _TEXT else float(v) for k, v in r.items() if v != '' or k in ('reason',)} for r in lines]
