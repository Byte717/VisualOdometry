"""GT-free distances of student rows to the teacher row, per image, and paired changes between rows (VOD-PREREG
Amendment 26 sections 5 and 9; design record experiments/VOD-E022_diag/DESIGN_E022_next.md section 5.3, corrected by
VERIFY.md). DESCRIPTIVE: nothing here is a registered hypothesis read. It supplies the teacher distances |dl| and |dphi|
(and the depth-level distances) that Amendment 26 section 9 requires next to every heal or scale-path result.

Inputs. Harness rows: teacher_eval per_image.csv files plus the per-pixel float16 log-ratio dumps named by each row's
config.json dump_dir. They are given as for `harness analyze --rows`: row folders, harness eval directories, or folders
of *_dev row folders (heal harness_reads/, headfit reads/). The teacher row L is the row labelled --ref-l (default
vitl). It is either exactly one row among --rows, or comes from --controls DIR. With --controls, DIR's L<tokens>_dev
and B<tokens>_dev rows replace every --ref-l / --ref-b row in --rows (recorded), as in harness. Each replaced row is
compared with the one read in every scored per_image.csv column (row_equality: the Amendment 24 comparator columns).
Any difference is a recorded warning, and the mechanics are then not registered. Every other row is a subject S, the
vitb control included. The rows must share one split and one token count. They must also share one code identity
(harness.row_code_identity), unless --allow-mixed-code, which is recorded.

Per image i, in natural-log units (report.txt and the *_lp columns are x100 = lp):
  dlms  = dl_i = l_S,i - l_L,i. l = log_metric_scale, the scale-head output, from the per_image.csv U row. One forward
          gives the same value in the U, K and Kc rows; this is checked (qa.max_abs_l_mode_spread).
  dfoc  = dphi_i = ln(pred_fx_n_S,i / pred_fx_n_L,i). phi = ln f of the U readout (unknown intrinsics); GT-free. It
          equals focal_log_err_S - focal_log_err_L, because the GT focal cancels. That difference is kept as dfle, and
          the largest gap between the two is qa.max_abs_dfoc_minus_dfle.
  mSL_U = median_p (e_S,p - e_L,p). e is the U dump's ln(D^/D_GT) on the image's pixels p (below). The GT depth cancels:
          e_S - e_L = ln(D^_S / D^_L), up to the dumps' float16 rounding. numpy median: the mean of the two middle
          values for an even count (teacher_eval's signed_log uses the lower median).
  rms_U = sqrt(mean_p (e_S,p - e_L,p)^2) on the same pixels: the level and shape discrepancies together.
GT depth enters only as the GT-valid pixel set (the dumps hold values only there). No GT depth value, no GT-derived
scale and no GT focal enters any reported distance; dfle is a QA cross-check only. The pair L vs L gives 0 everywhere.

Pixels and frames.
  --mask common (default) is the registered teacher_eval rule, exactly teacher_eval.Analysis._common over ALL rows read.
  So the frame set equals `harness analyze` over the same rows.
  - A pixel is used if it is GT-valid and every row read gives a finite positive depth there in every readout
    (U, K, Kc).
  - A frame is dropped from every row (excluded_frames) if a row failed on it (other than too few pixels), a dump is
    missing, a Kc factor is missing, or fewer than 50 pixels remain.
  - The dumps are streamed one frame at a time.
  --mask own is a labelled deviation that reads no dumps (e.g. rows whose dumps were deleted). A frame enters S if the U
  rows of S and L are both 'ok'. mSL_U and rms_U are then not computed.
  Splits: dev_select or train only (dev_estimate and confirmation rows are refused whatever --bucket-check says).

Statistics.
  - Per subject (subjects.csv; descriptive levels): family-equal means of |x| and of x over its frames.
  - Per pair (--pairs A,B; the change A - B, e.g. u250 - u0 of one run), for each metric m:
    - distances: abs:dlms, abs:dfoc, abs:mSL_U, rms_U; signed: dlms, dfoc, mSL_U.
    - Per family d: point_d = mean_i f(x_A,i) - mean_i f(x_B,i), over the frames with finite values in both rows
      (f = |.| for abs:). The pooled point is the mean over families.
    - Bootstrap: the harness.paired_diff / teacher_eval.Analysis.paired_ratio mechanics. Groups are resampled with
      replacement within each family (teacher_eval.group_counts); 10,000 draws; frame weighting. Families are resampled
      independently with aligned draws, and the pooled draw is the mean of the family draws (teacher_eval.pooled).
      LB / UB = 5th / 95th percentiles (one-sided 95%).
    - RNG per family: teacher_eval.stable_seed(20261224, RNG_PREFIX + '|<label A>|<label B>|<family>|<metric>'),
      RNG_PREFIX = 'diag'. These are the labels of the E022 diagnosis script (experiments/VOD-E022_diag/diag/diag.py,
      stat_pair seed_label), adopted so that its numbers reproduce bit for bit. Design record F4: b2 u250 - u0 |dl|
      -2.19 [-2.85, -1.53] lp; b1 +0.68 [+0.17, +1.17] lp. (VERIFY.md's own labels gave CIs within about 0.1 lp of
      these.)
    - Reading (descriptive, Amendment 26 section 9): for a distance metric, UB < 0 reads 'closer to L', LB > 0 reads
      'farther from L', otherwise 'inconclusive'. For a signed metric: 'lower', 'higher' or 'inconclusive'.
  - mechanics_registered is true iff the registered estimator settings were used: common mask, seed 20261224, 10,000
    draws, frame weighting, bucket check 'error', one code identity, complete rows, the registered row protocol
    (1200 tokens; a row of a harness eval directory also needs that eval's own registered flag, as harness analyze).

Outputs (a p1.Run record in --out, or <experiments>/<--exp-id>_<--name>):
  command.txt, config.json (every knob and the code identity), environment.json, stdout.txt, stderr.txt, progress.json,
  per_image.csv (one line per subject and frame, natural-log units), subjects.csv, comparisons.csv, report.txt and
  summary.json (status complete | refused | stopped | interrupted | failed; exit 0 | 2 | 3 | 130 | 1).
  - An existing record is refused without --resume.
  - --resume refuses any change of config.json (the code identity included) and then recomputes; the result is
    deterministic.
  - Inside the campaign scratch, assets.footprint (the 25 GB disk cap) is checked before writing.
  - CPU only: torch is imported through harness, but no tensor is made and no device is touched.

CLI (repository root, after `source /Users/Shared/Code/Globals/globalEnv/bin/activate`; X = the experiments folder):
  python -m research_reset.vodepth.teacherdist analyze \
      --rows $X/VOD-E022_b2_heal_width_heads/harness_reads $X/VOD-E022_b1_heal_tied_heads/harness_reads \
      --controls $X/VOD-E022_b1_heal_tied_heads/harness_reads \
      --pairs VOD-E022_b2_heal_width_heads@u0250,@u0000 VOD-E022_b1_heal_tied_heads@u0250,@u0000 \
      --out $X/VOD-E0##_teacherdist
  In a pair, B = '@u<n>' abbreviates A's label base with that read (A's label must contain one '@').
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import signal
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_reset.vodepth import harness as HA  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import teacher_eval as TE  # noqa: E402

EXPERIMENT = 'VOD-PREREG Amendment 26 section 5 (teacherdist; descriptive)'
VERSION = 'teacherdist-v1'
USE_ASSETS = True                     # assets.environment() in environment.json (tests switch this off)
RNG_PREFIX = 'diag'                   # bootstrap RNG labels of experiments/VOD-E022_diag/diag/diag.py (stat_pair)
DISTANCES = ('abs:dlms', 'abs:dfoc', 'abs:mSL_U', 'rms_U')
SIGNED = ('dlms', 'dfoc', 'mSL_U')
METRICS = DISTANCES + SIGNED
DUMP_FIELDS = ('mSL_U', 'rms_U')      # need the per-pixel dumps (--mask common)
FIELD_TEXT = dict(dlms='dl = log_metric_scale_S - _L (scale-head output)',
                  dfoc='dphi = ln(pred_fx_n_S / pred_fx_n_L) (U readout focal)',
                  mSL_U='median_p ln(D_S / D_L) on the U dumps (depth level)',
                  rms_U='rms_p ln(D_S / D_L) on the U dumps (level + shape)')
RESUME_FREE = ('resume',)
REGISTERED = dict(mask='common', draws=10000, boot_seed=TE.SEED, bucket_check='error')
BYTES_PER_LINE = 512                  # output size estimate per CSV line (disk-cap check)
SPLITS = ('dev_select', 'train')


class Refused(ValueError):
    """An input or option this analysis refuses (recorded; exit 2)."""


class Stop(RuntimeError):
    """A resource limit stopped the analysis before its outputs were written (exit 3)."""


class Run(P.Run):
    """p1.Run with this module's name in command.txt (as harness.Run / headfit.Run)."""

    def __init__(self, out: Path, argv: Sequence[str], config: dict, resume: bool = False):
        super().__init__(out, argv, config, resume)
        path = out / 'command.txt'
        text = path.read_text().rstrip('\n')
        head, sep, last = text.rpartition('\n')
        last = re.sub(r'(-m )research_reset\.vodepth\.p1(?=\s|$)', r'\1research_reset.vodepth.teacherdist', last,
                      count=1)
        path.write_text(head + sep + last + '\n')


def _now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def _finite(v) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------------------------------------------------
# Options
# --------------------------------------------------------------------------------------------------------------------
def split_metric(metric: str) -> Tuple[str, bool]:
    """'abs:<field>' -> (field, True); '<field>' -> (field, False)."""
    if metric.startswith('abs:'):
        field, absolute = metric[4:], True
    else:
        field, absolute = metric, False
    if field not in FIELD_TEXT:
        raise Refused(f'unknown metric {metric!r}')
    return field, absolute


def rng_label(a: str, b: str, fam: str, metric: str) -> str:
    """The bootstrap RNG label of one family of the pair (a, b) (teacher_eval.stable_seed(seed, label))."""
    return f'{RNG_PREFIX}|{a}|{b}|{fam}|{metric}'


def parse_pairs(items: Optional[Sequence[str]]) -> List[Tuple[str, str]]:
    """--pairs A,B ... (labels as in per_image.csv 'model'); B = '@u<n>' takes A's label base with that read."""
    out = []
    for item in items or []:
        for one in [x for x in re.split(r'\s+', str(item).strip()) if x]:
            parts = [x.strip() for x in one.split(',')]
            if len(parts) != 2 or not all(parts):
                raise Refused(f'--pairs item {one!r}: exactly two row labels A,B (the change A - B)')
            a, b = parts
            if b.startswith('@'):
                if a.count('@') != 1:
                    raise Refused(f'--pairs item {one!r}: the short form B = {b!r} needs A = <base>@<read>')
                if not re.fullmatch(r'@u\d+', b):
                    raise Refused(f'--pairs item {one!r}: the short form of B is @u<updates>, e.g. @u0000')
                b = a.split('@')[0] + b
            if a.startswith('@'):
                raise Refused(f'--pairs item {one!r}: A must be a full row label')
            if a == b:
                raise Refused(f'--pairs item {one!r}: A and B are the same row')
            if (a, b) in out:
                raise Refused(f'--pairs item {one!r}: listed twice')
            out.append((a, b))
    return out


def check_split(split: str) -> None:
    """dev_select (ranking split) or train only: dev_estimate and any confirmation cohort are read once, on the frozen
    candidate (VOD-PREREG; Amendment 23 R5), whatever --bucket-check says."""
    if split not in SPLITS:
        raise Refused(f'split {split!r}: teacherdist reads {list(SPLITS)} rows only (dev_estimate / confirmation rows '
                      'are read once, on the frozen candidate)')


def row_args(items: Sequence[str]) -> List[str]:
    return [x.strip() for it in items or [] for x in str(it).split(',') if x.strip()]


def core_config(args) -> dict:
    """Every knob (config.json; --resume refuses any difference outside RESUME_FREE)."""
    cfg = {k: v for k, v in vars(args).items() if k not in ('cmd',)}
    cfg.update(rows=row_args(args.rows), pairs=[list(p) for p in parse_pairs(args.pairs)],
               experiments_root=str(args.experiments_root), experiment=EXPERIMENT, version=VERSION,
               rng_prefix=RNG_PREFIX, metrics=list(METRICS), weighting='frame', min_pixels=TE.MIN_PIXELS,
               code=HA.code_identity())
    return json.loads(json.dumps(cfg, default=P._jsonable))


# --------------------------------------------------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------------------------------------------------
def resolve_rows(dirs: Sequence[str], controls: Optional[str], ref_l: str, ref_b: str,
                 allow_mixed: bool) -> Tuple[List[Path], dict]:
    """The per_image.csv paths of every row read (subjects, then references) and their record; the harness
    `analyze --rows / --controls` rules (harness._row_entries, _control_entries, row_code_identity)."""
    if not dirs:
        raise Refused('--rows: no row folder given')
    try:
        entries = [e for d in dirs for e in HA._row_entries(Path(d))]
        refs = HA._control_entries(Path(controls), ref_l, ref_b) if controls else None
    except ValueError as e:
        raise Refused(str(e)) from e
    ignored = []
    if controls:
        ignored = [dict(label=e['label'], path=str(e['path'])) for e in entries if e['label'] in (ref_l, ref_b)]
        entries = [e for e in entries if e['label'] not in (ref_l, ref_b)]
    else:
        hits = [e for e in entries if e['label'] == ref_l]
        if len(hits) != 1:
            raise Refused(f'--rows: {len(hits)} rows labelled {ref_l!r} ({[str(e["path"]) for e in hits]}); give '
                          'exactly one, or --controls DIR')
        refs = hits
        entries = [e for e in entries if e['label'] != ref_l]
    labs = [e['label'] for e in entries]
    dup = sorted({x for x in labs if labs.count(x) > 1})
    if dup:
        raise Refused(f'--rows: labels {dup} occur in more than one row '
                      f'({[str(e["path"]) for e in entries if e["label"] in dup]})')
    read = entries + refs
    codes = {e['label']: HA.row_code_identity(Path(e['path']).parent) for e in read}
    distinct = sorted({str(v) for v in codes.values()})
    mixed = len(distinct) != 1 or any(v is None or str(v).startswith('mixed:') for v in codes.values())
    if mixed and not allow_mixed:
        raise Refused(f'--rows: the rows were scored with different or unrecorded code identities {codes}; refused '
                      '(--allow-mixed-code reads them anyway, recorded, and the mechanics are then not registered)')
    ref_paths = {e['label']: Path(e['path']) for e in refs}
    warnings = []
    for item in ignored:            # an ignored control must equal the one used (Amendment 24 comparator columns)
        item.update(row_equality(Path(item['path']), ref_paths[item['label']]))
        if item['max_abs_diff'] or item['nan_mismatch'] or item['status_mismatch'] or item['id_mismatch']:
            warnings.append(f'ignored control {item["label"]} at {item["path"]} differs from the one read: '
                            f'{ {k: item[k] for k in EQUALITY_KEYS} }')
    warnings += [f'row {e["label"]} status {e.get("status")}' for e in read
                 if e.get('kind') == 'eval' and e.get('status') != 'complete']
    warnings += [f'row {e["label"]}: {Path(e["path"]).parent} status {HA._row_status(Path(e["path"]).parent)}'
                 for e in read if e.get('kind') in ('row', 'control')
                 and HA._row_status(Path(e['path']).parent) != 'complete']
    # review fix (tdist_review): as harness analyze (eval_registered), a row of a harness eval that is itself not
    # registered (e.g. --limit, a plan deviation) makes the mechanics unregistered
    warnings += [f'row {e["label"]}: harness eval {e.get("source")} is not registered '
                 f'(deviations {e.get("eval_deviations")})'
                 for e in read if e.get('kind') == 'eval' and e.get('eval_registered') is False]
    return [Path(e['path']) for e in read], dict(
        rows=[dict(label=e['label'], path=str(e['path']), source=e['source'], kind=e['kind']) for e in read],
        controls=str(controls) if controls else None, ignored_ref_rows=ignored, code_identities=codes,
        code_mixed=mixed, allow_mixed_code=bool(allow_mixed), warnings=warnings)


EQUALITY_COLS = TE.METRIC_KEYS + ('n', 'log_metric_scale', 'pred_fx_n', 'focal_log_err', 'kc_factor')
EQUALITY_KEYS = ('n_compared', 'id_mismatch', 'status_mismatch', 'nan_mismatch', 'max_abs_diff')


def row_equality(path_a: Path, path_b: Path) -> dict:
    """Two per_image.csv files of the same row label: (id, mode) keys in only one, status differences, NaN in only one,
    and the largest |difference| of EQUALITY_COLS over the keys in both (0 = bit-identical in those columns)."""
    a = {(r['id'], r['mode']): r for r in TE.read_rows([path_a])}
    b = {(r['id'], r['mode']): r for r in TE.read_rows([path_b])}
    common = sorted(set(a) & set(b))
    worst, nan_mis, st_mis = 0.0, 0, 0
    for k in common:
        st_mis += int(a[k]['status'] != b[k]['status'])
        for c in EQUALITY_COLS:
            x, y = a[k].get(c, float('nan')), b[k].get(c, float('nan'))
            fx, fy = _finite(x), _finite(y)
            if fx and fy:
                worst = max(worst, abs(float(x) - float(y)))
            elif fx != fy:
                nan_mis += 1
    return dict(n_compared=len(common), id_mismatch=len(set(a) ^ set(b)), status_mismatch=st_mis,
                nan_mismatch=nan_mis, max_abs_diff=worst)


def index_rows(rows: Sequence[dict]) -> Dict[Tuple[str, str], Dict[str, dict]]:
    """(label, mode) -> frame id -> per_image.csv row; a duplicate is an error (as teacher_eval.Analysis)."""
    by_km: Dict[Tuple[str, str], Dict[str, dict]] = defaultdict(dict)
    for r in rows:
        km = (r['model'], r['mode'])
        if r['id'] in by_km[km]:
            raise Refused(f'duplicate row {km} {r["id"]} (from {r.get("_src")})')
        by_km[km][r['id']] = r
    return dict(by_km)


# --------------------------------------------------------------------------------------------------------------------
# Per-image distances
# --------------------------------------------------------------------------------------------------------------------
def _scalars(rs: dict, rl: dict) -> dict:
    """dlms, dfoc and the QA difference dfle of one subject U row vs the teacher U row of the same frame."""
    fs, fl = rs.get('pred_fx_n'), rl.get('pred_fx_n')
    dfoc = math.log(fs / fl) if _finite(fs) and _finite(fl) and fs > 0 and fl > 0 else float('nan')
    return dict(dlms=float(rs['log_metric_scale']) - float(rl['log_metric_scale']), dfoc=dfoc,
                dfle=float(rs['focal_log_err']) - float(rl['focal_log_err']))


def frame_values(rows: Sequence[dict], meta: Dict[tuple, dict], ref: str, mask: str = 'common',
                 min_pixels: int = TE.MIN_PIXELS) -> Tuple[Dict[str, Dict[str, dict]], Dict[str, str], dict]:
    """per[label][fid] = dict(family, group, n, dlms, dfoc, dfle, mSL_U, rms_U) for every row read (the reference
    included: zeros), excluded {fid: reason} (--mask common) and QA maxima. --mask common mirrors
    teacher_eval.Analysis._common over ALL rows (frame exclusions, pixel rule, Kc factor), one frame at a time."""
    if mask not in ('common', 'own'):
        raise Refused(f'--mask {mask!r}: common or own')
    by_km = index_rows(rows)
    labels = sorted({km[0] for km in by_km})
    if ref not in labels or (ref, 'U') not in by_km:
        raise Refused(f'the reference row {ref!r} (U readout) is not among the rows {labels}')
    dump_dir = {}
    for (lab, _tok, _split), m in meta.items():
        dump_dir[lab] = m.get('dump_dir')
    per: Dict[str, Dict[str, dict]] = {lab: {} for lab in labels}
    excluded: Dict[str, str] = {}
    qa = dict(max_abs_l_mode_spread=0.0, max_abs_dfoc_minus_dfle=0.0, max_dump_vs_csv_raw_absrel=None,
              n_dump_vs_csv=0, family_group_mismatch=0, frames_without_reference=0, nonfinite=defaultdict(int))
    if mask == 'common':
        missing = [lab for lab in labels if not dump_dir.get(lab)]
        if missing:
            raise FileNotFoundError(f'per-pixel dumps unavailable for rows {missing}; --mask common needs them '
                                    '(--mask own reads per_image.csv only, labelled as a deviation)')
    for lab in labels:          # the scale-head output is one value per forward: the U, K and Kc rows must agree
        for m in ('K', 'Kc'):
            for fid, r in by_km.get((lab, m), {}).items():
                u = by_km.get((lab, 'U'), {}).get(fid)
                if u is not None and _finite(u['log_metric_scale']) and _finite(r['log_metric_scale']):
                    qa['max_abs_l_mode_spread'] = max(qa['max_abs_l_mode_spread'],
                                                      abs(u['log_metric_scale'] - r['log_metric_scale']))
    fids = sorted({fid for d in by_km.values() for fid in d})
    ref_u = by_km[(ref, 'U')]
    for fid in fids:
        kms = [km for km in sorted(by_km) if fid in by_km[km]]
        if mask == 'own':
            rl = ref_u.get(fid)
            if rl is None or rl['status'] != 'ok':
                qa['frames_without_reference'] += 1
                continue
            for lab in labels:
                rs = by_km.get((lab, 'U'), {}).get(fid)
                if rs is None or rs['status'] != 'ok':
                    continue
                v = _scalars(rs, rl)
                per[lab][fid] = dict(family=rs['family'], group=rs['group'], n=None, mSL_U=float('nan'),
                                     rms_U=float('nan'), **v)
            continue
        failed = [km for km in kms if by_km[km][fid]['status'] != 'ok'
                  and 'too_few_pixels' not in str(by_km[km][fid]['reason'])]
        if failed:
            excluded[fid] = f'row failed: {failed[0]}'
            continue
        u_arr, k_fin, shas, missing_dump = {}, {}, set(), False
        for lab in sorted({km[0] for km in kms}):
            p = Path(dump_dir[lab]) / f'{fid}.npz'
            if not p.exists():
                missing_dump = True
                break
            with np.load(p, allow_pickle=False) as z:
                shas.add(str(z['gt_valid_sha']))
                if 'U' in z.files:
                    u_arr[lab] = z['U'].astype(np.float64)
                if 'K' in z.files:
                    k_fin[lab] = np.isfinite(z['K'])
        if missing_dump:
            excluded[fid] = 'dump missing'
            continue
        if len(shas) != 1:
            raise ValueError(f'frame {fid}: GT-valid masks differ between rows (labels changed?)')
        parts, why = [], None
        for lab, mode in kms:
            if mode == 'K':
                if lab not in k_fin:
                    why = 'readout missing in dump'
                    break
                parts.append(k_fin[lab])
                continue
            if lab not in u_arr:
                why = 'readout missing in dump'
                break
            if mode == 'Kc':
                kc = by_km[(lab, mode)][fid]['kc_factor']
                if not (_finite(kc) and kc > 0):
                    why = 'Kc factor missing'
                    break
            parts.append(np.isfinite(u_arr[lab]))     # finite(U + ln kc) == finite(U) for a finite positive kc
        if why:
            excluded[fid] = why
            continue
        valid = np.logical_and.reduce(parts)
        n = int(valid.sum())
        if n < min_pixels:
            excluded[fid] = f'common mask has {n} < {min_pixels} pixels'
            continue
        rl = ref_u.get(fid)
        if rl is None:
            qa['frames_without_reference'] += 1
            continue
        el = u_arr[ref][valid]
        for lab in labels:
            rs = by_km.get((lab, 'U'), {}).get(fid)
            if rs is None:
                continue
            es = u_arr[lab][valid]
            if _finite(rs['n']) and int(rs['n']) == n and _finite(rs['raw_absrel']):   # dumps match rows (TE QA)
                err = abs(float(np.mean(np.abs(np.exp(es) - 1.0))) - float(rs['raw_absrel']))
                qa['max_dump_vs_csv_raw_absrel'] = max(qa['max_dump_vs_csv_raw_absrel'] or 0.0, err)
                qa['n_dump_vs_csv'] += 1
            d = es - el                                     # ln(D_S / D_L) per pixel: the GT depth cancels
            v = _scalars(rs, rl)
            if rs['family'] != rl['family'] or rs['group'] != rl['group']:
                qa['family_group_mismatch'] += 1
            per[lab][fid] = dict(family=rs['family'], group=rs['group'], n=n, mSL_U=float(np.median(d)),
                                 rms_U=float(np.sqrt(np.mean(d * d))), **v)
            del d, es
        del u_arr, k_fin, parts, valid, el
    for lab, d in per.items():
        for fid, v in d.items():
            if _finite(v['dfoc']) and _finite(v['dfle']):
                qa['max_abs_dfoc_minus_dfle'] = max(qa['max_abs_dfoc_minus_dfle'], abs(v['dfoc'] - v['dfle']))
            for f in FIELD_TEXT:
                if not _finite(v[f]) and not (mask == 'own' and f in DUMP_FIELDS):
                    qa['nonfinite'][f'{lab}|{f}'] += 1
    qa['nonfinite'] = dict(qa['nonfinite'])
    return per, excluded, qa


# --------------------------------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------------------------------
def level(per_s: Dict[str, dict], metric: str) -> dict:
    """Family-equal mean of f(x) over one subject's frames (descriptive; f = |.| for abs:)."""
    field, absolute = split_metric(metric)
    by_fam = defaultdict(list)
    for d in per_s.values():
        if _finite(d[field]):
            by_fam[d['family']].append(abs(d[field]) if absolute else d[field])
    fam = {f: float(np.mean(v)) for f, v in sorted(by_fam.items())}
    vals = [x for v in by_fam.values() for x in v]
    return dict(metric=metric, n_frames=len(vals), n_families=len(fam),
                mean=float(np.mean(list(fam.values()))) if fam else float('nan'), per_family=fam,
                frame_mean=float(np.mean(vals)) if vals else float('nan'))


def paired_change(per: Dict[str, Dict[str, dict]], a: str, b: str, metric: str, draws: int,
                  seed: int = TE.SEED) -> dict:
    """Pooled mean_f(A) - mean_f(B) (equal family weights) with the harness.paired_diff group bootstrap, RNG label
    rng_label(a, b, family, metric) per family."""
    field, absolute = split_metric(metric)
    f = np.abs if absolute else (lambda v: v)
    fa, fb = per.get(a, {}), per.get(b, {})
    fams = sorted({d['family'] for d in fa.values()} & {d['family'] for d in fb.values()})
    families, fam_ok = {}, {}
    for fam in fams:
        ids = sorted(i for i in set(fa) & set(fb) if fa[i]['family'] == fam and fb[i]['family'] == fam
                     and _finite(fa[i][field]) and _finite(fb[i][field]))
        if not ids:
            families[fam] = dict(family=fam, status='missing data', n_frames=0)
            continue
        g = [fa[i]['group'] for i in ids]
        w = TE.frame_weights(g, 'frame')
        xa = f(np.array([fa[i][field] for i in ids], np.float64))
        xb = f(np.array([fb[i][field] for i in ids], np.float64))
        point = float((TE.mm(w, xa) - TE.mm(w, xb)) / w.sum())
        res = dict(family=fam, status='ok', n_frames=len(ids), n_groups=len(set(g)),
                   m_a=float(TE.mm(w, xa) / w.sum()), m_b=float(TE.mm(w, xb) / w.sum()),
                   rng_label=rng_label(a, b, fam, metric))
        boot = None
        if len(set(g)) >= 2 and draws > 0:
            W = TE.group_counts(g, draws, TE.stable_seed(seed, rng_label(a, b, fam, metric))) * w
            boot = (TE.mm(W, xa) - TE.mm(W, xb)) / W.sum(1)
            res['diff'] = TE.bounds(point, boot)
        else:
            res['diff'] = dict(point=point)
        families[fam] = res
        fam_ok[fam] = (dict(res, point={'diff': point}), None if boot is None else {'diff': boot})
    return dict(kind='diff', metric=metric, families=families, pooled=TE.pooled(fam_ok, 'diff'))


def reading(metric: str, pool: dict) -> str:
    lb, ub = pool.get('lb95'), pool.get('ub95')
    if lb is None or ub is None:
        return 'not estimable'
    if metric in DISTANCES:
        return 'closer to L' if ub < 0 else 'farther from L' if lb > 0 else 'inconclusive'
    return 'lower' if ub < 0 else 'higher' if lb > 0 else 'inconclusive'


def _lp(v):
    return 100.0 * v if v is not None and _finite(v) else None


# --------------------------------------------------------------------------------------------------------------------
# The analysis
# --------------------------------------------------------------------------------------------------------------------
def _disk_check(out: Path, extra: int) -> Optional[int]:
    """assets.footprint (25 GB campaign cap, free-space floor) when `out` is inside the campaign scratch
    (p1.SCRATCH.parent == assets.SCRATCH); else None. assets (which points the cache variables at the scratch when
    imported) is imported only then."""
    try:
        Path(out).resolve().relative_to(P.SCRATCH.parent.resolve())
    except ValueError:
        return None
    from research_reset.vodepth import assets as A
    if A.SCRATCH.resolve() != P.SCRATCH.parent.resolve():
        raise Stop(f'disk cap: assets.SCRATCH {A.SCRATCH} is not p1.SCRATCH.parent {P.SCRATCH.parent}')
    try:
        return A.footprint(A.SCRATCH, extra=int(extra))
    except A.CapExceeded as e:
        raise Stop(f'disk cap: {e}') from e


def run_analyze(run: Run, args) -> dict:
    pairs = parse_pairs(args.pairs)
    paths, src = resolve_rows(row_args(args.rows), args.controls, args.ref_l, args.ref_b, args.allow_mixed_code)
    rows = TE.read_rows(paths)
    meta = TE.run_meta(paths)
    try:
        bucket = TE.check_buckets(rows, args.bucket_check)
    except ValueError as e:
        raise Refused(f'bucket check: {e}') from e
    splits = sorted({r['split'] for r in rows})
    tokens = sorted({r['tokens'] for r in rows})
    if len(splits) != 1 or len(tokens) != 1:
        raise Refused(f'rows of several splits {splits} or token counts {tokens}; one of each per analysis')
    check_split(splits[0])
    protocol_ok = all(v['protocol'].get('decode_grid') == 'image' and v['protocol'].get('max_area') == TE.MAX_AREA
                      and v['protocol'].get('min_pixels') == TE.MIN_PIXELS for v in meta.values())
    labels = sorted({r['model'] for r in rows})
    for a, b in pairs:
        for x in (a, b):
            if x not in labels:
                raise Refused(f'--pairs: row {x!r} not among the rows read {labels}')
    run.log(f'teacherdist: {len(labels)} rows ({len(paths)} files), split {splits[0]}, {tokens[0]} tokens, '
            f'mask {args.mask}, reference {args.ref_l}; {len(pairs)} pairs')
    t0 = time.time()
    per, excluded, qa = frame_values(rows, meta, args.ref_l, args.mask)
    run.log(f'per-image distances in {time.time() - t0:.1f} s; {len(excluded)} frames excluded by the common mask')
    metrics = [m for m in METRICS if args.mask == 'common' or split_metric(m)[0] not in DUMP_FIELDS]
    subjects = [lab for lab in labels if lab != args.ref_l]
    levels = {lab: {m: level(per[lab], m) for m in metrics} for lab in subjects}
    comps = []
    for a, b in pairs:
        for m in metrics:
            c = paired_change(per, a, b, m, args.draws, args.boot_seed)
            p = c['pooled']
            comps.append(dict(
                a=a, b=b, metric=m, kind=c['kind'], status=p.get('status'), point=p.get('point'), lb95=p.get('lb95'),
                ub95=p.get('ub95'), se=p.get('se'), draws=p.get('draws'), point_lp=_lp(p.get('point')),
                lb95_lp=_lp(p.get('lb95')), ub95_lp=_lp(p.get('ub95')), reading=reading(m, p),
                n_frames=sum(v.get('n_frames', 0) for v in c['families'].values()),
                n_families=len(p.get('families', [])),
                families=p.get('families', []), excluded_families=p.get('excluded_families', []),
                per_family={f: (v.get('diff') or {}).get('point') for f, v in c['families'].items()},
                per_family_n={f: v.get('n_frames', 0) for f, v in c['families'].items()},
                rng_label=rng_label(a, b, '{family}', m), bootstrap=p.get('bootstrap')))
    per_rows = [dict(subject=lab, ref=args.ref_l, id=fid, family=v['family'], group=v['group'], n=v['n'],
                     dlms=v['dlms'], dfoc=v['dfoc'], dfle=v['dfle'], mSL_U=v['mSL_U'], rms_U=v['rms_U'])
                for lab in subjects for fid, v in sorted(per[lab].items())]
    lvl_rows = [dict(subject=lab, metric=m, n_frames=r['n_frames'], n_families=r['n_families'], mean=r['mean'],
                     mean_lp=_lp(r['mean']), frame_mean=r['frame_mean'], per_family=r['per_family'])
                for lab in subjects for m, r in levels[lab].items()]
    _disk_check(run.out, BYTES_PER_LINE * (len(per_rows) + len(lvl_rows) + len(comps)) + (1 << 20))
    TE.write_csv(run.out / 'per_image.csv', per_rows,
                 ['subject', 'ref', 'id', 'family', 'group', 'n', 'dlms', 'dfoc', 'dfle', 'mSL_U', 'rms_U'])
    P._write_table(run.out / 'subjects.csv', lvl_rows)
    P._write_table(run.out / 'comparisons.csv', comps)
    registered = bool(args.mask == REGISTERED['mask'] and args.draws == REGISTERED['draws']
                      and args.boot_seed == REGISTERED['boot_seed'] and args.bucket_check == REGISTERED['bucket_check']
                      and not src['code_mixed'] and not src['warnings'] and protocol_ok
                      and not HA.row_deviations(paths)
                      and tokens[0] == HA.TOKENS)    # review fix (tdist_review): harness analyze's tok == TOKENS
    return dict(
        phase='teacherdist-analyze', experiment=EXPERIMENT, version=VERSION, descriptive=True, source=src,
        inputs=[dict(path=str(p), sha256=TE.sha256_file(p)) for p in paths],
        dump_dirs={lab: dump for (lab, _t, _s), dump in ((k, v.get('dump_dir')) for k, v in meta.items())},
        ref=args.ref_l, subjects=subjects, pairs=[list(p) for p in pairs], split=splits[0], tokens=tokens[0],
        settings=dict(mask=args.mask, seed=args.boot_seed, draws=args.draws, weighting='frame',
                      min_pixels=TE.MIN_PIXELS, metrics=metrics, mechanics_registered=registered,
                      row_protocols_registered=protocol_ok, row_deviations=HA.row_deviations(paths),
                      rng_label=rng_label('<label A>', '<label B>', '<family>', '<metric>'),
                      rng='teacher_eval.stable_seed(seed, rng_label) per family; teacher_eval.group_counts',
                      bound='one-sided 95%: LB = 5th, UB = 95th percentile of the group bootstrap',
                      pooling='equal-weight mean over families of per-family statistics; families resampled '
                              'independently, draws aligned (teacher_eval.pooled)',
                      units='natural-log units; *_lp and report.txt x100 (lp)',
                      reading='distance: UB < 0 closer to L, LB > 0 farther from L; signed: UB < 0 lower, LB > 0 '
                              'higher (descriptive, Amendment 26 section 9)'),
        definitions=dict(FIELD_TEXT, dfle='focal_log_err_S - focal_log_err_L (QA only; equals dfoc)'),
        gt_use='GT depth only as the GT-valid pixel set of the dumps; no GT value, GT-derived scale or GT focal in a '
               'reported distance',
        protocol='teacher harness rows; U = unknown intrinsics, raw (no alignment); distances to the teacher row',
        bucket_check=bucket,
        common_mask=(dict(excluded_frames=len(excluded), examples=dict(list(excluded.items())[:10]))
                     if args.mask == 'common' else dict(note='--mask own: no dumps read')),
        n_frames={lab: len(per[lab]) for lab in labels}, qa=qa, levels=levels, comparisons=comps, complete=True)


def text_report(res: dict) -> str:
    s = res['settings']
    L = [f'teacherdist ({res["version"]}): GT-free distances to the teacher row {res["ref"]}; DESCRIPTIVE',
         f'split {res["split"]}, {res["tokens"]} tokens; mask {s["mask"]}; bootstrap seed {s["seed"]}, {s["draws"]} '
         f'draws, frame weighting; mechanics registered: {s["mechanics_registered"]}',
         f'RNG label per family: {s["rng_label"]}',
         'units: lp = 100 x natural log. ' + '; '.join(f'{k}: {v}' for k, v in res['definitions'].items()),
         f'common mask: {res["common_mask"]}',
         f'QA: {res["qa"]}']
    if res['source'].get('warnings'):
        L.append(f'WARNINGS: {res["source"]["warnings"]}')
    if res['source'].get('code_mixed'):
        L.append(f'MIXED CODE IDENTITIES (--allow-mixed-code): {res["source"]["code_identities"]}')
    L.append('')
    L.append('Levels vs L (family-equal mean over frames, lp):')
    for lab in res['subjects']:
        lv = res['levels'][lab]
        L.append(f'  {lab} (n={lv[next(iter(lv))]["n_frames"]}): ' + '  '.join(
            f'{m} {_lp(r["mean"]):+.2f}' if _finite(r['mean']) else f'{m} n/a' for m, r in lv.items()))
    L.append('')
    L.append('Paired changes A - B (lp, point [LB, UB], one-sided 95%):')
    for c in res['comparisons']:
        if c['point'] is None:
            L.append(f'  {c["a"]} - {c["b"]}  {c["metric"]}: {c["status"]}')
            continue
        ci = (f'[{c["lb95_lp"]:+.2f}, {c["ub95_lp"]:+.2f}]' if c.get('lb95_lp') is not None
              else f'(bootstrap {c.get("bootstrap") or "not estimable"})')
        L.append(f'  {c["a"]} - {c["b"]}  {c["metric"]}: {c["point_lp"]:+.2f} {ci}  {c["reading"]}  '
                 f'(n={c["n_frames"]})')
    return '\n'.join(L) + '\n'


# --------------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python -m research_reset.vodepth.teacherdist',
                                 description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('analyze', help='GT-free teacher distances per image and paired changes (descriptive)')
    a.add_argument('--rows', nargs='+', required=True,
                   help='row folders (per_image.csv), harness eval directories or folders of *_dev row folders '
                        '(space or comma separated)')
    a.add_argument('--controls', default=None,
                   help='a folder holding the L<tokens>_dev / B<tokens>_dev rows (the reference; replaces --ref-l / '
                        '--ref-b rows of --rows)')
    a.add_argument('--pairs', nargs='*', default=[],
                   help='A,B items: the change A - B of every metric (B = @u<n>: A\'s label base at that read)')
    a.add_argument('--ref-l', default='vitl', help='label of the teacher row L')
    a.add_argument('--ref-b', default='vitb', help='label of the second control row (read as a subject)')
    a.add_argument('--mask', choices=('common', 'own'), default='common',
                   help='common = the registered common mask over every row read (needs the dumps)')
    a.add_argument('--draws', type=int, default=10000)
    a.add_argument('--boot-seed', type=int, default=TE.SEED, help='group bootstrap seed (E003: 20261224)')
    a.add_argument('--bucket-check', choices=('error', 'warn', 'off'), default='error')
    a.add_argument('--allow-mixed-code', action='store_true',
                   help='read rows of different code identities anyway (recorded; mechanics not registered)')
    a.add_argument('--out', default=None, help='output directory (or --exp-id)')
    a.add_argument('--exp-id', default=None, help='VOD-E###: output <experiments>/<exp-id>_<name>')
    a.add_argument('--name', default='teacherdist')
    a.add_argument('--resume', action='store_true', help='recompute into an existing record (same configuration)')
    a.add_argument('--experiments-root', type=Path, default=P.EXPERIMENTS, help=argparse.SUPPRESS)
    return ap


def check_args(args) -> None:
    parse_pairs(args.pairs)
    if not row_args(args.rows):
        raise Refused('--rows: no row folder given')
    if bool(args.out) == bool(args.exp_id):
        raise Refused('give exactly one of --out DIR and --exp-id VOD-E### (no automatic numbering)')
    if args.exp_id and not re.fullmatch(r'VOD-E\d{3}', args.exp_id):
        raise Refused(f'--exp-id {args.exp_id!r}: VOD-E###')
    if not re.fullmatch(r'[A-Za-z0-9_.\-]+', args.name):
        raise Refused(f'--name {args.name!r}: letters, digits and _.-')
    if int(args.draws) < 0:
        raise Refused('--draws must be >= 0')
    if args.ref_l == args.ref_b:
        raise Refused('--ref-l and --ref-b are the same label')


def out_dir(args) -> Path:
    return Path(args.out) if args.out else Path(args.experiments_root) / f'{args.exp_id}_{args.name}'


def _environment() -> dict:
    env = {}
    if USE_ASSETS:
        try:
            from research_reset.vodepth import assets as A
            env = A.environment()
        except Exception as e:      # noqa: BLE001  (recorded, not fatal)
            env = {'assets_error': f'{type(e).__name__}: {e}'}
    try:
        from depthModelMax.v5.config import code_identity
        env.setdefault('code_identity', code_identity())
    except Exception as e:          # noqa: BLE001
        env.setdefault('code_identity', f'unavailable: {e!r}')
    env.update(code=HA.code_identity(), teacher_eval_vodepth_sha256=TE.vodepth_digest(), numpy=np.__version__,
               python=sys.version.split()[0], executable=sys.executable, pid=os.getpid(), time=_now(),
               device='cpu (numpy only; no torch tensor, no MPS)')
    return env


def cmd_analyze(args, argv: Sequence[str]) -> int:
    try:
        check_args(args)
    except Refused as e:
        print(f'teacherdist analyze refused: {e}', file=sys.stderr, flush=True)
        return 2
    out = out_dir(args)
    if (out / 'config.json').exists() and not args.resume:
        print(f'teacherdist analyze refused: {out} already holds a record; pass --resume to recompute it',
              file=sys.stderr, flush=True)
        return 2
    config = core_config(args)
    if args.resume:
        if not (out / 'config.json').exists():
            print(f'teacherdist analyze refused: --resume: {out} holds no record', file=sys.stderr, flush=True)
            return 2
        old = json.loads((out / 'config.json').read_text())
        diff = sorted(k for k in set(old) | set(config) if k not in RESUME_FREE and old.get(k) != config.get(k))
        if diff:
            print(f'teacherdist analyze refused: --resume with a different configuration {diff}'
                  + (' (another code identity: start a new record)' if 'code' in diff else ''),
                  file=sys.stderr, flush=True)
            return 2
    try:
        _disk_check(out, 1 << 20)
    except Stop as e:
        print(f'teacherdist analyze stopped: {e}', file=sys.stderr, flush=True)
        return 3
    out.mkdir(parents=True, exist_ok=True)
    run = Run(out, list(argv), config, args.resume)
    env_name = 'environment.json' if not (args.resume and (out / 'environment.json').exists()) \
        else f'environment.resume{int(run.t0)}.json'
    status, rc, result, err = 'failed', 1, {}, None
    try:
        P.atomic_json(out / env_name, _environment())
        result = run_analyze(run, args)
        report = text_report(result)
        (out / 'report.txt').write_text(report)
        print(report, flush=True)
        status, rc = 'complete', 0
    except Refused as e:
        status, rc, err = 'refused', 2, f'{type(e).__name__}: {e}'
        print(f'REFUSED: {e}', file=sys.stderr, flush=True)
    except Stop as e:
        status, rc, err = 'stopped', 3, f'{type(e).__name__}: {e}'
        print(f'STOPPED: {e}', file=sys.stderr, flush=True)
    except KeyboardInterrupt as e:
        status, rc, err = 'interrupted', 130, f'KeyboardInterrupt: {e}'
    except Exception as e:          # noqa: BLE001  (status and traceback recorded, non-zero exit)
        status, rc, err = 'failed', 1, f'{type(e).__name__}: {e}'
        result = dict(result, traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        summary = dict(status=status, exit_code=rc, error=err, command='analyze', experiment=out.name,
                       code=config.get('code'), time=_now(), elapsed_s=time.time() - run.t0,
                       memory=dict(process_max_rss_bytes=int(rss if sys.platform == 'darwin' else rss * 1024)),
                       result=result)
        P.atomic_json(out / 'summary.json', summary)
        run.write_progress(status=status)
        run.log(f'teacherdist analyze {status} (exit {rc}): {out}' + (f': {err}' if err else ''))
        run.close()
    return rc


def _on_sigterm(signum, frame):
    raise KeyboardInterrupt(f'signal {signum}')


def main(argc: int, *argv: str) -> int:
    args = build_parser().parse_args(list(argv[1:argc]))
    old = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        return cmd_analyze(args, list(argv[1:argc]))
    finally:
        signal.signal(signal.SIGTERM, old)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
