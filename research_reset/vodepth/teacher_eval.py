"""P0.5 teacher baselines and the K credit: VOD-E003 (REASONED_IDEAS.md R15 P0.5 l.4272-4278; R17 row 3 l.5542 and
l.5555-5564; ctl l.4496, l.5246).  Definitions follow DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/
VOD-PREREG.md section 6 and VOD-E003 (REG = registered there); deviations are named options and are labelled.

Two subcommands (repository root, shared environment activated):

  python -m research_reset.vodepth.teacher_eval run --model {vitl,vitb} --tokens N --frames F.jsonl --out DIR [...]
  python -m research_reset.vodepth.teacher_eval analyze --runs DIR1/per_image.csv ... --t-off N --out DIR [...]

run
- Loads the frozen MoGe-2 teacher through research_reset/models/moge_adapter.py (weights only, SHA-256 checked against
  depthModelMax/v5/models.py; found through research_reset/vodepth/assets.py), fp32, batch 1, MPS when available
  (a CPU fallback is logged).  Nothing is downloaded.
- Input (REG, VOD-PREREG section 6 "common <= 0.4 MP", l.4521): RGB and GT share the source grid (cohort layout
  'native').  A sample with h*w > 400,000 is resized JOINTLY by research_reset/evaluation/dev_eval.py::_prep
  (interface.resize: RGB bilinear antialiased, rounded to uint8; GT nearest on pixel centres over valid pixels only;
  K rescaled).  The teacher runs on that RGB, decodes on that grid and is scored there: no prediction is resampled.
  A frame whose RGB and GT grids differ (cohort layout 's7') is refused (recorded as a failure) unless
  `--grid-mismatch resample` (labelled deviation, per-row score_grid='resampled'): RGB capped alone, decoded at the
  input grid (or the GT grid with `--decode-grid gt`, S7) and resampled to the GT grid with metrics.to_gt_grid.
- ONE forward per frame (the teacher's forward does not depend on fov_x, moge v2.py:276-300) and three readouts
  (REG, VOD-E003): U = s(z + t_U) (joint focal/shift solve), K = K_a = s(z + t_K) (shift-only solve at the GT focal,
  fov_x from the GT fx/W), Kc = U * f_K / f_U (U shape, known focal as a scale).  "K" in every decision means K_a.
  No GT-derived quantity enters U.
- Scored pixels per row: GT-valid AND finite positive prediction (apply_mask=False, l.3852).  The S7-style masked
  variant (MoGe mask > 0.5) is kept as extra columns.  `analyze` re-scores on the COMMON mask across all rows (REG);
  an image with fewer than 50 scored pixels is excluded from every row (REG).
- Writes per_image.csv (incrementally, flushed), sketch.jsonl (equal-count bin means of the scored ratios), a
  per-pixel float16 log-ratio dump per frame in the scratch root (for the common mask), config.json, command.txt,
  environment.json, stdout.txt, stderr.txt, memory.csv (E001 logger, research_reset/vodepth/memprofile.py) and
  summary.json (latency: median of --bench-repeats fixed-input runs after --bench-warmup, no logger attached).

Frames file (JSON lines; research_reset/vodepth/cohort.py `fetch --layout native` writes it): id; family|dataset;
group|scene; split|role (train | dev_select | dev_estimate); optional bucket; optional npz|path (absolute or relative to
--data-root, default <data-root>/<id>.npz).  The bucket is RECOMPUTED as group_bucket(family, group, 'vod1') and must
agree with the split and any recorded bucket (--bucket-check error, default).  npz arrays (vodepth cohort.py
convention): rgb uint8 (3,H,W) or (H,W,3); depth planar metres (invalid = non-finite or <= 0, or `valid` False when
present); k = 3x3 normalised intrinsics [[fx/W,0,(cx+.5)/W],[0,fy/H,(cy+.5)/H],[0,0,1]].  dev_estimate frames are
never run (`--splits dev_estimate` is refused; dev-estimate is read once, on the frozen candidate).

Per-row metrics (REG, VOD-PREREG section 6), with r_i = D^_i / D_i on the scored pixels:
  raw_absrel      mean |r_i - 1|                                        M_d = mean over family d of raw_absrel
  s_i             optimal_log_scale(D^, D) = log of the AbsRel-optimal scalar (weighted median of 1/r_i, weights r_i;
                  research_reset/evaluation/metrics.py:46-53).  It is a CORRECTION: s_i < 0 when D^ is too far.
  oracle_absrel   mean |exp(s_i) r_i - 1|   ("aligned AbsRel" in VOD-PREREG; ORACLE, diagnostic only)
  delta1          mean [max(r_i, 1/r_i) < 1.25]
  signed_log      lower median of log r_i (S7 convention; > 0: too far); medalign_absrel = mean |r_i e^-signed_log - 1|

analyze (VOD-E003 estimands, x100 in natural-log units, for c in {U, K}; L = the teacher model, default vitl)
  kappa_c,d(T)  = median of s_i over the train-bucket frames of family d for L@T (weighted lower median)
  H_off,c,d(T)  = log M_d(L@T) - log M_d(e^kappa L@T)  on dev_select
  P_c,d         = log M_d(L@T_off) - log M_d(L@1200)   (drift, S7 definition)
  H_c,d         = H_off,c,d(1200) + P_c,d              PRIMARY (decisive: pooled H_K, mean over families)
  secondary     = H_off,c,d(T_off); if its band is lower than the primary band, the lower band decides (REG)
  row 0a        = T_off <= 1800: the drift credit is dropped; the decisive read is H_off,c,d(T_off) (kappa from
                  train-bucket L@T_off), P is diagnostic only and there is no separate secondary read (REG)
  sensitivity   = H_off(T_off) + P (the task-brief variant; can double-count the constant part of the drift) and
                  H_off(T_off) with the AbsRel-optimal pooled constant; neither decides.
Group bootstrap: 10,000 paired draws by group, stratified by family, seed 20261224; every draw resamples the
train-bucket groups and refits kappa; LB/UB = 5th/95th percentiles.  Also: T* rule, the row 3 kills (U drift,
fwl-1, GT-first), CAP-LEDGER, KFI, W4.  Every family here is exposed to MoGe-2 training: diagnostic only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import resource
import shlex
import signal
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
VODEPTH = Path(__file__).resolve().parent
SCRATCH = REPO / 'DepthModelMax_Research' / '.scratch' / 'v5_macos_20261216' / 'vod'
DUMP_ROOT = SCRATCH / 'cache' / 'teacher_eval'
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MODELS = {'vitl': ('moge2_vitl', 'moge2_vitl_normal', 'RR_CKPT_VITL'),
          'vitb': ('moge2_vitb', 'moge2_vitb_normal', 'RR_CKPT_VITB')}
MODES = ('U', 'K', 'Kc')                 # K == K_a
CREDIT_MODES = ('K', 'U')
BUCKET_RANGES = {'train': (0, 79), 'dev_select': (80, 89), 'dev_estimate': (90, 99)}   # R15 P0.4, salt 'vod1'
BUCKET_SALT = 'vod1'
MIN_PIXELS = 50                          # REG (VOD-PREREG section 6): fewer than 50 scored pixels -> image excluded
#                                          from every row (dev_eval._metrics :74 and S7 score.py use 50)
MAX_AREA = 400_000                       # REG (l.3801)
GRID_JOINT, GRID_RESAMPLED = 'joint', 'resampled'   # REG joint <=0.4 MP resize | labelled deviation (layout s7)
SAFE_ID = re.compile(r'^[A-Za-z0-9_][A-Za-z0-9._-]*$')   # frame ids become dump file names
SKETCH_BINS = 256
SEED = 20261224                          # REG
AV2 = 'Argoverse2'                       # REG dataset string
U_NEEDS_PCT = (0.96, 1.37)               # R17 Step 7 (l.5400); no band is registered for U
FIELDS = ('id', 'family', 'group', 'split', 'bucket', 'model', 'tokens', 'mode', 'status', 'reason',
          'n_gt', 'n', 'n_excluded', 'coverage', 'raw_absrel', 'oracle_absrel', 's_i', 'delta1', 'signed_log',
          'mean_log', 'medalign_absrel', 'n_masked', 'raw_absrel_masked', 'coverage_masked',
          'pred_fx_n', 'gt_fx_n', 'gt_fy_n', 'focal_log_err', 'kc_factor', 'pp_dx', 'pp_dy', 'log_metric_scale',
          'shift', 'img_h0', 'img_w0', 'img_h', 'img_w', 'out_h', 'out_w', 'base_h', 'base_w', 'frame_index',
          'forward_s', 'readout_s', 'mps_current_peak', 'mps_driver_peak', 'rss_max', 'score_grid')
NUMERIC = set(FIELDS) - {'id', 'family', 'group', 'split', 'model', 'mode', 'status', 'reason', 'score_grid'}
METRIC_KEYS = ('raw_absrel', 'oracle_absrel', 's_i', 'delta1', 'signed_log', 'mean_log', 'medalign_absrel')
EXPOSURE = ('MoGe-2 trained on all five families, with unknown splits. This favours the teacher and any student '
            'distilled from it. Dev numbers are not evidence of generalization. (l.3880; ARKitScenes, Argoverse 2 and '
            'Taskonomy are home-field for the teacher: exposed, diagnostic only; VOD-PREREG section 2.)')
PROXY = ('H is a registered PROXY for the in-family credit, not a measurement of what a GT-trained student removes. '
         'kappa is one log-scale constant per family, mode and token count, fitted only on train-bucket frames; it is '
         'a diagnostic comparator, never a test-time input (l.5246).')
BANDS = (  # R17 row 3 (l.5555-5559), percent of natural-log units; first match wins and the bands are disjoint
    ('ub_lt_0.9', 'ub', 0.9, 'UB < 0.9%: no Step 7 row closes K centrally at either SE. Stop pricing the tied route '
                             'as K parity.'),
    ('ub_lt_1.3', 'ub', 1.3, "UB < 1.3%: no row closes K at the judge's SE of 0.0125."),
    ('lb_ge_1.93', 'lb', 1.93, 'LB >= 1.93%: every row closes, including the alpha_shape 0.110 row.'),
    ('lb_ge_1.62', 'lb', 1.62, 'LB >= 1.62%: the central F9K-v3 K gap closes at SE 0.0125.'),
)
BETWEEN = ('between', 'Between the bands: re-price the recipes.')
BAND_ORDER = ('ub_lt_0.9', 'ub_lt_1.3', 'between', 'lb_ge_1.62', 'lb_ge_1.93')   # low credit -> high credit


# ----------------------------------------------------------------------------------------------------------------
# scoring (pure numpy)
# ----------------------------------------------------------------------------------------------------------------

def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    from research_reset.evaluation.metrics import weighted_median as wm   # project implementation (lower median)
    return wm(np.asarray(x, np.float64), np.asarray(w, np.float64))


def mm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a @ b with numpy 2.0 + macOS Accelerate's spurious floating-point warnings suppressed; a non-finite result
    from finite inputs is still an error."""
    with np.errstate(all='ignore'):
        r = np.asarray(a) @ np.asarray(b)
    if not np.all(np.isfinite(r)) and np.all(np.isfinite(a)) and np.all(np.isfinite(b)):
        raise FloatingPointError('non-finite matmul result from finite inputs')
    return r


def bin_means(sorted_values: np.ndarray, bins: int = SKETCH_BINS) -> np.ndarray:
    """Means of `sorted_values` over min(bins, n) contiguous equal-count bins (counts from `bin_counts`)."""
    n = len(sorted_values)
    q = min(bins, n)
    if q == 0:
        return np.zeros(0)
    edges = np.round(np.linspace(0, n, q + 1)).astype(np.int64)
    return np.add.reduceat(np.asarray(sorted_values, np.float64), edges[:-1]) / np.diff(edges)


def bin_counts(n: int, q: int) -> np.ndarray:
    return np.diff(np.round(np.linspace(0, n, q + 1)).astype(np.int64))


def ratio_metrics(r: np.ndarray) -> Dict[str, float]:
    """REG metrics from the SORTED ratios r = D^/D of one row (see module docstring)."""
    n = len(r)
    rd = r[::-1]                       # 1/r ascending; weights r (metrics.optimal_log_scale), no second sort
    cw = np.cumsum(rd)
    s_star = float(1.0 / rd[min(n - 1, int(np.searchsorted(cw, 0.5 * cw[-1])))])
    med = math.log(r[(n - 1) // 2])
    return dict(raw_absrel=float(np.mean(np.abs(r - 1))), s_i=math.log(s_star),
                oracle_absrel=float(np.mean(np.abs(s_star * r - 1))),
                delta1=float(np.mean(np.maximum(r, 1.0 / r) < 1.25)), signed_log=med,
                mean_log=float(np.mean(np.log(r))), medalign_absrel=float(np.mean(np.abs(r * math.exp(-med) - 1))))


def score_depth(pred: np.ndarray, valid: np.ndarray, gt: np.ndarray, min_pixels: int = MIN_PIXELS,
                bins: int = SKETCH_BINS) -> Tuple[Dict[str, object], np.ndarray]:
    """Metrics on GT-valid AND `valid` AND finite positive `pred` (all on the GT grid). Returns (row, sketch)."""
    pred = np.asarray(pred, np.float64)
    gt = np.asarray(gt, np.float64)
    gt_valid = np.isfinite(gt) & (gt > 0)
    with np.errstate(invalid='ignore'):
        m = gt_valid & np.asarray(valid, bool) & np.isfinite(pred) & (pred > 0)
    n_gt, n = int(gt_valid.sum()), int(m.sum())
    row = dict(n_gt=n_gt, n=n, n_excluded=n_gt - n, coverage=n / max(1, n_gt))
    if n < min_pixels:
        row.update(status='fail', reason=f'too_few_pixels({n}<{min_pixels})')
        return row, np.zeros(0)
    r = np.sort(pred[m] / gt[m])
    row.update(status='ok', reason='', **ratio_metrics(r))
    return row, bin_means(r, bins)


def exact_curve(r_sorted: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """mean_i |e^kappa r_i - 1| for every kappa in `grid`, exactly (prefix sums over the sorted ratios)."""
    n = len(r_sorted)
    cs = np.concatenate([[0.0], np.cumsum(r_sorted)])
    k = np.searchsorted(r_sorted, np.exp(-grid), side='right')          # r <= e^-kappa  <=>  e^kappa r <= 1
    e = np.exp(grid)
    return (k - e * cs[k] + e * (cs[n] - cs[k]) - (n - k)) / n


def sketch_curve(means: Sequence[float], n: int, grid: np.ndarray) -> np.ndarray:
    """As exact_curve from an equal-count-bin sketch; exact except inside the one bin holding the kink."""
    means = np.asarray(means, np.float64)
    w = bin_counts(n, len(means)) / n
    return mm(np.abs(np.exp(grid)[:, None] * means[None, :] - 1.0), w)


def focal_from_moge(focal_half_diag: float, h: int, w: int) -> float:
    """MoGe focal (relative to half the image diagonal) -> fx / W (moge/model/v2.py infer)."""
    a = w / h
    return float(focal_half_diag) / 2 * math.sqrt(1 + a * a) / a


def moge_focal_from_fx(fx_n: float, h: int, w: int) -> float:
    a = w / h
    return 2.0 * fx_n * a / math.sqrt(1 + a * a)


def fov_x_from_normalized(fx_n: float) -> float:
    return math.degrees(2 * math.atan(1.0 / (2.0 * fx_n)))


def decision_band(lb_pct: float, ub_pct: float) -> Tuple[str, str]:
    """R17 row 3 band (percent of natural-log units). First matching band wins; the bands are disjoint."""
    if not (lb_pct is not None and ub_pct is not None and np.isfinite(lb_pct) and np.isfinite(ub_pct)):
        return 'not_estimable', 'Bounds not estimable (missing runs or fewer than 2 groups).'
    for code, side, thr, text in BANDS:
        if (side == 'ub' and ub_pct < thr) or (side == 'lb' and lb_pct >= thr):
            return code, text
    return BETWEEN


def lower_band(a: str, b: str) -> str:
    """REG: the lower of the primary and secondary bands decides; not_estimable secondary leaves the primary."""
    if a not in BAND_ORDER:
        return a
    if b not in BAND_ORDER:
        return a
    return min(a, b, key=BAND_ORDER.index)


def tstar_rule(ratio_u: Optional[float], ratio_k: Optional[float], margin: float = 1.02) -> Dict[str, object]:
    """l.4278, REG reading: T* = 1800 if exp(family mean of log(M_d(L@1200)/M_d(L@1800))) > 1.02 under U or K."""
    if ratio_u is None or ratio_k is None or not (np.isfinite(ratio_u) and np.isfinite(ratio_k)):
        return dict(t_star=None, decided=False, reason='L@1200 or L@1800 dev_select run missing')
    worse = [m for m, r in (('U', ratio_u), ('K', ratio_k)) if r > margin]
    return dict(t_star=1800 if worse else 1200, decided=True, worse_modes=worse, ratio_U=ratio_u, ratio_K=ratio_k,
                margin=margin, note='1200 stays as an arm if T* = 1800 (l.4278)')


# ----------------------------------------------------------------------------------------------------------------
# records, environment, logging
# ----------------------------------------------------------------------------------------------------------------

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    from depthModelMax.v5.backend import sha256_file as f
    return f(path)


def vodepth_digest(top_level_py_only: bool = False) -> Dict[str, object]:
    """REG (VOD-PREREG section 8): sha256 of EVERY file under research_reset/vodepth/, recursively (tests/ and any
    vendored folder included, __pycache__ excluded), keyed by relative path, plus a combined digest.  Symlinks are
    recorded by target text, never followed.  `top_level_py_only` gives the task-text digest (vodepth/*.py)."""
    files = {}
    paths = VODEPTH.glob('*.py') if top_level_py_only else VODEPTH.rglob('*')
    for p in sorted(paths):
        rel = p.relative_to(VODEPTH)
        if '__pycache__' in rel.parts or p.suffix == '.pyc':
            continue
        if p.is_symlink():
            files[str(rel)] = 'symlink:' + os.readlink(p)
        elif p.is_file():
            files[str(rel)] = sha256_bytes(p.read_bytes())
    return dict(files=files, combined=sha256_bytes(json.dumps(files, sort_keys=True).encode()))


def reasoned_ideas_sha256() -> Optional[str]:
    p = REPO / 'reasonedIdeas' / 'REASONED_IDEAS.md'
    return sha256_bytes(p.read_bytes()) if p.is_file() else None


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(['git', *args], cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception as e:  # noqa: BLE001  (recorded, never fatal)
        return f'unavailable: {type(e).__name__}'


def environment(device: Optional[str] = None) -> Dict[str, object]:
    import shutil
    import torch
    from depthModelMax.v5.backend import environment_report
    from depthModelMax.v5.config import code_identity
    env = dict(environment_report(), numpy=np.__version__, device=device, torch_threads=torch.get_num_threads(),
               machine=platform.machine(), git_head=_git('rev-parse', 'HEAD'),
               git_status_vodepth=_git('status', '--porcelain', '--', 'research_reset/vodepth'),
               git_status_research_reset_depthModelMax=_git('status', '--porcelain', '--', 'research_reset',
                                                            'depthModelMax'),          # REG section 8
               code_identity_v5=code_identity(), vodepth_sha256=vodepth_digest(),
               vodepth_py_sha256=vodepth_digest(top_level_py_only=True),
               reasoned_ideas_sha256=reasoned_ideas_sha256(),
               env={k: os.environ.get(k) for k in ('HF_HOME', 'TORCH_HOME', 'TMPDIR', 'HF_HUB_OFFLINE',
                                                   'RR_CKPT_VITL', 'RR_CKPT_VITB')},
               disk_free_bytes=shutil.disk_usage(REPO).free)
    try:
        env['ram_bytes'] = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True).strip())
    except Exception:  # noqa: BLE001
        env['ram_bytes'] = None
    return env


def clean(o):
    """JSON-safe copy: numpy scalars/arrays to Python, NaN/inf to None (strict JSON)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, Path):
        return str(o)
    return o


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_text(json.dumps(clean(obj), indent=1, allow_nan=False))
    tmp.replace(path)


def write_csv(path: Path, rows: List[dict], fields: Optional[Sequence[str]] = None) -> None:
    """Atomic CSV write.  Without `fields`, the columns are the union of every row's keys in first-seen order (rows
    of excluded frames carry fewer keys; taking the first row's keys would silently drop the metric columns)."""
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix('.csv.part')
    with tmp.open('w', newline='') as fh:
        w = csv.DictWriter(fh, list(fields), extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _json_default(o):
    return clean(o) if isinstance(o, (np.generic, np.ndarray, Path)) else str(o)


class _Tee:
    def __init__(self, stream, path: Path):
        self.stream, self.file = stream, open(path, 'a', buffering=1)

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)
        self.file.flush()
        return len(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


class tee_streams:
    """Mirror stdout/stderr into <out>/stdout.txt and <out>/stderr.txt (appended, flushed per write)."""

    def __init__(self, out: Path):
        self.out = out

    def __enter__(self):
        self.saved = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(sys.stdout, self.out / 'stdout.txt'), _Tee(sys.stderr, self.out / 'stderr.txt')
        return self

    def __exit__(self, *exc):
        for s in (sys.stdout, sys.stderr):
            s.file.close()
        sys.stdout, sys.stderr = self.saved
        return False


def log(event: str, **data) -> None:
    print(json.dumps(dict(event=event, t=round(time.time(), 3), **data), default=_json_default), flush=True)


def mac_memory() -> Tuple[Optional[float], Optional[int]]:
    """(swap used MiB, system-wide free %) on macOS; (None, None) elsewhere or on error."""
    try:
        swap = subprocess.check_output(['sysctl', '-n', 'vm.swapusage'], text=True)
        pressure = subprocess.check_output(['memory_pressure', '-Q'], text=True)
        return float(re.search(r'used = ([0-9.]+)M', swap)[1]), int(re.search(r'free percentage: (\d+)%', pressure)[1])
    except Exception:  # noqa: BLE001
        return None, None


class MemProbe:
    """Light MPS readings for the per-frame CSV columns (MPS has no peak counter): forward hooks on the ViT blocks,
    neck and heads plus a post-forward sample.  `current`/`driver` are run peaks, `frame_*` are reset per frame."""

    def __init__(self, device):
        self.device = device
        self.handles = []
        self.current = self.driver = 0
        self.reset_frame()

    def reset_frame(self):
        self.frame_current = self.frame_driver = 0

    def sample(self, *_):
        if self.device.type == 'mps':
            import torch
            c, d = int(torch.mps.current_allocated_memory()), int(torch.mps.driver_allocated_memory())
            self.frame_current, self.frame_driver = max(self.frame_current, c), max(self.frame_driver, d)
            self.current, self.driver = max(self.current, c), max(self.driver, d)

    def attach(self, modules: Iterable) -> None:
        if self.device.type == 'mps':
            self.handles = [m.register_forward_hook(self.sample) for m in modules]


def rss_max() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == 'darwin' else r * 1024)


# ----------------------------------------------------------------------------------------------------------------
# frames and teacher
# ----------------------------------------------------------------------------------------------------------------

def norm_split(s: str) -> str:
    return str(s).strip().lower().replace('-', '_')


def bucket_problem(family: str, group: str, split: str, recorded=None) -> Optional[str]:
    """None if the split label agrees with b = group_bucket(family, group, 'vod1') (R15 P0.4, VOD-PREREG section 5)
    and a recorded bucket equals b; else the reason.  The bucket is RECOMPUTED, never trusted from a file, so a
    mislabelled dev group can never enter the train-bucket constant (GT leakage)."""
    from research_reset.data.interface import group_bucket
    b = group_bucket(str(family), str(group), BUCKET_SALT)
    if recorded is not None:
        try:
            rb = float(recorded)
        except (TypeError, ValueError):
            rb = float('nan')
        if not (np.isfinite(rb) and int(rb) == b):
            return f'recorded bucket {recorded} != group_bucket({family!r}, {group!r}, {BUCKET_SALT!r}) = {b}'
    lo, hi = BUCKET_RANGES.get(split, (None, None))
    if lo is None or not lo <= b <= hi:
        return f'split {split!r} does not match bucket {b} of ({family!r}, {group!r})'
    return None


def read_frames(path: Path, bucket_check: str = 'error') -> List[Dict[str, object]]:
    out, seen, bad = [], set(), []
    for i, line in enumerate(Path(path).read_text().splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        rec = dict(id=str(r['id']), family=str(r.get('family', r.get('dataset'))),
                   group=str(r.get('group', r.get('scene'))), split=norm_split(r.get('split', r.get('role'))),
                   npz=r.get('npz', r.get('path')), bucket=r.get('bucket'))
        if rec['family'] == 'None' or rec['group'] == 'None' or rec['split'] == 'none':
            raise ValueError(f'frames line {i + 1}: family/dataset, group/scene and split/role are required')
        if not SAFE_ID.match(rec['id']):
            raise ValueError(f'frames line {i + 1}: unsafe frame id {rec["id"]!r} (it becomes a dump file name)')
        if rec['id'] in seen:
            raise ValueError(f'duplicate frame id {rec["id"]}')
        seen.add(rec['id'])
        if bucket_check != 'off':
            why = bucket_problem(rec['family'], rec['group'], rec['split'], rec['bucket'])
            if why:
                bad.append(f'{rec["id"]}: {why}')
        if rec['bucket'] is None:
            from research_reset.data.interface import group_bucket
            rec['bucket'] = group_bucket(rec['family'], rec['group'], BUCKET_SALT)
        out.append(rec)
    if bad and bucket_check == 'error':
        raise ValueError(f'{len(bad)} frames whose split/bucket disagree with group_bucket(..., {BUCKET_SALT!r}), '
                         f'e.g. {bad[:3]}; pass --bucket-check warn only for a labelled diagnostic')
    if bad:
        log('bucket_mismatch_warning', n=len(bad), examples=bad[:10])
    return out


def interleave(frames: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Round-robin over families (file order within a family), so a truncated run still covers every family."""
    by = defaultdict(list)
    for f in frames:
        by[f['family']].append(f)
    out, i = [], 0
    while len(out) < len(frames):
        for fam in sorted(by):
            if i < len(by[fam]):
                out.append(by[fam][i])
        i += 1
    return out


def load_frame(rec: Dict[str, object], data_root: Path):
    p = Path(rec['npz']) if rec.get('npz') else Path(f"{rec['id']}.npz")
    p = p if p.is_absolute() else Path(data_root) / p
    with np.load(p, allow_pickle=False) as z:
        if 'rgb' not in z.files:
            raise KeyError('no_rgb')
        rgb, depth = z['rgb'], np.asarray(z['depth'], np.float64)
        if 'valid' in z.files:                       # vodepth/cohort.py layout: depth 0 = invalid, `valid` agrees
            depth = np.where(np.asarray(z['valid'], bool), depth, np.nan)
        k = z['k'] if 'k' in z.files else (z['K_norm'] if 'K_norm' in z.files else None)
    if rgb.ndim != 3:
        raise ValueError(f'rgb shape {rgb.shape}')
    if rgb.shape[0] != 3 and rgb.shape[-1] == 3:
        rgb = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    rgb = rgb.astype(np.float32) / (255.0 if (rgb.dtype == np.uint8 or rgb.max() > 1.0) else 1.0)
    return rgb, np.asarray(depth, np.float64), (None if k is None else np.asarray(k, np.float64))


def prepare_frame(rgb: np.ndarray, gt: np.ndarray, k: Optional[np.ndarray], max_area: int,
                  grid_mismatch: str = 'error'):
    """REG input protocol (VOD-PREREG section 6, "common <= 0.4 MP"): RGB (3,H,W) in [0,1] and GT (H,W) on the SAME
    grid; if H*W > max_area the sample is resized jointly by research_reset/evaluation/dev_eval.py::_prep (interface.
    resize: RGB bilinear antialiased and rounded to uint8, GT nearest on pixel centres over valid pixels only, K
    rescaled).  Returns (rgb01 (3,h,w) float32, gt (h,w) float64 with NaN = invalid, k normalised from the resized K,
    score_grid).  Different RGB and GT grids (cohort layout 's7') raise unless grid_mismatch == 'resample' (labelled
    deviation: the RGB is capped alone and the prediction is later resampled to the GT grid)."""
    h0, w0 = rgb.shape[-2:]
    if (h0, w0) != tuple(gt.shape):
        if grid_mismatch != 'resample':
            raise ValueError(f'RGB grid {(h0, w0)} != GT grid {tuple(gt.shape)}: the registered protocol needs the '
                             f"cohort layout 'native' (RGB and GT on one grid, VOD-PREREG section 6); "
                             f'--grid-mismatch resample is a labelled deviation')
        import torch
        x = cap_area(torch.from_numpy(np.ascontiguousarray(rgb, np.float32))[None], max_area)[0].numpy()
        return x, gt, k, GRID_RESAMPLED
    f = min(1.0, math.sqrt(max_area / (h0 * w0))) if max_area else 1.0
    if f >= 1.0:
        return np.ascontiguousarray(rgb, np.float32), gt, k, GRID_JOINT
    from research_reset.data import interface as DI
    from research_reset.evaluation import dev_eval
    valid = np.isfinite(gt) & (gt > 0)
    u8 = np.clip(np.round(np.asarray(rgb, np.float64).transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
    K = None if k is None else np.array([[k[0, 0] * w0, 0.0, k[0, 2] * w0 - 0.5], [0.0, k[1, 1] * h0, k[1, 2] * h0 - 0.5],
                                         [0.0, 0.0, 1.0]], np.float64)          # cohort.py pixel_K convention
    s = DI.DepthSample(rgb=u8, depth=np.where(valid, gt, 0).astype(np.float32), valid=valid, K=K)
    s = dev_eval._prep(s, max_area)
    h, w = s.hw
    gt2 = np.where(s.valid, s.depth.astype(np.float64), np.nan)
    k2 = None if s.K is None else np.array([[s.K[0, 0] / w, 0.0, (s.K[0, 2] + 0.5) / w],
                                            [0.0, s.K[1, 1] / h, (s.K[1, 2] + 0.5) / h], [0.0, 0.0, 1.0]], np.float64)
    x = np.ascontiguousarray(s.rgb.transpose(2, 0, 1), np.float32) / 255.0
    return x, gt2, k2, GRID_JOINT


def cap_area(x, max_area: int):
    """(1,3,H,W) -> antialiased bilinear downscale to h*w <= max_area (REG l.3801; dev_eval.py _prep rounding)."""
    import torch.nn.functional as F
    h, w = x.shape[-2:]
    f = min(1.0, math.sqrt(max_area / (h * w))) if max_area else 1.0
    if f >= 1.0:
        return x
    return F.interpolate(x, (int(round(h * f)), int(round(w * f))), mode='bilinear', align_corners=False,
                         antialias=True)


class MoGeTeacher:
    """Frozen MoGe-2 via research_reset/models/moge_adapter.py: encode -> decode at `out_hw` (default: input size)."""

    def __init__(self, model):
        self.m = model

    def __call__(self, rgb01, tokens: int, out_hw: Optional[Tuple[int, int]]):
        from research_reset.models import moge_adapter as ma
        enc = ma.encode(self.m, rgb01, tokens)
        if out_hw is not None:
            enc['image_hw'] = tuple(out_hw)
        o = ma.decode(self.m, enc)
        return dict(points=o['points'], mask=o['mask'], log_scale=o['log_scale'], base_hw=(enc['base_h'], enc['base_w']))

    def probe_modules(self):
        mods = list(self.m.encoder.backbone.blocks) + [self.m.neck]
        return mods + [getattr(self.m, h) for h in ('points_head', 'normal_head', 'mask_head') if hasattr(self.m, h)]


def _assets():
    try:
        from research_reset.vodepth import assets
        return assets
    except ImportError as e:
        if getattr(e, 'name', None) not in ('research_reset.vodepth.assets', 'research_reset.vodepth'):
            raise
        return None


def prepare_env() -> None:
    """Scratch-local caches, offline hub. Must run before research_reset.models.moge_adapter is imported.
    Uses research_reset/vodepth/assets.py (HF_HOME, TORCH_HOME, TMPDIR, RR_CKPT_* defaults) when present."""
    A = _assets()
    if A is not None and hasattr(A, 'setup'):
        A.setup()
    else:
        log('assets_module_absent', detail='research_reset.vodepth.assets not usable; scratch defaults used')
        for key, sub in (('HF_HOME', 'cache/hf'), ('TORCH_HOME', 'cache/torch'), ('TMPDIR', 'cache/tmp')):
            os.environ.setdefault(key, str(SCRATCH / sub))
        Path(os.environ['TMPDIR']).mkdir(parents=True, exist_ok=True)
    os.environ['HF_HUB_OFFLINE'] = '1'          # this runner never downloads


def resolve_weights(model: str, weights: Optional[str], expect: str) -> Dict[str, object]:
    """Pick the checkpoint: --weights; else research_reset/vodepth/assets.py find_existing (env override, scratch
    destination, read-only reuse copies; SHA-checked); else RR_CKPT_* / adapter default and a size-matched *.pt under
    the scratch weights folder.  The SHA-256 must equal the pinned value (depthModelMax/v5/models.py) unless
    --expect-sha none.  Files are only read; nothing is downloaded."""
    from research_reset.models import moge_adapter as ma
    name, spec, _ = MODELS[model]
    pinned_sha, pinned_size = None, None
    try:
        from depthModelMax.v5.models import SPECS
        pinned_sha, pinned_size = SPECS[spec].sha256, SPECS[spec].size_bytes
    except Exception as e:  # noqa: BLE001
        log('pinned_spec_unavailable', error=repr(e))
    A_all = _assets()
    a_rec = getattr(A_all, 'ASSETS', {}).get(name) if A_all is not None else None
    if pinned_sha is None and a_rec is not None and a_rec.sha256:    # same digest, recorded in vodepth/assets.py
        pinned_sha, pinned_size = a_rec.sha256, a_rec.size
        log('pinned_spec_fallback', source='research_reset/vodepth/assets.py', sha256=pinned_sha)
    if expect == 'pinned' and pinned_sha is None:      # never let an import failure silently disable the check
        raise FileNotFoundError(f'No pinned SHA-256 for {name} (depthModelMax/v5/models.py and vodepth/assets.py '
                                f'unavailable); pass --expect-sha <hex> explicitly')
    want = None if expect == 'none' else (pinned_sha if expect == 'pinned' else expect.lower())
    A = None if weights else A_all
    if A is not None and hasattr(A, 'find_existing') and name in getattr(A, 'ASSETS', {}):
        found = A.find_existing(A.ASSETS[name], verify=True)
        if found and (want is None or found.get('sha256') == want):
            ma.CHECKPOINTS[name] = Path(found['path'])
            return dict(found, expected_sha256=want, source='vodepth.assets.find_existing')
        log('assets_lookup', name=name, found=found, expected_sha256=want)
    cands = [Path(weights)] if weights else [Path(ma.CHECKPOINTS[name])]
    if not weights and (SCRATCH / 'weights').is_dir() and pinned_size:
        cands += [p for p in sorted((SCRATCH / 'weights').rglob('*.pt'))
                  if p.is_file() and not p.is_symlink() and p.stat().st_size == pinned_size]
    tried = []
    for p in cands:
        if not p.is_file():
            tried.append(dict(path=str(p), result='missing'))
            continue
        sha = sha256_file(p)
        if want is None or sha == want:
            ma.CHECKPOINTS[name] = p
            return dict(path=str(p), sha256=sha, expected_sha256=want, size=p.stat().st_size, tried=tried,
                        source='--weights' if weights else 'fallback search')
        tried.append(dict(path=str(p), result='sha_mismatch', sha256=sha))
    raise FileNotFoundError(f'No verified {name} checkpoint (expected sha {want}); tried {tried}. Pass --weights or '
                            f'set {MODELS[model][2]}; this runner never downloads.')


# ----------------------------------------------------------------------------------------------------------------
# run
# ----------------------------------------------------------------------------------------------------------------

class StopRun(Exception):
    def __init__(self, status: str, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def readout(out, fov_x: Optional[float]) -> Dict[str, object]:
    """MoGe post-processing (moge_adapter.recover_depth): depth on the decode grid, the apply_mask=False validity
    (finite, z + t > 0) and the masked validity (MoGe mask > 0.5 as well), focal and shift."""
    import torch
    from research_reset.models import moge_adapter as ma
    r = ma.recover_depth(out['points'], out['mask'], out['log_scale'], fov_x=fov_x)
    depth = r['depth'][0].float()
    nomask = (r['z_rel'][0] > 0) & torch.isfinite(depth)
    return dict(depth=depth.cpu().numpy(), valid=nomask.cpu().numpy(), valid_masked=(r['valid'][0] & nomask).cpu().numpy(),
                focal=float(r['focal'].reshape(-1)[0]), shift=float(r['shift'].reshape(-1)[0]),
                log_scale=float(out['log_scale'].reshape(-1)[0]))


def frame_rows(rec, args, k, gt, ro: Dict[str, dict], extra: Dict[str, object], bins: int, min_pixels: int):
    """Score the readouts of one frame on the GT grid. Returns (rows, sketches, dump arrays)."""
    import torch
    rows, sketches, dump = [], [], {}
    gt_fx = float(k[0, 0]) if k is not None else float('nan')
    gt_valid = np.isfinite(gt) & (gt > 0)
    for mode in MODES:
        base = dict(id=rec['id'], family=rec['family'], group=rec['group'], split=rec['split'], bucket=rec['bucket'],
                    model=args.model, tokens=args.tokens, mode=mode, gt_fx_n=gt_fx,
                    gt_fy_n=float(k[1, 1]) if k is not None else float('nan'),
                    pp_dx=float(k[0, 2]) - 0.5 if k is not None else float('nan'),
                    pp_dy=float(k[1, 2]) - 0.5 if k is not None else float('nan'), **extra)
        o = ro.get(mode)
        if o is None:
            base.update(status='fail', reason='no_intrinsics' if mode != 'U' else 'no_readout',
                        n_gt=int(gt_valid.sum()))
            rows.append(base)
            continue
        depth, valid, valid_m = o['depth'], o['valid'], o['valid_masked']
        if depth.shape != gt.shape:
            if extra.get('score_grid') != GRID_RESAMPLED:          # REG: no prediction is ever resampled
                raise ValueError(f'decode grid {depth.shape} != GT grid {gt.shape} under the registered protocol')
            from research_reset.evaluation.metrics import to_gt_grid
            d_t = torch.from_numpy(np.ascontiguousarray(depth))
            d1, valid = (t.numpy() for t in to_gt_grid(d_t, torch.from_numpy(valid), gt.shape))
            _, valid_m = (t.numpy() for t in to_gt_grid(d_t, torch.from_numpy(valid_m), gt.shape))
            depth = d1
        row, sk = score_depth(depth, valid, gt, min_pixels, bins)
        row_m, sk_m = score_depth(depth, valid_m, gt, min_pixels, bins)
        oh, ow = o['depth'].shape
        fx = focal_from_moge(o['focal'], oh, ow)
        row.update(n_masked=row_m['n'], raw_absrel_masked=row_m.get('raw_absrel', float('nan')),
                   coverage_masked=row_m['coverage'], pred_fx_n=fx, kc_factor=o.get('kc_factor', float('nan')),
                   focal_log_err=math.log(fx / gt_fx) if np.isfinite(gt_fx) and gt_fx > 0 else float('nan'),
                   log_metric_scale=o['log_scale'], shift=o['shift'])
        base.update(row)
        rows.append(base)
        sketches.append(dict(id=rec['id'], model=args.model, tokens=args.tokens, split=rec['split'], mode=mode,
                             n=row['n'], r=[float(f'{v:.9g}') for v in sk], n_masked=row_m['n'],
                             r_masked=[float(f'{v:.9g}') for v in sk_m]))
        with np.errstate(divide='ignore', invalid='ignore'):
            ok = gt_valid & valid & np.isfinite(depth) & (depth > 0)
            lr = np.where(ok, np.log(np.where(ok, depth, 1.0) / np.where(gt_valid, gt, 1.0)), np.nan)
        dump[mode] = lr[gt_valid]
    return rows, sketches, dump


def write_dump(path: Path, dump: Dict[str, np.ndarray], gt: np.ndarray, dtype: str) -> int:
    """Per-pixel log(D^/D) on the GT-valid pixels (C order), NaN where the row's prediction is invalid.  Only U and K
    are stored: log r_Kc = log r_U + log kc_factor exactly (kc_factor is in per_image.csv)."""
    gt_valid = np.isfinite(gt) & (gt > 0)
    arrays = {m: dump[m].astype(dtype) for m in ('U', 'K') if m in dump}
    tmp = path.with_name(path.name + '.part.npz')
    np.savez(tmp, gt_shape=np.array(gt.shape), gt_valid_sha=np.array(sha256_bytes(np.packbits(gt_valid).tobytes())),
             **arrays)
    tmp.replace(path)
    return path.stat().st_size


RESUME_KEYS = ('model', 'tokens', 'frames_sha256', 'max_area', 'decode_grid', 'grid_mismatch', 'min_pixels',
               'separate_k_forward', 'dump_dtype', 'sketch_bins', 'expect_sha', 'dump_dir', 'data_root')


def _inside(path: Path, root: Path) -> bool:
    """realpath(path) lies inside realpath(root) (symlinks resolved, never trusted)."""
    try:
        Path(os.path.realpath(path)).relative_to(os.path.realpath(root))
        return True
    except ValueError:
        return False


def _resume_state(out: Path) -> Tuple[set, List[str]]:
    """Frames whose rows are complete (exactly one row per readout) in per_image.csv.  Rows and sketch lines of any
    other frame (an interrupt between writes) are removed by an atomic rewrite, so the resumed run re-scores them
    instead of duplicating rows.  The header must equal FIELDS (no misaligned appends)."""
    csv_path = out / 'per_image.csv'
    if not csv_path.exists():
        return set(), []
    with csv_path.open(newline='') as fh:
        rd = csv.DictReader(fh)
        header, rows = list(rd.fieldnames or []), list(rd)
    if header != list(FIELDS):
        raise ValueError(f'{csv_path} header differs from this version of teacher_eval (FIELDS); start a new --out')
    modes = defaultdict(list)
    for r in rows:
        modes[r['id']].append(r['mode'])
    done = {i for i, m in modes.items() if sorted(m) == sorted(MODES)}
    partial = sorted(set(modes) - done)
    if partial:
        write_csv(csv_path, [r for r in rows if r['id'] in done], FIELDS)
    sk = out / 'sketch.jsonl'
    if sk.exists():
        lines = [ln for ln in sk.read_text().splitlines() if ln.strip()]
        keep = [ln for ln in lines if json.loads(ln)['id'] in done]
        if len(keep) != len(lines):
            tmp = sk.with_name('sketch.jsonl.part')
            tmp.write_text(''.join(ln + '\n' for ln in keep))
            tmp.replace(sk)
    return done, partial


def _setup(args, out: Path, teacher, t_start):
    """Device, frame selection, config.json, environment.json and (unless injected) the verified teacher."""
    import torch
    from depthModelMax.v5 import backend
    try:
        device, fallback = backend.select_device(args.device), None
    except RuntimeError as e:
        device, fallback = torch.device('cpu'), f'{args.device} unavailable ({e}); CPU fallback'
        log('device_fallback', detail=fallback)
    allowed = {norm_split(s) for s in args.splits.split(',')}
    if 'dev_estimate' in allowed:
        raise ValueError('dev_estimate frames are never predicted or scored in this campaign (VOD-PREREG section 5; '
                         'dev-estimate is read once, on the frozen candidate)')
    frames_all = read_frames(Path(args.frames), args.bucket_check)
    excluded = defaultdict(int)
    frames = []
    for f in frames_all:
        if f['split'] not in allowed:
            excluded[f['split']] += 1
        else:
            frames.append(f)
    frames = interleave(frames) if args.order == 'interleave' else frames
    if args.limit:
        frames = frames[:args.limit]
    dump_dir = None if args.no_dump else Path(os.path.realpath(args.dump_dir)) if args.dump_dir else \
        DUMP_ROOT / f'{out.resolve().parent.name}__{out.name}'
    config = dict(vars(args), frames_sha256=sha256_file(Path(args.frames)), device=str(device),
                  device_fallback=fallback, precision='fp32', batch=1, sketch_bins=args.sketch_bins,
                  bucket_salt=BUCKET_SALT, shared_forward=not args.separate_k_forward, readouts=list(MODES),
                  apply_mask=False, dump_dir=str(dump_dir) if dump_dir else None, selected=len(frames),
                  excluded_by_split=dict(excluded),
                  protocol_registered=(args.max_area == MAX_AREA and args.decode_grid == 'image' and
                                       args.grid_mismatch == 'error' and args.min_pixels == MIN_PIXELS))
    config.pop('argv', None)
    done, partial = set(), []
    if args.resume and (out / 'per_image.csv').exists():
        prev = json.loads((out / 'config.json').read_text()) if (out / 'config.json').exists() else {}
        diff = {k: (prev.get(k), config.get(k)) for k in RESUME_KEYS if k in prev and prev.get(k) != config.get(k)}
        if diff:
            raise ValueError(f'--resume with settings that differ from {out / "config.json"}: {diff}')
        for name in ('config.json', 'environment.json'):          # keep the first process's records
            if (out / name).exists() and not (out / f'initial_{name}').exists():
                (out / f'initial_{name}').write_text((out / name).read_text())
        done, partial = _resume_state(out)
        if partial:
            log('resume_dropped_partial_frames', n=len(partial), ids=partial[:20])
    elif dump_dir is not None and dump_dir.is_dir() and any(dump_dir.iterdir()):
        raise FileExistsError(f'dump folder {dump_dir} is not empty; use a new --out/--dump-dir or --resume')
    if dump_dir is not None and dump_dir.is_symlink():
        raise ValueError(f'dump folder {dump_dir} is a symlink; refusing (footprint accounting never follows links)')
    config.update(resumed_done=len(done), resume_dropped_partial=partial)
    write_json(out / 'config.json', config)
    env = environment(str(device))
    if teacher is None:
        env['weights'] = resolve_weights(args.model, args.weights, args.expect_sha)
        write_json(out / 'environment.json', env)
        from research_reset.models import moge_adapter as ma
        t0 = time.time()
        model, info = ma.load_moge2(MODELS[args.model][0], str(device))
        model = model.requires_grad_(False).eval()
        if next(model.parameters()).dtype != torch.float32:
            raise TypeError('teacher is not fp32')
        teacher = MoGeTeacher(model)
        env['teacher'] = dict(info, load_s=time.time() - t0, memory_after_load=backend.memory_report(device))
    env['run_started'] = t_start
    write_json(out / 'environment.json', env)
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
    return device, fallback, frames_all, frames, excluded, done, teacher, dump_dir


def run(args, teacher=None) -> int:
    """`teacher(rgb01, tokens, out_hw) -> dict(points, mask, log_scale, base_hw)`; loaded from MoGe-2 when None."""
    import torch
    from depthModelMax.v5 import backend
    from research_reset.training import compat
    compat.install()            # Python 3.9 shims for the pinned MoGe source (as S7 cache.py); idempotent
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path, sk_path = out / 'per_image.csv', out / 'sketch.jsonl'
    if csv_path.exists() and not args.resume:
        raise FileExistsError(f'{csv_path} exists; use a new --out or --resume')
    t_start = time.time()
    status = dict(status='running', exit_code=None, started=t_start)
    summary_path = out / 'summary.json'
    with tee_streams(out):
        with (out / 'command.txt').open('a') as cf:          # appended: a --resume keeps the first command
            cf.write(' '.join(shlex.quote(a) for a in getattr(args, 'argv', sys.argv)) + '\n')
        try:
            setup = _setup(args, out, teacher, t_start)
        except BaseException as e:
            import traceback
            traceback.print_exc()
            failed_path = summary_path if not summary_path.exists() else out / 'summary_failed_setup.json'
            write_json(failed_path, dict(status='interrupted' if isinstance(e, KeyboardInterrupt) else 'failed_setup',
                                          exit_code=130 if isinstance(e, KeyboardInterrupt) else 1, detail=repr(e),
                                          started=t_start, finished=time.time(), model=args.model,
                                          tokens=args.tokens, exposure=EXPOSURE))
            raise
        device, fallback, frames_all, frames, excluded, done, teacher, dump_dir = setup
        probe = MemProbe(device)
        if hasattr(teacher, 'probe_modules'):
            probe.attach(teacher.probe_modules())
        swap0, free0 = mac_memory()
        log('start', model=args.model, tokens=args.tokens, device=str(device), frames=len(frames), done=len(done),
            excluded=dict(excluded), swap_mib=swap0, free_pct=free0, dump_dir=dump_dir)
        lat, rd_lat = [], []
        bench, memlog, memlog_info = None, None, dict(mode=args.memlog)
        dump_bytes = 0
        new_file = not csv_path.exists()
        fh = csv_path.open('a', newline='')
        if new_file:
            fh.write(','.join(FIELDS) + '\n')
            fh.flush()
        skf = sk_path.open('a')
        processed = consecutive_fail = 0
        data_root = Path(args.data_root or Path(args.frames).parent)
        A = _assets()
        # dumps inside the campaign scratch are counted by footprint()'s walk; dumps anywhere else still count toward
        # the campaign's temporary-footprint cap (AGENTS section 4), so their bytes are passed as `extra`
        dump_counted = dump_dir is not None and A is not None and _inside(dump_dir, getattr(A, 'SCRATCH', SCRATCH))

        def guard(i):
            if time.time() - t_start > args.max_minutes * 60:
                raise StopRun('truncated_time', f'max {args.max_minutes} min reached after {i} frames')
            if probe.driver > args.max_mps_bytes:
                raise StopRun('stopped_memory', f'MPS driver {probe.driver} > {args.max_mps_bytes}')
            if i % args.guard_every == 0:
                swap, free = mac_memory()
                if free is not None and free < args.min_free_pct:
                    raise StopRun('stopped_memory', f'free {free}% < {args.min_free_pct}%')
                if swap is not None and swap0 is not None and swap - swap0 > args.max_swap_growth_mib:
                    raise StopRun('stopped_memory', f'swap grew {swap - swap0:.0f} MiB > {args.max_swap_growth_mib}')
                if dump_dir is not None and A is not None and hasattr(A, 'footprint'):
                    try:
                        A.footprint(extra=0 if dump_counted else dump_bytes)
                    except Exception as e:  # noqa: BLE001  (cap exceeded: stop, keep partial results)
                        raise StopRun('stopped_disk', f'scratch footprint check failed: {e}')

        def forward(x, gt_hw):
            backend.synchronize(device)
            t0 = time.perf_counter()
            o = teacher(x, args.tokens, tuple(gt_hw) if args.decode_grid == 'gt' else None)
            backend.synchronize(device)
            probe.sample()
            return o, time.perf_counter() - t0

        def inputs(rec):
            rgb, gt, k = load_frame(rec, data_root)
            hw0 = tuple(rgb.shape[-2:])
            x, gt, k, grid = prepare_frame(rgb, gt, k, args.max_area, args.grid_mismatch)
            return torch.from_numpy(x)[None].to(device), hw0, gt, k, grid

        todo = [f for f in frames if f['id'] not in done]
        try:
            with torch.inference_mode():
                guard(0)                                   # memory pre-check before any forward
                if args.bench_repeats > 0 and todo:
                    try:                                   # clean latency: no E001 logger attached yet
                        x, _, gt, _, _ = inputs(todo[0])
                        for _ in range(args.bench_warmup):
                            forward(x, gt.shape)
                        times = [forward(x, gt.shape)[1] for _ in range(args.bench_repeats)]
                        bench = dict(frame=todo[0]['id'], input_hw=list(x.shape[-2:]), gt_hw=list(gt.shape),
                                     warmup=args.bench_warmup, repeats=args.bench_repeats,
                                     median_s=float(np.median(times)), p10_s=float(np.percentile(times, 10)),
                                     p90_s=float(np.percentile(times, 90)), mean_s=float(np.mean(times)),
                                     note='forward only (encode + decode), synchronized, E001 logger detached')
                        log('bench', **bench)
                        del x
                    except Exception as e:  # noqa: BLE001  (recorded; the scoring pass still runs)
                        bench = dict(error=repr(e))
                        log('bench_failed', error=repr(e))
                if args.memlog == 'e001' and hasattr(teacher, 'm'):
                    try:
                        from research_reset.vodepth import memprofile
                        memlog = memprofile.attach_logger(teacher.m, device, depth=args.memlog_depth, sample_all=False,
                                                           sync=True)
                    except Exception as e:  # noqa: BLE001
                        memlog_info['error'] = repr(e)
                        log('memlog_unavailable', error=repr(e))
                for i, rec in enumerate(todo):
                    guard(i)
                    probe.reset_frame()
                    extra = dict(frame_index=i)
                    dump = {}
                    try:
                        x, hw0, gt, k, grid = inputs(rec)
                        extra.update(score_grid=grid)
                        o, dt = forward(x, gt.shape)
                        extra.update(img_h0=hw0[0], img_w0=hw0[1], img_h=x.shape[-2], img_w=x.shape[-1],
                                     base_h=o['base_hw'][0], base_w=o['base_hw'][1], forward_s=dt)
                        t1 = time.perf_counter()
                        ro = {'U': readout(o, None)}
                        if k is not None and np.isfinite(k[0, 0]) and k[0, 0] > 0:
                            o_k = forward(x, gt.shape)[0] if args.separate_k_forward else o
                            ro['K'] = readout(o_k, fov_x_from_normalized(float(k[0, 0])))
                            del o_k
                            hh, ww = ro['U']['depth'].shape
                            factor = moge_focal_from_fx(float(k[0, 0]), hh, ww) / ro['U']['focal']
                            ro['Kc'] = dict(ro['U'], depth=ro['U']['depth'] * factor, kc_factor=factor)
                        backend.synchronize(device)
                        extra.update(readout_s=time.perf_counter() - t1, out_h=ro['U']['depth'].shape[0],
                                     out_w=ro['U']['depth'].shape[1], mps_current_peak=probe.frame_current,
                                     mps_driver_peak=probe.frame_driver, rss_max=rss_max())
                        rows, sketches, dump = frame_rows(rec, args, k, gt, ro, extra, args.sketch_bins,
                                                          args.min_pixels)
                        if dump_dir is not None:
                            dump_bytes += write_dump(dump_dir / f"{rec['id']}.npz", dump, gt, args.dump_dtype)
                        del x, o, ro
                        lat.append(dt) if i >= args.warmup else None
                        rd_lat.append(extra['readout_s']) if i >= args.warmup else None
                        consecutive_fail = 0
                    except StopRun:
                        raise
                    except Exception as e:  # noqa: BLE001  (recorded per frame, never silently dropped)
                        consecutive_fail += 1
                        reason = f'{type(e).__name__}: {e}'[:300]
                        rows = [dict(id=rec['id'], family=rec['family'], group=rec['group'], split=rec['split'],
                                     bucket=rec['bucket'], model=args.model, tokens=args.tokens, mode=m,
                                     status='fail', reason=reason, **extra) for m in MODES]
                        sketches = []
                        log('frame_failed', id=rec['id'], reason=reason)
                    # sketches first, then all rows of the frame in ONE write: a complete set of CSV rows implies a
                    # complete sketch; an interrupt between writes leaves a partial frame that --resume removes
                    skf.write(''.join(json.dumps(s) + '\n' for s in sketches))
                    skf.flush()
                    buf = io.StringIO()
                    csv.DictWriter(buf, FIELDS, extrasaction='ignore', lineterminator='\n').writerows(rows)
                    fh.write(buf.getvalue())
                    fh.flush()
                    processed += 1
                    if consecutive_fail >= args.max_consecutive_failures:
                        raise StopRun('failed', f'{consecutive_fail} consecutive frame failures; last: '
                                                f'{rows[0].get("reason")}')
                    if i % args.fsync_every == 0:
                        os.fsync(fh.fileno())
                        os.fsync(skf.fileno())
                    if i % args.log_every == 0:
                        log('progress', i=i, of=len(todo), seconds=round(time.time() - t_start, 1),
                            mps_driver_peak=probe.driver, rss_max=rss_max(), dump_bytes=dump_bytes)
                    if device.type == 'mps' and args.empty_cache_every and i % args.empty_cache_every == 0:
                        backend.empty_cache(device)
            status.update(status='complete', exit_code=0)
        except StopRun as e:
            status.update(status=e.status, exit_code=0 if e.status == 'truncated_time' else 2, detail=e.detail)
            log('stopped', status=e.status, detail=e.detail)
        except KeyboardInterrupt:
            status.update(status='interrupted', exit_code=130)
            log('interrupted')
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            status.update(status='failed', exit_code=1, detail=repr(e))
            log('failed', error=repr(e))
            raise
        finally:
            fh.flush()
            os.fsync(fh.fileno())
            fh.close()
            skf.close()
            if memlog is not None:
                try:
                    msum = memlog.summary()
                    memlog.remove()
                    from research_reset.vodepth import memprofile
                    memprofile.write_phase_csv(out / 'memory.csv', [dict(index=0, phases=msum['phases'])])
                    memlog_info.update(global_max=msum['global_max'], global_max_phase=msum['global_max_phase'],
                                       peak=msum['peak'], n_samples=msum['n_samples'], file='memory.csv')
                except Exception as e:  # noqa: BLE001
                    memlog_info['error'] = repr(e)
            summ = run_summary(csv_path, args, status, t_start, device, fallback, lat, rd_lat, bench, probe,
                               dict(in_file=len(frames_all), selected=len(frames), excluded_by_split=dict(excluded),
                                    resumed_done=len(done), processed_this_process=processed,
                                    not_run=len(todo) - processed), memlog_info, dump_dir, dump_bytes)
            write_json(summary_path, summ)
            log('summary', status=summ['status'], counts=summ['counts'], bench=summ['latency'].get('bench'))
    return int(status['exit_code'] or 0)


def _nanmean(v) -> float:
    v = np.asarray(v, np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float('nan')


def _stats(x: List[float]) -> Dict[str, object]:
    if not x:
        return dict(n=0)
    a = np.asarray(x)
    return dict(n=len(a), median_s=float(np.median(a)), p10_s=float(np.percentile(a, 10)),
                p90_s=float(np.percentile(a, 90)), mean_s=float(a.mean()))


def run_summary(csv_path, args, status, t_start, device, fallback, lat, rd_lat, bench, probe, frames_counts,
                memlog_info, dump_dir, dump_bytes):
    rows = read_rows([csv_path]) if csv_path.exists() else []
    counts = defaultdict(int)
    acc = defaultdict(list)
    for r in rows:
        counts[f"{r['split']}/{r['mode']}/{r['status']}"] += 1
        if r['status'] == 'ok':
            acc[(r['split'], r['family'], r['mode'])].append(r)
    quick = []
    for (split, fam, mode), rs in sorted(acc.items()):
        quick.append(dict(split=split, family=fam, mode=mode, n_frames=len(rs), n_groups=len({r['group'] for r in rs}),
                          **{f'mean_{k}': _nanmean([r[k] for r in rs])
                             for k in ('raw_absrel', 's_i', 'oracle_absrel', 'delta1', 'coverage', 'raw_absrel_masked',
                                       'focal_log_err')}))
    fail_frac = {m: (sum(v for k, v in counts.items() if k.endswith(f'/{m}/fail')) /
                     max(1, sum(v for k, v in counts.items() if f'/{m}/' in k))) for m in MODES}
    warnings = [f'{m}: {100 * f:.1f}% of rows failed (see the reason column)' for m, f in fail_frac.items() if f > 0]
    grids = defaultdict(int)
    for r in rows:
        if r['mode'] == 'U':
            grids[r.get('score_grid') or 'unknown'] += 1
    registered = (args.decode_grid == 'image' and args.max_area == MAX_AREA and args.min_pixels == MIN_PIXELS
                  and grids.get(GRID_RESAMPLED, 0) == 0)
    if not registered:
        warnings.append('protocol differs from VOD-PREREG section 6 (decode_grid/max_area/min_pixels or frames '
                        'scored on a resampled grid); label every number')
    return dict(status=status['status'], exit_code=status['exit_code'], detail=status.get('detail'),
                failure_fraction=fail_frac, warnings=warnings,
                started=t_start, finished=time.time(), wall_s=time.time() - t_start,
                model=args.model, tokens=args.tokens, device=str(device), device_fallback=fallback, precision='fp32',
                batch=1, decode_grid=args.decode_grid, max_area=args.max_area, readouts=list(MODES),
                shared_forward=not args.separate_k_forward, frames=frames_counts, counts=dict(counts),
                latency=dict(bench=bench, per_frame=dict(_stats(lat), warmup_excluded=args.warmup,
                                                         note='scoring pass; E001 logger attached (synchronizing '
                                                              'hooks) when memlog=e001; inputs vary in size'),
                             readout=_stats(rd_lat)),
                memory=dict(mps_current_allocated_peak=probe.current, mps_driver_allocated_peak=probe.driver,
                            process_max_rss=rss_max(), e001_logger=memlog_info,
                            sampling='MPS has no peak counter: maxima over hook samples'),
                dump=dict(dir=dump_dir, bytes=dump_bytes, dtype=args.dump_dtype,
                          note='scratch; delete after analysis (campaign cleanup rule)'),
                descriptive_means=quick,
                protocol=dict(label='common <= 0.4 MP' if registered else
                              f'DEVIATION: max_area={args.max_area}, decode_grid={args.decode_grid}, '
                              f'min_pixels={args.min_pixels}, score_grid={dict(grids)}',
                              registered=registered, score_grid_frames=dict(grids), min_pixels=args.min_pixels,
                              intrinsics='U (recovered), K = K_a (GT fx/W -> fov_x), Kc (U x f_K/f_U)',
                              alignment='raw primary; oracle-scalar and median-aligned are diagnostics',
                              mask='apply_mask=False per row here; analyze applies the common mask', tokens=args.tokens,
                              precision='fp32', device=str(device)),
                exposure=EXPOSURE)


# ----------------------------------------------------------------------------------------------------------------
# analyze
# ----------------------------------------------------------------------------------------------------------------

def read_rows(paths: Sequence[Path]) -> List[Dict[str, object]]:
    rows = []
    for p in paths:
        with Path(p).open() as fh:
            for r in csv.DictReader(fh):
                for k in NUMERIC:
                    v = r.get(k, '')
                    r[k] = float(v) if v not in ('', None) else float('nan')
                r['tokens'] = int(r['tokens'])
                r['_src'] = str(p)
                rows.append(r)
    return rows


def read_sketches(paths: Sequence[Path]) -> Dict[tuple, dict]:
    out = {}
    for p in paths:
        sp = Path(p).parent / 'sketch.jsonl'
        if not sp.exists():
            continue
        for line in sp.read_text().splitlines():
            if line.strip():
                s = json.loads(line)
                out[(s['model'], int(s['tokens']), s['split'], s['id'], s['mode'])] = s
    return out


def run_meta(paths: Sequence[Path]) -> Dict[tuple, dict]:
    """(model, tokens, split) -> dump dir and parameter count, read from the files beside each per_image.csv."""
    meta = {}
    for p in paths:
        d = Path(p).parent
        cfg = json.loads((d / 'config.json').read_text()) if (d / 'config.json').exists() else {}
        env = json.loads((d / 'environment.json').read_text()) if (d / 'environment.json').exists() else {}
        with Path(p).open() as fh:
            keys = {(r['model'], int(r['tokens']), r['split']) for r in csv.DictReader(fh)}
        for key in keys:
            meta[key] = dict(dump_dir=cfg.get('dump_dir'), params=(env.get('teacher') or {}).get('params'),
                             protocol=dict(decode_grid=cfg.get('decode_grid'), max_area=cfg.get('max_area'),
                                           min_pixels=cfg.get('min_pixels'), grid_mismatch=cfg.get('grid_mismatch'),
                                           device=cfg.get('device')), src=str(p))
    return meta


def stable_seed(seed: int, label: str) -> np.random.Generator:
    key = int(hashlib.sha256(label.encode()).hexdigest()[:8], 16)
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(key,)))


def group_counts(groups: Sequence[str], draws: int, rng: np.random.Generator) -> np.ndarray:
    """(draws, n_frames) multiplicity of each frame when groups are resampled with replacement."""
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    g = len(uniq)
    pick = rng.integers(g, size=(draws, g)) + (np.arange(draws) * g)[:, None]
    c = np.bincount(pick.ravel(), minlength=draws * g).reshape(draws, g).astype(np.float64)
    return c[:, inv]


def frame_weights(groups: Sequence[str], weighting: str) -> np.ndarray:
    if weighting == 'frame':
        return np.ones(len(groups))
    uniq, inv, cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    return 1.0 / cnt[inv]


def wmedian_rows(values: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Per row of the weight matrix W (b, n): the weighted lower median of `values` (same rule as
    research_reset/evaluation/metrics.weighted_median). Returns indices into np.sort(values)'s order and the values."""
    o = np.argsort(values, kind='stable')
    cw = np.cumsum(W[:, o], axis=1)
    idx = np.argmax(cw >= 0.5 * cw[:, -1:], axis=1)
    return idx, values[o][idx]


def q(x: np.ndarray, p: float) -> float:
    x = np.asarray(x)[np.isfinite(x)]
    return float(np.quantile(x, p)) if len(x) else float('nan')


def bounds(point: float, draws: Optional[np.ndarray]) -> Dict[str, object]:
    if draws is None:
        return dict(point=point)
    return dict(point=point, boot_mean=float(np.nanmean(draws)), se=float(np.nanstd(draws, ddof=1)),
                lb95=q(draws, 0.05), ub95=q(draws, 0.95), draws=int(np.isfinite(draws).sum()))


class Analysis:
    """Per-row frame data on the common mask (exact, from the per-pixel dumps) or, with mask='own', on each row's own
    apply_mask=False pixels (metrics from per_image.csv, curves from the sketches)."""

    def __init__(self, rows, sketches=None, meta=None, mask='common', weighting='frame', grid_step=0.001,
                 grid_max=2.0, families=None, min_pixels=MIN_PIXELS, need_curve=None):
        self.weighting, self.mask, self.min_pixels = weighting, mask, min_pixels
        self.need_curve = need_curve or (lambda key, mode: True)
        k = int(round(grid_max / grid_step))
        self.grid = np.arange(-k, k + 1) * grid_step
        self.zero = k
        self.rows = defaultdict(dict)        # (key, mode) -> fid -> csv row
        for r in rows:
            if families and r['family'] not in families:
                continue
            km = ((r['model'], r['tokens'], r['split']), r['mode'])
            if r['id'] in self.rows[km]:
                raise ValueError(f'duplicate row {km} {r["id"]} (from {r["_src"]})')
            self.rows[km][r['id']] = r
        self.rows = dict(self.rows)
        self.keys = sorted({km[0] for km in self.rows})
        self.qa = defaultdict(list)
        self.common_excluded = {}
        by_split = defaultdict(set)
        for (key, mode) in self.rows:
            by_split[key[2]].add((key, mode))
        self.incomplete = {}
        for split, kms in by_split.items():
            ids = {fid for km in kms for fid in self.rows[km]}
            for fid in ids:
                miss = [km for km in kms if fid not in self.rows[km]]
                if miss:
                    self.incomplete[fid] = f'absent from {len(miss)} of {len(kms)} {split} rows, e.g. {miss[0]}'
        self.data = self._common(meta or {}) if mask == 'common' else self._own(sketches or {})

    # --- frame data -------------------------------------------------------------------------------------------
    def _own(self, sketches):
        data = defaultdict(dict)
        for (key, mode), rows in self.rows.items():
            for fid, r in rows.items():
                if r['status'] != 'ok' or not np.isfinite(r['raw_absrel']):
                    continue
                s = sketches.get((key[0], key[1], key[2], fid, mode))
                if self.need_curve(key, mode) and (s is None or not s.get('r')):
                    raise KeyError(f'missing sketch for {key} {fid} {mode}')
                d = {k: r[k] for k in METRIC_KEYS}
                d.update(family=r['family'], group=r['group'], n=r['n'], n_excluded=r['n_excluded'],
                         focal_log_err=r['focal_log_err'],
                         curve=sketch_curve(s['r'], int(s['n']), self.grid) if self.need_curve(key, mode) else None)
                data[(key, mode)][fid] = d
        return data

    def _common(self, meta):
        """REG: a pixel is scored if it is GT-valid and every row of the table gives a finite positive depth there."""
        missing = [str(k) for k in self.keys if not (meta.get(k) or {}).get('dump_dir')]
        if missing:
            raise FileNotFoundError(f'per-pixel dumps unavailable for runs {missing}; the registered common mask needs '
                                    f'them (pass --mask own to analyse on per-row masks, labelled as a deviation)')
        data = defaultdict(dict)
        fids = sorted({fid for rows in self.rows.values() for fid in rows})
        for fid in fids:
            kms = [km for km, rows in self.rows.items() if fid in rows]
            failed = [km for km in kms if self.rows[km][fid]['status'] != 'ok' and
                      'too_few_pixels' not in self.rows[km][fid]['reason']]
            if failed:
                self.common_excluded[fid] = f'row failed: {failed[0]}'
                continue
            arrays, shas = {}, set()
            for key in {km[0] for km in kms}:
                p = Path(meta[key]['dump_dir']) / f'{fid}.npz'
                if not p.exists():
                    arrays = None
                    break
                with np.load(p, allow_pickle=False) as z:
                    shas.add(str(z['gt_valid_sha']))
                    for m in ('U', 'K'):
                        if m in z.files:
                            arrays[(key, m)] = z[m].astype(np.float64)
            if arrays is None:
                self.common_excluded[fid] = 'dump missing'
                continue
            if len(shas) != 1:
                raise ValueError(f'frame {fid}: GT-valid masks differ between runs (labels changed?)')
            lr = {}
            for key, mode in kms:
                base = arrays.get((key, 'U' if mode == 'Kc' else mode))
                if base is None:
                    lr = None
                    break
                kc = self.rows[(key, mode)][fid]['kc_factor']
                if mode == 'Kc' and not (np.isfinite(kc) and kc > 0):
                    lr = None
                    break
                lr[(key, mode)] = base + (math.log(kc) if mode == 'Kc' else 0.0)
            if lr is None:
                self.common_excluded[fid] = 'readout missing in dump'
                continue
            valid = np.logical_and.reduce([np.isfinite(v) for v in lr.values()])
            n = int(valid.sum())
            if n < self.min_pixels:
                self.common_excluded[fid] = f'common mask has {n} < {self.min_pixels} pixels'
                continue
            for km, v in lr.items():
                r = np.sort(np.exp(v[valid]))
                row = self.rows[km][fid]
                d = ratio_metrics(r)
                if int(row['n']) == n and np.isfinite(row['raw_absrel']):
                    self.qa['dump_vs_csv_raw_abs_err'].append(abs(d['raw_absrel'] - row['raw_absrel']))
                d.update(family=row['family'], group=row['group'], n=n, n_excluded=int(len(valid) - n),
                         focal_log_err=row['focal_log_err'],
                         curve=exact_curve(r, self.grid) if self.need_curve(*km) else None)
                data[km][fid] = d
        return data

    def ok(self, key, mode) -> Dict[str, dict]:
        return self.data.get((key, mode), {})

    def families(self, key, mode) -> List[str]:
        return sorted({d['family'] for d in self.ok(key, mode).values()})

    def per_image(self) -> List[dict]:
        out = []
        for (key, mode), rows in sorted(self.rows.items()):
            for fid, r in sorted(rows.items()):
                d = self.ok(key, mode).get(fid)
                base = dict(id=fid, family=r['family'], group=r['group'], split=key[2], model=key[0], tokens=key[1],
                            mode=mode, mask=self.mask)
                if d is None:
                    base.update(status='excluded', reason=self.common_excluded.get(fid) or r['reason'] or r['status'])
                else:
                    base.update(status='ok', reason='', n=d['n'], n_excluded=d['n_excluded'],
                                focal_log_err=d['focal_log_err'], **{k: d[k] for k in METRIC_KEYS})
                base.update(forward_s=r['forward_s'], mps_driver_peak=r['mps_driver_peak'])
                out.append(base)
        return out

    # --- descriptive --------------------------------------------------------------------------------------------
    def family_table(self) -> List[dict]:
        out = []
        for key in self.keys:
            for mode in MODES:
                rows = self.ok(key, mode)
                for fam in self.families(key, mode):
                    ds = [d for d in rows.values() if d['family'] == fam]
                    w = frame_weights([d['group'] for d in ds], self.weighting)

                    def mean(c):
                        v = np.array([d[c] for d in ds], np.float64)
                        k = np.isfinite(v)
                        return float(np.average(v[k], weights=w[k])) if k.any() else float('nan')
                    allr = [r for r in self.rows.get((key, mode), {}).values() if r['family'] == fam]
                    raw, orc = mean('raw_absrel'), mean('oracle_absrel')
                    out.append(dict(model=key[0], tokens=key[1], split=key[2], mode=mode, family=fam,
                                    n_frames=len(ds), n_groups=len({d['group'] for d in ds}),
                                    n_not_scored=len(allr) - len(ds), excluded_pixels=int(sum(d['n_excluded'] for d in ds)),
                                    M_raw=raw, mean_s_i=mean('s_i'), mean_signed_log=mean('signed_log'),
                                    M_oracle=orc, oracle_over_raw=orc / raw, M_medalign=mean('medalign_absrel'),
                                    mean_delta1=mean('delta1'), mean_focal_log_err=mean('focal_log_err')))
        return out

    # --- estimands ----------------------------------------------------------------------------------------------
    def _paired(self, kms: Sequence[tuple], fam: str) -> List[str]:
        sets = [{i for i, d in self.ok(*km).items() if d['family'] == fam} for km in kms]
        return sorted(set.intersection(*sets)) if sets else []

    def credit(self, mode, fam, teacher, t_off, base, draws=10000, seed=SEED, chunk=500):
        """Per family and mode: P, H_off(base), H_off(T_off), H = H_off(base) + P (primary), the task-brief variant
        H_off(T_off) + P and the AbsRel-optimal-constant H_off(T_off).  Dev frames are paired across the dev runs.
        kappa(T) uses EVERY train-bucket frame scored in the train run at T (a truncated train run at the other token
        count never shrinks it); train groups are drawn once per bootstrap draw over the union of the train frames and
        applied to each run's own frames; dev and train draws are independent; kappa is refitted in every draw."""
        dev = {t: ((teacher, t, 'dev_select'), mode) for t in (t_off, base)}
        trn = {t: ((teacher, t, 'train'), mode) for t in (t_off, base)}
        dev = {t: km for t, km in dev.items() if km in self.data}
        trn = {t: km for t, km in trn.items() if km in self.data}
        res = dict(family=fam, mode=mode, dev_runs=sorted(dev), train_runs=sorted(trn))
        if t_off not in dev:
            res['status'] = f'missing dev_select run at T_off={t_off}'
            return res, None
        dev_ids = self._paired(list(dev.values()), fam)
        if not dev_ids:
            res['status'] = 'no paired dev_select frames'
            return res, None
        dd = {t: self.ok(*km) for t, km in dev.items()}
        td = {t: self.ok(*km) for t, km in trn.items()}
        g_dev = [dd[t_off][i]['group'] for i in dev_ids]
        w_dev = frame_weights(g_dev, self.weighting)
        x = {t: np.array([dd[t][i]['raw_absrel'] for i in dev_ids]) for t in dd}
        cdev = {t: np.stack([dd[t][i]['curve'] for i in dev_ids]) for t in dd}
        tr_sets = {t: sorted(i for i, d in td[t].items() if d['family'] == fam) for t in td if t in dd}
        tr_sets = {t: ids for t, ids in tr_sets.items() if ids}
        all_tr = sorted(set().union(*tr_sets.values())) if tr_sets else []
        grp_of = {i: td[t][i]['group'] for t, ids in tr_sets.items() for i in ids}
        g_tr = [grp_of[i] for i in all_tr]
        pos = {i: j for j, i in enumerate(all_tr)}
        res.update(n_dev_frames=len(dev_ids), n_dev_groups=len(set(g_dev)), n_train_frames=len(all_tr),
                   n_train_frames_by_tokens={str(t): len(ids) for t, ids in sorted(tr_sets.items())},
                   n_train_groups=len(set(g_tr)))
        fits = {}
        for t, ids in tr_sets.items():
            s = np.array([td[t][i]['s_i'] for i in ids])
            s_sorted = np.sort(s, kind='stable')
            cs = np.stack([np.interp(s_sorted, self.grid, c) for c in cdev[t]])   # (n_dev, n_train_t)
            ctr = np.stack([td[t][i]['curve'] for i in ids])
            fits[t] = (s, cs, ctr, np.array([pos[i] for i in ids], np.int64),
                       frame_weights([grp_of[i] for i in ids], self.weighting))
        edge = float(self.grid[-1])
        roles = {t: [r for r, tt in (('toff', t_off), ('base', base)) if tt == t] for t in dd}

        def stats(W, V):
            sw = W.sum(1)
            m = {t: mm(W, x[t]) / sw for t in x}
            o = {'m_toff': m[t_off]}
            if base in m:
                o['m_base'] = m[base]
                o['p'] = np.log(m[t_off] / m[base])
            for t, (s, cs, ctr, cols, w_t) in fits.items():
                Vt = V[:, cols] * w_t                      # this run's train frames, multiplicity x frame weight
                empty = Vt.sum(1) <= 0                     # a draw holding none of this run's groups: no kappa
                idx, kap = wmedian_rows(s, Vt)
                m0 = mm(W, cdev[t][:, self.zero]) / sw
                mk = np.einsum('bf,fb->b', W, cs[:, idx]) / sw
                kap, mk = np.where(empty, np.nan, kap), np.where(empty, np.nan, mk)
                for role in roles[t]:
                    o[f'kappa_{role}'], o[f'm_ctl_{role}'], o[f'h_off_{role}'] = kap, mk, np.log(m0 / mk)
                if t == t_off:
                    io = np.argmin(mm(Vt, ctr), axis=1)
                    o['c_opt_toff'] = np.where(empty, np.nan, self.grid[io])
                    o['h_off_opt_toff'] = np.where(empty, np.nan, np.log(
                        m0 / (np.einsum('bf,fb->b', W, cdev[t][:, io]) / sw)))
            if 'p' in o and 'h_off_base' in o:
                o['h'] = o['h_off_base'] + o['p']                  # PRIMARY (REG)
            if 'p' in o and 'h_off_toff' in o:
                o['h_brief'] = o['h_off_toff'] + o['p']            # task-brief variant (sensitivity)
            return o

        V0 = np.ones((1, len(all_tr)))
        point = {k: float(v[0]) for k, v in stats(w_dev[None], V0).items()}
        res['point'] = point
        res['kappa_outside_grid'] = any(abs(v) >= edge for k, v in point.items() if k.startswith(('kappa', 'c_opt')))
        res['status'] = 'ok'
        enough = len(set(g_dev)) >= 2 and (not all_tr or res['n_train_groups'] >= 2)
        if not enough or draws <= 0:
            res['bootstrap'] = 'not estimable (fewer than 2 groups)' if draws > 0 else 'not run'
            return res, None
        rng = stable_seed(seed, f'credit|{teacher}|{t_off}|{base}|{mode}|{fam}')
        acc = defaultdict(list)
        for start in range(0, draws, chunk):
            b = min(chunk, draws - start)
            W = group_counts(g_dev, b, rng) * w_dev
            V = group_counts(g_tr, b, rng) if all_tr else np.zeros((b, 0))
            for k, v in stats(W, V).items():
                acc[k].append(v)
        boot = {k: np.concatenate(v) for k, v in acc.items()}
        res['bootstrap'] = {k: bounds(point[k], boot[k]) for k in point}
        return res, boot

    def paired_ratio(self, km_a, km_b, fam, draws=10000, seed=SEED, field='raw_absrel'):
        """log(M_a / M_b) on frames scored in both rows, with paired group-bootstrap draws."""
        ids = self._paired([km_a, km_b], fam)
        if not ids:
            return dict(family=fam, status='missing data', n_frames=0), None
        ra, rb = self.ok(*km_a), self.ok(*km_b)
        g = [ra[i]['group'] for i in ids]
        w = frame_weights(g, self.weighting)
        xa, xb = np.array([ra[i][field] for i in ids]), np.array([rb[i][field] for i in ids])
        point = float(np.log(mm(w, xa) / mm(w, xb)))
        res = dict(family=fam, status='ok', n_frames=len(ids), n_groups=len(set(g)), m_a=float(mm(w, xa) / w.sum()),
                   m_b=float(mm(w, xb) / w.sum()))
        if len(set(g)) < 2 or draws <= 0:
            res['log_ratio'] = dict(point=point)
            return res, None
        W = group_counts(g, draws, stable_seed(seed, f'ratio|{km_a}|{km_b}|{fam}|{field}')) * w
        boot = np.log(mm(W, xa) / mm(W, xb))
        res['log_ratio'] = bounds(point, boot)
        return res, boot

    def ratio_table(self, km_a, km_b, draws, seed, families=None):
        fams = sorted(set(self.families(*km_a)) & set(self.families(*km_b)))
        fams = [f for f in fams if not families or f in families]
        per = {f: self.paired_ratio(km_a, km_b, f, draws, seed) for f in fams}
        fam_ok = {f: (dict(r, point={'log_ratio': r['log_ratio']['point']}), None if b is None else {'log_ratio': b})
                  for f, (r, b) in per.items() if r['status'] == 'ok'}
        return dict(families={f: r for f, (r, _) in per.items()}, pooled=pooled(fam_ok, 'log_ratio'))


def pooled(per_family: Dict[str, Tuple[dict, Optional[dict]]], stat: str) -> Dict[str, object]:
    """Equal-weight mean over families (stratified bootstrap: families resampled independently, draws aligned)."""
    fams = sorted(f for f, (r, b) in per_family.items() if r.get('status') == 'ok' and stat in r.get('point', {}))
    excluded = sorted(set(per_family) - set(fams))
    if not fams:
        return dict(status='missing data', families=[], excluded_families=excluded)
    point = float(np.mean([per_family[f][0]['point'][stat] for f in fams]))
    out = dict(status='ok', families=fams, excluded_families=excluded)
    if all(per_family[f][1] is not None and stat in per_family[f][1] for f in fams):
        out.update(bounds(point, np.mean([per_family[f][1][stat] for f in fams], axis=0)))
    else:
        out.update(point=point, bootstrap='not estimable for: ' + ', '.join(
            f for f in fams if per_family[f][1] is None or stat not in per_family[f][1]))
    return out


def band_record(b: dict) -> Dict[str, object]:
    lb = 100 * b['lb95'] if b.get('lb95') is not None else float('nan')
    ub = 100 * b['ub95'] if b.get('ub95') is not None else float('nan')
    code, text = decision_band(lb, ub)
    return dict(code=code, text=text, lb_pct=lb, ub_pct=ub,
                point_pct=100 * b['point'] if b.get('point') is not None else float('nan'))


def check_buckets(rows, mode: str) -> Dict[str, object]:
    """Split labels must match R15 P0.4 bucket ranges (salt 'vod1'); kappa must see train-bucket frames only.  The
    bucket is RECOMPUTED from (family, group), never trusted from the CSV."""
    if mode == 'off':
        return dict(mode='off', note='bucket/split consistency NOT checked (--bucket-check off)')
    bad, cache = [], {}
    for r in rows:
        key = (r['family'], r['group'], r['split'], r.get('bucket'))
        if key not in cache:
            cache[key] = bucket_problem(*key)
        if cache[key]:
            bad.append(dict(id=r['id'], split=r['split'], bucket=r.get('bucket'), why=cache[key]))
    res = dict(mode=mode, rows=len(rows), frames=len({r['id'] for r in rows}), mismatches=len(bad), examples=bad[:10])
    n_est = sum(1 for r in rows if r['split'] == 'dev_estimate')
    if n_est:
        res['dev_estimate_rows'] = n_est
        if mode == 'error':
            raise ValueError('dev_estimate rows supplied to analyze; dev-estimate is read once on the frozen candidate')
    if bad and mode == 'error':
        raise ValueError(f'{len(bad)} rows whose split does not match their bucket, e.g. {bad[:3]}; check the '
                         f'bucket salt/spelling or pass --bucket-check warn')
    return res


def analyze(args) -> int:
    paths = [Path(p) for p in args.runs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tee_streams(out):
        (out / 'command.txt').write_text(' '.join(shlex.quote(a) for a in getattr(args, 'argv', sys.argv)) + '\n')
        rows = read_rows(paths)
        meta = run_meta(paths)
        config = dict(vars(args), inputs=[dict(path=str(p), sha256=sha256_file(p)) for p in paths])
        config.pop('argv', None)
        write_json(out / 'config.json', config)
        write_json(out / 'environment.json', environment(None))
        bucket = check_buckets(rows, args.bucket_check)
        fams = [f for f in args.families.split(',') if f] if args.families else None
        L, T, B0 = args.teacher, args.t_off, args.base_tokens
        row_0a = T <= 1800                               # R17 row 0a (VOD-PREREG section 4.5 and VOD-E003)
        protocol_ok = (all(v['protocol'].get('decode_grid') == 'image' and v['protocol'].get('max_area') == MAX_AREA
                           and v['protocol'].get('min_pixels') == MIN_PIXELS for v in meta.values())
                       and not any(r.get('score_grid') == GRID_RESAMPLED for r in rows))
        A = Analysis(rows, read_sketches(paths) if args.mask == 'own' else None, meta, args.mask, args.weighting,
                     args.grid_step, args.grid_max, set(fams) if fams else None, args.min_pixels,
                     need_curve=lambda key, mode: key[0] == L and mode in CREDIT_MODES)
        dev = lambda t, m, model=L: ((model, t, 'dev_select'), m)  # noqa: E731
        protocols = {str(k): v['protocol'] for k, v in meta.items()}
        summary = dict(
            experiment='VOD-E003 teacher baselines and the K credit (P0.5; R17 row 3; ctl)',
            exposure=EXPOSURE, proxy_note=PROXY,
            settings=dict(teacher=L, t_off=T, base_tokens=B0, seed=args.seed, draws=args.draws, mask=args.mask,
                          weighting=args.weighting, grid_step=args.grid_step, grid_max=args.grid_max,
                          min_pixels=args.min_pixels, families=fams or 'all present',
                          registered=(args.mask == 'common' and args.weighting == 'frame' and args.seed == SEED
                                      and args.draws == 10000 and args.min_pixels == MIN_PIXELS and protocol_ok),
                          run_protocols_registered=protocol_ok,
                          bound='one-sided 95%: LB = 5th, UB = 95th percentile of the group bootstrap',
                          units='log ratios x100 = percent of natural-log units'),
            protocols=protocols, inputs=config['inputs'], bucket_check=bucket,
            runs=[dict(model=k[0], tokens=k[1], split=k[2], mode=m, rows=len(A.rows.get((k, m), {})),
                       scored=len(A.ok(k, m)), not_scored=len(A.rows.get((k, m), {})) - len(A.ok(k, m)))
                  for k in A.keys for m in MODES],
            common_mask=dict(excluded_frames=len(A.common_excluded), examples=dict(list(A.common_excluded.items())[:10]),
                             dump_vs_csv_raw_max_abs_err=max(A.qa['dump_vs_csv_raw_abs_err'], default=None))
            if args.mask == 'common' else dict(note='NOT the registered common mask (--mask own): per-row masks'),
            incomplete_frames=dict(n=len(A.incomplete), examples=dict(list(A.incomplete.items())[:10]),
                                   note='frames missing from some rows of their split (truncated or partial runs); '
                                        'paired estimands use only frames present in every row they compare'))
        per_image = A.per_image()
        write_csv(out / 'per_image.csv', per_image)
        table = A.family_table()
        summary['family_table'] = table
        write_csv(out / 'family_table.csv', table)
        # credit read (decisive: pooled K primary)
        credit = {}
        for mode in CREDIT_MODES:
            per = {f: A.credit(mode, f, L, T, B0, args.draws, args.seed) for f in A.families(*dev(T, mode))}
            pool = {s: pooled(per, s) for s in ('h', 'p', 'h_off_base', 'h_off_toff', 'h_brief', 'h_off_opt_toff',
                                                'kappa_base', 'kappa_toff', 'c_opt_toff')}
            # REG: primary H = H_off(base) + P with the secondary H_off(T_off) (lower band decides); if row 0a fires
            # (T_off <= 1800) the drift credit is dropped: the decisive read is H_off(T_off) and there is no secondary
            prim_key, sec_key = ('h_off_toff', None) if row_0a else ('h', 'h_off_toff')
            fam_view = {}
            for f, (r, _) in per.items():
                bs = r.get('bootstrap') if isinstance(r.get('bootstrap'), dict) else {}
                pt = r.get('point', {})
                fam_view[f] = dict(r, band_primary=band_record(bs.get(prim_key) or {'point': pt.get(prim_key)}),
                                   band_secondary=None if sec_key is None else
                                   band_record(bs.get(sec_key) or {'point': pt.get(sec_key)}))
            primary = band_record(pool[prim_key])
            secondary = None if sec_key is None else band_record(pool[sec_key])
            entry = dict(families=fam_view, pooled=pool, decisive_read=prim_key, secondary_read=sec_key,
                         band_primary=primary, band_secondary=secondary,
                         decision_band=primary['code'] if secondary is None else
                         lower_band(primary['code'], secondary['code']))
            entry['decision_text'] = dict(BANDS_TEXT).get(entry['decision_band'], primary['text'])
            if mode == 'U':
                entry['note'] = 'H_U is diagnostic; no band is registered for U (read against the Step 7 U needs)'
                entry['u_needs_pct'] = U_NEEDS_PCT
            credit[mode] = entry
        credit['definitions'] = dict(
            primary=(f'ROW 0a (T_off={T} <= 1800): decisive read H_off(T_off) = log M(L@T_off) - log M(e^kappa(T_off) '
                     f'L@T_off), kappa from train-bucket L@T_off; no secondary read' if row_0a else
                     'H = H_off(base) + P = log M(L@T_off) - log M(e^kappa(base) L@base)'),
            secondary=(None if row_0a else
                       f'H_off(T_off={T}); the lower of the primary and secondary bands decides (REG)'),
            brief_variant='H_off(T_off) + P (task-brief definition; may double-count; never decides)',
            opt_variant='H_off(T_off) with the AbsRel-optimal pooled train constant (sensitivity; never decides)',
            kappa='weighted lower median of s_i over train-bucket frames (research_reset/evaluation/metrics.py)')
        if row_0a:
            credit['row_0a'] = (f'T_off={T} <= 1,800: the drift credit is dropped (R17 row 0a); the decision uses '
                                f'H_off(T_off) only; P and H = H_off(base) + P are diagnostics and must not count')
        summary['credit'] = credit
        # kills
        pu = credit['U']['pooled']['p']
        fw = A.ratio_table(dev(T, 'Kc'), dev(T, 'K'), args.draws, args.seed, fams)
        av2 = {(r['mode']): r for r in table if r['family'] == args.av2_family and r['model'] == L and
               r['tokens'] == T and r['split'] == 'dev_select'}
        drop = (av2['K']['M_oracle'] - av2['Kc']['M_oracle']) if 'K' in av2 and 'Kc' in av2 else None
        fw_ub = fw['pooled'].get('ub95')
        summary['kills'] = dict(
            u_drift=dict(rule='KILL the U drift credit if the LB of mean_d P_U,d <= 0', lb=pu.get('lb95'),
                         kill=None if pu.get('lb95') is None else bool(pu['lb95'] <= 0)),
            fwl_1=dict(rule='KILL the fwl-1 credit if the UB of mean log(K_c/K_a) >= 0 and the AV2 oracle-scalar drops '
                            'by < 0.001', mean_log_kc_over_ka=fw, av2_oracle_drop=drop,
                       kill=None if fw_ub is None or drop is None else bool(fw_ub >= 0 and drop < 0.001)),
            gt_first={m: dict(share=(av2[m]['oracle_over_raw'] if m in av2 else None),
                              kill=(bool(av2[m]['oracle_over_raw'] < 0.5) if m in av2 else None))
                      for m in CREDIT_MODES},
            gt_first_rule='KILL GT-first if the AV2 aligned/raw share is < 0.5 (aligned = oracle-scalar; per mode)')
        # T* rule
        ts = {m: A.ratio_table(dev(1200, m, 'vitl'), dev(1800, m, 'vitl'), args.draws, args.seed, fams)
              for m in CREDIT_MODES}
        ratio = {m: math.exp(ts[m]['pooled']['point']) if ts[m]['pooled'].get('status') == 'ok' else None
                 for m in CREDIT_MODES}
        summary['t_star'] = dict(rule=tstar_rule(ratio['U'], ratio['K']), by_mode=ts)
        # CAP-LEDGER (B vs L), KFI and W4 are in family_table (mean_focal_log_err, oracle_over_raw)
        cap = []
        for t in sorted({T, B0}):
            kb, kl = (('vitb', t, 'dev_select')), (('vitl', t, 'dev_select'))
            nb, nl = (meta.get(kb) or {}).get('params'), (meta.get(kl) or {}).get('params')
            for m in CREDIT_MODES:
                if (kb, m) in A.data and (kl, m) in A.data:
                    tab = A.ratio_table((kb, m), (kl, m), args.draws, args.seed, fams)
                    for f, r in tab['families'].items():
                        lr = r.get('log_ratio', {}).get('point')
                        cap.append(dict(tokens=t, mode=m, family=f, log_MB_over_ML=r.get('log_ratio'),
                                        alpha=(lr / math.log(nl / nb)) if (lr is not None and nb and nl) else None,
                                        params_B=nb, params_L=nl))
        summary['cap_ledger'] = cap
        write_json(out / 'summary.json', summary)
        report = text_report(summary)
        (out / 'report.txt').write_text(report)
        print(report, flush=True)
    return 0


BANDS_TEXT = tuple((c, t) for c, _, _, t in BANDS) + (BETWEEN,)


def _fmt(b: dict) -> str:
    if not isinstance(b, dict) or b.get('point') is None:
        return 'n/a'
    s = f"{100 * b['point']:+.2f}"
    if b.get('lb95') is not None:
        s += f" [LB {100 * b['lb95']:+.2f}, UB {100 * b['ub95']:+.2f}]"
    return s


def text_report(s: dict) -> str:
    L = ['VOD-E003 teacher baselines (diagnostic only; exposed families)', 'Exposure: ' + s['exposure'], '',
         f"mask={s['settings']['mask']} registered_settings={s['settings']['registered']}",
         'M_d (mean raw AbsRel), mean s_i and M_oracle by row, family and readout:']
    for r in s['family_table']:
        L.append(f"  {r['model']}@{r['tokens']} {r['split']:<10} {r['mode']:<2} {r['family']:<12} n={r['n_frames']:>4} "
                 f"g={r['n_groups']:>3} M={r['M_raw']:.4f} s_i={r['mean_s_i']:+.4f} oracle={r['M_oracle']:.4f} "
                 f"not_scored={r['n_not_scored']}")
    L += ['', f"T* rule: {s['t_star']['rule']}", '', 'Credit (percent = 100 x natural log):']
    for mode in CREDIT_MODES:
        c = s['credit'][mode]
        p = c['pooled']
        L.append(f"  {mode}: H {_fmt(p['h'])} = H_off(base) {_fmt(p['h_off_base'])} + P {_fmt(p['p'])}; "
                 f"secondary H_off(T_off) {_fmt(p['h_off_toff'])}; families {p['h'].get('families')} "
                 f"(excluded {p['h'].get('excluded_families')})")
        sec = c['band_secondary']['code'] if c.get('band_secondary') else 'none (row 0a)'
        L.append(f"     decisive read {c.get('decisive_read')}: band primary={c['band_primary']['code']} "
                 f"secondary={sec} -> decision {c['decision_band']}: {c['decision_text']}")
        L.append(f"     sensitivity: brief H_off(T_off)+P {_fmt(p['h_brief'])}; AbsRel-opt constant "
                 f"{_fmt(p['h_off_opt_toff'])}")
    if 'row_0a' in s['credit']:
        L.append('  ' + s['credit']['row_0a'])
    k = s['kills']
    L += ['', f"Kills: U drift kill={k['u_drift']['kill']} (LB {k['u_drift']['lb']}); fwl-1 kill={k['fwl_1']['kill']} "
              f"(AV2 oracle drop {k['fwl_1']['av2_oracle_drop']}); GT-first {k['gt_first']}",
          '', 'Proxy: ' + s['proxy_note']]
    return '\n'.join(L) + '\n'


# ----------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='python -m research_reset.vodepth.teacher_eval')
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='teacher inference + per-frame scoring (U, K = K_a, Kc)')
    r.add_argument('--model', choices=sorted(MODELS), required=True)
    r.add_argument('--tokens', type=int, required=True)
    r.add_argument('--frames', required=True, help='frames.jsonl (see module docstring)')
    r.add_argument('--out', required=True, help='row folder, e.g. .../experiments/VOD-E003_teacher/L3600_dev')
    r.add_argument('--data-root', default=None, help='npz root (default: folder of the frames file)')
    r.add_argument('--splits', default='train,dev_select', help='splits to process; others are excluded and counted')
    r.add_argument('--weights', default=None, help='checkpoint path (default: vodepth.assets lookup / RR_CKPT_*)')
    r.add_argument('--expect-sha', default='pinned', help="'pinned' (depthModelMax/v5/models.py), 'none' or a hex")
    r.add_argument('--device', default='mps', help='mps (default; CPU fallback is logged) | cpu | auto')
    r.add_argument('--max-area', type=int, default=MAX_AREA, help='input pixel cap (REG 400,000; 0 = none)')
    r.add_argument('--decode-grid', choices=('image', 'gt'), default='image',
                   help="image = REG; gt = S7 (only matters with --grid-mismatch resample)")
    r.add_argument('--grid-mismatch', choices=('error', 'resample'), default='error',
                   help="RGB and GT on different grids (cohort layout 's7'): error = REG (needs layout 'native'); "
                        "resample = labelled deviation (prediction resampled to the GT grid)")
    r.add_argument('--min-pixels', type=int, default=MIN_PIXELS, help='REG 50')
    r.add_argument('--bucket-check', choices=('error', 'warn', 'off'), default='error',
                   help="split labels vs group_bucket(family, group, 'vod1') (recomputed)")
    r.add_argument('--separate-k-forward', action='store_true', help='second forward for K (default: shared)')
    r.add_argument('--order', choices=('interleave', 'file'), default='interleave')
    r.add_argument('--limit', type=int, default=0)
    r.add_argument('--resume', action='store_true')
    r.add_argument('--warmup', type=int, default=3, help='first frames excluded from the per-frame time median')
    r.add_argument('--bench-warmup', type=int, default=5)
    r.add_argument('--bench-repeats', type=int, default=50, help='fixed-input latency runs on the first frame; 0=off')
    r.add_argument('--memlog', choices=('e001', 'off'), default='e001', help='E001 memory logger in the scoring pass')
    r.add_argument('--memlog-depth', type=int, default=2, help='module depth of the E001 logger phases')
    r.add_argument('--dump-dir', default=None, help=f'per-pixel dumps (default {DUMP_ROOT}/<out parent>__<out name>)')
    r.add_argument('--dump-dtype', choices=('float16', 'float32'), default='float16')
    r.add_argument('--no-dump', action='store_true', help='no per-pixel dump (analyze then needs --mask own)')
    r.add_argument('--sketch-bins', type=int, default=SKETCH_BINS)
    r.add_argument('--max-minutes', type=float, default=90.0)
    r.add_argument('--max-mps-bytes', type=float, default=12.5e9)
    r.add_argument('--min-free-pct', type=int, default=20)
    r.add_argument('--max-swap-growth-mib', type=float, default=768.0)
    r.add_argument('--guard-every', type=int, default=5)
    r.add_argument('--max-consecutive-failures', type=int, default=5)
    r.add_argument('--empty-cache-every', type=int, default=0)
    r.add_argument('--log-every', type=int, default=10)
    r.add_argument('--fsync-every', type=int, default=10)
    a = sub.add_parser('analyze', help='VOD-E003 tables, credit read with bands, kills, T*, CAP-LEDGER')
    a.add_argument('--runs', nargs='+', required=True, help='per_image.csv of every row (config.json beside each)')
    a.add_argument('--out', required=True)
    a.add_argument('--t-off', type=int, required=True)
    a.add_argument('--base-tokens', type=int, default=1200)
    a.add_argument('--teacher', default='vitl')
    a.add_argument('--seed', type=int, default=SEED)
    a.add_argument('--draws', type=int, default=10000)
    a.add_argument('--mask', choices=('common', 'own'), default='common', help='common = REG (needs the dumps)')
    a.add_argument('--weighting', choices=('frame', 'group'), default='frame')
    a.add_argument('--min-pixels', type=int, default=MIN_PIXELS)
    a.add_argument('--grid-step', type=float, default=0.001)
    a.add_argument('--grid-max', type=float, default=2.0)
    a.add_argument('--families', default='', help='comma list (default: all present); exclusions must be labelled')
    a.add_argument('--av2-family', default=AV2)
    a.add_argument('--bucket-check', choices=('error', 'warn', 'off'), default='error')
    return p


def _on_sigterm(signum, frame):
    raise KeyboardInterrupt(f'signal {signum}')


def main(argc: int, *argv: str) -> int:
    args = parser().parse_args(list(argv[1:]))
    args.argv = ['python', '-m', 'research_reset.vodepth.teacher_eval', *argv[1:]]
    if args.cmd == 'run':
        prepare_env()
        signal.signal(signal.SIGTERM, _on_sigterm)     # partial results and summary.json are still written
        return run(args)
    return analyze(args)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
