"""VO-Depth P1 runners (Mac): P1a exactness, P1b block drops, P1c zero-shot tying fidelity, P1d ridge depth probe.

Plan of record: reasonedIdeas/REASONED_IDEAS.md, Round 15 P1 table and rules 1-4 (zero-shot results are diagnostic
only, rule 3) and Round 17 17.5 rows 5-6 (I3 alignment, 2r split, spectrum, F8 control). The tying maths is in
tying.py. Nothing here downloads; weights are read from local .pth files with weights_only=True.

Usage (repository root, shared env active; M = the cohort frames.jsonl, e.g.
DepthModelMax_Research/.scratch/v5_macos_20261216/vod/data/s7/frames.jsonl). Each run writes one experiment directory
DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E###_<name>/ with config.json, command.txt,
stdout.txt, stderr.txt, environment.json, progress.json, frames.csv, per_image.csv (+ extra tables, including the
VOD-PREREG E004 names p1a_exactness.csv, p1b_skip.csv, p1c_fidelity.csv, i3_pairs.csv, p1d_probe.csv) and
summary.json (status complete | partial | aborted | interrupted | failed; exit code 0 | 0 | 3 | 130 | 1). Rows are
flushed as they are produced; --max-minutes stops starting new work and records the rest as "not run"; --resume
--exp-id continues a run. Memory guards (VOD-PREREG §3): --max-rss-gb (RSS and MPS driver), --min-free-pct 20,
--max-swap-growth-mib 768.
  python -m research_reset.vodepth.p1 p1a --manifest M --roles dev_select [--n-images 8]   # float64 CPU, forced
  python -m research_reset.vodepth.p1 p1b --manifest M --roles dev_select --device mps [--n-images 120]
  python -m research_reset.vodepth.p1 p1c --manifest M --roles dev_select --device mps --p1b DIR_P1B
  python -m research_reset.vodepth.p1 p1d --manifest M --roles dev_select --device mps --p1b DIR_P1B --p1c DIR_P1C
Options shared by p1c/p1d: --variants (NAME[@r1/r2][:mode1/mode2] items; default = the registered sets), --ranks
(32,64), --modes (vanilla,i3,split,i3split), --whiten off|on|both (activation-whitened LoRA / split initialisation;
off by default).

Registered settings (DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-PREREG.md §5, §6, E004),
all CLI defaults: fidelity subset = 120 dev-select frames split equally over the families (salt 'vod1-fid120'),
P1a = its first 8 (--pool 120 --n-images 8); P1d = 240 frames by salt 'vod1-p1d'; group_kfold salt 'vod1-probe';
ridge lambda grid {1e-2, ..., 1e4} (penalty lambda ||w||^2); bootstrap clustered by (family, group), stratified
by family, 10,000 draws, seed 20261224; row 5 at r = 32 with C_u over the whole fidelity subset.

Images: cohort .npz files with rgb (HxWx3 or 3xHxW, uint8 or [0,1] float), depth (metres; non-finite or <= 0 is
invalid), optional valid mask and K (unused here). The manifest (jsonl, json or csv) gives per frame an id, the npz
path (or <data-dir>/<id>.npz), dataset and group. Frames are kept only if group_bucket(dataset, group, 'vod1') is in
the dev-select range [80, 89] (Round 15 P0.4) unless --no-bucket-filter is given. A hashed subset (sha256 of
'<salt>:<id>'; family-balanced with --balance) picks the n images. Preprocessing follows DINOv2: RGB in [0,1],
ImageNet mean/std, bilinear (antialiased) resize to (14 h_p, 14 w_p) with h_p w_p ~= --tokens at the aspect ratio.

Definitions used in the outputs:
  tap relative MSE   rel_k = sum_tokens ||f_X - f_L||^2 / sum_tokens ||f_L||^2 over patch tokens of tap k, after the
                     tap normalisation (--tap-norm, default 'ln' = parameter-free per-token LayerNorm, i.e. the
                     student's per-tap LN at init); f_L is untied DINOv2-L at taps 6, 12, 18, 24. rel_mean = mean of
                     the 4 taps; "tap-4" = rel_4. cos_k = mean token cosine; cls_k = CLS cosine.
  P1b positions      a skip keeps every other block in place; taps are read at the original depth positions (after
                     B5, B11, B17, B23), so a skipped tap block reads the stream of the block before it.
  whitened residual  R_p = sum_{u, matrices} tr(E_u C_u E_u^T) / sum_{u, matrices} tr(W_u C_u W_u^T) (a ratio of
                     sums over both applications u and the 4 matrices), E_u = W_u - W_s - dW_u for the plain-SVD LoRA,
                     C_u = untied input second moment (tying.py). cut_p = 1 - R_p(i3) / R_p(vanilla) at the decision
                     rank (default 32); I3 is killed if median_p cut_p < 0.15.
  probe G            per image: SI-log RMSE = sqrt(mean(e^2) - mean(e)^2), e = predicted - true mean-removed log
                     depth on labelled patches (natural log units); G = mean over images. Features: the 4 taps after
                     --tap-norm, concatenated, centred per image; target: patch-mean log depth (cells with >=
                     --min-pixels valid label pixels), centred per image. Ridge penalty lambda ||w||^2 (--ridge-penalty
                     scaled: lambda n sum_j var_j w_j^2); lambda chosen by inner group CV inside each outer fold (no
                     outer leakage). Group-wise 5-fold CV (research_reset.data.interface.group_kfold, stratified by
                     dataset). Bootstrap unit: (family, group), stratified by family; two-sided 95% percentile CIs.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.data.interface import group_bucket, group_kfold  # noqa: E402
from depthModelMax.v5 import backend  # noqa: E402

SCRATCH = REPO / 'DepthModelMax_Research' / '.scratch' / 'v5_macos_20261216' / 'vod'
EXPERIMENTS = REPO / 'DepthModelMax_Research' / 'campaigns' / 'v5_macos_20261216' / 'experiments'
SHARED_HUB = Path.home() / '.cache' / 'torch' / 'hub' / 'checkpoints'      # pre-existing shared cache: read only
# same locations as research_reset/vodepth/assets.py ASSETS['dinov2_vit*14'] (path, then read-only reuse)
DEFAULT_L = (SCRATCH / 'weights' / 'dinov2' / 'dinov2_vitl14_pretrain.pth', SCRATCH / 'weights' / 'dinov2_vitl14_pretrain.pth',
             SHARED_HUB / 'dinov2_vitl14_pretrain.pth')
DEFAULT_B = (SCRATCH / 'weights' / 'dinov2' / 'dinov2_vitb14_pretrain.pth', SCRATCH / 'weights' / 'dinov2_vitb14_pretrain.pth',
             SHARED_HUB / 'dinov2_vitb14_pretrain.pth')
USE_ASSETS = True       # use research_reset.vodepth.assets.setup()/environment() (tests switch this off)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SALT = 'vod1'
DEV_SELECT = (80, 89)
EXACT_TOL = 1e-6                       # P1a: max|delta| <= 1e-6 x RMS(tap)
SPLIT_EXACT_TOL = 1e-10                # P1a (VOD-PREREG E004): max|W_u - (W_s + dW_u)| <= 1e-10 x max|W_u|, rank-2r pair
I3_MIN_CUT, I3_MIN_BETTER, SPLIT_MAX_WORSE = 0.15, 7 / 9, 5 / 9   # Round 17 row 5
RULE4_MARGIN = 0.30                    # Round 15 rule 4
# Registered in DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-PREREG.md (§5, §6, VOD-E004)
FID_SALT = f'{SALT}-fid120'            # fidelity subset: 120 frames split equally over the families; P1a = first 8
FID_POOL = 120
P1D_SALT = f'{SALT}-p1d'               # P1d: 240 dev-select frames by this salted hash
FOLD_SALT = f'{SALT}-probe'            # P1d: group_kfold salt
BOOT_SEED = 20261224                   # group bootstrap seed (clustered by group, stratified by family, 10,000 draws)
DECISION_RANK = 32                     # row 5: whitened residual and per-pair tap-4 test at svd32
PROBE_LAMBDAS = '1e-2,1e-1,1,10,100,1e3,1e4'   # P1d ridge lambda grid (standard ridge penalty lambda * ||w||^2)
MIN_FREE_PCT, MAX_SWAP_GROWTH_MIB = 20, 768    # stop if free memory < 20% or swap grows > 768 MiB (l.4142)
P1C_VARIANTS = 'T22:vanilla,D22,T24:vanilla,F9:vanilla/i3/i3split,F8@64:vanilla/i3/i3split'   # l.4289 + l.5545
P1D_VARIANTS = 'T22:vanilla,T24:vanilla,F9,F8@64'


class GuardError(RuntimeError):
    pass


# --------------------------------------------------------------------------------------------------------------------
# Run directory, logs and records
# --------------------------------------------------------------------------------------------------------------------
class Tee(io.TextIOBase):
    def __init__(self, stream, path):
        self.stream = stream
        self.file = open(path, 'a', buffering=1)

    def write(self, s):
        self.stream.write(s)
        self.file.write(s)
        self.file.flush()
        return len(s)

    def flush(self):
        self.stream.flush()
        self.file.flush()


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (Path, torch.device, torch.dtype)):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return repr(o)


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=_jsonable, allow_nan=True))
    os.replace(tmp, path)


class CsvSink:
    """Append-only CSV with a fixed header; every row is flushed (and fsynced) immediately."""

    def __init__(self, path: Path, fields: Sequence[str]):
        self.path = path
        self.fields = list(fields)
        new = not path.exists() or path.stat().st_size == 0
        self.f = open(path, 'a', newline='')
        self.w = csv.DictWriter(self.f, fieldnames=self.fields, extrasaction='ignore', restval='')
        if new:
            self.w.writeheader()
            self.f.flush()

    def write(self, row: dict) -> None:
        self.w.writerow({k: _fmt(v) for k, v in row.items()})
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self):
        self.f.close()


def _fmt(v):
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return json.dumps(v, default=_jsonable)
    return v


def read_csv(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def allocate_dir(exp_id: Optional[str], name: str, resume: bool, root: Path = EXPERIMENTS) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if exp_id:
        out = root / f'{exp_id}_{name}'
        if out.exists() and not resume:
            raise FileExistsError(f'{out} exists; pass --resume to continue it or choose another --exp-id')
        out.mkdir(parents=True, exist_ok=True)
        return out
    if resume:
        raise ValueError('--resume needs --exp-id')
    nums = [int(m.group(1)) for p in root.iterdir() for m in [re.match(r'VOD-E(\d{3})_', p.name)] if m]
    n = max(nums, default=0) + 1
    while True:
        out = root / f'VOD-E{n:03d}_{name}'
        try:
            out.mkdir(parents=False, exist_ok=False)
            return out
        except FileExistsError:
            n += 1


class Run:
    def __init__(self, out: Path, argv: Sequence[str], config: dict, resume: bool = False):
        self.out = out
        self.t0 = time.time()
        self.resume = resume
        self._stdout, self._stderr = sys.stdout, sys.stderr
        # Round 15 §2.4 record names (as assets.Experiment and teacher_eval): stdout.txt, stderr.txt
        sys.stdout = Tee(sys.__stdout__ if self._stdout is None else self._stdout, out / 'stdout.txt')
        sys.stderr = Tee(sys.__stderr__ if self._stderr is None else self._stderr, out / 'stderr.txt')
        cmd = shlex.join([sys.executable, '-m', 'research_reset.vodepth.p1', *argv])
        with open(out / 'command.txt', 'a') as f:
            f.write(f'# {time.strftime("%Y-%m-%dT%H:%M:%S%z")} cwd={os.getcwd()}\n{cmd}\n')
        config = json.loads(json.dumps(config, default=_jsonable))
        if resume and (out / 'config.json').exists():
            old = json.loads((out / 'config.json').read_text())
            atomic_json(out / f'config.resume{int(self.t0)}.json', config)
            if {k: v for k, v in old.items() if k != 'resume'} != {k: v for k, v in config.items() if k != 'resume'}:
                print('WARNING: --resume with a different configuration; see config.resume*.json', flush=True)
        else:
            atomic_json(out / 'config.json', config)
        self.sinks: Dict[str, CsvSink] = {}
        self.progress_state: Dict[str, object] = {'status': 'running', 'started': self.t0}
        # memory-safety limits read by check_guards (main() fills them from the CLI; None = not checked)
        self.limits: Dict[str, Optional[float]] = dict(min_free_pct=None, max_swap_growth_mib=None, swap0_mib=None)
        self.write_progress()

    def sink(self, name: str, fields: Sequence[str]) -> CsvSink:
        if name not in self.sinks:
            self.sinks[name] = CsvSink(self.out / name, fields)
        return self.sinks[name]

    def write_progress(self, **kw):
        self.progress_state.update(kw)
        self.progress_state['elapsed_s'] = time.time() - self.t0
        atomic_json(self.out / 'progress.json', self.progress_state)

    def log(self, msg: str):
        print(f'[{time.time() - self.t0:8.1f}s] {msg}', flush=True)

    def close(self):
        for s in self.sinks.values():
            s.close()
        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, Tee):
                stream.file.close()
        sys.stdout, sys.stderr = self._stdout, self._stderr


def _git(*args) -> str:
    try:
        return subprocess.run(['git', *args], cwd=REPO, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:      # noqa: BLE001  (recorded, not fatal)
        return f'error: {e}'


def vodepth_digest() -> dict:
    files = sorted((REPO / 'research_reset' / 'vodepth').glob('*.py'))
    per = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    combined = hashlib.sha256(''.join(f'{k}:{v}\n' for k, v in sorted(per.items())).encode()).hexdigest()
    return {'files': per, 'combined': combined}


def environment(device, weights: Dict[str, Path], frames, extra=None, base_env=None) -> dict:
    """assets.environment() (scratch, ledger, git, code digests) when available, plus this run's device, weights
    digests, DINOv2 code digest and frame list digest."""
    env = dict(base_env or {})
    env.update(backend.environment_report())
    try:
        from depthModelMax.v5.config import code_identity
        env['code_identity'] = code_identity()
    except Exception as e:      # noqa: BLE001
        env['code_identity'] = f'error: {e}'
    env.update(numpy=np.__version__, scipy=__import__('scipy').__version__, machine=platform.machine(),
               cpu_count=os.cpu_count(), torch_threads=torch.get_num_threads(), device=str(device),
               time=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    try:
        env['ram_bytes'] = int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True).stdout)
    except Exception:           # noqa: BLE001
        env['ram_bytes'] = None
    env['disk_free_bytes'] = shutil.disk_usage(REPO).free
    env.setdefault('git_head', _git('rev-parse', 'HEAD'))
    env['git_status_vodepth_v5'] = _git('status', '--porcelain', '--', 'research_reset/vodepth', 'depthModelMax/v5')
    env.setdefault('vodepth_sha256', vodepth_digest())      # assets.py scheme when available (one scheme per build)
    env['dinov2_code'] = T.dinov2_code_digest()
    env['weights'] = {k: {'path': str(p), 'bytes': p.stat().st_size, 'sha256': T.sha256_file(p)}
                      for k, p in weights.items() if p is not None}
    ids = [f.id for f in frames]
    env['frames'] = {'n': len(ids), 'ids_sha256': hashlib.sha256('\n'.join(ids).encode()).hexdigest()}
    env['scratch_env'] = {k: os.environ.get(k) for k in ('HF_HOME', 'TORCH_HOME', 'TMPDIR', 'HF_HUB_OFFLINE')}
    env.update(extra or {})
    return env


def scratch_env() -> None:
    """Campaign-controlled caches (AGENTS §4). Pre-existing shared caches are only read by explicit path."""
    for key, sub in (('HF_HOME', 'cache/hf'), ('TORCH_HOME', 'cache/torch'), ('TMPDIR', 'cache/tmp')):
        p = SCRATCH / sub
        p.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(p)
    os.environ['HF_HUB_OFFLINE'] = '1'
    tempfile.tempdir = None


# --------------------------------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class Frame:
    id: str
    path: Path
    dataset: str = ''
    group: str = ''
    bucket: Optional[int] = None
    role: str = ''


@dataclass(eq=False)
class Item:
    frame: Frame
    x: torch.Tensor                  # (1, 3, 14 h_p, 14 w_p) float32, normalised
    grid: Tuple[int, int]
    y: Optional[np.ndarray] = None   # patch-mean log depth (uncentred), float64
    idx: Optional[np.ndarray] = None  # flat patch indices of y
    label_pixels: int = 0


def _first(rec: dict, keys: Sequence[str], default=None):
    for k in keys:
        if k in rec and rec[k] not in (None, ''):
            return rec[k]
    return default


def read_records(path: Path) -> List[dict]:
    text = path.read_text()
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if path.suffix == '.csv':
        return list(csv.DictReader(io.StringIO(text)))
    obj = json.loads(text)
    if isinstance(obj, dict):
        for key in ('frames', 'records', 'items', 'images', 'samples'):
            if isinstance(obj.get(key), list):
                return obj[key]
        raise ValueError(f'{path}: no frame list under frames/records/items/images/samples')
    return list(obj)


def _npz_meta(path: Path) -> dict:
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for k in ('dataset', 'group', 'scene', 'id'):
            if k in z.files and z[k].dtype.kind in 'US' and z[k].ndim == 0:
                out[k] = str(z[k])
    return out


def load_frames(manifest: Optional[Path], data_dir: Optional[Path], bucket_range: Optional[Tuple[int, int]],
                roles: Sequence[str] = (), ids_file: Optional[Path] = None, salt: str = SALT,
                group_field: Optional[str] = None, skipped: Optional[list] = None) -> List[Frame]:
    """Frames of a cohort manifest (research_reset/vodepth/cohort.py frames.jsonl: id, dataset/family, group/scene,
    bucket, role/split, npz relative to the manifest folder). Records whose `status` is not 'ok' (cohort.py writes
    'excluded' / 'failed' records without an npz to its partial files) are skipped and appended to `skipped`;
    a duplicated frame id is an error (it would be counted twice in every mean and bootstrap)."""
    frames: List[Frame] = []
    if manifest is not None:
        for rec in read_records(manifest):
            fid = str(_first(rec, ('id', 'frame_id', 'sample_id', 'frame', 'name')))
            if rec.get('status') not in (None, '', 'ok'):
                if skipped is not None:
                    skipped.append(dict(id=fid, status=rec.get('status'), reason=rec.get('reason')))
                continue
            rel = _first(rec, ('npz', 'npz_path', 'path', 'file'))
            cands = []
            if rel:
                rel = Path(rel)
                cands = [rel] if rel.is_absolute() else [d / rel for d in (data_dir, manifest.parent, REPO) if d]
            elif data_dir:
                cands = [data_dir / f'{fid}.npz']
            path = next((c for c in cands if c.is_file()), cands[0] if cands else Path(f'{fid}.npz'))
            group = rec.get(group_field) if group_field else _first(rec, ('group', 'group_id', 'scene', 'sequence',
                                                                           'log', 'visit', 'building'))
            bucket = rec.get('bucket')
            frames.append(Frame(fid, path, str(_first(rec, ('dataset', 'family'), '')), str(group or ''),
                                None if bucket in (None, '') else int(bucket),
                                str(_first(rec, ('role', 'split', 'subset'), ''))))
    elif data_dir is not None:
        for p in sorted(data_dir.glob('*.npz')):
            meta = _npz_meta(p)
            frames.append(Frame(meta.get('id', p.stem), p, meta.get('dataset', ''),
                                meta.get('group', meta.get('scene', ''))))
    else:
        raise ValueError('give --manifest or --data-dir')
    seen: Dict[str, int] = {}
    for f in frames:
        seen[f.id] = seen.get(f.id, 0) + 1
    dup = sorted(k for k, v in seen.items() if v > 1)
    if dup:
        raise ValueError(f'duplicated frame ids in the manifest: {dup[:5]} ({len(dup)} in all)')
    if roles:
        frames = [f for f in frames if f.role in set(roles)]
    if ids_file is not None:
        text = ids_file.read_text().strip()
        wanted = json.loads(text) if text.startswith('[') else [s.strip() for s in text.splitlines() if s.strip()]
        order = {k: i for i, k in enumerate(wanted)}
        frames = sorted((f for f in frames if f.id in order), key=lambda f: order[f.id])
        if len(frames) != len(wanted):
            raise ValueError(f'--ids-file lists {len(wanted)} ids, {len(frames)} found in the manifest')
    if bucket_range is not None:
        kept = []
        for f in frames:
            if not (f.dataset and f.group):
                raise ValueError(f'frame {f.id}: dataset/group unknown, cannot verify the split bucket '
                                 '(fix the manifest or pass --no-bucket-filter for non-cohort data)')
            b = group_bucket(f.dataset, f.group, salt)
            if f.bucket is not None and f.bucket != b:
                raise ValueError(f'frame {f.id}: manifest bucket {f.bucket} != group_bucket(...)={b}; '
                                 'check the group field (--group-field) and salt')
            f.bucket = b
            if bucket_range[0] <= b <= bucket_range[1]:
                kept.append(f)
        frames = kept
    return frames


def _hkey(salt: str):
    return lambda f: hashlib.sha256(f'{salt}:{f.id}'.encode()).hexdigest()


def hashed_subset(frames: Sequence[Frame], n: Optional[int], salt: str) -> List[Frame]:
    order = sorted(frames, key=_hkey(salt))
    return order if n is None else order[:n]


def balanced_subset(frames: Sequence[Frame], n: Optional[int], salt: str) -> List[Frame]:
    """VOD-PREREG §5 fidelity subset: n frames split equally over the families (datasets) present, each family's
    frames taken in sha256('<salt>:<id>') order. A family with too few frames gives its shortfall to the others
    (equal shares again, remainder to families in sorted name order). The result is ordered by the same hash, so
    'the first k of these' (P1a: k = 8) is a prefix."""
    key = _hkey(salt)
    order = sorted(frames, key=key)
    if n is None or n >= len(order):
        return order
    by: Dict[str, List[Frame]] = {}
    for f in order:
        by.setdefault(f.dataset, []).append(f)
    fams = sorted(by)
    quota = {d: 0 for d in fams}
    left, active = n, list(fams)
    while left > 0 and active:
        share, extra = divmod(left, len(active))
        for i, d in enumerate(active):
            give = min(share + (1 if i < extra else 0), len(by[d]) - quota[d])
            quota[d] += give
            left -= give
        active = [d for d in active if quota[d] < len(by[d])]
    return sorted((f for d in fams for f in by[d][:quota[d]]), key=key)


def subset_counts(frames: Sequence[Frame]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for f in frames:
        out[f.dataset] = out.get(f.dataset, 0) + 1
    return dict(sorted(out.items()))


def load_npz(path: Path):
    with np.load(path, allow_pickle=False) as z:
        rgb = np.asarray(z['rgb'])
        depth = np.asarray(z['depth'], dtype=np.float32).squeeze()
        valid = np.asarray(z['valid']).astype(bool).squeeze() if 'valid' in z.files else np.ones(depth.shape, bool)
    if rgb.ndim == 3 and rgb.shape[0] == 3 and rgb.shape[-1] != 3:
        rgb = rgb.transpose(1, 2, 0)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f'{path}: rgb shape {rgb.shape}')
    valid = valid & np.isfinite(depth) & (depth > 0)
    return rgb, depth, valid


def token_grid(h: int, w: int, tokens: int) -> Tuple[int, int]:
    aspect = w / h
    return max(1, round(math.sqrt(tokens / aspect))), max(1, round(math.sqrt(tokens * aspect)))


def preprocess(rgb: np.ndarray, tokens: int, patch: int = 14) -> Tuple[torch.Tensor, Tuple[int, int]]:
    hp, wp = token_grid(rgb.shape[0], rgb.shape[1], tokens)
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].to(torch.float32)
    if rgb.dtype == np.uint8:
        x = x / 255.0
    x = F.interpolate(x, size=(hp * patch, wp * patch), mode='bilinear', align_corners=False, antialias=True)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std, (hp, wp)


def patch_targets(depth: np.ndarray, valid: np.ndarray, hp: int, wp: int, min_pixels: int = 1):
    """Mean log depth per patch cell over valid label pixels (same field of view as the RGB); cells with fewer than
    min_pixels valid pixels are unlabelled. Returns (y, flat indices, number of valid label pixels)."""
    H, W = depth.shape
    ys, xs = np.nonzero(valid)
    cy = np.clip(((ys + 0.5) * hp / H).astype(np.int64), 0, hp - 1)
    cx = np.clip(((xs + 0.5) * wp / W).astype(np.int64), 0, wp - 1)
    cell = cy * wp + cx
    sums = np.bincount(cell, weights=np.log(depth[ys, xs].astype(np.float64)), minlength=hp * wp)
    cnt = np.bincount(cell, minlength=hp * wp)
    keep = np.nonzero(cnt >= max(1, min_pixels))[0]
    return sums[keep] / cnt[keep], keep, int(len(ys))


def prepare(frames: Sequence[Frame], tokens: int, targets: bool, min_pixels: int = 1):
    items, failures = [], []
    for f in frames:
        try:
            rgb, depth, valid = load_npz(f.path)
            x, grid = preprocess(rgb, tokens)
            it = Item(f, x, grid)
            if targets:
                it.y, it.idx, it.label_pixels = patch_targets(depth, valid, *grid, min_pixels)
            items.append(it)
        except Exception as e:      # noqa: BLE001  (reported, never silently dropped)
            failures.append({'id': f.id, 'path': str(f.path), 'error': f'{type(e).__name__}: {e}'})
    return items, failures


# --------------------------------------------------------------------------------------------------------------------
# Models and fidelity
# --------------------------------------------------------------------------------------------------------------------
def find_weights(explicit: Optional[str], defaults: Sequence[Path], env_key: str) -> Optional[Path]:
    """An explicit path is used or rejected (never silently replaced); otherwise $env_key, then the defaults."""
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.is_file() else None
    for c in ([os.environ[env_key]] if os.environ.get(env_key) else []) + list(defaults):
        p = Path(c).expanduser()
        if p.is_file():
            return p
    return None


def norm_tap(h: torch.Tensor, kind: str, final_norm) -> torch.Tensor:
    return T.tap_norm(h, kind, final_norm)[0].detach().float().cpu()


def compare(taps: Sequence[torch.Tensor], refs: Sequence[torch.Tensor]) -> dict:
    """taps/refs: normalised (1 + N, d) CPU tensors. Relative MSE and cosine over patch tokens; CLS cosine."""
    out = {}
    for k, (t, r) in enumerate(zip(taps, refs), 1):
        t, r = t.double(), r.double()
        tp, rp = t[1:], r[1:]
        out[f'rel{k}'] = float(((tp - rp) ** 2).sum() / (rp ** 2).sum())
        out[f'cos{k}'] = float(F.cosine_similarity(tp, rp, dim=-1).mean())
        out[f'cls{k}'] = float(F.cosine_similarity(t[0], r[0], dim=0))
    out['rel_mean'] = float(np.mean([out[f'rel{k}'] for k in range(1, len(taps) + 1)]))
    return out


FID_FIELDS = ['phase', 'config', 'variant', 'rank', 'mode', 'whiten', 'pair', 'image', 'dataset', 'group',
              'rel1', 'rel2', 'rel3', 'rel4', 'rel_mean', 'cos1', 'cos2', 'cos3', 'cos4',
              'cls1', 'cls2', 'cls3', 'cls4']


def _spec_fields(spec: T.TieSpec) -> dict:
    r = '' if not spec.pairs else ('full' if spec.rank == 'full' else str(spec.rank))
    return dict(config=spec.label, variant=spec.name, rank=r, mode=spec.mode if spec.pairs else '',
                whiten=int(spec.whiten), pair=';'.join(f'{a}-{b}' for a, b in spec.pairs) if len(spec.pairs) == 1 else '')


def mac_memory() -> Tuple[Optional[float], Optional[int]]:
    """(swap used MiB, system-wide free %) on macOS; (None, None) elsewhere or on error (same reading as
    teacher_eval.mac_memory)."""
    try:
        swap = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True, timeout=10).stdout
        pressure = subprocess.run(['memory_pressure', '-Q'], capture_output=True, text=True, timeout=10).stdout
        return (float(re.search(r'used = ([0-9.]+)M', swap)[1]),
                int(re.search(r'free percentage: (\d+)%', pressure)[1]))
    except Exception:           # noqa: BLE001
        return None, None


def check_guards(run: Run, device, max_rss_gb: Optional[float]):
    """Memory safety (VOD-PREREG §3 / l.4142): peak RSS and the MPS driver allocation against --max-rss-gb, system
    free memory against --min-free-pct and swap growth since the start against --max-swap-growth-mib."""
    rep = backend.memory_report(device)
    limits = getattr(run, 'limits', {}) or {}
    if limits.get('min_free_pct') is not None or limits.get('max_swap_growth_mib') is not None:
        rep['swap_used_mib'], rep['free_pct'] = mac_memory()
    run.write_progress(memory=rep)
    if max_rss_gb and rep['process_max_rss_bytes'] > max_rss_gb * 1e9:
        raise GuardError(f'peak RSS {rep["process_max_rss_bytes"] / 1e9:.2f} GB > --max-rss-gb {max_rss_gb}')
    if max_rss_gb and rep.get('mps_driver_allocated_bytes', 0) > max_rss_gb * 1e9:
        raise GuardError(f'MPS driver allocation {rep["mps_driver_allocated_bytes"] / 1e9:.2f} GB > '
                         f'--max-rss-gb {max_rss_gb}')
    free_pct, lim = rep.get('free_pct'), limits.get('min_free_pct')
    if lim is not None and free_pct is not None and free_pct < lim:
        raise GuardError(f'system free memory {free_pct}% < --min-free-pct {lim}%')
    swap, swap0, lim = rep.get('swap_used_mib'), limits.get('swap0_mib'), limits.get('max_swap_growth_mib')
    if lim is not None and swap is not None and swap0 is not None and swap - swap0 > lim:
        raise GuardError(f'swap grew {swap - swap0:.0f} MiB > --max-swap-growth-mib {lim}')
    return rep


def free(device):
    gc.collect()
    backend.empty_cache(device)


def mean_rows(rows: Sequence[dict], keys: Sequence[str]) -> dict:
    return {k: float(np.mean([float(r[k]) for r in rows])) for k in keys} if rows else {}


def summarise_fidelity(rows: Sequence[dict]) -> Dict[str, dict]:
    by: Dict[str, List[dict]] = {}
    for r in rows:
        by.setdefault(r['config'], []).append(r)
    keys = ['rel1', 'rel2', 'rel3', 'rel4', 'rel_mean', 'cos1', 'cos2', 'cos3', 'cos4', 'cls4']
    return {c: dict(n_images=len(v), **mean_rows(v, keys)) for c, v in by.items()}


def table_rows(table: Dict[str, dict], **extra) -> List[dict]:
    return [dict(extra, config=c, **{k: v for k, v in rec.items() if not isinstance(v, (list, dict))})
            for c, rec in table.items()]


def variant_items(text: str, ranks: Sequence[int], modes: Sequence[str]) -> List[Tuple[str, List[int], List[str]]]:
    """'NAME[@r1/r2][:mode1/mode2]' items, comma separated. Without '@' an item uses --ranks, without ':' --modes.
    Example (the registered P1c set, l.4289 + l.5545): T22:vanilla,D22,T24:vanilla,F9:vanilla/i3/i3split,F8@64."""
    out = []
    for item in filter(None, (s.strip() for s in text.split(','))):
        name, _, mpart = item.partition(':')
        name, _, rpart = name.partition('@')
        rs = [int(v) for v in rpart.split('/') if v] if rpart else [int(r) for r in ranks]
        ms = [v for v in mpart.split('/') if v] if mpart else list(modes)
        bad = [m for m in ms if m not in T.MODES]
        if bad or not name or not rs or not ms:
            raise ValueError(f'bad variant item {item!r} (modes must be in {T.MODES})')
        out.append((name, rs, ms))
    return out


# --------------------------------------------------------------------------------------------------------------------
# P1a: exactness (float64, CPU)
# --------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def run_p1a(run: Run, base64, items: Sequence[Item], modes: Sequence[str], variant_name: str = 'T24',
            tol: float = EXACT_TOL) -> dict:
    """Rule 1: full-rank tied `variant_name` vs untied, float64 CPU, max|delta| <= tol * RMS(tap), per tap and image.
    The decisive row is mode 'vanilla' (Round 15 P1a); i3/split/i3split rows are the Round 17 row-5 exactness check."""
    depth = len(base64.blocks)
    builder = T.TyingBuilder(base64)
    L = builder.build(T.variant('L', depth))
    sink = run.sink('per_image.csv', ['config', 'mode', 'image', 'tap', 'max_abs', 'rms', 'ratio', 'pass'])
    refs, extractor = [], 0.0
    for it in items:
        x = it.x.double()
        r = L(x)
        refs.append(r)
        gi = base64.get_intermediate_layers(x, n=[t - 1 for t in L.taps], norm=False)
        extractor = max(extractor, max(float((a[:, 1:] - b).abs().max()) for a, b in zip(r, gi)))
    run.log(f'untied reference done; tap extractor vs get_intermediate_layers max|diff| = {extractor:.3e}')
    results = {}
    for mode in modes:
        t0 = time.time()
        spec = T.variant(variant_name, depth, rank='full', mode=mode)
        trunk = builder.build(spec)
        build_s = time.time() - t0
        worst, ok = 0.0, True
        for it, ref in zip(items, refs):
            out = trunk(it.x.double())
            for k, (o, r) in enumerate(zip(out, ref), 1):
                max_abs = float((o - r).abs().max())
                rms = float(r.pow(2).mean().sqrt())
                ratio = max_abs / rms
                worst = max(worst, ratio)
                ok &= ratio <= tol
                sink.write(dict(config=spec.label, mode=mode, image=it.frame.id, tap=k, max_abs=max_abs, rms=rms,
                                ratio=ratio, **{'pass': int(ratio <= tol)}))
        results[mode] = dict(config=spec.label, max_ratio=worst, passed=bool(ok), n_images=len(items),
                             build_seconds=build_s, seconds=time.time() - t0, unique_params=trunk.unique_params())
        run.log(f'P1a {spec.label}: max ratio {worst:.3e} -> {"PASS" if ok else "FAIL"}')
        run.write_progress(done=list(results))
        del trunk
        gc.collect()
    split_check = split_rank2r_check(base64)
    sink2 = run.sink('split_rank2r.csv', ['pair', 'matrix', 'whitened', 'rank', 'app', 'max_abs', 'max_w', 'ratio',
                                          'pass'])
    for row in split_check['rows']:
        sink2.write(row)
    run.log(f'P1a 2r split on a rank-2r pair: max ratio {split_check["max_ratio"]:.3e} -> '
            f'{"PASS" if split_check["passed"] else "FAIL"}')
    rule1 = results.get('vanilla')
    row5 = {m: v['passed'] for m, v in results.items() if m != 'vanilla'}
    row5['split_rank2r'] = split_check['passed']
    _write_table(run.out / 'p1a_exactness.csv',
                 [dict(check=f'full-rank {v["config"]}', max_ratio=v['max_ratio'], tolerance=tol, passed=v['passed'],
                       n_images=v['n_images']) for v in results.values()] +
                 [dict(check='2r split, synthetic rank-2r pair', max_ratio=split_check['max_ratio'],
                       tolerance=SPLIT_EXACT_TOL, passed=split_check['passed'], n_images=0)])
    return dict(phase='P1a', tolerance=tol, tap_extractor_max_abs=extractor, variant=variant_name, modes=results,
                rule1=None if rule1 is None else dict(passed=rule1['passed'], max_ratio=rule1['max_ratio'],
                                                      decision='pass' if rule1['passed'] else 'FAIL -> stop (rule 1)'),
                split_rank2r={k: v for k, v in split_check.items() if k != 'rows'},
                row5_exactness=row5,
                # VOD-PREREG E004 P1a = full-rank T24 (rule 1) + the I3-aligned model (full-rank i3 = aligned untied
                # model) + the 2r split on a rank-2r pair; a failure of the last two is a row-5 exactness failure
                all_registered_checks_passed=bool(rule1 and rule1['passed'] and all(row5.values())))


@torch.no_grad()
def split_rank2r_check(base, pair: Tuple[int, int] = (1, 2), rank: int = 32, tol: float = SPLIT_EXACT_TOL,
                       seed: int = 0) -> dict:
    """VOD-PREREG E004 P1a: "the 2r split, on a synthetic pair whose difference has rank <= 2r, must be exact to
    <= 1e-10": max|W_u - (W_s + dW_u)| <= 1e-10 x max|W_u| for every matrix of both applications, float64.
    The pair is built from the real matrices of blocks (a, b): W_a and W_b' = W_a - trunc_2r(W_a - W_b), so
    rank(W_a - W_b') = 2r. Checked with the plain split and with the whitened split (a seeded random PSD second
    moment per application). r is lowered to (min(out, in) - 1) // 2 when needed, so 2r is never full rank."""
    a, b = pair
    Pa, Pb = T.block_params64(T._blocks(base)[a]), T.block_params64(T._blocks(base)[b])
    g = torch.Generator().manual_seed(seed)
    rows, worst = [], 0.0
    for m in T.MATRICES:
        Wa, Wb = Pa[m + '.weight'], Pb[m + '.weight']
        r = min(rank, (min(Wa.shape) - 1) // 2)
        U, s, Vt = T.truncated_svd(Wa - Wb, 2 * r)
        Wb2 = Wa - (U * s) @ Vt
        for whiten in (False, True):
            C = None
            if whiten:          # diagonal + low-rank PSD second moment (cheap at 4096 x 4096)
                n_in = Wa.shape[1]
                Z = torch.randn(64, n_in, generator=g, dtype=torch.float64)
                C = torch.diag(0.1 + 2.9 * torch.rand(n_in, generator=g, dtype=torch.float64)) + Z.T @ Z / 64
            Ws, La, Lb = T.tie_matrix(Wa, Wb2, r, split=True, Ca=C, Cb=C, whiten=whiten)
            for app, W, Lu in (('a', Wa, La), ('b', Wb2, Lb)):
                err = float((W - Ws - Lu[1] @ Lu[0]).abs().max())
                mw = float(W.abs().max())
                ratio = err / mw
                worst = max(worst, ratio)
                rows.append(dict(pair=f'{a}-{b}', matrix=m, whitened=int(whiten), rank=r, app=app, max_abs=err,
                                 max_w=mw, ratio=ratio, **{'pass': int(ratio <= tol)}))
    return dict(pair=list(pair), rank=rank, tolerance=tol, max_ratio=worst, passed=bool(worst <= tol), rows=rows)


# --------------------------------------------------------------------------------------------------------------------
# P1b: which two blocks to drop
# --------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def reference_pass(L: T.Trunk, x: torch.Tensor):
    h = L.embed(x)
    states = [h]
    for app in L.apps:
        h = app(h)
        states.append(h)
    return states


@torch.no_grad()
def _fidelity_phase(run, phase, trunks: Dict[str, T.Trunk], L: T.Trunk, items, device, norm, rows, done, deadline,
                    max_rss_gb=None):
    """Per-image tap fidelity of `trunks` against L. Returns False if the deadline stopped it before the last image."""
    sink = run.sink('per_image.csv', FID_FIELDS)
    final = L.norm
    for i, it in enumerate(items):
        if time.time() > deadline:
            return False
        todo = {c: t for c, t in trunks.items() if (phase, c, it.frame.id) not in done}
        if not todo:
            continue
        states = reference_pass(L, it.x.to(device))
        refs = [norm_tap(states[t], norm, final) for t in L.taps]
        for c, tr in todo.items():
            start = T.common_prefix(tr, L)
            known = {t: states[t] for t in tr.taps if t <= start}
            taps = T.run_apps(tr, states[start], start, known)
            row = dict(phase=phase, image=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                       **_spec_fields(tr.spec), **compare([norm_tap(t, norm, final) for t in taps], refs))
            sink.write(row)
            rows.append(row)
        del states
        if (i + 1) % 10 == 0 or i + 1 == len(items):
            run.log(f'{phase}: {i + 1}/{len(items)} images')
            run.write_progress(phase=phase, images_done=i + 1)
            check_guards(run, device, max_rss_gb)
    return True


def run_p1b(run: Run, base, items, device, norm: str, deadline: float, max_rss_gb=None) -> dict:
    depth = len(base.blocks)
    builder = T.TyingBuilder(base)
    L = builder.build(T.variant('L', depth))
    prior = read_csv(run.out / 'per_image.csv') if run.resume else []
    done = {(r['phase'], r['config'], r['image']) for r in prior}
    rows = list(prior)
    singles = {f'S{k}': builder.build(T.variant(f'S{k}', depth)) for k in range(1, depth - 1)}
    complete = _fidelity_phase(run, 'single', singles, L, items, device, norm, rows, done, deadline, max_rss_gb)
    check_guards(run, device, max_rss_gb)
    table = summarise_fidelity([r for r in rows if r['phase'] == 'single'])
    order = sorted(table, key=lambda c: (table[c]['rel_mean'], int(c[1:])))
    out = dict(phase='P1b', tap_positions=[t - 1 for t in T.default_taps(depth)], norm=norm, single=table,
               single_order=order, complete=complete)
    _write_table(run.out / 'p1b_skip.csv', table_rows(table, phase='single'))
    if not complete or len(order) < 2:
        out['not_run'] = (['single-skip images after the deadline', 'greedy second drop'] if not complete
                          else ['greedy second drop (fewer than 2 single skips)'])
        out['decision'] = 'not decided (single-skip phase incomplete)'
        return out
    k1 = int(order[0][1:])
    pairs = {f'S{k1}+{k}': builder.build(T.variant(f'S{k1}+{k}', depth)) for k in range(1, depth - 1) if k != k1}
    complete = _fidelity_phase(run, 'greedy', pairs, L, items, device, norm, rows, done, deadline, max_rss_gb)
    greedy = summarise_fidelity([r for r in rows if r['phase'] == 'greedy'])
    gorder = sorted(greedy, key=lambda c: (greedy[c]['rel_mean'], c))
    out.update(greedy=greedy, greedy_order=gorder, complete=complete)
    _write_table(run.out / 'p1b_skip.csv', table_rows(table, phase='single') + table_rows(greedy, phase='greedy'))
    if not complete:
        # the greedy phase was cut by --max-minutes: the run is partial and rule 2 is not decided (no drops output)
        out['not_run'] = ['greedy second drop images after the deadline']
        out['decision'] = 'not decided (greedy phase incomplete)'
        return out
    k2 = int(gorder[0].split('+')[1])
    med = float(np.median([v['rel4'] for v in table.values()]))
    raise1 = table[f'S{k1}']['rel4']
    raise2 = greedy[gorder[0]]['rel4'] - raise1
    t24 = raise1 > 2 * med or raise2 > 2 * med
    out['rule2'] = dict(drops=sorted([k1, k2]), first=k1, second=k2,
                        two_lowest_single=sorted(int(c[1:]) for c in order[:2]),
                        median_single_tap4=med, tap4_raise_first=raise1, tap4_raise_second=raise2,
                        threshold=2 * med, t24_default=bool(t24),
                        decision=('T24 becomes the default (a drop raises tap-4 rel MSE by > 2x the median single-'
                                  'skip value)') if t24 else f'T22 with drops B{min(k1, k2)}, B{max(k1, k2)}')
    out['drops'] = sorted([k1, k2])
    out['notes'] = ('Rule 2 read as: first drop = lowest single-skip mean-tap rel MSE; second = greedy given the first. '
                    'Raise of the first drop = its single-skip tap-4 rel MSE; raise of the second = tap-4(both) - '
                    'tap-4(first). two_lowest_single is reported for comparison.')
    return out


# --------------------------------------------------------------------------------------------------------------------
# P1c: zero-shot tying fidelity, I3, 2r split, spectrum, F8 control
# --------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def run_p1c(run: Run, base, items, device, args, deadline: float) -> dict:
    depth = len(base.blocks)
    norm = args.tap_norm
    ranks = [int(r) for r in args.ranks.split(',')]
    modes = [m for m in args.modes.split(',') if m]
    dr = int(args.decision_rank)
    pp_ranks = ([int(r) for r in args.per_pair_ranks.split(',')] if getattr(args, 'per_pair_ranks', None)
                else [dr])                    # registered: the per-pair tap-4 test is at the decision rank (svd32)
    items_v = variant_items(args.variants, ranks, modes)
    whitens = WHITEN[getattr(args, 'whiten', 'off')]
    n_stats = len(items) if args.stats_images is None or args.stats_images < 0 else min(args.stats_images, len(items))
    if any(whitens) and n_stats <= 0:
        raise ValueError('--whiten needs --stats-images != 0')
    f9 = T.f9_pairs(depth)
    t24 = T.adjacent_pairs(range(1, depth - 1))
    drops = _drops(args)
    analysis = sorted(set(t24) if args.analysis_pairs == 'all' else set(f9))
    all_ranks = sorted({*ranks, *pp_ranks, dr, *(r for _, rs, _ in items_v for r in rs)})
    summary: Dict[str, object] = dict(phase='P1c', diagnostic_only=True, norm=norm, ranks=ranks, modes=modes,
                                      decision_rank=dr, per_pair_ranks=pp_ranks, stats_images=n_stats,
                                      variants=[dict(variant=v, ranks=rs, modes=ms) for v, rs, ms in items_v],
                                      drops=drops, not_run=[])
    # 1. untied input statistics C_u for the whitened residual (registered: on the fidelity subset, i.e. all images
    #    by default) and for whitened tying; unlabelled activations only
    stats = {}
    if n_stats > 0:
        t0 = time.time()
        blocks = sorted({k for p in analysis for k in p} | (set(range(1, depth - 1)) if any(whitens) else set()))
        stats = T.collect_input_stats(base, (it.x.to(device) for it in items[:n_stats]), blocks)
        run.log(f'input statistics for {len(blocks)} blocks on {n_stats} images ({time.time() - t0:.0f}s)')
        check_guards(run, device, args.max_rss_gb)
    builder = T.TyingBuilder(base, stats=stats, max_cached=max(128, 2 * max(all_ranks)))
    L = builder.build(T.variant('L', depth))
    # 2. weight-space analyses per pair (alignment, exactness, spectrum, residuals)
    al_rows, sp_rows, res_rows, exact = [], [], [], {}
    x0 = items[0].x.to(device)
    states0 = reference_pass(L, x0)
    for a, b in analysis:
        if time.time() > deadline:
            summary['not_run'].append(f'weight analyses {a}-{b}')
            continue
        t0 = time.time()
        al = builder.alignment(a, b)
        Pa, Pb = builder.params(a, b, False)
        _, Pb2 = builder.params(a, b, True)
        before, after = T.relative_distance(Pa, Pb), T.relative_distance(Pa, Pb2)
        exact[f'{a}-{b}'] = builder.alignment_exactness(a, b, states0[b])
        for m in T.MATRICES:
            al_rows.append(dict(pair=f'{a}-{b}', matrix=m, rel_dist_before=before[m], rel_dist_after=after[m],
                                heads_moved=al.info['heads_moved'], units_moved=al.info['units_moved'],
                                exactness_float64=exact[f'{a}-{b}'], seconds=time.time() - t0))
        sp_rows += builder.spectrum(a, b, ks=sorted({32, 64, 128, *ranks, *(2 * r for r in ranks)}),
                                    whitened=bool(stats))
        res_rows += builder.residuals(a, b, [0, *all_ranks], modes=('vanilla', 'i3', 'split', 'i3split'))
        for name, tab in (('alignment.csv', al_rows), ('spectrum.csv', sp_rows), ('residual.csv', res_rows)):
            _write_table(run.out / name, tab)
        run.log(f'pair {a}-{b}: weight analyses {time.time() - t0:.1f}s, alignment exactness '
                f'{exact[f"{a}-{b}"]:.2e}')
    del states0
    summary['alignment_exactness_max'] = max(exact.values()) if exact else None
    # 3. reference taps (normalised) for every image
    refs = []
    for it in items:
        st = L(it.x.to(device))
        refs.append([norm_tap(t, norm, L.norm) for t in st])
    run.log(f'reference taps cached for {len(items)} images')
    prior = read_csv(run.out / 'per_image.csv') if run.resume else []
    done = {(r['phase'], r['config'], r['image']) for r in prior}
    rows = list(prior)

    def run_group(phase, specs, subset):
        trunks = {s.label: builder.build(s) for s in specs}
        start = min(T.common_prefix(t, L) for t in trunks.values())
        sink = run.sink('per_image.csv', FID_FIELDS)
        for i, it in enumerate(subset):          # subset is always a prefix of items, so refs[i] belongs to it
            todo = {c: t for c, t in trunks.items() if (phase, c, it.frame.id) not in done}
            if not todo:
                continue
            h = L.embed(it.x.to(device))
            prefix = {}
            for j, app in enumerate(L.apps[:start], 1):
                h = app(h)
                prefix[j] = h
            ref = refs[i]
            for c, tr in todo.items():
                # taps inside the untouched prefix are the reference stream itself (same modules, same input)
                known = {t: prefix[t] for t in tr.taps if t <= start}
                taps = T.run_apps(tr, h, start, known)
                row = dict(phase=phase, image=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                           **_spec_fields(tr.spec), **compare([norm_tap(t, norm, L.norm) for t in taps], ref))
                sink.write(row)
                rows.append(row)
        info = {c: T.describe(t) for c, t in trunks.items()}
        del trunks
        free(device)
        return info

    params: Dict[str, dict] = {}
    # 4. per-pair diagnostics on the F9 pairs (Round 17 row 5): only pair (a, b) tied, everything else untied
    pp_items = items[:args.per_pair_images] if args.per_pair_images else items
    if args.per_pair:
        for a, b in f9:
            if time.time() > deadline:
                summary['not_run'].append(f'per-pair {a}-{b}')
                continue
            specs = [T.variant(f'P{a}-{b}', depth, rank=r, mode=m, whiten=w) for r in pp_ranks for w in whitens
                     for m in modes]
            t0 = time.time()
            params.update(run_group('pair', specs, pp_items))
            run.log(f'per-pair {a}-{b}: {len(specs)} configs x {len(pp_items)} images, {time.time() - t0:.0f}s')
            check_guards(run, device, args.max_rss_gb)
            run.write_progress(phase='per-pair', last=f'{a}-{b}')
    table = summarise_fidelity([r for r in rows if r['phase'] == 'pair'])
    per_pair = _per_pair_table(table, f9, pp_ranks, modes, whitens)
    _write_table(run.out / 'per_pair.csv', per_pair)
    # 5. F8 control: untie the F9 pair with the largest per-pair tap-4 rel MSE (vanilla, decision rank)
    f8 = T.parse_pairs(args.f8_untie)[0] if args.f8_untie not in (None, '', 'auto') else None
    if f8 is None:
        cand = [(r['tap4'], (r['a'], r['b'])) for r in per_pair if r['mode'] == 'vanilla' and r['rank'] == dr]
        f8 = max(cand)[1] if cand else f9[-1]
        summary['f8_rule'] = ('largest per-pair tap-4 rel MSE (vanilla, decision rank)' if cand
                              else 'fallback: last F9 pair (no per-pair results)')
    summary['f8_untie'] = list(f8)
    # 6. main variants ('NAME[@ranks][:modes]' items; registered set l.4289 + l.5545 by default)
    drop_only = f'D{depth - 2}'
    for v, v_ranks, v_modes in items_v:
        if v in (f'T{depth - 2}', drop_only) and not drops:
            summary['not_run'].append(f'{v} (no P1b drops: pass --p1b or --drops)')
            continue
        rank_list = [0] if v == drop_only else v_ranks
        for r in rank_list:
            if time.time() > deadline:
                summary['not_run'].append(f'{v} svd{r}')
                continue
            specs = ([T.variant(v, depth, drops=drops)] if v == drop_only else
                     [T.variant(v, depth, drops=drops, f8_untie=f8, rank=r, mode=m, whiten=w)
                      for w in whitens for m in v_modes])
            t0 = time.time()
            params.update(run_group('main', specs, items))
            run.log(f'{v} r={r}: {len(specs)} configs x {len(items)} images, {time.time() - t0:.0f}s')
            check_guards(run, device, args.max_rss_gb)
            run.write_progress(phase='main', last=f'{v}|{r}')
    main = summarise_fidelity([r for r in rows if r['phase'] == 'main'])
    for c, v in main.items():
        v.update(params.get(c, {}))
    summary['main'] = main
    summary['fidelity_order'] = sorted(main, key=lambda c: main[c]['rel_mean'])
    summary['per_pair'] = per_pair
    summary['row5'] = _row5(per_pair, res_rows, f9, dr, summary['alignment_exactness_max'], bool(stats))
    summary['spectrum_median'] = _spectrum_median(sp_rows)
    summary['plan_param_check'] = _param_check(main, depth, base.embed_dim)
    _write_table(run.out / 'p1c_fidelity.csv', table_rows(main, phase='main'))
    _write_table(run.out / 'i3_pairs.csv', summary['row5'].get('pairs', []))
    summary['notes'] = ('Zero-shot results are diagnostic only and never kill the route (rule 3). Tap-4 comparisons '
                        'tie one F9 pair at a time. Row 5 as registered (VOD-PREREG E004): R_p is a ratio of sums '
                        'over both applications and the 4 matrices at the decision rank; the split is compared '
                        'with alignment alone (i3split vs i3); survivor = i3split, or i3 if the split is worse on '
                        '>= 5/9 pairs, or vanilla if I3 is killed.')
    return summary


def _drops(args) -> Optional[List[int]]:
    if getattr(args, 'drops', None):
        return sorted(int(v) for v in args.drops.split(','))
    if getattr(args, 'p1b', None):
        s = json.loads((Path(args.p1b) / 'summary.json').read_text())
        drops = s.get('result', s).get('drops')
        return sorted(drops) if drops else None
    return None


def _write_table(path: Path, rows: Sequence[dict]):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval='')
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})
    os.replace(tmp, path)


def _per_pair_table(table, pairs, ranks, modes, whitens=(False,)) -> List[dict]:
    """One row per pair, rank and mode; whitened configurations carry mode '<mode>+w'."""
    out = []
    for a, b in pairs:
        for r in ranks:
            for w in whitens:
                for m in modes:
                    c = T.variant(f'P{a}-{b}', rank=r, mode=m, whiten=w).label
                    if c in table:
                        out.append(dict(pair=f'{a}-{b}', a=a, b=b, rank=r, mode=m + ('+w' if w else ''),
                                        n_images=table[c]['n_images'], tap4=table[c]['rel4'],
                                        rel_mean=table[c]['rel_mean']))
    return out


WHITEN = {'off': (False,), 'on': (True,), 'both': (False, True)}


def whitened_pair_residual(res_rows) -> Dict[tuple, float]:
    """VOD-PREREG E004: R_p = sum_{u in p, matrices} ||(W_u - W_s - dW_u) C_u^1/2||_F^2 / sum ||W_u C_u^1/2||_F^2, a
    ratio of sums over both applications and the 4 matrices (not a sum of per-matrix ratios). Keyed by
    (pair, rank as str, mode); only keys with all 4 matrices."""
    num: Dict[tuple, float] = {}
    den: Dict[tuple, float] = {}
    cnt: Dict[tuple, int] = {}
    for r in res_rows:
        if r.get('white_num') is None or r.get('white_den') is None:
            continue
        key = (r['pair'], str(r['rank']), r['mode'])
        num[key] = num.get(key, 0.0) + float(r['white_num'])
        den[key] = den.get(key, 0.0) + float(r['white_den'])
        cnt[key] = cnt.get(key, 0) + 1
    return {k: num[k] / den[k] for k in num if den[k] > 0 and cnt[k] == len(T.MATRICES)}


def _row5(per_pair, res_rows, pairs, dr, exact_max, have_stats) -> dict:
    """Round 17 row 5 with the VOD-PREREG E004 definitions. KILL I3 if the median over the F9 pairs of
    cut_p = 1 - R_p(i3) / R_p(vanilla) is < 15%, or if i3 tap-4 < vanilla tap-4 on < 7/9 pairs (only pair p tied, at
    the decision rank). The split is 'worse' on a pair when its tap-4 is higher than with alignment alone (i3split vs
    i3); it is the default unless worse on >= 5/9 pairs. Survivor: i3split, or i3 if the split is worse on >= 5/9
    pairs, or vanilla if I3 is killed. Float64 exactness must hold. Plain split vs vanilla is a diagnostic only."""
    n = len(pairs)
    tap4 = {(p['pair'], p['rank'], p['mode']): p['tap4'] for p in per_pair}
    R = whitened_pair_residual(res_rows)
    out = dict(decision_rank=dr, n_pairs=n, exactness_max=exact_max,
               exactness_ok=None if exact_max is None else bool(exact_max <= EXACT_TOL))
    cuts, table = {}, []
    for a, b in pairs:
        p = f'{a}-{b}'
        v, i = R.get((p, str(dr), 'vanilla')), R.get((p, str(dr), 'i3'))
        if v is not None and i is not None and v > 0:
            cuts[p] = 1 - i / v
        t = {m: tap4.get((p, dr, m)) for m in T.MODES}
        table.append(dict(pair=p, rank=dr, R_vanilla=v, R_i3=i, cut=cuts.get(p),
                          R_split=R.get((p, str(dr), 'split')), R_i3split=R.get((p, str(dr), 'i3split')),
                          **{f'tap4_{m}': t[m] for m in T.MODES},
                          i3_better=None if t['vanilla'] is None or t['i3'] is None else int(t['i3'] < t['vanilla']),
                          split_worse=None if t['i3'] is None or t['i3split'] is None else int(t['i3split'] > t['i3'])))
    out['pairs'] = table

    def count(x, y, worse):    # pairs where tap4(x) is lower (better) / higher (worse) than tap4(y)
        hit = [f'{a}-{b}' for a, b in pairs if (f'{a}-{b}', dr, x) in tap4 and (f'{a}-{b}', dr, y) in tap4
               and ((tap4[(f'{a}-{b}', dr, x)] > tap4[(f'{a}-{b}', dr, y)]) if worse
                    else (tap4[(f'{a}-{b}', dr, x)] < tap4[(f'{a}-{b}', dr, y)]))]
        compared = sum(1 for a, b in pairs if (f'{a}-{b}', dr, x) in tap4 and (f'{a}-{b}', dr, y) in tap4)
        return hit, compared

    better, compared = count('i3', 'vanilla', False)
    out['i3'] = dict(whitened_cut_per_pair=cuts, median_whitened_cut=float(np.median(list(cuts.values()))) if cuts
                     else None, n_cuts=len(cuts), tap4_better_pairs=better, tap4_better=len(better),
                     tap4_compared=compared)
    if not have_stats or len(cuts) < n or compared < n:
        out['i3']['decision'] = 'not decided (missing whitened statistics or per-pair tap-4 results)'
        i3_alive = None
    else:
        kill = out['i3']['median_whitened_cut'] < I3_MIN_CUT or len(better) < I3_MIN_BETTER * n - 1e-9
        i3_alive = not kill
        out['i3']['decision'] = 'KILL I3' if kill else 'I3 survives'
    worse, compared = count('i3split', 'i3', True)
    out['split'] = dict(compared_against='i3', split_mode='i3split', worse_pairs=worse, worse=len(worse),
                        compared=compared)
    if compared < n:
        out['split']['decision'] = 'not decided (missing per-pair results)'
        split_default = None
    else:
        split_default = len(worse) < SPLIT_MAX_WORSE * n - 1e-9
        out['split']['decision'] = 'split is the default' if split_default else 'split is NOT the default'
    dworse, dcomp = count('split', 'vanilla', True)
    out['split_vs_vanilla_diagnostic'] = dict(worse_pairs=dworse, worse=len(dworse), compared=dcomp)
    if i3_alive is None:
        out['survivor_mode'] = None
    elif not i3_alive:
        out['survivor_mode'] = 'vanilla'                 # registered: vanilla if I3 is killed (no split)
    else:
        out['survivor_mode'] = None if split_default is None else ('i3split' if split_default else 'i3')
    if out['exactness_ok'] is False:
        out['survivor_mode'] = None
        out['exactness_decision'] = 'float64 alignment exactness failed: no survivor (bug)'
    return out


def _spectrum_median(rows) -> List[dict]:
    out = []
    keys = sorted({k for r in rows for k in r if k.startswith('energy_')}, key=lambda k: int(k.split('_')[1]))
    for m in T.MATRICES:
        for aligned in (False, True):
            for white in (False, True):
                sel = [r for r in rows if r['matrix'] == m and r['aligned'] == aligned and r['whitened'] == white]
                if sel:
                    out.append(dict(matrix=m, aligned=aligned, whitened=white, n_pairs=len(sel),
                                    rel_diff=float(np.median([r['rel_diff'] for r in sel])),
                                    **{k: float(np.median([r[k] for r in sel])) for k in keys}))
    return out


def _param_check(main, depth, d) -> dict:
    """unique_params() vs the Round 15 §1.2 arithmetic (trunk only), for ViT-L variants with integer rank."""
    out = {}
    if d != 1024 or depth != 24:
        return out
    for c, v in main.items():
        parts = c.split('|')
        if len(parts) < 3 or not parts[1].startswith('svd') or parts[2] not in ('vanilla', 'i3'):
            continue
        n_pairs = len(v.get('pairs', []))
        n_untied = len(v.get('blocks', [])) - 2 * n_pairs
        plan = T.plan_trunk_params(d, n_untied, n_pairs, int(parts[1][3:]))
        out[c] = dict(unique_params=v.get('unique_params'), plan=plan, match=v.get('unique_params') == plan)
    return out


# --------------------------------------------------------------------------------------------------------------------
# P1d: ridge depth probe
# --------------------------------------------------------------------------------------------------------------------
def si_log_rmse(pred: np.ndarray, y: np.ndarray) -> float:
    e = np.asarray(pred, np.float64) - np.asarray(y, np.float64)
    return float(math.sqrt(max(float(np.mean(e * e) - np.mean(e) ** 2), 0.0)))


class RidgeProbe:
    """Group-wise K-fold ridge probe from sufficient statistics (numpy/torch only; no sklearn).

    Fit on images of the training folds: minimise sum_i ||X_i w - y_i||^2 + pen(lam, w), X_i and y_i centred per image
    (so the per-image SI-log residual is exactly what is minimised).
      penalty 'plain' (default; the registered grid {1e-2, ..., 1e4} is for this):  pen = lam * ||w||^2
      penalty 'scaled':  pen = lam * n * sum_j var_j w_j^2, n = training rows, var_j = diag(X^T X)/n
    lam is chosen per outer fold by an inner group CV over the remaining folds (mean per-image SI-log RMSE), then
    refitted on all training folds and applied to the held-out fold. Solved through one symmetric eigendecomposition
    per training set (eigenvalues clamped at 0), which is robust to the exactly singular directions of LayerNorm-ed
    taps (every token's channels sum to 0) and to float32 rounding of the Gram matrix; a Cholesky solve can fail
    there for small lam."""

    def __init__(self, lambdas: Sequence[float] = tuple(float(v) for v in PROBE_LAMBDAS.split(',')),
                 penalty: str = 'plain', jitter: float = 1e-9):
        if penalty not in ('plain', 'scaled'):
            raise ValueError(penalty)
        self.lambdas = list(lambdas)
        self.penalty = penalty
        self.jitter = jitter

    @staticmethod
    def _centred(Xi) -> np.ndarray:
        Xi = np.asarray(Xi, np.float32)
        return Xi - Xi.mean(0, keepdims=True)

    def fit_predict(self, X: Sequence[np.ndarray], y: Sequence[np.ndarray], folds: Sequence[int]):
        """X: per-image (n_i, p) arrays (float16/32; re-centred here in float32, never copied to float64 in bulk),
        y: per-image (n_i,) targets, folds: per-image fold index. Returns per-image G, chosen lambdas, inner scores
        and, per outer fold, whether the chosen lambda sits on an edge of the grid."""
        folds = np.asarray(folds)
        K = int(folds.max()) + 1
        if any(not (folds == f).any() for f in range(K)):
            raise ValueError('every fold needs at least one image')
        p = X[0].shape[1]
        G = np.zeros((K, p, p))
        bvec = np.zeros((K, p))
        n = np.zeros(K)
        yc = [np.asarray(yi, np.float64) - float(np.mean(yi)) for yi in y]
        for Xi, yi, f in zip(X, yc, folds):
            Xt = torch.from_numpy(np.ascontiguousarray(self._centred(Xi)))
            G[f] += (Xt.T @ Xt).double().numpy()
            bvec[f] += (Xt.double().T @ torch.from_numpy(yi)).numpy()
            n[f] += len(yi)

        cache: Dict[tuple, np.ndarray] = {}

        def solve(train: Sequence[int]):
            # the inner set "all but folds {f, j}" equals the one for (j, f): K + K(K-1)/2 distinct solves, not K^2
            key = tuple(sorted(train))
            if key not in cache:
                cache[key] = _solve(key)
            return cache[key]

        def _solve(train: Sequence[int]):
            Gt, bt, nt = G[list(train)].sum(0), bvec[list(train)].sum(0), n[list(train)].sum()
            if self.penalty == 'scaled':
                var = np.diag(Gt) / nt
                var = var + self.jitter * max(float(var.mean()), 1e-300)
                sc, c = 1.0 / np.sqrt(var), nt
            else:
                sc, c = np.ones(p), 1.0
            Gs = torch.from_numpy(Gt * sc[:, None] * sc[None, :])
            e, Vt = torch.linalg.eigh((Gs + Gs.T) / 2)      # torch: ~4x faster than scipy's eigh at p = 4096
            e = e.clamp_min(0.0)
            Vb = Vt.T @ torch.from_numpy(bt * sc)
            W = np.empty((p, len(self.lambdas)))
            for j, lam in enumerate(self.lambdas):
                W[:, j] = sc * (Vt @ (Vb / (e + lam * c))).numpy()
            if not np.isfinite(W).all():
                raise FloatingPointError('non-finite ridge solution')
            return W

        def predict(i, W):   # torch matmul: numpy + macOS Accelerate raises spurious FP warnings in matmul
            P = torch.from_numpy(np.ascontiguousarray(self._centred(X[i]))) @ torch.from_numpy(W.astype(np.float32))
            P = P.double().numpy()
            if not np.isfinite(P).all():
                raise FloatingPointError('non-finite probe prediction')
            return P

        def scores(W, members):
            out = []
            for i in members:
                P = predict(i, W)
                out.append([si_log_rmse(P[:, j], yc[i]) for j in range(W.shape[1])])
            return np.array(out)

        g = np.full(len(X), np.nan)
        chosen, inner_table, edge = {}, {}, {}
        for f in range(K):
            outer_train = [k for k in range(K) if k != f]
            inner = []
            for j in outer_train:
                W = solve([k for k in outer_train if k != j])
                inner.append(scores(W, np.nonzero(folds == j)[0]))
            inner = np.concatenate(inner, 0).mean(0)
            jbest = int(np.argmin(inner))
            chosen[f] = self.lambdas[jbest]
            inner_table[f] = inner.tolist()
            edge[f] = bool(len(self.lambdas) > 1 and jbest in (0, len(self.lambdas) - 1))
            W = solve(outer_train)[:, [jbest]]
            for i in np.nonzero(folds == f)[0]:
                g[i] = si_log_rmse(predict(i, W)[:, 0], yc[i])
        return dict(g=g, lam=chosen, inner=inner_table, lam_at_grid_edge=edge)


def group_bootstrap(groups: Sequence[str], cols: Dict[str, np.ndarray], draws: int = 10000, seed: int = BOOT_SEED,
                    strata: Optional[Sequence[str]] = None):
    """Per-draw means of each column over a with-replacement resample of groups (all images of a drawn group), paired
    across columns. VOD-PREREG §6: clustered by group, stratified by family: each draw resamples, within every
    stratum, as many groups as that stratum holds. A cluster is (stratum, group), so equal group ids in two
    families are never merged."""
    groups = [str(g) for g in groups]
    strata = [''] * len(groups) if strata is None else [str(s) for s in strata]
    keys = sorted(set(zip(strata, groups)))
    index = {k: i for i, k in enumerate(keys)}
    inv = np.array([index[k] for k in zip(strata, groups)])
    cnt = np.bincount(inv, minlength=len(keys)).astype(np.float64)
    rng = np.random.default_rng(seed)
    parts = []
    for st in sorted({k[0] for k in keys}):
        members = np.array([i for i, k in enumerate(keys) if k[0] == st])
        parts.append(members[rng.integers(0, len(members), size=(draws, len(members)))])
    idx = np.concatenate(parts, 1)
    c = cnt[idx].sum(1)
    return {k: np.bincount(inv, weights=np.asarray(v, np.float64), minlength=len(keys))[idx].sum(1) / c
            for k, v in cols.items()}


def ci(a: np.ndarray) -> List[float]:
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


@torch.no_grad()
def extract_features(trunk: T.Trunk, it: Item, device, norm: str, dtype=np.float16) -> np.ndarray:
    taps = trunk(it.x.to(device))
    idx = torch.as_tensor(it.idx, device=taps[0].device)
    feats = [T.tap_norm(t, norm, trunk.norm)[0, 1:][idx] for t in taps]
    X = torch.cat(feats, -1).float()
    X = X - X.mean(0, keepdim=True)
    return X.cpu().numpy().astype(dtype)


def probe_configs(args, depth, drops, f8) -> List[Tuple[str, Optional[T.TieSpec]]]:
    out = [('L', None), ('B', None)]
    ranks = [int(r) for r in args.ranks.split(',')]
    modes = [m for m in args.modes.split(',') if m]
    whitens = WHITEN[getattr(args, 'whiten', 'off')]
    for v, v_ranks, v_modes in variant_items(args.variants, ranks, modes):
        if v in (f'T{depth - 2}', f'D{depth - 2}') and not drops:
            continue
        if v == f'D{depth - 2}':
            s = T.variant(v, depth, drops=drops)
            out.append((s.label, s))
            continue
        for r in v_ranks:
            for w in whitens:
                for m in v_modes:
                    s = T.variant(v, depth, drops=drops, f8_untie=f8, rank=r, mode=m, whiten=w)
                    out.append((s.label, s))
    return out


def run_p1d(run: Run, base_l, base_b, items: Sequence[Item], device, args, deadline: float) -> dict:
    depth = len(base_l.blocks)
    norm = args.tap_norm
    drops = _drops(args)
    f8 = None
    p1c = {}
    if args.p1c:
        p1c = json.loads((Path(args.p1c) / 'summary.json').read_text()).get('result', {})
        f8 = tuple(p1c['f8_untie']) if p1c.get('f8_untie') else None
    if args.f8_untie not in (None, '', 'auto'):
        f8 = T.parse_pairs(args.f8_untie)[0]
    keep = [it for it in items if it.y is not None and len(it.y) >= args.min_patches]
    kept_ids = {it.frame.id for it in keep}
    excluded = [dict(id=it.frame.id, labelled_patches=0 if it.y is None else int(len(it.y)))
                for it in items if it.frame.id not in kept_ids]
    groups = [it.frame.group for it in keep]
    fams = [it.frame.dataset for it in keep]
    n_groups = len(set(zip(fams, groups)))          # a cluster is (family, group)
    if n_groups < args.folds:
        raise ValueError(f'{n_groups} groups < {args.folds} folds')
    fold_salt = getattr(args, 'fold_salt', None) or FOLD_SALT
    folds = group_kfold(groups, args.folds, salt=fold_salt, strata=fams)
    ys = [it.y for it in keep]
    probe = RidgeProbe([float(v) for v in args.lambdas.split(',')], penalty=getattr(args, 'ridge_penalty', 'plain'))
    configs = probe_configs(args, depth, drops, f8)
    stats = {}
    if any(WHITEN[getattr(args, 'whiten', 'off')]):
        n = getattr(args, 'stats_images', -1)
        n = len(items) if n is None or n < 0 else max(1, n)
        stats = T.collect_input_stats(base_l, (it.x.to(device) for it in items[:n]), range(1, depth - 1))
        run.log(f'input statistics for whitened tying on {min(n, len(items))} images')
    all_ranks = [r for _, spec in configs if spec is not None and spec.pairs for r in [int(spec.rank)]]
    builder = T.TyingBuilder(base_l, stats=stats, max_cached=max([128] + [2 * r for r in all_ranks]))
    sink = run.sink('per_image.csv', ['config', 'image', 'dataset', 'group', 'fold', 'lambda', 'g', 'n_patches',
                                      'label_pixels'])
    prior = read_csv(run.out / 'per_image.csv') if run.resume else []
    per: Dict[str, Dict[str, float]] = {}
    for r in prior:
        per.setdefault(r['config'], {})[r['image']] = float(r['g'])
    ids = [it.frame.id for it in keep]
    meta: Dict[str, dict] = {}
    not_run = []
    for label, spec in configs:
        if label in per and set(per[label]) >= set(ids):
            continue
        if time.time() > deadline:
            not_run.append(label)
            continue
        if label == 'B' and base_b is None:
            not_run.append('B (no DINOv2-B weights)')
            continue
        t0 = time.time()
        if label == 'L':
            trunk = builder.build(T.variant('L', depth))
        elif label == 'B':
            trunk = T.TyingBuilder(base_b).build(T.variant('B', len(base_b.blocks)))
        else:
            trunk = builder.build(spec)
        X = [extract_features(trunk, it, device, norm) for it in keep]
        fx = time.time() - t0
        info = T.describe(trunk)
        del trunk
        free(device)
        res = probe.fit_predict(X, ys, folds)
        del X
        gc.collect()
        per[label] = {}
        for it, f, gi in zip(keep, folds, res['g']):
            per[label][it.frame.id] = float(gi)
            sink.write(dict(config=label, image=it.frame.id, dataset=it.frame.dataset, group=it.frame.group, fold=f,
                            **{'lambda': res['lam'][f]}, g=float(gi), n_patches=len(it.y),
                            label_pixels=it.label_pixels))
        meta[label] = dict(features_seconds=fx, probe_seconds=time.time() - t0 - fx, lambdas=res['lam'],
                           lambda_at_grid_edge=res['lam_at_grid_edge'], inner=res['inner'],
                           unique_params=info['unique_params'], taps=info['taps'])
        run.log(f'P1d {label}: G = {np.mean(res["g"]):.5f} ({time.time() - t0:.0f}s)')
        check_guards(run, device, args.max_rss_gb)
        run.write_progress(phase='P1d', done=sorted(per))
    boot_seed = getattr(args, 'boot_seed', BOOT_SEED)
    summary = dict(phase='P1d', diagnostic_only=True, norm=norm, n_images=len(keep), excluded=excluded,
                   n_groups=n_groups, folds=args.folds, fold_salt=fold_salt, ridge_penalty=probe.penalty,
                   lambdas=probe.lambdas, bootstrap=dict(draws=args.draws, seed=boot_seed, cluster='family:group',
                                                         stratified_by='family'),
                   drops=drops, f8_untie=None if f8 is None else list(f8), not_run=not_run, meta=meta,
                   **probe_summary(per, ids, groups, args.draws, boot_seed, args.primary, p1c,
                                   sorted({int(r) for r in args.ranks.split(',')}), strata=fams))
    _write_table(run.out / 'p1d_probe.csv', probe_rows(summary))
    return summary


def probe_rows(summary: dict) -> List[dict]:
    rows = []
    for c, g in summary.get('G', {}).items():
        d = summary.get('diff_vs_L', {}).get(c, {})
        cl = summary.get('closure', {}).get(c, {}) or {}
        rows.append(dict(config=c, G=g, G_ci=summary.get('G_ci', {}).get(c), diff_vs_L=d.get('point'),
                         diff_vs_L_ci=d.get('ci'), closure=cl.get('point'), closure_ci=cl.get('ci'),
                         n_images=summary.get('n_images')))
    return rows


def probe_summary(per: Dict[str, Dict[str, float]], ids, groups, draws, seed, primary, p1c,
                  ranks: Sequence[int] = (32, 64), strata: Optional[Sequence[str]] = None) -> dict:
    """G per config with group-bootstrap CIs (clustered by (family, group), stratified by family when `strata`
    is given), differences vs L, closure of the B->L gap and the rule-4 rank call, comparing the lowest and highest
    probed ranks (32 and 64 in the plan)."""
    complete = {c: np.array([v[i] for i in ids]) for c, v in per.items() if all(i in v for i in ids)}
    out: Dict[str, object] = {'G': {c: float(v.mean()) for c, v in complete.items()}}
    if 'L' not in complete:
        out['rule4'] = 'not decided (no untied-L probe)'
        return out
    boot = group_bootstrap(groups, complete, draws, seed, strata=strata)
    out['G_ci'] = {c: ci(b) for c, b in boot.items()}
    out['diff_vs_L'] = {c: dict(point=float(complete[c].mean() - complete['L'].mean()), ci=ci(boot[c] - boot['L']))
                        for c in complete if c != 'L'}
    if 'B' not in complete:
        out['rule4'] = 'not decided (no untied-B probe)'
        return out
    gap = boot['B'] - boot['L']
    gap_pt = float(complete['B'].mean() - complete['L'].mean())
    informative = bool(ci(gap)[0] > 0 or ci(gap)[1] < 0)
    out['gap_B_minus_L'] = dict(point=gap_pt, ci=ci(gap), informative=informative)
    closure, rule4 = {}, {}
    for c in complete:
        if c in ('L', 'B'):
            continue
        pt = float((complete['B'].mean() - complete[c].mean()) / gap_pt) if gap_pt != 0 else float('nan')
        with np.errstate(divide='ignore', invalid='ignore'):
            dr = (boot['B'] - boot[c]) / gap
        closure[c] = dict(point=pt, ci=ci(dr[np.isfinite(dr)]) if np.isfinite(dr).any() else None)
    out['closure'] = closure
    fams = sorted({tuple(c.split('|')[::2]) for c in closure if c.count('|') == 2})   # (variant, mode)
    lo, hi = min(ranks), max(ranks)
    for v, m in fams:
        c32, c64 = f'{v}|svd{lo}|{m}', f'{v}|svd{hi}|{m}'
        if lo == hi or c32 not in closure or c64 not in closure:
            continue
        d_pt = closure[c64]['point'] - closure[c32]['point']
        with np.errstate(divide='ignore', invalid='ignore'):
            d_bt = (boot[c32] - boot[c64]) / gap
        rec = dict(rank_low=lo, rank_high=hi, closure_low=closure[c32]['point'], closure_high=closure[c64]['point'],
                   delta=d_pt,
                   delta_ci=ci(d_bt[np.isfinite(d_bt)]) if np.isfinite(d_bt).any() else None,
                   relative_30pct=bool(closure[c64]['point'] > (1 + RULE4_MARGIN) * closure[c32]['point']))
        if not informative:
            rec['rank'] = lo
            rec['decision'] = (f'probe uninformative (CI of G(B)-G(L) includes 0): use tap-fidelity order, '
                               f'keep r = {lo}')
        elif gap_pt <= 0:
            rec['rank'] = lo
            rec['decision'] = (f'anomalous: G(B) < G(L) with a CI excluding 0, so "closing the B->L gap" is undefined; '
                               f'keep r = {lo} and report')
        else:
            rec['rank'] = hi if d_pt > RULE4_MARGIN else lo
            rec['decision'] = (f'r = {rec["rank"]} (closure{hi} - closure{lo} = {d_pt:+.3f} vs margin '
                               f'{RULE4_MARGIN})')
        rule4[f'{v}|{m}'] = rec
    out['rule4'] = rule4
    pv = primary.split(':')[0] if primary else 'F9'
    survivor = (p1c.get('row5') or {}).get('survivor_mode')
    if primary and ':' in primary:
        pm, source = primary.split(':')[1], '--primary'
    elif survivor:
        pm, source = survivor, 'P1c row5 survivor_mode'
    else:
        pm, source = 'vanilla', 'fallback: no P1c survivor (P1c not given, undecided or incomplete)'
    out['rule4_primary'] = dict(variant=pv, mode=pm, mode_source=source, result=rule4.get(f'{pv}|{pm}', 'not run'))
    out['notes'] = ('Rule 4 margin read as an absolute closure difference (svd64 closes > 0.30 more of the B->L gap); '
                    'relative_30pct gives the 1.3x reading. Probe results are zero-shot diagnostics (rule 3).')
    return out


# --------------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python -m research_reset.vodepth.p1', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p, n_images, name, salt, pool=None, balance=False):
        p.add_argument('--manifest', type=Path)
        p.add_argument('--data-dir', type=Path)
        p.add_argument('--ids-file', type=Path, help='explicit frame ids (one per line or a JSON list), in order')
        p.add_argument('--roles', default='', help='comma list of manifest role/split/subset values to keep')
        p.add_argument('--group-field', default=None, help='manifest field holding the group id')
        p.add_argument('--bucket-range', default=f'{DEV_SELECT[0]}-{DEV_SELECT[1]}',
                       help='group_bucket(dataset, group, "vod1") range to keep (dev-select by default)')
        p.add_argument('--no-bucket-filter', action='store_true', help='skip the bucket check (non-cohort data only)')
        p.add_argument('--n-images', type=int, default=n_images, help='images used: the first n of the subset pool')
        p.add_argument('--subset-salt', default=salt)
        p.add_argument('--pool', type=int, default=pool,
                       help='subset pool size before taking --n-images (default: --n-images); the fidelity pool is '
                            f'{FID_POOL} frames (VOD-PREREG §5: P1a uses the first 8 of these)')
        p.add_argument('--balance', action=argparse.BooleanOptionalAction, default=balance,
                       help='split the pool equally over the families present (VOD-PREREG §5 fidelity subset)')
        p.add_argument('--tokens', type=int, default=1200, help='patch tokens per image (T*)')
        p.add_argument('--tap-norm', default='ln', choices=('ln', 'none', 'final'))
        p.add_argument('--weights-l', default=None,
                       help='DINOv2-L .pth (default: $VOD_DINOV2_L, scratch weights/, then the read-only torch hub copy)')
        p.add_argument('--exp-id', default=None, help='VOD-E### (default: next free number)')
        p.add_argument('--name', default=name)
        p.add_argument('--resume', action='store_true')
        p.add_argument('--max-minutes', type=float, default=None, help='stop starting new work after this; rest = not run')
        p.add_argument('--max-rss-gb', type=float, default=24.0,
                       help='abort (partial results kept) above this peak RSS or MPS driver allocation')
        p.add_argument('--min-free-pct', type=float, default=MIN_FREE_PCT,
                       help='abort if macOS system-wide free memory drops below this (VOD-PREREG §3; <0 = off)')
        p.add_argument('--max-swap-growth-mib', type=float, default=MAX_SWAP_GROWTH_MIB,
                       help='abort if swap grows by more than this since the start (VOD-PREREG §3; <0 = off)')
        p.add_argument('--seed', type=int, default=0)
        p.add_argument('--experiments-root', type=Path, default=EXPERIMENTS, help=argparse.SUPPRESS)
        p.add_argument('--arch-l', default=None, help=argparse.SUPPRESS)   # JSON DinoVisionTransformer kwargs (tests)
        p.add_argument('--arch-b', default=None, help=argparse.SUPPRESS)

    p = sub.add_parser('p1a', help='float64 CPU exactness of full-rank tying (rule 1)')
    common(p, 8, 'p1a_exactness', FID_SALT, FID_POOL, True)
    p.add_argument('--variant', default='T24')
    p.add_argument('--modes', default='vanilla,i3,split,i3split')

    p = sub.add_parser('p1b', help='single-block skips and greedy second drop (rule 2)')
    common(p, FID_POOL, 'p1b_drops', FID_SALT, FID_POOL, True)
    p.add_argument('--device', default='auto')

    for cmd, n, name, salt, pool, bal in (('p1c', FID_POOL, 'p1c_fidelity', FID_SALT, FID_POOL, True),
                                          ('p1d', 240, 'p1d_probe', P1D_SALT, None, False)):
        p = sub.add_parser(cmd)
        common(p, n, name, salt, pool, bal)
        p.add_argument('--device', default='auto')
        p.add_argument('--variants', default=P1C_VARIANTS if cmd == 'p1c' else P1D_VARIANTS,
                       help="comma list of NAME[@r1/r2][:mode1/mode2] (without @ or : the item uses --ranks/--modes)")
        p.add_argument('--ranks', default='32,64')
        p.add_argument('--modes', default='vanilla,i3,split,i3split' if cmd == 'p1c' else 'vanilla,i3,i3split')
        p.add_argument('--drops', default=None, help='comma pair of blocks to drop for T22/D22 (else from --p1b)')
        p.add_argument('--p1b', default=None, help='P1b experiment directory (reads summary.json drops)')
        p.add_argument('--f8-untie', default='auto', help="'a-b' or 'auto' (P1c: largest per-pair tap-4 damage)")
        p.add_argument('--decision-rank', type=int, default=DECISION_RANK,
                       help='row 5 rank: whitened residual and per-pair tap-4 test (registered: 32)')
        p.add_argument('--whiten', default='off', choices=sorted(WHITEN),
                       help='activation-whitened LoRA/split initialisation (tying.py docstring): off, on, or both')
    pc = sub.choices['p1c']
    pc.add_argument('--stats-images', type=int, default=-1,
                    help='images for untied input statistics C_u (-1 = all images = the fidelity subset, as '
                         'registered; 0 = none, then row 5 is not decided)')
    pc.add_argument('--per-pair', action=argparse.BooleanOptionalAction, default=True)
    pc.add_argument('--per-pair-ranks', default=None, help='ranks of the per-pair runs (default: --decision-rank)')
    pc.add_argument('--per-pair-images', type=int, default=0, help='images for per-pair runs (0 = all)')
    pc.add_argument('--analysis-pairs', default='all', choices=('all', 'f9'),
                    help='pairs for alignment/spectrum/residual tables (all = the 11 T24 pairs)')
    pd = sub.choices['p1d']
    pd.add_argument('--weights-b', default=None,
                    help='DINOv2-B .pth (default: $VOD_DINOV2_B, scratch weights/, then the read-only torch hub copy)')
    pd.add_argument('--p1c', default=None, help='P1c experiment directory (reads f8_untie and the survivor mode)')
    pd.add_argument('--folds', type=int, default=5)
    pd.add_argument('--stats-images', type=int, default=-1,
                    help='images for input statistics (only with --whiten; -1 = all)')
    pd.add_argument('--lambdas', default=PROBE_LAMBDAS, help='ridge lambda grid (registered: 1e-2 ... 1e4)')
    pd.add_argument('--ridge-penalty', default='plain', choices=('plain', 'scaled'),
                    help="plain: lambda ||w||^2 (registered grid); scaled: lambda n sum_j var_j w_j^2")
    pd.add_argument('--fold-salt', default=FOLD_SALT, help='group_kfold salt (registered: vod1-probe)')
    pd.add_argument('--boot-seed', type=int, default=BOOT_SEED, help='bootstrap seed (registered: 20261224)')
    pd.add_argument('--min-pixels', type=int, default=1, help='valid label pixels for a labelled patch')
    pd.add_argument('--min-patches', type=int, default=8, help='labelled patches for an image to enter the probe')
    pd.add_argument('--draws', type=int, default=10000)
    pd.add_argument('--primary', default=None, help="variant[:mode] for the headline rule-4 call (default F9 and "
                                                     "the P1c survivor mode, else vanilla)")
    return ap


def _arch(text: Optional[str]) -> Optional[dict]:
    return json.loads(text) if text else None


def main(argc: int, *argv: str) -> int:
    args = build_parser().parse_args(list(argv[1:]))
    base_env = {}
    if USE_ASSETS:
        try:            # the build's single source of scratch paths, caps and ledger
            from research_reset.vodepth import assets as A
            A.setup()
            base_env = A.environment()
        except Exception as e:      # noqa: BLE001  (recorded; the local fallback sets the same variables)
            scratch_env()
            base_env = {'assets_error': f'{type(e).__name__}: {e}'}
    else:
        scratch_env()
    torch.manual_seed(args.seed)
    out = allocate_dir(args.exp_id, args.name, args.resume, args.experiments_root)
    run = Run(out, argv[1:], {k: v for k, v in vars(args).items()}, args.resume)
    status, result, return_code = 'failed', {}, 1
    deadline = run.t0 + args.max_minutes * 60 if args.max_minutes else float('inf')
    use = lambda v: None if v is None or v < 0 else v     # noqa: E731
    run.limits.update(min_free_pct=use(args.min_free_pct), max_swap_growth_mib=use(args.max_swap_growth_mib),
                      swap0_mib=mac_memory()[0])
    frames: List[Frame] = []
    try:
        weights_l = find_weights(args.weights_l, DEFAULT_L, 'VOD_DINOV2_L')
        if weights_l is None:
            raise FileNotFoundError(f'DINOv2-L weights not found (--weights-l {args.weights_l}, $VOD_DINOV2_L, '
                                    f'{[str(d) for d in DEFAULT_L]}); this tool never downloads')
        weights = {'dinov2_vitl14': weights_l}
        lo_hi = None if args.no_bucket_filter else tuple(int(v) for v in args.bucket_range.split('-'))
        roles = [r for r in args.roles.split(',') if r]
        skipped_records: List[dict] = []
        frames = load_frames(args.manifest, args.data_dir, lo_hi, roles, args.ids_file, SALT, args.group_field,
                             skipped_records)
        available = len(frames)
        eligible_by_family = subset_counts(frames)
        if args.ids_file is None:
            pool_n = args.pool or args.n_images
            pick = balanced_subset if args.balance else hashed_subset
            pool = pick(frames, pool_n, args.subset_salt)
            frames = pool[:args.n_images] if args.n_images else pool
        else:
            pool = frames
            frames = frames[:args.n_images] if args.n_images else frames
        subset = dict(salt=args.subset_salt, balanced=bool(args.balance and args.ids_file is None),
                      manifest_records_not_ok=skipped_records,
                      pool=len(pool), pool_by_family=subset_counts(pool), n=len(frames),
                      by_family=subset_counts(frames), eligible_by_family=eligible_by_family,
                      ids_file=None if args.ids_file is None else str(args.ids_file))
        items, failures = prepare(frames, args.tokens, args.cmd == 'p1d', getattr(args, 'min_pixels', 1))
        run.log(f'{args.cmd}: {len(items)} images prepared ({available} eligible, {len(failures)} failed to load; '
                f'subset {subset["by_family"]})')
        if not items:
            raise RuntimeError('no images')
        _write_table(out / 'frames.csv', [dict(id=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                                               bucket=it.frame.bucket, path=str(it.frame.path), grid=list(it.grid))
                                          for it in items])
        device = torch.device('cpu') if args.cmd == 'p1a' else backend.select_device(args.device)
        dtype = torch.float64 if args.cmd == 'p1a' else torch.float32      # P1a: float64 on the CPU (rule 1)
        wb = None
        if args.cmd == 'p1d':
            wb = find_weights(args.weights_b, DEFAULT_B, 'VOD_DINOV2_B')
            if wb is None and args.weights_b:
                raise FileNotFoundError(f'--weights-b {args.weights_b} does not exist')
            if wb is not None:
                weights['dinov2_vitb14'] = wb
        # environment first, so even a failed load leaves the run's identity on disk; a resume keeps the first one
        env_path = out / 'environment.json'
        if args.resume and env_path.exists():
            env_path = out / f'environment.resume{int(run.t0)}.json'
        atomic_json(env_path, environment(device, weights, frames, {'dtype': str(dtype)}, base_env))
        base = T.load_dinov2(weights_l, 'vit_large', dtype, _arch(args.arch_l)).to(device)
        if args.cmd == 'p1a':
            result = run_p1a(run, base, items, [m for m in args.modes.split(',') if m], args.variant)
        elif args.cmd == 'p1b':
            result = run_p1b(run, base, items, device, args.tap_norm, deadline, args.max_rss_gb)
        elif args.cmd == 'p1c':
            result = run_p1c(run, base, items, device, args, deadline)
        else:
            base_b = None if wb is None else T.load_dinov2(wb, 'vit_base', dtype, _arch(args.arch_b)).to(device)
            result = run_p1d(run, base, base_b, items, device, args, deadline)
        result['load_failures'] = failures
        result['eligible_frames'] = available
        result['subset'] = subset
        status = 'complete' if not result.get('not_run') and result.get('complete', True) else 'partial'
        return_code = 0
    except GuardError as e:
        status, return_code = 'aborted', 3
        result = dict(error=str(e), progress=dict(run.progress_state))
        print(f'GUARD: {e}', file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        status, return_code = 'interrupted', 130
        result = dict(error='KeyboardInterrupt', progress=dict(run.progress_state))
    except Exception as e:      # noqa: BLE001  (status and traceback are recorded, exit code is non-zero)
        status, return_code = 'failed', 1
        result = dict(error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        if not (out / 'environment.json').exists():      # a run that failed before the model load still has one
            try:
                atomic_json(out / 'environment.json',
                            environment(torch.device('cpu'), {}, frames, {'early_exit': status}, base_env))
            except Exception as e:      # noqa: BLE001
                print(f'environment.json not written: {e}', file=sys.stderr, flush=True)
        summary = dict(status=status, command=args.cmd, experiment=out.name, elapsed_s=time.time() - run.t0,
                       memory=backend.memory_report(torch.device('cpu')), result=result)
        atomic_json(out / 'summary.json', summary)
        run.write_progress(status=status)
        run.log(f'{args.cmd} {status}: {out}')
        run.close()
    return return_code


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
