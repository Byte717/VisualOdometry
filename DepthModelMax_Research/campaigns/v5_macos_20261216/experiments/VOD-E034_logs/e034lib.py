"""VOD-E034 (Amendment 34 + Addendum 34.1) shared helpers for the driver.

The driver lives at <campaign>/experiments/VOD-E034_logs/ (or anywhere, with --repo / E034_REPO). Nothing under
research_reset/ is changed: the cohort tool and the harness are imported and, where the registered design needs it,
two module values are set in-process (cohort.ROLE_CAP['train'], assets.DOWNLOAD_CAP) and, on CUDA only, one function
is wrapped (harness._row_namespace, whose --device choices are mps|cpu).

Exit codes of the python entry points: 0 pass, 1 check failed, 2 usage, 3 HOLD (needs a person).

Command line (helpers used by run_e034.sh):
  python e034lib.py identity [--repo R] [--device mps|cuda|cpu]   G34a (backbone digest: checked at each package load)
  python e034lib.py code-event [--repo R]                         prints the events.jsonl line with the driver sha256s
                                                                  (the lead appends it; the driver never writes it)
  python e034lib.py g34d [--repo R]                               G34d over the three conf rows
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

AMENDMENT = 34
EXPERIMENT = 'VOD-E034'
FAMILIES = ('ARKitScenes', 'Argoverse2')
PRIMARY_N = {'ARKitScenes': 216, 'Argoverse2': 150}
FRAMES_PER_GROUP = {'ARKitScenes': 2, 'Argoverse2': 1}
MAX_REPLACEMENTS = {'ARKitScenes': 22, 'Argoverse2': 15}
TRAIN_CAP = 1_950_000_000
LABEL = 'hyb221pkg'
TOKENS = 1200
ROWS = ('hyb221pkg_train', 'L1200_train', 'B1200_train')

FROZEN_SHA = '835fc270e1cb13eae13048e49c53eaa0da5b65f38bc75b95031c9ed19f964ff0'
PACKAGE_SHA = 'd4700c602faaf0394ef18bdaf9012cf6db36bfce75deadcc24fd5a7deebebcaa'
PACKAGE_BYTES = 989942965
BACKBONE_SHA = '13b3f2688ee528382194c60b1d0fd984818c563230b3cb7e07a3df1f9cfddda2'
IDENTITY = '5191b9f7b90afa7139a49ea807b74719df09cb7659365bc4f69b5c3686e6438f'
ROBUST_SHA = 'edb3768ef2d32a33c66e677c0eed44eae6d1d5ef1f3021d7ac2232b4a7f437a7'
ROWS_EQ_SHA = 'db6ce06bb562c8d644ce3d3c6214bf9a43ec90852f6d6e8284c09183f6099dba'
VERIFY_SHA = '5add719c2f60b7d3f6d0dac244edbabf10912e05084735ff1cb3463b2700ee7c'    # verify_hyb221_export.py (executed)
BUILD_SHA = '21826521b884fcfa8dc39dcc40c282b875930bd27a6b0cf312fa5b1e058d2bbd'     # its build.json (topology)
E024_CSV_SHA = '2f02388535cac9312b83523a2bf7317a8fed0d092619eb29aba6abb78cea88b6'  # G34b reference per_image.csv
G34B_FILES = ('e034lib.py', 'read_e034.py')   # the loader and the reader: a change to either voids a G34b pass

E024_ROW = 'vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev'
DRIVER_FILES = ('e034lib.py', 'plan_e034.py', 'fetch_e034.py', 'read_e034.py', 'g34c_check.py', 'verdicts_e034.py',
                'run_e034.sh', 'monitor_e034.sh')

VOLATILE = ('forward_s', 'readout_s', 'rss_max', 'mps_current_peak', 'mps_driver_peak')   # as rows_eq.py
REL_TOL = 1e-3
ABS_FLOOR = 1e-4          # Addendum 34.2: a cell fails iff |a - b| > REL_TOL * max(|a|, |b|) + ABS_FLOOR
SMALL_ABS = 1e-6
LOG_COLUMNS = ('s_i', 'signed_log', 'mean_log', 'focal_log_err', 'log_metric_scale', 'shift')   # diagnostic only

CAMPAIGN_REL = Path('DepthModelMax_Research/campaigns/v5_macos_20261216')
SCRATCH_REL = Path('DepthModelMax_Research/.scratch/v5_macos_20261216')

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_HOLD = 0, 1, 2, 3


class Hold(RuntimeError):
    """Stop and leave the decision to a person (exit 3)."""


class CheckFailed(RuntimeError):
    """A registered gate failed (exit 1)."""


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str) + '\n')
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# ------------------------------------------------------------------------------------------------ repo and paths
def valid_repo(p: Path) -> bool:
    return (Path(p) / 'research_reset' / 'vodepth').is_dir() and (Path(p) / CAMPAIGN_REL).is_dir()


def repo_root(explicit=None, env=None, start=None) -> Path:
    """--repo, else E034_REPO, else the first parent of this file that holds research_reset/vodepth and the campaign.
    An explicit or environment value that is not such a folder is an error (no silent fallback)."""
    env = os.environ if env is None else env
    for label, value in (('--repo', explicit), ('E034_REPO', env.get('E034_REPO'))):
        if value:
            p = Path(value).resolve()
            if not valid_repo(p):
                raise Hold(f'{label} {p} lacks research_reset/vodepth or {CAMPAIGN_REL}')
            return p
    for p in Path(start or __file__).resolve().parents:
        if valid_repo(p):
            return p
    raise Hold('repository root not found: pass --repo or set E034_REPO')


class Paths:
    def __init__(self, repo: Path):
        self.repo = Path(repo)
        self.campaign = self.repo / CAMPAIGN_REL
        self.x = self.campaign / 'experiments'
        self.logs = self.x / 'VOD-E034_logs'
        self.scratch = self.repo / SCRATCH_REL
        self.vod = self.scratch / 'vod'
        self.frozen = self.x / 'VOD-A34_cohort' / 'a34_groups.json'
        self.robust = self.x / 'VOD-E033_logs' / 'robust.py'
        self.rows_eq = self.x / 'VOD-A26merge_logs' / 'rows_eq.py'
        self.e024_row = self.x / 'VOD-E024_eval' / E024_ROW
        self.e033_analysis = self.x / 'VOD-E033_analysis'
        self.export_check = self.campaign / 'session_reports' / 'hyb221_export_check'
        self.package = self.vod / 'exports' / 'HYB221_opencheck_20261225' / 'hyb221.pt'
        self.native = self.vod / 'data' / 'native' / 'frames.jsonl'
        self.conf_root = self.vod / 'data' / 'conf_exp1'
        self.frames = self.conf_root / 'frames.jsonl'
        self.candidates = self.campaign / 'manifests' / 'vod_cohort_plan_e033.candidates.jsonl'
        self.e033_exposure = self.campaign / 'manifests' / 'vod_exposure_e033.json'
        self.events = self.campaign / 'events.jsonl'
        self.g34b_dir = self.x / 'VOD-E034_g34b_device'
        self.plan_dir = self.x / 'VOD-E034_cohort_plan'
        self.fetch_dir = self.x / 'VOD-E034_cohort_fetch'
        self.conf_dir = self.x / 'VOD-E034_conf_exp1_hyb221'
        self.analysis_dir = self.x / 'VOD-E034_analysis'
        self.owner_caps = self.logs / 'owner_caps.json'


def use_repo(repo: Path) -> None:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


# ------------------------------------------------------------------------------------------------ frozen cohort
def load_frozen(path: Path, expected_sha: str = FROZEN_SHA, check_design: bool = True) -> dict:
    data = Path(path).read_bytes()
    got = sha256_bytes(data)
    if got != expected_sha:
        raise CheckFailed(f'frozen list {path}: sha256 {got} != {expected_sha}; refusing to use it')
    doc = json.loads(data)
    for fam in FAMILIES:
        sec = doc['families'][fam]
        groups = [e['group'] for e in sec['order']]
        if len(groups) != len(set(groups)):
            raise CheckFailed(f'frozen list {fam}: duplicate groups')
        if check_design and int(sec['primary_n']) != PRIMARY_N[fam]:
            raise CheckFailed(f'frozen list {fam}: primary_n {sec["primary_n"]} != {PRIMARY_N[fam]}')
    return doc


def select_with_replacement(order, primary_n: int, max_repl: int, unavailable: dict, records=()):
    """Pure.  `order`: the frozen group list (primary = order[:primary_n], rest = ordered reserve).  `unavailable`:
    group -> {stage, reason} for every group known not plannable / not fetchable.  `records`: replacements decided
    earlier, [{out, in, stage, reason}] in decision order (never re-decided).  Each unavailable active group, taken in
    frozen order, gets the next unused reserve group, at most `max_repl` reserve groups in total; beyond that (or with
    the reserve exhausted) `in` is None (a recorded shortfall).  A reserve group that is itself unavailable is replaced
    in turn (and counts).  Returns (selected groups in frozen order, records)."""
    records = [dict(r) for r in records]
    order = list(order)
    while True:
        used = sum(r['in'] is not None for r in records)
        outs = {r['out'] for r in records}
        pending = [g for g in order[:primary_n + used] if g in unavailable and g not in outs]
        if not pending:
            break
        g = pending[0]
        nxt = order[primary_n + used] if used < max_repl and primary_n + used < len(order) else None
        records.append(dict(out=g, stage=unavailable[g].get('stage'), reason=unavailable[g].get('reason'),
                            **{'in': nxt}))
    used = sum(r['in'] is not None for r in records)
    outs = {r['out'] for r in records}
    return [g for g in order[:primary_n + used] if g not in outs], records


def check_replacements(order, primary_n: int, max_repl: int, records, final_groups) -> list:
    """G34c, pure: the listed replacements come from the reserve in order, within the maximum, and the final groups are
    exactly the primary list plus the replacements minus the replaced groups."""
    order, v = list(order), []
    ins = [r['in'] for r in records if r['in'] is not None]
    outs = [r['out'] for r in records]
    if len(ins) > max_repl:
        v.append(f'{len(ins)} replacements > maximum {max_repl}')
    if ins != order[primary_n:primary_n + len(ins)]:
        v.append('replacements are not the reserve groups in order')
    if len(outs) != len(set(outs)):
        v.append('a group is replaced twice')
    allowed, used = set(order[:primary_n]), 0
    for r in records:
        if r['out'] not in allowed:
            v.append(f'replaced group {r["out"]} was not in the primary list or an earlier replacement')
        if r['in'] is None:
            if used < max_repl and primary_n + used < len(order):
                v.append(f'shortfall for {r["out"]} although reserve groups remained')
        else:
            allowed.add(r['in'])
            used += 1
    want = set(order[:primary_n + len(ins)]) - set(outs)
    got = list(final_groups)
    if len(got) != len(set(got)) or set(got) != want:
        v.append(f'planned groups differ from primary + replacements (missing {sorted(want - set(got))[:5]}, extra '
                 f'{sorted(set(got) - want)[:5]})')
    return v


def exclusion_violations(groups, *, candidates: dict, native: set, e033: set, locked, bucket) -> list:
    """G34c, pure.  `groups`: iterable of (family, group); `candidates`: (family, group) -> record of the E033
    candidate table; `native` / `e033`: sets of (family, group); locked(family, group) -> reason or None;
    bucket(family, group) -> 0..99."""
    v = []
    for fam, g in groups:
        key = (fam, str(g))
        b = bucket(fam, str(g))
        if not 0 <= b < 80:
            v.append(f'{fam}/{g}: bucket {b} is not a train bucket')
        rec = candidates.get(key)
        if rec is None:
            v.append(f'{fam}/{g}: not in the candidate table')
        elif rec.get('exposed') is not True:
            v.append(f'{fam}/{g}: exposed flag is not true')
        elif rec.get('role') != 'train':
            v.append(f'{fam}/{g}: candidate table role {rec.get("role")}')
        if key in native:
            v.append(f'{fam}/{g}: has frames in data/native/frames.jsonl')
        if key in e033:
            v.append(f'{fam}/{g}: a VOD-E033 group')
        why = locked(fam, str(g))
        if why:
            v.append(f'{fam}/{g}: V6-locked ({why})')
    return v


def exclusion_sets(P: Paths):
    cand = {(r['dataset'], str(r['group'])): r for r in read_jsonl(P.candidates)}
    native = {(r['dataset'], str(r['group'])) for r in read_jsonl(P.native)}
    e033 = {(r['dataset'], str(r['group'])) for r in json.loads(P.e033_exposure.read_text())['groups']}
    return cand, native, e033


# ------------------------------------------------------------------------------------------------ caps, devices
def resolve_download_cap(path: Path, default: int):
    """assets.DOWNLOAD_CAP unless the owner's record <logs>/owner_caps.json exists ({"download_cap": int,
    "ruling": str, "recorded": str}).  The driver only reads that file.  A malformed file is a HOLD."""
    path = Path(path)
    if not path.exists():
        return int(default), dict(source='assets.DOWNLOAD_CAP', download_cap=int(default))
    try:
        rec = json.loads(path.read_text())
        cap, ruling, recorded = rec['download_cap'], rec['ruling'], rec['recorded']
        if type(cap) is not int or cap <= 0 or not (isinstance(ruling, str) and ruling.strip()) \
                or not (isinstance(recorded, str) and recorded.strip()):
            raise ValueError('wrong type or empty value')
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Hold(f'{path} is not a valid owner cap record ({type(e).__name__}: {e})')
    return cap, dict(source=str(path), sha256=sha256_file(path), download_cap=cap, ruling=ruling, recorded=recorded)


def device_setup(device: str, torch_mod=None) -> dict:
    """The requested backend must exist (no silent CPU fallback).  On CUDA, TF32 is switched off and recorded.
    torch.cuda is touched only in the cuda branch."""
    if device not in ('mps', 'cuda', 'cpu'):
        raise Hold(f'device {device!r} is not one of mps, cuda, cpu')
    if torch_mod is None:
        import torch as torch_mod
    rec = dict(device=device, torch=str(torch_mod.__version__))
    if device == 'cuda':
        if not torch_mod.cuda.is_available():
            raise Hold('CUDA requested but unavailable')
        torch_mod.backends.cuda.matmul.allow_tf32 = False
        torch_mod.backends.cudnn.allow_tf32 = False
        rec.update(allow_tf32_matmul=bool(torch_mod.backends.cuda.matmul.allow_tf32),
                   allow_tf32_cudnn=bool(torch_mod.backends.cudnn.allow_tf32),
                   cuda=str(torch_mod.version.cuda), gpu=str(torch_mod.cuda.get_device_name(0)))
    elif device == 'mps':
        if not torch_mod.backends.mps.is_available():
            raise Hold('MPS requested but unavailable')
    return rec


def cuda_mem_guard(device: str, label: str, min_free: int = None, torch_mod=None):
    """CUDA only: refuse to load another model when less than `min_free` bytes are free (default 4e9, or
    E034_CUDA_MIN_FREE_BYTES).  Returns the reading or None."""
    if device != 'cuda':
        return None
    if torch_mod is None:
        import torch as torch_mod
    if min_free is None:
        min_free = int(float(os.environ.get('E034_CUDA_MIN_FREE_BYTES', 4e9)))
    free, total = torch_mod.cuda.mem_get_info()
    log(f'cuda memory before {label}: free {free} of {total} B (need {min_free})')
    if free < min_free:
        raise Hold(f'CUDA free memory {free} B < {min_free} B before loading {label}; another job may be using the '
                   'GPU (it is not touched)')
    return dict(label=label, free=int(free), total=int(total))


def patch_harness_device(HA, device: str) -> bool:
    """CUDA only: harness._row_namespace parses --device through build_parser (choices mps, cpu).  Replace it from
    outside: parse with 'cpu', then set ns.device.  Returns True if (already) patched."""
    if not str(device).startswith('cuda'):
        return False
    if getattr(HA._row_namespace, '_e034_patched', False):
        return True
    original = HA._row_namespace

    def patched(manifest, dev, tokens, opts):
        name = dev.type if hasattr(dev, 'type') else str(dev)
        if not name.startswith('cuda'):
            return original(manifest, dev, tokens, opts)
        ns = original(manifest, 'cpu', tokens, opts)
        ns.device = name
        return ns

    patched._e034_patched = True
    patched._e034_original = original
    HA._row_namespace = patched
    return True


def assert_row_device(row_dir, device: str) -> dict:
    cfg = json.loads((Path(row_dir) / 'config.json').read_text())
    if cfg.get('device') != device or cfg.get('device_fallback'):
        raise CheckFailed(f'{row_dir}/config.json records device {cfg.get("device")!r} (fallback '
                          f'{cfg.get("device_fallback")!r}), requested {device!r}')
    return dict(row_dir=str(row_dir), device=cfg['device'])


def load_package(P: Paths, teacher):
    """HYB221 from the frozen tensor package on any device (device-agnostic form of read_e033.load_student).  Only
    restore_layout and aliases are taken from the export-check script.  build.json, size, sha256, topology, a strict
    weights-only load and the backbone digest are checked before any frame is read."""
    import torch
    from research_reset.vodepth import harness as HA
    from research_reset.models import moge_adapter as MA
    from research_reset.training import compat
    check_export_files(P)
    spec = importlib.util.spec_from_file_location('hyb221_export', P.export_check / 'verify_hyb221_export.py')
    VX = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(VX)
    expected = json.loads((P.export_check / 'build.json').read_text())
    check_build(expected)
    check_package(P.package)
    compat.install()
    MA.add_pinned_moge()
    from moge.model.v2 import MoGeModel
    model = MoGeModel(**expected['config'])
    VX.restore_layout(model, expected['layout'])
    if VX.aliases(model) != expected['aliases']:
        raise CheckFailed('topology did not reconstruct the saved shared parameters')
    weights = torch.load(P.package, map_location='cpu', weights_only=True, mmap=True)
    full = dict(weights)
    full.update({n: weights[k] for n, k in expected['aliases'].items()})
    model.load_state_dict(full, strict=True)
    del weights, full
    model.eval().requires_grad_(False)
    bb = model.encoder.backbone
    digest = HA.backbone_digest(bb)
    rec = dict(package=str(P.package), package_sha256=PACKAGE_SHA, backbone_sha256=digest,
               backbone_params=HA.count_params(bb), total_params=HA.count_params(model),
               g33a=digest == BACKBONE_SHA)
    names = HA.head_param_names(teacher.m)
    own = dict(teacher.m.named_parameters())
    pk = dict(model.named_parameters())
    rec['heads_equal_teacher'] = all(torch.equal(own[n].detach().cpu(), pk[n].detach().cpu()) for n in names)
    if digest != BACKBONE_SHA:
        raise CheckFailed(f'G34a: backbone digest {digest} != {BACKBONE_SHA}')
    dev = next(teacher.m.parameters()).device
    bb = bb.to(dev).eval().requires_grad_(False)
    del model
    return bb, rec


def check_sha(path: Path, want: str) -> str:
    try:
        got = sha256_file(path)
    except OSError as e:
        raise CheckFailed(f'{path} is unreadable ({type(e).__name__})')
    if got != want:
        raise CheckFailed(f'{path}: sha256 {got} != {want}')
    return got


def check_export_files(P) -> None:
    """Before the export-check script is executed and its build.json is believed."""
    check_sha(P.export_check / 'verify_hyb221_export.py', VERIFY_SHA)
    check_sha(P.export_check / 'build.json', BUILD_SHA)


def g34b_stale(recorded) -> list:
    """The G34B_FILES whose present sha256 differs from the recorded driver_sha256."""
    now_shas, recorded = driver_shas(), recorded or {}
    return [n for n in G34B_FILES if recorded.get(n) != now_shas[n]]


def g34b_dump_dir(P) -> Path:
    """Where teacher_eval puts the G34b row's per-pixel dumps: DUMP_ROOT/<row parent>__<row name>.  It lies outside
    the row folder, and a row without per_image.csv is refused while it is not empty."""
    return P.vod / 'cache' / 'teacher_eval' / f'{P.g34b_dir.name}__{LABEL}_dev'


def g34b_reset_steps(P) -> str:
    return (f'move {P.g34b_dir.name} aside (keep it), move the dump folder {g34b_dump_dir(P)} aside too (keep it), '
            f'remove {P.logs.name}/done/g34b and run g34b again')


def require_g34b(P, device: str = None) -> None:
    p = P.g34b_dir / 'g34b.json'
    if not p.is_file():
        raise Hold('G34b has not passed (no VOD-E034_g34b_device/g34b.json); it runs before any fetch or read')
    j = json.loads(p.read_text())
    if not j.get('passed') or j.get('code_identity') != IDENTITY or (device and j.get('device') != device):
        raise Hold(f'G34b record is not a pass{" on " + device if device else ""} under identity {IDENTITY[:8]} ({p})')
    stale = g34b_stale(j.get('driver_sha256'))
    if stale:
        raise Hold(f'G34b passed with another version of {", ".join(stale)}; {g34b_reset_steps(P)}')


def check_build(expected: dict) -> None:
    if expected.get('status') != 'complete' or expected.get('weights_sha256') != PACKAGE_SHA \
            or expected.get('weights_bytes') != PACKAGE_BYTES:
        raise CheckFailed('build.json is not the completed HYB221 build')


def check_package(path: Path) -> None:
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size != PACKAGE_BYTES:
        raise CheckFailed(f'package {path} is missing, a symlink or has the wrong size')
    got = sha256_file(path)
    if got != PACKAGE_SHA:
        raise CheckFailed(f'package sha256 {got} != {PACKAGE_SHA}')


# ------------------------------------------------------------------------------------------------ G34b tolerance
def compare_tolerance(new_csv: Path, ref_csv: Path, rel: float = REL_TOL, floor: float = ABS_FLOOR) -> dict:
    """G34b on CUDA / CPU: every scored per-frame value within relative `rel` of the E024 row.  Scored = every column
    except the volatile ones and 'model' (as rows_eq.py --ignore-model).  Text must be equal; nan matches nan only.
    Addendum 34.2: a cell fails iff |a - b| > rel * max(|a|, |b|) + floor (floor 1e-4, in the column's own units).
    Failing cells with an absolute difference <= SMALL_ABS are counted apart (diagnostic only)."""
    def rows(p):
        with open(p, newline='') as fh:
            r = csv.reader(fh)
            return next(r), list(r)
    hn, rn = rows(new_csv)
    hr, rr = rows(ref_csv)
    res = dict(new=str(new_csv), ref=str(ref_csv), rel_tol=rel, abs_floor=floor, header_equal=hn == hr,
               n_new=len(rn), n_ref=len(rr))
    if hn != hr or len(rn) != len(rr) or not rn:
        res.update(passed=False, reason='header or line count differs (or no lines)')
        return res
    ki, km = hn.index('id'), hn.index('mode')
    keys = [(a[ki], a[km]) for a in rn] == [(b[ki], b[km]) for b in rr]
    skip = set(VOLATILE) | {'model'}
    max_abs, max_rel, bad, nonnum, log_bad_over_abs = {}, {}, [], {}, 0
    for a, b in zip(rn, rr):
        for i, col in enumerate(hn):
            if col in skip or a[i] == b[i]:
                continue
            try:
                x, y = float(a[i]), float(b[i])
            except ValueError:
                nonnum[col] = nonnum.get(col, 0) + 1
                continue
            if math.isnan(x) and math.isnan(y):
                continue
            if not (math.isfinite(x) and math.isfinite(y)):
                if x != y:
                    nonnum[col] = nonnum.get(col, 0) + 1
                continue
            d = abs(x - y)
            big = max(abs(x), abs(y))
            r = d / big if big else 0.0
            max_abs[col] = max(max_abs.get(col, 0.0), d)
            max_rel[col] = max(max_rel.get(col, 0.0), r)
            if d > rel * big + floor:
                bad.append(dict(id=a[ki], mode=a[km], column=col, new=x, ref=y, abs=d, rel=r))
                if col in LOG_COLUMNS and d > rel:
                    log_bad_over_abs += 1
    bad.sort(key=lambda c: -c['rel'])
    log_only = sum(c['column'] in LOG_COLUMNS for c in bad)
    res.update(keys_equal=keys, max_abs_diff=max_abs, max_rel_diff=max_rel, n_failing_cells=len(bad),
               worst_cells=bad[:20], nonnumeric_mismatch=nonnum,
               diagnostic_not_deciding=dict(failing_cells_in_log_columns=log_only,
                                            of_those_also_above_abs_rel_tol=log_bad_over_abs,
                                            failing_cells_with_abs_diff_le_1e6=sum(c['abs'] <= SMALL_ABS for c in bad),
                                            log_columns=list(LOG_COLUMNS)),
               passed=bool(keys and not nonnum and not bad))
    return res


# ------------------------------------------------------------------------------------------------ G34d
def g34d_check(conf_dir: Path, manifest: Path, rows=ROWS) -> dict:
    """All three rows complete and every manifest frame present in each readout; failed frames are counted."""
    frames = read_jsonl(manifest)
    want = {f['id'] for f in frames if (f.get('split') or f.get('role')) == 'train'}
    out, problems = {}, []
    for row in rows:
        d = Path(conf_dir) / row
        try:
            status = json.loads((d / 'summary.json').read_text()).get('status')
            with open(d / 'per_image.csv', newline='') as fh:
                lines = list(csv.DictReader(fh))
        except (OSError, ValueError) as e:
            problems.append(f'{row}: unreadable ({type(e).__name__})')
            continue
        if status != 'complete':
            problems.append(f'{row}: status {status}')
        modes = {}
        for mode in ('U', 'K', 'Kc'):
            got = [r for r in lines if r['mode'] == mode]
            ids = [r['id'] for r in got]
            missing = sorted(want - set(ids))
            modes[mode] = dict(rows=len(got), status=dict(collections.Counter(r['status'] for r in got)),
                               missing=len(missing), extra=len(set(ids) - want),
                               duplicates=len(ids) - len(set(ids)),
                               failed=[dict(id=r['id'], status=r['status'], reason=r.get('reason'))
                                       for r in got if r['status'] != 'ok'],
                               excluded_pixels=sum(int(float(r.get('n_excluded') or 0)) for r in got))
            if missing or modes[mode]['extra'] or modes[mode]['duplicates']:
                problems.append(f'{row}/{mode}: {len(missing)} missing, {modes[mode]["extra"]} extra, '
                                f'{modes[mode]["duplicates"]} duplicate frames')
        out[row] = dict(status=status, modes=modes)
    if not want:
        problems.append('manifest holds no train frame')
    return dict(manifest=str(manifest), frames=len(want), rows=out, problems=problems, passed=not problems)


# ------------------------------------------------------------------------------------------------ G34a
def driver_shas(folder: Path = None) -> dict:
    folder = Path(folder or Path(__file__).resolve().parent)
    return {n: (sha256_file(folder / n) if (folder / n).is_file() else 'missing') for n in DRIVER_FILES}


def code_event_status(events: Path, shas: dict) -> str:
    """'match' | 'mismatch' | 'absent' against the last VOD-E034 event that carries driver_sha256."""
    last = None
    if Path(events).is_file():
        for line in Path(events).read_text().splitlines():
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if j.get('experiment') == EXPERIMENT and 'driver_sha256' in j:
                last = j
    if last is None:
        return 'absent'
    return 'match' if last['driver_sha256'] == shas else 'mismatch'


def require_code_event(P: Paths) -> None:
    status = code_event_status(P.events, driver_shas())
    if status != 'match':
        raise Hold(f'code event {status}: the lead must append the line printed by "python e034lib.py code-event" to '
                   f'{P.events} before any plan, fetch or read of these groups (Amendment 34 section 3)')


def vodepth_identity() -> str:
    from research_reset.vodepth import harness as HA
    from research_reset.vodepth import teacher_eval as TE
    a, b = HA.code_identity(), str(TE.vodepth_digest()['combined'])
    if a != IDENTITY or b != IDENTITY:
        raise CheckFailed(f'vodepth identity {a} / {b} != {IDENTITY}')
    return a


def identity_report(P: Paths, device: str = None) -> dict:
    """G34a plus the pinned inputs of the gates.  Raises CheckFailed on any mismatch."""
    rep = dict(t=now(), repo=str(P.repo), platform=platform.platform(), machine=platform.machine(),
               driver_sha256=driver_shas())
    frozen = load_frozen(P.frozen)
    rep['frozen_sha256'] = FROZEN_SHA
    for name, path, want in (('robust.py', P.robust, ROBUST_SHA), ('rows_eq.py', P.rows_eq, ROWS_EQ_SHA)):
        got = sha256_file(path)
        if got != want:
            raise CheckFailed(f'{name} sha256 {got} != {want}')
        rep[f'{name}_sha256'] = got
    for name, path in (('candidates', P.candidates), ('native_frames', P.native), ('e033_exposure', P.e033_exposure)):
        want = frozen['inputs'][name][1]
        got = sha256_file(path)
        if got != want:
            raise CheckFailed(f'exclusion input {path}: sha256 {got} != {want} recorded in the frozen list')
        rep[f'{name}_sha256'] = got
    check_export_files(P)
    rep.update(verify_script_sha256=VERIFY_SHA, build_json_sha256=BUILD_SHA)
    check_build(json.loads((P.export_check / 'build.json').read_text()))
    check_package(P.package)
    rep['package_sha256'] = PACKAGE_SHA
    rep['e024_per_image_sha256'] = check_sha(P.e024_row / 'per_image.csv', E024_CSV_SHA)
    use_repo(P.repo)
    rep['code_identity'] = vodepth_identity()
    rep['code_event'] = code_event_status(P.events, rep['driver_sha256'])
    if rep['code_event'] == 'mismatch':
        raise CheckFailed('driver sha256s differ from the recorded code event')
    if device:
        rep['device'] = device_setup(device)
    return rep


# ------------------------------------------------------------------------------------------------ command line
def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(prog='e034lib.py')
    ap.add_argument('cmd', choices=('identity', 'code-event', 'g34d'))
    ap.add_argument('--repo', default=None)
    ap.add_argument('--device', default=None, choices=('mps', 'cuda', 'cpu'))
    a = ap.parse_args(list(argv[1:argc]))
    try:
        P = Paths(repo_root(a.repo))
        if a.cmd == 'code-event':
            print(json.dumps(dict(t=now(), event='code_event', experiment=EXPERIMENT, driver_sha256=driver_shas())))
        elif a.cmd == 'identity':
            rep = identity_report(P, a.device)
            write_json(P.logs / 'identity.json', rep)
            print(json.dumps(rep, indent=1))
            if rep['code_event'] == 'absent':
                log('WARNING: no code event yet; plan, fetch and the conf read will HOLD until the lead records it')
            log('G34a pinned inputs match (the backbone digest is checked at each package load)')
        else:
            res = g34d_check(P.conf_dir, P.frames)
            write_json(P.logs / 'g34d.json', res)
            print(json.dumps(dict(passed=res['passed'], frames=res['frames'], problems=res['problems'],
                                  failed={r: {m: len(v['failed']) for m, v in x['modes'].items()}
                                          for r, x in res['rows'].items()}), indent=1))
            if not res['passed']:
                return EXIT_FAIL
    except Hold as e:
        log(f'HOLD: {e}')
        return EXIT_HOLD
    except CheckFailed as e:
        log(f'FAIL: {e}')
        return EXIT_FAIL
    return EXIT_OK


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
