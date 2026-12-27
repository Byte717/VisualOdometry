"""VO-Depth cohort builder: `plan` (dry run) -> `fetch` (dev_select and train frames only) -> `check`.

Plan of record: REASONED_IDEAS.md Round 15 P0.3/P0.4 (l.4248-4270), data firewall and previously evaluated groups
(l.4166-4179).  Group definitions, listing, fetching and preprocessing reuse S6/S7 (research_reset/architecture_v1/s6,
s7 cohort.py) and the S4 readers (research_reset/prep/arkit.py, av2.py, taskonomy.py).

Groups (physical units: the split hash and every bootstrap cluster use them; identical to S6/S7):
  ARKitScenes  visit_id   one video per visit = prep ARKitScenes.plan(100000, 'pilot', 61), Training fold (as S7)
  Argoverse2   log id     sensor `train` split; S6 ring cameras (front-left/right, side-left/right), 1 sweep (as S7)
  Taskonomy    building   prep Taskonomy.fetch (per-building tar prefixes + point_info)

Buckets: b = group_bucket(dataset, group, salt='vod1') (research_reset/data/interface.py:195):
  train [0, 79]   dev_select [80, 89]   dev_estimate [90, 99].
dev_estimate group IDs are listed (for the power pre-check) but no frame is picked or fetched for them.

Firewall (never planned, never fetched):
  ARKitScenes  V6 key reproduced exactly: bucket('arkitscenes', visit_id) (V6 session2/src/b04_fetch_arkit.py:53);
               excluded when visit OR video id falls in V6 confirm/final (>= 80), prep.common.v6_locked (conservative).
  Argoverse2   V6 key reproduced exactly: bucket('av2', log) (V6 src/b01_fetch_av2.py:197); excluded when >= 80.
  Taskonomy    V6 never fetched Taskonomy, so no V6 key can be reproduced.  R15 l.4172 then applies: excluded when the
               V6-style bucket is >= 60 under EITHER candidate spelling ('taskonomy' or 'Taskonomy' + building)
               (conservative reading of "under both candidate key spellings").
Exposure (previously acquired or evaluated groups; excluded from dev_select AND dev_estimate, allowed in train):
  * repository records scanned generically under research_reset/, research_autonomy/, DepthModelMax_Research/campaigns/:
    JSON/JSONL/CSV objects with a family value and a group-like key (also suffixed keys such as K41 `dscene`, and K25
    `site`), positional records [family, group, ...] (K23 k23_photos.json), family-named containers of ids (C1/R4
    leaks.json), plus an id-pattern pass over JSON/JSONL/CSV/TXT/MD/PY text: ARKit '<visit>/<video>_<stamp>' and
    raw/<fold>/<visit>/ URLs, AV2 log UUIDs in files that mention AV2.  Group ids are canonicalised per family (ARKit
    digits, AV2 UUID, Taskonomy lower-case name).  S4, S6, S7 (groups.json is EXPOSED), S10, S11, S12, research_autonomy
    ledgers ...; this build's own outputs (vod_*, VOD-*) are skipped.  The full list and its sha256 are written next to
    the plan (<plan stem>.exposure.json; R15 l.4177 "Hash the list");
  * V6 historical acquisition prefixes (S6 `select` rule: 180/90 ARKit visits, 100/50 AV2 logs in V6 buckets
    <60 / 60-79, salts 'ark_visit' / 'v6-av2-pick') and prep sample-mode groups;
  * --exposed FILE lists compiled by the lead.
  The scan cannot prove completeness for every source named in R15 l.4174-4176; the plan lists those as
  "not verified" and marks ranking eligibility as pending the lead's exposure audit.  Overlap of every source with
  our buckets (e.g. S7 dev/train groups landing in our train bucket) is reported in plan['exposure']['overlap'].

Train exposure (VOD-E033): train picks may include exposed groups unless `--set FAMILY.train_unexposed=1`; then they
skip the family's whole exposure set (including --exposed files, e.g. an earlier cohort's frames.jsonl; such a file that
yields no record blocks the plan).  Fetch: a done marker whose npz is absent under --out-root fails that group, and an
existing <out_root>/frames.jsonl is rewritten only by the plan that wrote it (sidecar frames.plan.json).

Policy (VOD-PREREG section 5 defaults, REG): up to 4 frames per group; dev_select 20 groups x 4 per family for
ARKitScenes and Argoverse2 and 12 x 4 for Taskonomy, train 25 x 4 and 12 x 4.  All three ranking families are planned
and fetched by default (R17 l.5232; R15 P0.3 l.4262).  Each split's projected bytes must be <= 0.6 GB (R15 P0.3 table):
whole groups are dropped in reverse hash order (the last pick of the family holding the most picked groups; ties in
FAMILIES order) and every drop is recorded as a shortfall (VOD-PREREG section 5).

Licence gate (R15 l.4226, VOD-PREREG E002 (c)): `plan` and `fetch` refuse to run unless the owner's record
<scratch>/vod/data/LICENCES_ACCEPTED.json (written only by `research_reset/deploy/prepare_data.sh accept`) exists and
names every requested family.

Frame npz (layout 'native', default: RGB and GT on the same source grid, VOD-PREREG section 6): rgb uint8 (H, W, 3);
depth float32 planar z in metres, 0 = invalid; valid bool; K float64 pixel intrinsics (0-based pixel centres); K_rgb
(= K here); k float32 normalised intrinsics [[fx/W, 0, (cx+.5)/W], [0, fy/H, (cy+.5)/H], [0, 0, 1]].
Layout 's7' (S7 convert = S6 cache.inputs) stores rgb at 896 px long side and depth on the 384 px long-side label grid
(sparse AV2 lidar rasterised by minimum depth, never filled), K for the label grid and K_rgb for the rgb grid; it is
kept for S7 comparisons only.  frames.jsonl: id (S7 scheme sha256('dataset/group/frame')[:16]), dataset/family,
group/scene, bucket, role/split, npz (relative to the frames file folder), rgb_sha256 (source RGB, S7 convention),
label_sha256 (stored depth), s7_z_sha256 (S7 inf-filled label digest, layout s7), K, counts, licence.

CLI (repository root, shared environment activated):
  python -m research_reset.vodepth.cohort plan  --exp-dir EXP [--families ...] [--set FAMILY.key=value ...] [--exposed F]
  python -m research_reset.vodepth.cohort fetch --exp-dir EXP [--families ARKitScenes,Argoverse2,Taskonomy]
                                                [--roles dev_select,train] [--max-bytes FAMILY=N ...]
                                                [--layout native|s7] [--workers 4]
  python -m research_reset.vodepth.cohort check --exp-dir EXP [--frames F] [--verify-npz]
"""
from __future__ import annotations

import argparse
import collections
import copy
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import threading
import time
import traceback
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import assets as A
from research_reset.data.interface import group_bucket
from research_reset.prep import net
from research_reset.prep.common import Group, v6_bucket, v6_locked

SALT = 'vod1'
BUCKETS = (('train', 0, 79), ('dev_select', 80, 89), ('dev_estimate', 90, 99))
ROLES = tuple(r for r, _, _ in BUCKETS)
FETCHABLE = ('dev_select', 'train')
SELECTION_ROLE = {'train': 'train', 'dev_select': 'development', 'dev_estimate': 'final'}   # depthModelMax/v5/selection.py
CLONE_MAP: Dict[str, set] = {}   # documented clone pairs (VKITTI2 -> KITTI) involve no family of this cohort
FAMILIES = ('ARKitScenes', 'Argoverse2', 'Taskonomy')
# Review fix: Taskonomy was left out of the default fetch and of the role totals, although it is one of the three
# ranking families (R17 l.5232) and R15 P0.3 plans ~12 buildings x 4 frames for it.
FETCH_DEFAULT = FAMILIES
ROLE_CAP = {'dev_select': 600_000_000, 'train': 600_000_000}   # R15 P0.3 table ("<= 0.6 GB, set by the dry run")
LAYOUT_DEFAULT = 'native'     # VOD-PREREG section 6: RGB and GT on the same source grid (review fix: was 's7')
AV2_SPLITS = ('train',)                                          # S7 pool
AV2_CAMERAS = ('ring_front_left', 'ring_front_right', 'ring_side_left', 'ring_side_right')   # s6/cohort.py CAMERAS
TASKONOMY_TRAIN_MAX_RGB = 3.0e9          # prep taskonomy.py:61 filter: training mix only (R15 P0.4: a recorded bias)
MIN_VALID = 50                           # S7 convert
LISTING_CAP = 50_000_000                 # per-family guard while planning (listings, metadata, size probes)
PLAN_PATH = A.MANIFESTS/'vod_cohort_plan.json'
STATE = A.RAW/'done'


def candidates_path(plan_path: Path) -> Path:
    """Full bucket table next to the plan: <plan stem>.candidates.jsonl."""
    return Path(plan_path).with_name(Path(plan_path).stem+'.candidates.jsonl')

POLICY = {   # frames per family; *_per_group = preferred frames per group; fixed: every picked group gets per_group
    # VOD-PREREG section 5 (REG): "Up to 4 per group"; dev-select 20 groups x 4, train-bucket 25 groups x 4, Taskonomy
    # about 12 buildings x 4 (l.4262).  Review fix: the defaults were ARKit 60 dev groups x 2 (max 8 per group) and
    # 150/150 train frames, which broke the registered counts and projected ~0.65 GB for train (> 0.6 GB).
    'ARKitScenes': dict(dev_frames=80, dev_per_group=4, train_frames=100, train_per_group=4, max_per_group=4, fixed=True),
    'Argoverse2': dict(dev_frames=80, dev_per_group=4, train_frames=100, train_per_group=4, max_per_group=4, fixed=True),
    'Taskonomy': dict(dev_frames=48, dev_per_group=4, train_frames=48, train_per_group=4, max_per_group=4, fixed=True),
}
MAX_FRAMES_PER_GROUP = 4      # VOD-PREREG section 5
# VOD-E033: optional per-family policy key (`--set FAMILY.train_unexposed=1`).  Deliberately NOT an entry of POLICY: it
# is present in a policy only when True, so default plans and recorded configs are unchanged.  True: train picks skip
# every group of the family's exposure set (the set that already excludes groups from dev_select / dev_estimate).
TRAIN_UNEXPOSED = 'train_unexposed'
PLAN_SIDECAR = 'frames.plan.json'      # <out_root>/frames.plan.json: the plan that wrote <out_root>/frames.jsonl
# Byte estimates (charged bytes; SPEC unless stated).  ARKit/AV2 per-frame values are the prep modules'
# est_bytes_per_frame(); AV2 listings are charged the bounded 500 kB estimate (S3 sends chunked bodies, s6/cohort.py).
# Taskonomy: bytes per RGB view 279,601 is DERIVED so that the first-attempt prefix formula of prep Taskonomy.fetch
# reproduces the MEASURED S12 charge (16 buildings x 8 frames = 1,028,402,898 B, s12/RESEARCH_JOURNAL.md:33).
EST = {
    'ARKitScenes': dict(group=500_000, frame=2_900_000),
    'Argoverse2': dict(listing=A.UNKNOWN_LENGTH_CHARGE, calib=300_000, sweep=1_000_000, frame=330_000),
    'Taskonomy': dict(view=279_601),
}
DISK_PER_FRAME = {'s7': {'ARKitScenes': 1_700_000, 'Argoverse2': 1_800_000, 'Taskonomy': 2_400_000},
                  'native': {'ARKitScenes': 14_000_000, 'Argoverse2': 8_000_000, 'Taskonomy': 1_400_000}}   # SPEC


# ----------------------------------------------------------------------------------------------------------------
# buckets, firewall, exposure
# ----------------------------------------------------------------------------------------------------------------
def bucket_of(dataset: str, group: str) -> int:
    return group_bucket(dataset, str(group), salt=SALT)


def role_of(b: int) -> str:
    for role, lo, hi in BUCKETS:
        if lo <= b <= hi:
            return role
    raise ValueError(f'bucket {b} outside 0-99')


def firewall(dataset: str, group: str, info: Optional[dict] = None) -> Optional[str]:
    """Reason a group may never be planned or fetched, or None."""
    info = info or {}
    if dataset == 'ARKitScenes':
        if v6_locked('ARKitScenes', str(group), info.get('video')):
            return 'V6 confirm/final (arkitscenes visit or video bucket >= 80)'
    elif dataset == 'Argoverse2':
        if v6_locked('Argoverse2', str(group)):
            return 'V6 confirm/final (av2 log bucket >= 80)'
    elif dataset == 'Taskonomy':
        if any(v6_bucket(k, str(group)) >= 60 for k in ('taskonomy', 'Taskonomy')):
            return 'no reproducible V6 key: conservative V6-style bucket >= 60 under either spelling (R15 l.4172)'
    else:
        return f'family {dataset} is not part of this cohort'
    return None


FIREWALL_DOC = {
    'ARKitScenes': 'exclude if v6 bucket(arkitscenes, visit) >= 80 or v6 bucket(arkitscenes, video) >= 80; exact V6 key '
                   'reproduced (V6 session2/src/b04_fetch_arkit.py:53)',
    'Argoverse2': 'exclude if v6 bucket(av2, log) >= 80; exact V6 key reproduced (V6 src/b01_fetch_av2.py:197)',
    'Taskonomy': 'V6 never fetched Taskonomy (no V6 key exists); R15 l.4172 conservative rule: exclude if v6-style bucket '
                 '>= 60 under taskonomy OR Taskonomy spelling',
    'all': 'the 10 benchmarks, VKITTI2, RELLIS-3D, X6 fresh sets, Booster, SPECTRA, ZEDD, FIORD, RealX3D, ZuriPano, '
           'Holo360D and locked ETH3D are not families of this cohort (R15 l.4166-4170)',
}
UNVERIFIED_SOURCES = [   # R15 l.4174-4176: named sources whose group-level completeness this tool cannot prove
    'S1-S3, S5, S8, S9 (no group-level files found; S8-S12 reused the S7 cohort)',
    'E-series (research_reset/experiments: scanned generically only)',
    'V6 exact manifests (archived in DepthModelMax_Research/archives/DepthModelMax_V6_V7_research_archive_20261218.tar.xz,'
    ' not extracted; covered conservatively by the reproduced V6 pick rule)',
    'research_autonomy: EXPERIMENT_LEDGER.jsonl, per-test group files, C1/R4 training, K22/K23/K41/K1b, X6 rehearsal on '
    'DDAD and AV2, D84 AV2 check (scanned generically only)',
]
EXPOSURE_ROOTS = ('research_reset', 'research_autonomy', 'DepthModelMax_Research/campaigns')
SKIP_PARTS = {'.scratch', '__pycache__', '.git', 'third_party', 'vodepth', 'archives', 'node_modules'}
DATASET_KEYS = ('dataset', 'family', 'domain')
GROUP_KEYS = ('group', 'scene', 'log', 'log_id', 'visit', 'visit_id', 'building', 'site')
ROLE_KEYS = ('role', 'subset', 'split', 'bucket')
MAX_SCAN_BYTES = 50_000_000
STRUCTURED = ('.json', '.jsonl', '.csv')
TEXT_ONLY = ('.txt', '.md', '.py')                 # id-pattern pass only (per-test group files, notes, hard-coded ids)
# id patterns (review fix: the key-based walk alone missed K23 positional records, K25 `site`, K41 donor `dscene` and
# the C1/R4 leak lists, all named in R15 l.4175-4176)
ARKIT_FRAME = re.compile(r'(?<![\w.])(\d{6})/(\d{8})_\d')                  # '<visit>/<video>_<stamp>'
ARKIT_RAW_URL = re.compile(r'/raw/(?:Training|Validation)/(\d{6})/\d{8}')   # raw asset URL with the visit id
UUID = re.compile(r'(?<![0-9A-Za-z-])([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})'
                  r'(?![0-9A-Za-z-])')
AV2_MENTION = re.compile(r'(?i)argoverse|(?<![a-z0-9])av2(?![0-9])')
TASKONOMY_NAME = re.compile(r'[a-z][a-z0-9\-]{1,63}')


def family_of(name) -> Optional[str]:
    n = str(name).lower().replace('-', '').replace('_', '').replace(' ', '')
    if n.startswith('arkit'):
        return 'ARKitScenes'
    if n.startswith('av2') or n.startswith('argoverse'):
        return 'Argoverse2'
    if n.startswith('taskonomy'):
        return 'Taskonomy'
    return None


def canonical_group(family: str, value) -> Optional[str]:
    """The group id a recorded value names for `family`, or None: ARKit visit = digits (or the visit of a
    '<visit>/<video>_<stamp>' frame id), AV2 log = UUID (lower case), Taskonomy building = lower-case name."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    v = str(value).strip()
    if not v or len(v) > 128:
        return None
    if family == 'ARKitScenes':
        if v.isdigit():
            return v
        m = ARKIT_FRAME.search(v)
        return m.group(1) if m else None
    if family == 'Argoverse2':
        m = UUID.search(v)
        return m.group(1).lower() if m else None
    if family == 'Taskonomy':
        return v if TASKONOMY_NAME.fullmatch(v) else None
    return None


def _is_group_key(k) -> bool:
    k = str(k).lower()
    return k in GROUP_KEYS or any(k.endswith(g) and len(k) > len(g) for g in ('scene', 'group', 'visit', 'building',
                                                                              'site', 'log_id'))


def _family_mentions(d: dict) -> set:
    """Families named by short string values of a record (dataset/family/dfam/g/... keys)."""
    out = set()
    for v in d.values():
        if isinstance(v, str) and 0 < len(v) <= 40 and '/' not in v:
            f = family_of(v)
            if f:
                out.add(f)
    return out


def _walk(obj, inherited: Optional[str], emit: Callable[[str, str, Optional[str]], None]) -> None:
    if isinstance(obj, dict):
        named = next((obj[k] for k in DATASET_KEYS if isinstance(obj.get(k), str)), None)
        fam = family_of(named) if named is not None else inherited
        fams = _family_mentions(obj) | ({fam} if fam else set())
        if fams:
            role = next((str(obj[r]) for r in ROLE_KEYS if isinstance(obj.get(r), (str, int))), None)
            for k, v in obj.items():
                if _is_group_key(k):
                    for f in sorted(fams):
                        g = canonical_group(f, v)
                        if g:
                            emit(f, g, role)
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                kf = family_of(k) if isinstance(k, str) and len(k) <= 64 else None
                _walk(v, kf or fam, emit)        # {"ARKitScenes_poster_views": {...}}: the key names the family
    elif isinstance(obj, list):
        head = obj[0] if obj else None
        hf = family_of(head) if isinstance(head, str) and 0 < len(head) <= 40 and '/' not in head else None
        if hf and len(obj) >= 2:                 # positional record [family, group, frame id, ...] (K23)
            for v in obj[1:4]:
                g = canonical_group(hf, v)
                if g:
                    emit(hf, g, None)
                    break
        for v in obj:
            if isinstance(v, (dict, list)):
                _walk(v, hf or inherited, emit)
            elif inherited and hf is None and isinstance(v, str) and family_of(v) is None:
                g = canonical_group(inherited, v)   # bare ids in a family-named container (C1/R4 leaks.json)
                if g:
                    emit(inherited, g, None)


def scan_text(text: str, emit: Callable[[str, str, Optional[str]], None]) -> None:
    """Id-pattern pass over raw text (any file type): ARKit frame ids / raw URLs, AV2 UUIDs in files naming AV2."""
    for m in ARKIT_FRAME.finditer(text):
        emit('ARKitScenes', m.group(1), None)
    for m in ARKIT_RAW_URL.finditer(text):
        emit('ARKitScenes', m.group(1), None)
    if AV2_MENTION.search(text):
        for m in UUID.finditer(text):
            emit('Argoverse2', m.group(1).lower(), None)


def scan_file(path: Path, label: str, emit_to: Dict[Tuple[str, str], set]) -> int:
    """Add (family, group) -> {label[role=...] | label[id-pattern]} from one file; returns the number of records."""
    n = [0]

    def emit(fam, group, role):
        emit_to.setdefault((fam, group), set()).add(f'{label}[role={role}]' if role else label)
        n[0] += 1

    def emit_pattern(fam, group, role):
        emit_to.setdefault((fam, group), set()).add(f'{label}[id-pattern]')
        n[0] += 1
    suffix = path.suffix.lower()
    text = path.read_text(errors='replace')
    if suffix == '.json':
        try:
            _walk(json.loads(text), None, emit)
        except ValueError:
            pass
    elif suffix == '.jsonl':
        for line in text.splitlines():
            try:
                _walk(json.loads(line), None, emit)
            except ValueError:
                continue
    elif suffix == '.csv':
        for row in csv.DictReader(io.StringIO(text, newline='')):
            _walk(dict(row), None, emit)
    scan_text(text, emit_pattern)
    return n[0]


def scan_exposure(roots: Sequence[Path], base: Path = A.REPO, extra: Sequence[Path] = ()) -> Tuple[Dict[Tuple[str, str], set], List[dict]]:
    """Generic scan of repository records for previously used (family, group) pairs.  Symlinks are not followed."""
    found: Dict[Tuple[str, str], set] = {}
    sources = []
    files = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            sources.append(dict(path=str(root), status='missing'))
            continue
        for dirpath, dirs, names in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_PARTS and not d.startswith('VOD-'))
            for name in sorted(names):
                p = Path(dirpath)/name
                if (p.suffix.lower() in STRUCTURED+TEXT_ONLY and not name.startswith(('vod_', 'VOD-'))
                        and not p.is_symlink()):
                    files.append(p)
    files += [Path(p) for p in extra]
    for p in files:
        try:
            label = str(p.relative_to(base))
        except ValueError:
            label = str(p)
        try:
            if p.stat().st_size > MAX_SCAN_BYTES:
                sources.append(dict(path=label, status='skipped: larger than scan limit'))
                continue
            before = len(found)
            n = scan_file(p, label, found)
        except OSError as e:
            sources.append(dict(path=label, status=f'unreadable: {e!r}'))
            continue
        if n:
            sources.append(dict(path=label, status='scanned', records=n, new_groups=len(found)-before))
    return found, sources


def historical_prefixes(family: str, ids: Iterable[str]) -> set:
    """V6 acquisition prefixes, reproduced with the S6 `select` rule (conservative superset of the V6 picks)."""
    if family == 'ARKitScenes':
        key, salt, skip = 'arkitscenes', 'ark_visit', (180, 90)
    elif family == 'Argoverse2':
        key, salt, skip = 'av2', 'v6-av2-pick', (100, 50)
    else:
        return set()
    ids = sorted(set(map(str, ids)))
    out = set()
    for buckets, n in zip((range(60), range(60, 80)), skip):
        out.update(net.deterministic_pick([i for i in ids if v6_bucket(key, i) in buckets], str, n, salt))
    return out


# ----------------------------------------------------------------------------------------------------------------
# picking and estimates
# ----------------------------------------------------------------------------------------------------------------
def allocate(n_avail: int, target: int, per_group: int, max_per_group: int, fixed: bool) -> List[int]:
    """Frames per picked group (hash order).  Non-fixed families spread `target` exactly over as many groups as
    `per_group` allows (capped by availability and `max_per_group`); fixed families give every group `per_group`."""
    if target <= 0 or n_avail <= 0:
        return []
    n = min(n_avail, math.ceil(target/per_group))
    if fixed:
        return [per_group]*n
    base, extra = divmod(target, n)
    return [min(max_per_group, base+(1 if i < extra else 0)) for i in range(n)]


def av2_info(info: dict, k: int) -> dict:
    cams = list(AV2_CAMERAS) if k >= len(AV2_CAMERAS) else list(AV2_CAMERAS[:k])
    if k > len(AV2_CAMERAS) and k % len(AV2_CAMERAS):
        raise ValueError(f'Argoverse2 frames per group must be <= {len(AV2_CAMERAS)} or a multiple of it: {k}')
    return dict(split=info['split'], cams=cams, sweeps=max(1, k//len(cams)))


def fetch_info(family: str, info: dict, k: int) -> dict:
    if family == 'ARKitScenes':
        return dict(video=info['video'], fold=info['fold'], sky=info['sky'], per_group=k)
    if family == 'Argoverse2':
        return av2_info(info, k)
    if family == 'Taskonomy':
        return dict(sizes=info['sizes'], per_group=k)
    raise ValueError(family)


def taskonomy_bytes(sizes: dict, k: int, view: float = EST['Taskonomy']['view']) -> int:
    """point_info + first-attempt rgb/depth prefixes of prep Taskonomy.fetch, with N views ~ rgb tar size / view."""
    sr, sd, pi = float(sizes['rgb']), float(sizes['depth_zbuffer']), float(sizes['point_info'])
    n_views = max(1.0, sr/view)
    need = min(1.0, 2.0*k/n_views)
    a = min(1.0, math.sqrt(need*sr/sd))
    b = min(1.0, need/max(a, 1e-9))
    return int(pi+sd*a+sr*b)


def group_bytes(family: str, info: dict, k: int) -> int:
    if family == 'ARKitScenes':
        e = EST['ARKitScenes']
        return e['group']+k*e['frame']
    if family == 'Argoverse2':
        e, fi = EST['Argoverse2'], av2_info(info, k)
        return (1+len(fi['cams']))*e['listing']+e['calib']+fi['sweeps']*e['sweep']+fi['sweeps']*len(fi['cams'])*e['frame']
    if family == 'Taskonomy':
        return taskonomy_bytes(info['sizes'], k)
    raise ValueError(family)


def pick_role(family: str, rows: List[dict], role: str, policy: dict, probe: Optional[Callable] = None) -> Tuple[List[dict], List[dict]]:
    """Deterministic (salted hash) group picks for one role; Taskonomy sizes are probed for picked buildings."""
    key = 'dev' if role == 'dev_select' else 'train'
    order = net.deterministic_pick(rows, lambda r: r['group'], len(rows), f'{SALT}-{role}:{family}')
    counts = allocate(len(order), policy[f'{key}_frames'], policy[f'{key}_per_group'], policy['max_per_group'], policy['fixed'])
    picks, skipped, it = [], [], iter(order)
    for k in counts:
        for r in it:
            info = dict(r['info'])
            if family == 'Taskonomy':
                try:
                    info['sizes'] = probe(r['group'])
                except Exception as e:  # noqa: BLE001
                    skipped.append(dict(group=r['group'], role=role, reason=f'size probe failed: {e!r}'))
                    continue
                if role == 'train' and info['sizes']['rgb'] > TASKONOMY_TRAIN_MAX_RGB:
                    skipped.append(dict(group=r['group'], role=role, reason='rgb tar > 3.0e9 (training-mix filter, recorded bias)'))
                    continue
            picks.append(dict(r, info=fetch_info(family, info, k), frames=k, est_bytes=group_bytes(family, info, k),
                              rank=len(picks)))      # position in the salted hash order of this family and role
            break
    return picks, skipped


def pick_summary(picks: Sequence[dict], role: str, policy: dict) -> dict:
    key = 'dev' if role == 'dev_select' else 'train'
    n = sum(p['frames'] for p in picks)
    return dict(groups=len(picks), frames=n, target=policy[f'{key}_frames'], shortfall=max(0, policy[f'{key}_frames']-n),
                est_bytes=sum(p['est_bytes'] for p in picks), exposed_groups=sum(bool(p['exposure']) for p in picks))


TRIM_RULE = ('per fetchable role, while the projected bytes exceed the role cap: drop the last-ranked (salted hash '
             'order) pick of the family holding the most picks of that role; ties: earlier family in FAMILIES')


def trim_to_caps(groups: Sequence[dict], caps: Dict[str, int] = ROLE_CAP,
                 order: Sequence[str] = FAMILIES) -> Tuple[List[dict], List[dict]]:
    """Each fetchable role's projected bytes <= caps[role] (R15 P0.3 table: "<= 0.6 GB, set by the dry run").
    Whole groups only, dropped in reverse hash order (VOD-PREREG section 5): repeatedly the last-ranked pick of the
    family that holds the most picks of that role (ties: earlier family in `order`).  Returns (kept, dropped).
    Review fix: the plan only flagged `over_cap` and froze anyway, and the fetch never checked the role caps."""
    kept = list(groups)
    dropped: List[dict] = []
    for role in FETCHABLE:
        while sum(g['est_bytes'] for g in kept if g['role'] == role) > caps[role]:
            per = collections.Counter(g['dataset'] for g in kept if g['role'] == role)
            if not per:
                break
            fam = max(per, key=lambda f: (per[f], -(list(order).index(f) if f in order else len(order))))
            victim = max((g for g in kept if g['role'] == role and g['dataset'] == fam), key=lambda g: g.get('rank', 0))
            kept.remove(victim)
            dropped.append(dict(dataset=victim['dataset'], group=victim['group'], role=role, rank=victim.get('rank'),
                                frames=victim['frames'], est_bytes=victim['est_bytes'],
                                reason=f'role cap {caps[role]} B (whole groups, reverse hash order)'))
    return kept, dropped


def plan_family(family: str, candidates: Sequence[dict], *, exposure: Dict[Tuple[str, str], set], policy: dict,
                probe: Optional[Callable] = None, all_ids: Iterable[str] = (), sample: Iterable[str] = ()) -> Tuple[dict, List[dict], List[dict]]:
    """Pure planning for one family.  Returns (family section, picked group rows, all bucketed candidate rows)."""
    hist = historical_prefixes(family, all_ids)
    sample = set(map(str, sample))
    rows: Dict[str, dict] = {}
    firewalled, duplicates = collections.Counter(), 0
    for c in candidates:
        g = str(c['group'])
        if g in rows:
            duplicates += 1
            continue
        reason = firewall(family, g, c.get('info'))
        if reason:
            firewalled[reason] += 1
            continue
        b = bucket_of(family, g)
        src = set(exposure.get((family, g), ()))
        if g in hist:
            src.add('V6 historical acquisition prefix (S6 select rule)')
        if g in sample:
            src.add('prep sample-mode group (S4 adapter validation)')
        rows[g] = dict(dataset=family, group=g, bucket=b, role=role_of(b), info=dict(c.get('info') or {}), exposure=sorted(src))
    by_role = {r: [x for x in rows.values() if x['role'] == r] for r in ROLES}
    clean = {r: [x for x in by_role[r] if not x['exposure']] for r in ROLES}
    overlap: Dict[str, Dict[str, int]] = {}
    for x in rows.values():
        for s in x['exposure']:
            overlap.setdefault(s, collections.Counter())[x['role']] += 1
    dev, dev_skip = pick_role(family, clean['dev_select'], 'dev_select', policy, probe)
    unexposed = bool(policy.get(TRAIN_UNEXPOSED))
    train_pool = clean['train'] if unexposed else by_role['train']
    train, train_skip = pick_role(family, train_pool, 'train', policy, probe)
    digest = hashlib.sha256(json.dumps(sorted((x['group'], x['bucket']) for x in rows.values())).encode()).hexdigest()

    def summary(picks, role):
        return pick_summary(picks, role, policy)
    section = dict(status='planned', candidates=len(candidates), duplicates=duplicates, firewalled=dict(firewalled),
                   buckets={r: len(by_role[r]) for r in ROLES},
                   exposed={r: len(by_role[r])-len(clean[r]) for r in ROLES},
                   eligible={'dev_select': len(clean['dev_select']), 'dev_estimate': len(clean['dev_estimate']),
                             'train': len(train_pool)},
                   dev_estimate_groups=sorted(x['group'] for x in clean['dev_estimate']),
                   exposed_dev_groups={r: sorted(x['group'] for x in by_role[r] if x['exposure']) for r in ('dev_select', 'dev_estimate')},
                   exposure_overlap={s: dict(v) for s, v in sorted(overlap.items())},
                   picks={'dev_select': summary(dev, 'dev_select'), 'train': summary(train, 'train')},
                   skipped=dev_skip+train_skip,
                   policy={k: v for k, v in policy.items() if k != TRAIN_UNEXPOSED or v}, candidate_digest=digest,
                   ranking_eligibility='pending lead exposure audit (R15 l.4174-4178)',
                   firewall_rule=FIREWALL_DOC.get(family))
    return section, dev+train, list(rows.values())


# ----------------------------------------------------------------------------------------------------------------
# network: listings and readers (prep modules, metered by the VOD ledger)
# ----------------------------------------------------------------------------------------------------------------
_local = threading.local()


def dataset_class(family: str):
    if family == 'ARKitScenes':
        from research_reset.prep.arkit import ARKitScenes
        return ARKitScenes
    if family == 'Argoverse2':
        from research_reset.prep.av2 import Argoverse2
        return Argoverse2
    if family == 'Taskonomy':
        from research_reset.prep.taskonomy import Taskonomy
        return Taskonomy
    raise ValueError(family)


def readers(family: str, budget: A.Budget, family_cap: Optional[int], purpose: str = 'data'):
    """Thread-local prep reader whose HTTP session charges the VOD ledger (tagged with the family) before every body."""
    cache = getattr(_local, 'ds', None)
    if cache is None:
        cache = _local.ds = {}
    key = (family, str(budget.ledger), family_cap, purpose)
    if key not in cache:
        store = net.Store(A.RAW, 10**12)
        store.session = A.Meter(budget, family=family, family_cap=family_cap, purpose=purpose)
        store.charge = lambda n: None      # the Meter charges actual responses (S7 pattern)
        cache[key] = dataset_class(family)(store, A.RAW)
    return cache[key]


def list_family(family: str, ds) -> Tuple[List[dict], List[str], set, dict]:
    """(candidates, all ids for the V6 prefix rule, sample-mode groups, listing facts) using the S6/S7 listings."""
    if family == 'ARKitScenes':
        meta = ds._meta()
        ids = sorted({r['visit_id'] for r in meta})
        training = sorted({r['visit_id'] for r in meta if r['fold'].lower() == 'training'})
        pool = [g for g in ds.plan(100000, 'pilot', 61) if g.info['fold'].lower() == 'training']
        sample = {g.scene for g in ds.plan(0, 'sample', 0)}
        cands = [dict(dataset=family, group=g.scene, info=dict(video=g.info['video'], fold=g.info['fold'], sky=g.info['sky']))
                 for g in pool]
        facts = dict(videos=len(meta), visits=len(ids), training_fold_visits=len(training),
                     training_visits_after_prep_v6_lock=len(pool),
                     note='prep ARKitScenes.plan drops videos with visit or video V6 bucket >= 80 before choosing one '
                          'video per visit; Validation-fold visits are not used (as S6/S7)')
    elif family == 'Argoverse2':
        logs = ds._logs()
        ids = [log for _, log in logs]
        cands = [dict(dataset=family, group=log, info=dict(split=s)) for s, log in logs if s in AV2_SPLITS]
        sample = {g.scene for g in ds.plan(0, 'sample', 0)}
        facts = dict(logs=len(logs), by_split=dict(collections.Counter(s for s, _ in logs)), used_splits=list(AV2_SPLITS))
    elif family == 'Taskonomy':
        blds = ds._index()
        ids = list(blds)
        cands = [dict(dataset=family, group=b, info={}) for b in blds]
        sample = set()
        facts = dict(buildings=len(blds), note='sample-mode buildings come from the S4 record (scanned), not re-probed')
    else:
        raise ValueError(family)
    return cands, ids, sample, facts


def taskonomy_sizes(ds, building: str) -> dict:
    from research_reset.prep.taskonomy import BASE
    return {d: ds.store.size_of(f'{BASE}{building}_{d}.tar') for d in ('rgb', 'depth_zbuffer', 'point_info')}


# ----------------------------------------------------------------------------------------------------------------
# conversion and fetch
# ----------------------------------------------------------------------------------------------------------------
class Excluded(ValueError):
    """Data-quality exclusion of one frame (reported, never silently dropped)."""


def frame_id_of(dataset: str, group: str, frame: str) -> str:
    return hashlib.sha256(f'{dataset}/{group}/{frame}'.encode()).hexdigest()[:16]


def pixel_K(k: np.ndarray, h: int, w: int) -> np.ndarray:
    return np.array([[k[0, 0]*w, 0.0, k[0, 2]*w-0.5], [0.0, k[1, 1]*h, k[1, 2]*h-0.5], [0.0, 0.0, 1.0]], dtype=np.float64)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 64 else f'array{list(x.shape)}'
    if isinstance(x, np.generic):
        return x.item()
    return x


def convert(s, row: dict, item, layout: str, out_root: Path) -> dict:
    """One DepthSample -> one npz + frames.jsonl record.  Never resamples depth across discontinuities."""
    from research_reset.data import interface as DI
    from research_reset.training.moge_format import normalized_intrinsics
    problems = DI.validate(s)
    if problems:
        raise ValueError(f'{s.sample_id}: {problems}')
    s = DI.to_planar(s)
    fid = frame_id_of(row['dataset'], row['group'], item.frame)
    rgb_sha = hashlib.sha256(np.ascontiguousarray(s.rgb).tobytes()).hexdigest()
    s7_z_sha = None
    if layout == 's7':
        from research_reset.architecture_v1.s6.cache import inputs     # S7 convert preprocessing
        rgb_t, depth_t, k_t = inputs(s)
        z = depth_t.numpy().astype(np.float32)
        s7_z_sha = hashlib.sha256(depth_t.numpy().tobytes()).hexdigest()
        rgb = np.ascontiguousarray(rgb_t.permute(1, 2, 0).numpy()).astype(np.uint8)
        valid = np.isfinite(z) & (z > 0)
        depth = np.where(valid, z, 0).astype(np.float32)
        k = k_t.numpy().astype(np.float64)
    elif layout == 'native':
        rgb = np.ascontiguousarray(s.rgb, dtype=np.uint8)
        valid = np.asarray(s.valid, dtype=bool)
        depth = np.where(valid, s.depth, 0).astype(np.float32)
        k = normalized_intrinsics(s.K, *s.hw).astype(np.float64)
    else:
        raise ValueError(layout)
    n_valid = int(valid.sum())
    if n_valid < MIN_VALID:
        raise Excluded(f'insufficient label: {n_valid} valid pixels < {MIN_VALID}')
    (h, w), (H, W) = depth.shape, rgb.shape[:2]
    K, K_rgb = pixel_K(k, h, w), pixel_K(k, H, W)
    rel = f"{row['dataset']}/{fid}.npz"
    out = Path(out_root)/rel
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f'{fid}.part.npz')
    np.savez_compressed(tmp, rgb=rgb, depth=depth, valid=valid, K=K, K_rgb=K_rgb, k=k.astype(np.float32))
    os.replace(tmp, out)
    return dict(id=fid, dataset=row['dataset'], family=row['dataset'], group=row['group'], scene=row['group'],
                bucket=row['bucket'], role=row['role'], split=row['role'], frame=item.frame, sample_id=s.sample_id,
                info=_jsonable(item.info), layout=layout, npz=rel, npz_bytes=out.stat().st_size,
                npz_sha256=A.sha256_file(out), rgb_sha256=rgb_sha, label_sha256=hashlib.sha256(depth.tobytes()).hexdigest(),
                s7_z_sha256=s7_z_sha, rgb_hw=[H, W], label_hw=[h, w], source_hw=list(s.hw), valid_pixels=n_valid,
                source_valid_pixels=int(s.valid.sum()), K=K.tolist(), k=k.tolist(), gt_source=s.gt_source,
                depth_type='planar', units='m', camera=s.camera, meta=_jsonable(s.meta),
                exposure=list(row.get('exposure', [])), status='ok')


SAFE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9._\-]{0,127}')


def unsafe_ids(row: dict) -> List[str]:
    """Ids that become path components of the prep readers' raw folders (and of their per-group rmtree cleanup) but
    are not plain names.  Review fix (hardening): a plan row with e.g. a '..' or '/' video id would have pointed the
    prep cleanup's shutil.rmtree outside <scratch>/vod/raw; such a row is now refused before any request."""
    ids = [row.get('group')]
    if row.get('dataset') == 'ARKitScenes':
        ids.append((row.get('info') or {}).get('video'))
    if row.get('dataset') == 'Argoverse2':
        ids += list((row.get('info') or {}).get('cams') or [])
    return [str(i) for i in ids if not SAFE_ID.fullmatch(str(i))]


class LicenceMissing(PermissionError):
    pass


def licence_record(families: Sequence[str], data: Optional[Path] = None) -> dict:
    """The owner's licence record <scratch>/vod/data/LICENCES_ACCEPTED.json (research_reset/deploy/prepare_data.sh
    accept).  Raises LicenceMissing if it is absent, a symlink, unreadable, or does not name every family.
    Review fix: neither `plan` nor `fetch` checked it, against R15 l.4226 and VOD-PREREG E002 (c)."""
    p = Path(data if data is not None else A.DATA)/'LICENCES_ACCEPTED.json'
    if p.is_symlink() or not p.is_file():
        raise LicenceMissing(f'{p} is absent: the owner runs research_reset/deploy/prepare_data.sh accept with '
                             'RR_DATA=<scratch>/vod/data (VOD-PREREG E002 (c)); the tool never accepts licences')
    try:
        rec = json.loads(p.read_text())
    except ValueError as e:
        raise LicenceMissing(f'{p} is not valid JSON: {e}')
    named = set(rec.get('datasets') or []) if isinstance(rec, dict) else set()
    missing = [f for f in families if f not in named]
    if missing:
        raise LicenceMissing(f'{p} does not record acceptance for {missing}')
    return dict(path=str(p), sha256=A.sha256_file(p), accepted_at=rec.get('accepted_by_owner_at'),
                datasets=sorted(named))


def fetch_refusal(row: dict) -> Optional[str]:
    """Why a planned row must not be fetched (re-derived from the group id, never trusted from the plan)."""
    fam, g = row['dataset'], str(row['group'])
    bad = unsafe_ids(row)
    if bad:
        return f'unsafe id(s) {bad}: not plain names'
    b = bucket_of(fam, g)
    r = role_of(b)
    if r == 'dev_estimate' or row.get('role') == 'dev_estimate':
        return 'dev_estimate group: never fetched in this build'
    if b != row.get('bucket') or r != row.get('role'):
        return f"bucket mismatch: plan {row.get('bucket')}/{row.get('role')}, recomputed {b}/{r}"
    if r not in FETCHABLE:
        return f'role {r} is not fetchable'
    fw = firewall(fam, g, row.get('info'))
    if fw:
        return f'firewall: {fw}'
    if r == 'dev_select' and row.get('exposure'):
        return 'exposed group in dev_select'
    return None


def stale_frame_cache(row: dict, ds) -> Optional[str]:
    """Remove a prep `frames.json` (Argoverse2, Taskonomy) whose listed raw files are gone or whose cameras / frame
    count do not match the planned row, so that `ds.fetch` re-downloads instead of returning items it cannot load.
    Review fix: prep `cleanup` deletes the images but keeps frames.json, so any re-fetch of a cleaned group under a new
    state key (e.g. a second layout) reused the stale list and every frame failed, permanently.  Returns the removed
    path or None.  Only a regular file inside the reader's raw root is unlinked (never a symlink, never a directory)."""
    raw = getattr(ds, 'raw', None)
    fam, g = row['dataset'], str(row['group'])
    if raw is None or fam not in ('Argoverse2', 'Taskonomy') or unsafe_ids(row):
        return None
    d = Path(raw)/('av2' if fam == 'Argoverse2' else 'taskonomy')/g
    p = d/'frames.json'
    if p.is_symlink():
        raise PermissionError(f'{p} is a symlink; refusing to use or remove it')
    if not p.is_file():
        return None
    try:
        items = json.loads(p.read_text())
        if fam == 'Argoverse2':
            cams = set(row['info']['cams'])
            stale = any(info['cam'] not in cams or not (d/'cameras'/info['cam']/f"{info['cam_ts']}.jpg").is_file()
                        or not (d/'lidar'/f"{info['lidar_ts']}.feather").is_file() for _, info in items)
        else:
            stale = len(items) > int(row['info']['per_group']) or any(
                not (d/'rgb'/f'{f}.png').is_file() or not (d/'depth_zbuffer'/f'{f}.png').is_file() for f, _, _ in items)
    except (ValueError, KeyError, TypeError):
        stale = True
    if not stale:
        return None
    if not A._inside(p, Path(raw)):
        raise PermissionError(f'{p} resolves outside the raw root {raw}')
    p.unlink()
    return str(p)


def fetch_group(row: dict, ds, layout: str, out_root: Path) -> Tuple[List[dict], Callable[[], None]]:
    refusal = fetch_refusal(row)
    if refusal:
        raise PermissionError(refusal)
    group = Group(row['dataset'], str(row['group']), [], copy.deepcopy(row['info']))
    if row['dataset'] == 'Taskonomy':
        ds._index()                        # link and md5 lists (cached in RAW by `plan`)
    stale_frame_cache(row, ds)
    ds.fetch(group)
    records = []
    licence = getattr(ds, 'licence', None)
    for item in group.items:
        fid = frame_id_of(row['dataset'], row['group'], item.frame)
        try:
            s, _ = ds.load(item)
            records.append(dict(convert(s, row, item, layout, out_root), licence=licence))
        except Excluded as e:
            records.append(dict(id=fid, dataset=row['dataset'], group=row['group'], role=row['role'], bucket=row['bucket'],
                                frame=item.frame, status='excluded', reason=str(e)))
        except Exception as e:  # noqa: BLE001  (frame-level failure: reported, the rest of the group continues)
            records.append(dict(id=fid, dataset=row['dataset'], group=row['group'], role=row['role'], bucket=row['bucket'],
                                frame=item.frame, status='failed', reason=f'{type(e).__name__}: {e}'))
    return records, lambda: ds.cleanup(group)


PER_IMAGE_FIELDS = ('id', 'dataset', 'group', 'role', 'bucket', 'frame', 'status', 'reason', 'sample_id', 'layout', 'npz',
                    'npz_bytes', 'rgb_sha256', 'label_sha256', 'valid_pixels', 'source_valid_pixels', 'label_h', 'label_w',
                    'rgb_h', 'rgb_w', 'fx', 'fy', 'cx', 'cy', 'exposed')


def per_image_row(r: dict) -> dict:
    out = {k: r.get(k, '') for k in PER_IMAGE_FIELDS}
    out['reason'] = r.get('reason', '')
    if r.get('status') == 'ok':
        out.update(label_h=r['label_hw'][0], label_w=r['label_hw'][1], rgb_h=r['rgb_hw'][0], rgb_w=r['rgb_hw'][1],
                   fx=r['K'][0][0], fy=r['K'][1][1], cx=r['K'][0][2], cy=r['K'][1][2], exposed=int(bool(r.get('exposure'))))
    return out


def state_key(row: dict, layout: str) -> str:
    """Per-group completion marker; changes if the planned frames or fetch parameters change."""
    ident = json.dumps([row['dataset'], str(row['group']), row['role'], row['frames'], row['info'], layout], sort_keys=True, default=str)
    return hashlib.sha256(ident.encode()).hexdigest()[:24]


def missing_npz(records: Sequence[dict], out_root: Path) -> List[str]:
    """npz paths (relative) of the 'ok' records that do not exist under out_root.  The done markers live in STATE,
    which does not depend on --out-root, so a marker may name frames written under another folder."""
    return [str(r.get('npz')) for r in records
            if r.get('status') == 'ok' and not (r.get('npz') and (Path(out_root)/r['npz']).is_file())]


def missing_reason(missing: Sequence[str], out_root: Path, done: Path) -> str:
    return (f'done marker {done} exists but {len(missing)} npz file(s) are absent under {out_root} (first: '
            f'{missing[0]}); no frames.jsonl row is written for this group (use the --out-root that holds them)')


def frames_plan_refusal(out_root: Path, plan: dict, plan_sha256: str, layout: str, state_dir: Path) -> Optional[str]:
    """Why fetch must not (re)write <out_root>/frames.jsonl for this plan, or None.  A frames.jsonl with a sidecar is
    rewritten only by the same plan file (sha256) and layout.  One without a sidecar (written before the sidecar
    existed) is rewritten only if it is exactly this plan's: every row is a record of this plan's done markers, every
    planned group has a row, the rewrite would neither add nor drop a frame (every 'ok' marker frame of those groups
    is in it, every npz it names is under out_root), and the plan is not a train_unexposed plan (none predates the
    sidecar)."""
    out_root = Path(out_root)
    frames_path, side = out_root/'frames.jsonl', out_root/PLAN_SIDECAR
    if not (frames_path.exists() or frames_path.is_symlink()):
        return None
    head = f'{frames_path} exists and was written from a different plan'
    if side.exists() or side.is_symlink():
        try:
            rec = json.loads(side.read_text())
            prev_sha, prev_layout = rec['plan_sha256'], rec['layout']
        except (OSError, ValueError, KeyError, TypeError) as e:
            return f'{head}: unreadable sidecar {side} ({type(e).__name__})'
        if prev_sha == plan_sha256 and prev_layout == layout:
            return None
        return (f'{head}: {side} records plan sha256 {prev_sha} layout {prev_layout}, this fetch is {plan_sha256} '
                f'layout {layout}; use a new --out-root')
    if any(p.get(TRAIN_UNEXPOSED) for p in (plan.get('policy') or {}).values()):
        return f'{head}: it has no {PLAN_SIDECAR} and this is a train_unexposed plan; use a new --out-root'
    planned = {(g['dataset'], str(g['group'])): g for g in plan['groups']}
    markers: Dict[Tuple[str, str], set] = {}
    kept: Dict[Tuple[str, str], set] = {}       # marker frames a rewrite would emit
    seen: Dict[Tuple[str, str], set] = {}
    try:
        for r in read_jsonl(frames_path):
            key = (r['dataset'], str(r['group']))
            g = planned.get(key)
            if g is None or g['role'] != r['role']:
                return f"{head}: no {PLAN_SIDECAR}, and its group {key} ({r['role']}) is not in this plan"
            if key not in markers:
                done = Path(state_dir)/f'{state_key(g, layout)}.json'
                recs = json.loads(done.read_text()) if done.is_file() else []
                markers[key] = {(f.get('id'), f.get('npz_sha256')) for f in recs}
                kept[key] = {(f.get('id'), f.get('npz_sha256')) for f in recs if f.get('status') == 'ok'}
            if (r['id'], r.get('npz_sha256')) not in markers[key]:
                return f"{head}: no {PLAN_SIDECAR}, and frame {r['id']} of {key} is not a frame of this plan"
            if r.get('npz') and not (out_root/r['npz']).is_file():
                return f"{head}: no {PLAN_SIDECAR}, and a rewrite would drop rows (absent: {r['npz']})"
            seen.setdefault(key, set()).add((r['id'], r.get('npz_sha256')))
    except (OSError, ValueError, KeyError, TypeError) as e:
        return f'{head}: no {PLAN_SIDECAR} and it cannot be checked ({type(e).__name__}: {e})'
    added = sorted(k for k in seen if kept[k]-seen[k])
    if added:
        return f'{head}: no {PLAN_SIDECAR}, and a rewrite would add frames to {len(added)} group(s) (first: {added[0]})'
    absent = sorted(set(planned)-set(seen))
    if absent:
        return (f'{head}: no {PLAN_SIDECAR}, and {len(absent)} planned group(s) have no row in it (first: {absent[0]}); '
                'use a new --out-root')
    return None


def run_fetch(plan: dict, *, families: Sequence[str], roles: Sequence[str], caps: Dict[str, int], layout: str,
              out_root: Path, state_dir: Path, budget: A.Budget, workers: int = 4, exp: Optional[Path] = None,
              get_reader: Optional[Callable[[str], object]] = None, log=print) -> dict:
    """Fetch planned groups (dev_select first), resumable per group.  Writes partial results as groups finish."""
    if 'dev_estimate' in roles:
        raise PermissionError('dev_estimate frames are never fetched in this build')
    get_reader = get_reader or (lambda fam: readers(fam, budget, caps[fam]))
    rows = [g for g in plan['groups'] if g['dataset'] in families and g['role'] in roles]
    # dev_select first whatever the --roles order (review fix: the order followed the command line)
    rows.sort(key=lambda g: (FETCHABLE.index(g['role']), list(families).index(g['dataset']), g['group']))
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    stopped: Dict[str, str] = {}
    lock = threading.Lock()
    done_count = [0]
    partial = Path(exp)/'frames.partial.jsonl' if exp else None
    failures = Path(exp)/'failures.jsonl' if exp else None

    partial_csv = Path(exp)/'per_image.partial.csv' if exp else None

    def emit(path, obj):
        if path is not None:
            with lock, open(path, 'a') as f:
                f.write(json.dumps(obj, default=str)+'\n')
                f.flush()

    def emit_csv(rec):
        if partial_csv is not None:
            with lock:
                new = not partial_csv.exists()
                with open(partial_csv, 'a', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(PER_IMAGE_FIELDS))
                    if new:
                        w.writeheader()
                    w.writerow(per_image_row(rec))
                    f.flush()

    def one(row):
        fam = row['dataset']
        reason = stopped.get('*') or stopped.get(fam)
        if reason:
            return dict(row=row, status='not_run', reason=reason, frames=[])
        done = state_dir/f'{state_key(row, layout)}.json'
        if done.is_file():
            recs = json.loads(done.read_text())
            gone = missing_npz(recs, out_root)
            if not gone:
                return dict(row=row, status='done_before', frames=recs)
            res = dict(row=row, status='failed', reason=missing_reason(gone, out_root, done), frames=[])
            emit(failures, dict(dataset=fam, group=row['group'], role=row['role'], reason=res['reason']))
            try:
                log(f"[fetch] {fam} {row['role']} {row['group']}: failed reason={res['reason']}")
            except Exception:  # noqa: BLE001
                pass
            return res
        t0 = time.time()
        try:
            recs, cleanup = fetch_group(row, get_reader(fam), layout, out_root)
            for r in recs:
                emit(partial, r)
                emit_csv(r)
            bad = [r for r in recs if r['status'] == 'failed']
            if bad:      # keep raw files and no done marker: the group stays retryable
                res = dict(row=row, status='failed', frames=recs, reason=f"{len(bad)} frame(s) failed: {bad[0]['reason']}")
            else:
                A.write_json_atomic(done, recs)
                cleanup()
                res = dict(row=row, status='ok', frames=recs, seconds=round(time.time()-t0, 1))
        except A.CapExceeded as e:
            with lock:
                stopped['*' if e.scope in ('total', 'disk') else fam] = f'{e.scope} cap: {e}'
            res = dict(row=row, status='failed', reason=f'CapExceeded({e.scope}): {e}', frames=[])
        except Exception as e:  # noqa: BLE001
            res = dict(row=row, status='failed', reason=f'{type(e).__name__}: {e}', frames=[],
                       traceback=traceback.format_exc(limit=6))
        if res['status'] == 'failed':
            emit(failures, dict(dataset=fam, group=row['group'], role=row['role'], reason=res['reason'],
                                traceback=res.get('traceback')))
        try:        # progress only: a logging problem must never lose the group's result (review fix)
            fam_used, total_used = budget.used(fam), budget.used()
        except Exception as e:  # noqa: BLE001
            fam_used = total_used = f'unavailable ({type(e).__name__})'
        with lock:
            done_count[0] += 1
            ok = sum(f.get('status') == 'ok' for f in res['frames'])
            try:
                log(f"[fetch {done_count[0]}/{len(rows)}] {fam} {row['role']} {row['group']}: {res['status']} "
                    f"frames_ok={ok}/{row['frames']} family_bytes={fam_used}/{caps.get(fam)} "
                    f"total_bytes={total_used}/{budget.cap}" + (f" reason={res.get('reason')}" if res.get('reason') else ''))
            except Exception:  # noqa: BLE001
                pass
        return res

    if workers <= 1:
        results = [one(r) for r in rows]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as pool:
            results = list(pool.map(one, rows))
    frames = [f for res in results for f in res['frames']]
    counts, short = {}, []
    for res in results:
        row = res['row']
        c = counts.setdefault(f"{row['dataset']}/{row['role']}", collections.Counter())
        c['groups_planned'] += 1
        c['frames_planned'] += row['frames']
        c[f"groups_{res['status']}"] += 1
        n_ok = 0
        for f in res['frames']:
            c[f"frames_{f.get('status')}"] += 1
            n_ok += f.get('status') == 'ok'
        if res['status'] in ('ok', 'done_before') and n_ok < row['frames']:
            short.append(dict(dataset=row['dataset'], group=row['group'], role=row['role'], planned=row['frames'], ok=n_ok))
    missing: List[dict] = []
    ok_frames = collect_done(plan, layout, state_dir, out_root=out_root, missing=missing)
    return dict(results=results, frames=frames, ok_frames=ok_frames, missing_npz_groups=missing,
                counts={k: dict(v) for k, v in counts.items()}, short_groups=short, stopped=stopped)


def collect_done(plan: dict, layout: str, state_dir: Path, *, out_root: Optional[Path] = None,
                 missing: Optional[List[dict]] = None) -> List[dict]:
    """All completed groups of this plan and layout (any earlier run), status 'ok' frames only, sorted.  With out_root,
    a group whose marker names an npz absent under it is left out whole and appended to `missing`."""
    out = []
    for row in plan['groups']:
        p = Path(state_dir)/f'{state_key(row, layout)}.json'
        if p.is_file():
            recs = json.loads(p.read_text())
            gone = missing_npz(recs, out_root) if out_root is not None else []
            if gone:
                if missing is not None:
                    missing.append(dict(dataset=row['dataset'], group=row['group'], role=row['role'],
                                        reason=missing_reason(gone, out_root, p)))
                continue
            out += [f for f in recs if f.get('status') == 'ok']
    return sorted(out, key=lambda f: (f['role'], f['dataset'], str(f['group']), f['id']))


# ----------------------------------------------------------------------------------------------------------------
# checks
# ----------------------------------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def check_plan(plan: dict, frames: Optional[Sequence[dict]] = None, data_root: Optional[Path] = None,
               verify_npz: bool = False, s7_frames: Optional[Path] = None) -> dict:
    """Bucket recomputation, firewall, exposure and depthModelMax/v5/selection.py check_disjoint over the plan (and
    over fetched frames if given).  Returns a report; report['ok'] is False on any violation."""
    from depthModelMax.v5.selection import ROLES as SELECTION_ROLES, SelectionError, check_disjoint
    # check_disjoint silently ignores role names outside selection.ROLES (VOD-PREREG section 5: "the run asserts that
    # every role it passes is in ROLES"; review fix: the assertion was missing)
    unknown = set(SELECTION_ROLE.values())-set(SELECTION_ROLES)
    if unknown:
        raise AssertionError(f'roles {sorted(unknown)} are not in depthModelMax/v5/selection.py ROLES')
    problems: List[str] = []
    split = {v: set() for v in SELECTION_ROLE.values()}
    planned = {}
    for role in FETCHABLE:     # R15 P0.3 table: each split <= 0.6 GB (review fix: never enforced)
        est = sum(int(g.get('est_bytes', 0)) for g in plan['groups'] if g['role'] == role)
        if est > ROLE_CAP[role]:
            problems.append(f'{role}: projected {est} B > role cap {ROLE_CAP[role]} B')
    for g in plan['groups']:
        fam, gid = g['dataset'], str(g['group'])
        if unsafe_ids(g):
            problems.append(f'{fam}/{gid}: unsafe id(s) {unsafe_ids(g)}')
        b = bucket_of(fam, gid)
        r = role_of(b)
        if b != g['bucket'] or r != g['role']:
            problems.append(f"{fam}/{gid}: plan bucket {g['bucket']}/{g['role']} != recomputed {b}/{r}")
        if r not in FETCHABLE or g['role'] not in FETCHABLE:
            problems.append(f'{fam}/{gid}: planned for fetch in role {g["role"]}')
        fw = firewall(fam, gid, g.get('info'))
        if fw:
            problems.append(f'{fam}/{gid}: firewall: {fw}')
        if g['role'] == 'dev_select' and g.get('exposure'):
            problems.append(f'{fam}/{gid}: exposed group in dev_select')
        if g['role'] == 'train' and g.get('exposure') and (plan.get('policy') or {}).get(fam, {}).get(TRAIN_UNEXPOSED):
            problems.append(f'{fam}/{gid}: exposed group in train of a train_unexposed plan')
        if (fam, gid) in planned:
            problems.append(f'{fam}/{gid}: planned twice')
        planned[(fam, gid)] = g
        split[SELECTION_ROLE[g['role']]].add(f'{fam}:{gid}')
    est_counts = {}
    for fam, sec in plan.get('families', {}).items():
        exposed_est = set((sec.get('exposed_dev_groups') or {}).get('dev_estimate', []))
        for gid in sec.get('dev_estimate_groups', []):
            if gid in exposed_est:
                problems.append(f'{fam}/{gid}: exposed group listed as dev_estimate')
            r = role_of(bucket_of(fam, gid))
            if r != 'dev_estimate':
                problems.append(f'{fam}/{gid}: listed as dev_estimate but recomputed role is {r}')
            if firewall(fam, gid, {}):
                problems.append(f'{fam}/{gid}: dev_estimate group fails the firewall')
            split['final'].add(f'{fam}:{gid}')
        est_counts[fam] = len(sec.get('dev_estimate_groups', []))
    try:
        check_disjoint(split, CLONE_MAP)
        disjoint = True
    except SelectionError as e:
        disjoint = False
        problems.append(f'check_disjoint (plan): {e}')
    report = dict(plan_groups={k: len(v) for k, v in split.items()}, dev_estimate_groups=est_counts, disjoint_plan=disjoint)
    if frames is not None:
        seen, rgb_seen = set(), {}
        fsplit = {v: set() for v in SELECTION_ROLE.values()}
        counts = collections.Counter()
        for f in frames:
            fam, gid, fid = f['dataset'], str(f['group']), f['id']
            counts[(fam, f['role'])] += 1
            if fid in seen:
                problems.append(f'duplicate frame id {fid}')
            seen.add(fid)
            g = planned.get((fam, gid))
            r = role_of(bucket_of(fam, gid))
            if g is None:
                problems.append(f'frame {fid}: group {fam}/{gid} not in the plan')
            elif g['role'] != f['role']:
                problems.append(f"frame {fid}: role {f['role']} != plan role {g['role']}")
            if r != f['role'] or r == 'dev_estimate':
                problems.append(f"frame {fid}: recomputed role {r} (frame role {f['role']})")
            if frame_id_of(fam, gid, f['frame']) != fid:
                problems.append(f'frame {fid}: id does not match sha256(dataset/group/frame)')
            prev = rgb_seen.setdefault(f.get('rgb_sha256'), fid)
            if f.get('rgb_sha256') and prev != fid:
                problems.append(f'frames {prev} and {fid}: identical source RGB')
            fsplit[SELECTION_ROLE.get(f['role'], 'final')].add(f'{fam}:{gid}')
            if data_root is not None:
                p = Path(data_root)/f['npz']
                if not p.is_file():
                    problems.append(f'frame {fid}: missing {p}')
                elif verify_npz and A.sha256_file(p) != f.get('npz_sha256'):
                    problems.append(f'frame {fid}: npz sha256 mismatch')
        try:
            check_disjoint(fsplit, CLONE_MAP)
            report['disjoint_frames'] = True
        except SelectionError as e:
            report['disjoint_frames'] = False
            problems.append(f'check_disjoint (frames): {e}')
        report['frames'] = {f'{fam}/{role}': n for (fam, role), n in sorted(counts.items())}
        report['frame_groups'] = {k: len(v) for k, v in fsplit.items()}
        if s7_frames is not None and Path(s7_frames).is_file():
            s7 = {r['id']: r.get('role') for r in read_jsonl(Path(s7_frames))}
            ov = collections.Counter((f['role'], s7[f['id']]) for f in frames if f['id'] in s7)
            report['s7_frame_overlap'] = {f'ours={a} s7={b}': n for (a, b), n in sorted(ov.items())}
            for (a, b), n in ov.items():
                if a != 'train':
                    problems.append(f'{n} S7 frames (S7 role {b}) in our {a}')
    report['ok'] = not problems
    report['problems'] = problems
    return report


# ----------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------
def _csv_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(',') if x.strip()]


def _num(v: str):
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    if v.lower() in ('true', 'false'):
        return v.lower() == 'true'
    raise ValueError(v)


def apply_overrides(policy: dict, sets: Sequence[str]) -> dict:
    policy = copy.deepcopy(policy)
    for s in sets:
        key, value = s.split('=', 1)
        fam, field = key.split('.', 1)
        if fam in policy and field == TRAIN_UNEXPOSED:
            v = value.strip().lower()
            if v not in ('1', '0', 'true', 'false'):
                raise ValueError(f'{key}={value}: expected 1, 0, true or false')
            if v in ('1', 'true'):
                policy[fam][field] = True
            else:
                policy[fam].pop(field, None)
            continue
        if fam not in policy or field not in policy[fam]:
            raise ValueError(f'unknown policy key {key}')
        policy[fam][field] = _num(value)
    for fam, p in policy.items():
        for field in ('dev_per_group', 'train_per_group', 'max_per_group'):
            if not 1 <= int(p[field]) <= MAX_FRAMES_PER_GROUP:
                raise ValueError(f'{fam}.{field}={p[field]}: VOD-PREREG section 5 allows 1..{MAX_FRAMES_PER_GROUP} '
                                 'frames per group')
    return policy


def parse_caps(values: Sequence[str], families: Sequence[str], default: Dict[str, int]) -> Dict[str, int]:
    caps = {f: int(default[f]) for f in families if f in default}
    for v in values:
        if '=' in v:
            fam, n = v.split('=', 1)
            caps[fam] = int(float(n))
        else:
            caps.update({f: int(float(v)) for f in families})
    missing = [f for f in families if f not in caps]
    if missing:
        raise ValueError(f'no --max-bytes guard for {missing} (and none recommended in the plan)')
    return caps


def exposure_digest(exposure: Dict[Tuple[str, str], set]) -> Tuple[List[list], str]:
    """Sorted [family, group, [sources]] list and the sha256 of its sorted [family, group] pairs (R15 l.4177)."""
    rows = sorted([f, g, sorted(s)] for (f, g), s in exposure.items())
    return rows, hashlib.sha256(json.dumps([[f, g] for f, g, _ in rows]).encode()).hexdigest()


def unread_exposed(extra: Sequence[str], sources: Sequence[dict], base: Path = A.REPO) -> List[str]:
    """--exposed files that contributed no record (absent, unreadable, over the scan limit or without a group)."""
    scanned = {s['path'] for s in sources if s.get('status') == 'scanned'}

    def label(p):
        try:
            return str(Path(p).relative_to(base))
        except ValueError:
            return str(Path(p))
    return [str(p) for p in extra if label(p) not in scanned]


def exposure_path(plan_path: Path) -> Path:
    return Path(plan_path).with_name(Path(plan_path).stem+'.exposure.json')


def _blocked(exp: A.Experiment, what: str, reason: str) -> int:
    print(f'{what} refused: {reason}', flush=True)
    exp.write('summary.json', dict(status='blocked', reason=reason))
    return 2


def cmd_plan(a, exp: A.Experiment, budget: A.Budget) -> int:
    unknown = [f for f in a.families if f not in FAMILIES]
    if unknown:
        return _blocked(exp, 'plan', f'unknown families {unknown} (known: {list(FAMILIES)})')
    try:
        licence = licence_record([f for f in FAMILIES if f in a.families])
    except LicenceMissing as e:
        return _blocked(exp, 'plan', f'licence record: {e}')
    policy = apply_overrides(POLICY, a.set)
    out = Path(a.out)
    cand_path, exp_path = candidates_path(out), exposure_path(out)
    for p in (out, cand_path, exp_path):
        if p.exists():
            print(f'{p} already exists (a frozen plan); refusing to overwrite (pass --out NEW_PATH)')
            return 2
    used_before = budget.used()
    exposure, sources = scan_exposure([A.REPO/r for r in EXPOSURE_ROOTS], extra=[Path(p) for p in a.exposed])
    exposure_rows, exposure_sha = exposure_digest(exposure)
    if any(p.get(TRAIN_UNEXPOSED) for p in policy.values()):
        unread = unread_exposed(a.exposed, sources)
        if unread:     # a mistyped path would silently fetch "unexposed" groups that were already read
            return _blocked(exp, 'plan', f'train_unexposed: --exposed file(s) gave no group record: {unread}')
    print(f'exposure scan: {len(exposure)} (family, group) pairs from {sum(s.get("status") == "scanned" for s in sources)} '
          f'files; list sha256 {exposure_sha}', flush=True)
    families, groups, table, failed = {}, [], [], False
    for fam in FAMILIES:
        if fam not in a.families:
            families[fam] = dict(status='not run', reason='not requested (--families)')
            continue
        try:
            ds = readers(fam, budget, budget.used(fam)+a.listing_cap, purpose='listing')
            cands, ids, sample, facts = list_family(fam, ds)
            probe = (lambda b, ds=ds: taskonomy_sizes(ds, b)) if fam == 'Taskonomy' else None
            section, picks, rows = plan_family(fam, cands, exposure=exposure, policy=policy[fam], probe=probe,
                                               all_ids=ids, sample=sample)
            section['listing'] = facts
            section['listing_bytes'] = budget.used(fam)
            families[fam] = section
            groups += picks
            table += [dict(dataset=r['dataset'], group=r['group'], bucket=r['bucket'], role=r['role'],
                           exposed=bool(r['exposure'])) for r in rows]
        except Exception as e:  # noqa: BLE001
            failed = True
            families[fam] = dict(status='failed', error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc(limit=8))
            print(f'{fam}: FAILED {e!r}', flush=True)
    groups, trimmed = trim_to_caps(groups)
    for fam, sec in families.items():
        if sec.get('status') != 'planned':
            continue
        sec['picks_before_trim'] = sec['picks']
        sec['picks'] = {role: pick_summary([g for g in groups if g['dataset'] == fam and g['role'] == role], role,
                                           policy[fam]) for role in FETCHABLE}
        sec['trimmed'] = [t for t in trimmed if t['dataset'] == fam]
        p = sec['picks']
        print(f"{fam}: candidates={sec['candidates']} firewalled={sum(sec['firewalled'].values())} "
              f"buckets={sec['buckets']} exposed={sec['exposed']} dev_select picks={p['dev_select']['groups']} groups/"
              f"{p['dev_select']['frames']} frames, train picks={p['train']['groups']}/{p['train']['frames']}, "
              f"trimmed={len(sec['trimmed'])}, dev_estimate eligible={sec['eligible']['dev_estimate']}", flush=True)
    totals, recommended = {}, {}
    for scope, fams in (('fetch_default', FETCH_DEFAULT), ('all_planned', FAMILIES)):
        t = {}
        for role in FETCHABLE:
            est = sum(g['est_bytes'] for g in groups if g['role'] == role and g['dataset'] in fams)
            t[role] = dict(est_bytes=est, cap=ROLE_CAP[role], over_cap=est > ROLE_CAP[role])
        t['disk_bytes_est'] = {lay: sum(g['frames']*DISK_PER_FRAME[lay][g['dataset']] for g in groups if g['dataset'] in fams)
                               for lay in DISK_PER_FRAME}
        totals[scope] = t
    for fam, sec in families.items():
        if sec.get('status') == 'planned':
            est = sum(g['est_bytes'] for g in groups if g['dataset'] == fam)
            recommended[fam] = int(budget.used(fam)+math.ceil(A.OVERSIZE*est))
    exposure_doc = dict(schema='vod-exposure/1', list_sha256=exposure_sha, pairs=len(exposure_rows),
                        note='[family, group, sources]; sha256 over the sorted [family, group] pairs', rows=exposure_rows)
    exposure_text = json.dumps(exposure_doc, indent=0, sort_keys=True)+'\n'
    plan = dict(schema='vod-cohort-plan/1', created=A._now(), salt=SALT,
                buckets={r: [lo, hi] for r, lo, hi in BUCKETS}, selection_roles=SELECTION_ROLE, policy=policy,
                firewall=FIREWALL_DOC, licence=licence,
                exposure=dict(scanned_roots=list(EXPOSURE_ROOTS), extra_files=list(a.exposed), sources=sources,
                              pairs=len(exposure), list_sha256=exposure_sha, list_file=str(exp_path),
                              list_file_sha256=hashlib.sha256(exposure_text.encode()).hexdigest(),
                              unverified_sources=UNVERIFIED_SOURCES,
                              audit='incomplete: the lead must confirm the unverified sources before ranking'),
                families=families, groups=sorted(groups, key=lambda g: (g['role'], g['dataset'], g['group'])),
                trimmed=trimmed, trim_rule=TRIM_RULE,
                totals=totals, role_caps=ROLE_CAP, fetch_default_families=list(FETCH_DEFAULT),
                recommended_max_bytes=recommended, byte_estimates=dict(EST=EST, disk_per_frame=DISK_PER_FRAME),
                ledger=dict(path=str(A.LEDGER), used_before=used_before, used_after=budget.used(), cap=budget.cap),
                complete=not failed)
    report = check_plan(plan)
    plan['check'] = report
    print(json.dumps(dict(totals=totals, recommended_max_bytes=recommended, trimmed=len(trimmed), check_ok=report['ok'],
                          problems=report['problems'][:10]), indent=1), flush=True)
    if failed or not report['ok']:
        exp.write('plan.incomplete.json', plan)
        exp.write('summary.json', dict(status='incomplete', reason='family failure or check problem',
                                       problems=report['problems'][:50],
                                       failed_families=[f for f, s in families.items() if s.get('status') == 'failed']))
        print('plan NOT frozen (family failure or check problem); see plan.incomplete.json')
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plan, indent=1, sort_keys=True, default=str)+'\n'
    with open(out, 'x') as f:
        f.write(text)
    with open(cand_path, 'x') as f:
        for r in sorted(table, key=lambda r: (r['dataset'], r['group'])):
            f.write(json.dumps(r, sort_keys=True)+'\n')
    with open(exp_path, 'x') as f:
        f.write(exposure_text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    (exp.path/'plan.json').write_text(text)
    with open(exp.path/'per_group.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'group', 'bucket', 'role', 'rank', 'frames', 'est_bytes', 'exposed',
                                          'exposure'])
        w.writeheader()
        for g in plan['groups']:
            w.writerow(dict(dataset=g['dataset'], group=g['group'], bucket=g['bucket'], role=g['role'], rank=g.get('rank'),
                            frames=g['frames'], est_bytes=g['est_bytes'], exposed=int(bool(g['exposure'])),
                            exposure='; '.join(g['exposure'])))
    exp.write('summary.json', dict(status='complete', plan=str(out), plan_sha256=digest, candidates=str(cand_path),
                                   exposure_list=str(exp_path), exposure_list_sha256=exposure_sha,
                                   families={f: {k: s.get(k) for k in ('status', 'candidates', 'buckets', 'eligible', 'picks',
                                                                       'trimmed', 'reason')}
                                             for f, s in families.items()},
                                   totals=totals, recommended_max_bytes=recommended, bytes_charged=budget.used()-used_before,
                                   licence=licence, check=report,
                                   per_image='not applicable (plan has no images); see per_group.csv'))
    print(f'plan frozen: {out} sha256 {digest}')
    return 0


def cmd_fetch(a, exp: A.Experiment, budget: A.Budget) -> int:
    plan_bytes = Path(a.plan).read_bytes()
    plan, plan_sha = json.loads(plan_bytes), hashlib.sha256(plan_bytes).hexdigest()
    if plan.get('schema') != 'vod-cohort-plan/1' or not plan.get('complete') or not plan.get('check', {}).get('ok'):
        print('plan is not a complete, checked vod-cohort-plan/1')
        return 2
    report = check_plan(plan)
    if not report['ok']:
        print('plan check failed:', report['problems'][:10])
        return 2
    planned_families = [f for f in FAMILIES if any(g['dataset'] == f for g in plan['groups'])]
    families, roles = (_csv_list(a.families) if a.families else planned_families), _csv_list(a.roles)
    if 'dev_estimate' in roles or any(r not in FETCHABLE for r in roles):
        print('only dev_select and train may be fetched')
        return 2
    unknown = [f for f in families if f not in FAMILIES]
    if unknown:
        return _blocked(exp, 'fetch', f'unknown families {unknown} (known: {list(FAMILIES)})')
    unplanned = [f for f in families if f not in {g['dataset'] for g in plan['groups']}]
    if unplanned:
        return _blocked(exp, 'fetch', f'families {unplanned} have no planned groups in {a.plan}')
    try:
        licence = licence_record(families)
    except LicenceMissing as e:
        return _blocked(exp, 'fetch', f'licence record: {e}')
    caps = parse_caps(a.max_bytes, families, plan.get('recommended_max_bytes', {}))
    out_root = Path(a.out_root) if a.out_root else A.DATA/a.layout
    if not A._inside(out_root/'frames.jsonl', A.ROOT):
        return _blocked(exp, 'fetch', f'--out-root {out_root} is outside the scratch root {A.ROOT}')
    refusal = frames_plan_refusal(out_root, plan, plan_sha, a.layout, STATE)
    if refusal:
        return _blocked(exp, 'fetch', refusal)
    print(json.dumps(dict(families=families, roles=roles, layout=a.layout, out_root=str(out_root), caps=caps,
                          used={f: budget.used(f) for f in families}, total_used=budget.used(), total_cap=budget.cap,
                          est_bytes={f: sum(g['est_bytes'] for g in plan['groups'] if g['dataset'] == f and g['role'] in roles)
                                     for f in families}), indent=1), flush=True)
    t0 = time.time()
    res = run_fetch(plan, families=families, roles=roles, caps=caps, layout=a.layout, out_root=out_root,
                    state_dir=STATE, budget=budget, workers=a.workers, exp=exp.path)
    text = ''.join(json.dumps(f, sort_keys=True, default=str)+'\n' for f in res['ok_frames'])
    frames_path = out_root/'frames.jsonl'
    out_root.mkdir(parents=True, exist_ok=True)
    A.write_json_atomic(out_root/PLAN_SIDECAR,          # before frames.jsonl: an interruption leaves it claimed
                        dict(plan=str(a.plan), plan_sha256=plan_sha, layout=a.layout))
    tmp = frames_path.with_name('frames.jsonl.tmp')
    tmp.write_text(text)
    os.replace(tmp, frames_path)
    (exp.path/'frames.jsonl').write_text(text)
    with open(exp.path/'per_image.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(PER_IMAGE_FIELDS))
        w.writeheader()
        for r in sorted(res['frames'], key=lambda r: (r.get('role', ''), r.get('dataset', ''), str(r.get('group', '')), r.get('id', ''))):
            w.writerow(per_image_row(r))
    chk = check_plan(plan, res['ok_frames'], data_root=out_root, s7_frames=A.REPO/'research_reset'/'architecture_v1'/'s7'/'frames.jsonl')
    bad = [r for r in res['results'] if r['status'] in ('failed', 'not_run')]
    missing = res['missing_npz_groups']
    summary = dict(status='complete' if not (bad or missing) else 'incomplete', seconds=round(time.time()-t0, 1), layout=a.layout,
                   frames_file=str(frames_path), frames_sha256=hashlib.sha256(text.encode()).hexdigest(),
                   frames_ok=len(res['ok_frames']), counts=res['counts'], stopped=res['stopped'],
                   short_groups=res['short_groups'],
                   failed_groups=[dict(dataset=r['row']['dataset'], group=r['row']['group'], role=r['row']['role'],
                                       status=r['status'], reason=r.get('reason')) for r in bad],
                   excluded_frames=[dict(id=f['id'], reason=f.get('reason')) for f in res['frames'] if f.get('status') == 'excluded'],
                   failed_frames=[dict(id=f['id'], reason=f.get('reason')) for f in res['frames'] if f.get('status') == 'failed'],
                   bytes={f: budget.used(f) for f in families}, caps=caps, total_bytes=budget.used(),
                   footprint=A.footprint(A.SCRATCH, cap=None, min_free=None), check=chk, licence=licence,
                   plan=str(a.plan), plan_sha256=plan_sha)
    if missing:
        summary['missing_npz_groups'] = missing
    exp.write('summary.json', summary)
    print(json.dumps({k: summary[k] for k in ('status', 'frames_ok', 'counts', 'stopped', 'bytes', 'total_bytes', 'footprint')}, indent=1))
    print('check ok' if chk['ok'] else f"check problems: {chk['problems'][:10]}")
    return 0 if (not bad and not missing and chk['ok']) else 3


def cmd_check(a, exp: A.Experiment, budget: A.Budget) -> int:
    plan = json.loads(Path(a.plan).read_text())
    frames_path = Path(a.frames) if a.frames else None
    if frames_path is None:
        cands = [A.DATA/lay/'frames.jsonl' for lay in ('s7', 'native')]
        frames_path = next((p for p in cands if p.is_file()), None)
    frames = read_jsonl(frames_path) if frames_path else None
    report = check_plan(plan, frames, data_root=frames_path.parent if frames_path else None, verify_npz=a.verify_npz,
                        s7_frames=A.REPO/'research_reset'/'architecture_v1'/'s7'/'frames.jsonl')
    report['frames_file'] = str(frames_path) if frames_path else 'none (plan only)'
    report['families'] = {f: {k: s.get(k) for k in ('status', 'buckets', 'eligible', 'exposed', 'picks', 'reason')}
                           for f, s in plan['families'].items()}
    report['ledger'] = dict(used=budget.used(), by_family=budget.by_family(), cap=budget.cap)
    exp.write('summary.json', dict(status='ok' if report['ok'] else 'problems', **report))
    print(json.dumps(report, indent=1, default=str))
    return 0 if report['ok'] else 1


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(prog='python -m research_reset.vodepth.cohort', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('plan', 'fetch', 'check'):
        p = sub.add_parser(name)
        p.add_argument('--exp-dir', required=True, help='campaigns/v5_macos_20261216/experiments/VOD-E###_<name>')
        p.add_argument('--plan' if name != 'plan' else '--out', default=str(PLAN_PATH))
        p.add_argument('--role-cap', type=int, default=None, help='per-role byte cap for dev_select and train (VOD-PREREG amendment 1); default ROLE_CAP')
    sp = sub.choices['plan']
    sp.add_argument('--families', type=_csv_list, default=list(FAMILIES))
    sp.add_argument('--set', action='append', default=[], help='policy override FAMILY.key=value (e.g. ARKitScenes.dev_frames=100)')
    sp.add_argument('--exposed', action='append', default=[], help='extra JSON/JSONL/CSV list of previously used groups')
    sp.add_argument('--listing-cap', type=int, default=LISTING_CAP, help='per-family byte guard for listings and probes')
    sf = sub.choices['fetch']
    sf.add_argument('--families', default=None, help='default: every family with planned groups (all three by default)')
    sf.add_argument('--roles', default=','.join(FETCHABLE))
    sf.add_argument('--max-bytes', action='append', default=[], help='FAMILY=N (cumulative ledger bytes of that family) or N for all')
    sf.add_argument('--layout', choices=('native', 's7'), default=LAYOUT_DEFAULT)
    sf.add_argument('--out-root', default=None, help='default: <scratch>/vod/data/<layout>')
    sf.add_argument('--workers', type=int, default=4)
    sc = sub.choices['check']
    sc.add_argument('--frames', default=None)
    sc.add_argument('--verify-npz', action='store_true')
    a = ap.parse_args(list(argv[1:argc]))
    if getattr(a, 'role_cap', None):
        if not 0 < a.role_cap <= 1_000_000_000:
            raise SystemExit('--role-cap must be in (0, 1e9] (VOD-PREREG amendment 1)')
        for k in ROLE_CAP:
            ROLE_CAP[k] = int(a.role_cap)   # mutate in place: trim_to_caps' default and check_plan read this dict
    A.setup()
    budget = A.Budget()
    config = dict(vars(a), salt=SALT, buckets=BUCKETS, role_caps=ROLE_CAP, est=EST,
                  policy=apply_overrides(POLICY, a.set) if a.cmd == 'plan' else POLICY)
    with A.Experiment(Path(a.exp_dir), ['-m', 'research_reset.vodepth.cohort', *argv[1:argc]], config, budget) as exp:
        exp.rc = dict(plan=cmd_plan, fetch=cmd_fetch, check=cmd_check)[a.cmd](a, exp, budget)
    return exp.rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
