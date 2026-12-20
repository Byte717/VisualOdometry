"""Dataset management: evaluation sets, split manifest, leakage checks, bounded preparation. Reuses the V2 caches.

Cache layout (written by ``depthModelMax.v2.data``): ``<root>/<dataset>/<split>/{rgb.npy uint8 (N,H,W,3),
depth.npy float16 (N,H,W) meters 0 = invalid, manifest.jsonl, meta.json, COMPLETE}``. This module only READS them
(pure numpy; no cv2) except in ``prepare``, which calls the V2 preparation code (streaming, Range-resume, MD5/size,
free-space checks) under a V4 download ledger.

Splits (scene aware):
* train       : training rows of the training caches (NYU guard band applied: no training frame within ``nyu_guard``
                recording indices of a development-validation frame);
* dev         : scene-disjoint holdouts of the training caches (identical images to V2/V3 validation);
                the ONLY data used for model selection and every automated decision;
* test (locked): the official NYU test, DIODE val indoor/outdoor caches (``official_eval``). Used once, after the
                selection is frozen (``scheduler`` enforces the lock).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..v2.camera import intrinsics_for, quality_for
from .common import DataIntegrityError, Paths, event, json_hash, now, read_json, sha256_file, write_json

KNOWN = (('nyu', 'train'), ('nyu', 'test'), ('diode', 'train'), ('diode', 'val_indoor'), ('diode', 'val_outdoor'),
         ('hypersim', 'train'), ('hypersim', 'val'), ('hypersim', 'test'), ('vkitti2', 'train'), ('vkitti2', 'val'))
TEST_SPLITS = {'nyu_test': ('nyu', 'test'), 'diode_indoor_test': ('diode', 'val_indoor'), 'diode_outdoor_test': ('diode', 'val_outdoor')}
TEST_DOMAIN_KEY = {'nyu_test': 'nyu', 'diode_indoor_test': 'diode_indoor', 'diode_outdoor_test': 'diode_outdoor'}
ZOE_CAPS = {'nyu_test': 10.0, 'diode_indoor_test': 10.0, 'diode_outdoor_test': 80.0}   # secondary protocol, test sets only
DOWNLOAD_ESTIMATE_GB = {'nyu': 0.45, 'diode_val': 2.8, 'diode_train': 86.8, 'hypersim': 6.0, 'vkitti2': 15.7}
_IDENTITY_CACHE: Dict[str, Tuple[Tuple, Dict[str, str]]] = {}


def cache_content_identity(path: Path) -> Dict[str, str]:
    """Content hashes cached per process while file identity and timestamps remain unchanged."""
    from .cache_integrity import dataset_files_identity
    path = Path(path).resolve()
    names = ('meta.json', 'manifest.jsonl', 'rgb.npy', 'depth.npy')
    signature = lambda: tuple((p.stat().st_dev, p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns)
                              for p in (path / name for name in names))
    before = signature()
    cached = _IDENTITY_CACHE.get(str(path))
    if cached is not None and cached[0] == before:
        return dict(cached[1])
    value = dataset_files_identity(path)
    if signature() != before:
        raise DataIntegrityError(f'{path}: dataset changed while computing its content identity')
    _IDENTITY_CACHE[str(path)] = (before, value)
    return dict(value)


def split_dir(root: Path, dataset: str, split: str) -> Path:
    return Path(root) / dataset / split


def read_meta(path: Path) -> Dict[str, Any]:
    return json.loads((Path(path) / 'meta.json').read_text(encoding='utf-8'))


def read_manifest(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in (Path(path) / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]


def split_ready(path: Path) -> Tuple[bool, str]:
    """Cheap readiness check (marker + header shapes). The V2 ``validate_split`` is used for deep checks on Lambda."""
    path = Path(path)
    if not (path / 'COMPLETE').is_file():
        return False, 'missing COMPLETE marker'
    try:
        meta = read_meta(path)
        rgb = np.load(path / 'rgb.npy', mmap_mode='r')
        depth = np.load(path / 'depth.npy', mmap_mode='r')
    except (OSError, ValueError, KeyError) as error:
        return False, f'unreadable: {error}'
    n, h, w = meta['count'], meta['height'], meta['width']
    if rgb.shape != (n, h, w, 3) or rgb.dtype != np.uint8 or depth.shape != (n, h, w) or depth.dtype != np.float16:
        return False, f'array shapes/dtypes do not match meta ({rgb.shape} {rgb.dtype}, {depth.shape} {depth.dtype})'
    return True, 'ok'


# ---------------------------------------------------------------------------
# Evaluation sets
# ---------------------------------------------------------------------------

@dataclass
class EvalSet:
    name: str                         # nyu | diode_indoor | diode_outdoor | ... (dev)  or  nyu_test | ... (held-out)
    kind: str                         # dev | test
    dataset: str
    split: str
    path: Path
    meta: Dict[str, Any]
    rows: np.ndarray                  # indices into the cache
    scenes: List[str]                 # scene per cache row
    domain: str                       # indoor | outdoor
    official: bool

    @property
    def score_key(self) -> str:
        return TEST_DOMAIN_KEY.get(self.name, self.name)

    @property
    def eigen_crop(self) -> bool:
        return self.dataset == 'nyu'

    @property
    def depth_range(self) -> Tuple[float, float]:
        lo, hi = float(self.meta['min_depth']), float(self.meta['max_depth'])
        if self.meta.get('domain') == 'mixed':            # DIODE train holdouts: per-domain range
            lo, hi = (0.1, 50.0) if self.domain == 'indoor' else (0.1, 300.0)
        return lo, hi

    def intrinsics(self) -> Optional[Tuple[float, float, float, float]]:
        return intrinsics_for(self.meta)

    def __len__(self) -> int:
        return len(self.rows)

    def open(self):
        return np.load(self.path / 'rgb.npy', mmap_mode='r'), np.load(self.path / 'depth.npy', mmap_mode='r')

    def identity(self) -> Dict[str, Any]:
        return {'name': self.name, 'kind': self.kind, 'dataset': self.dataset, 'split': self.split, 'count': len(self.rows),
                'rows_hash': json_hash(self.rows.tolist()), 'official': self.official,
                'scenes': len({self.scenes[int(r)] for r in self.rows}), 'cache_content_sha256': cache_content_identity(self.path)}


def _domain_of(scene: str, meta: Dict[str, Any]) -> str:
    if meta.get('domain') in ('indoor', 'outdoor'):
        return meta['domain']
    return 'outdoor' if str(scene).lower().startswith('outdoor') else 'indoor'


def dev_sets(root: Path, spec) -> List[EvalSet]:
    """Development-validation sets: the V3 holdout rows (same images as V2/V3 internal validation)."""
    from ..v3 import data as v3data            # lazy: imports the V2 dataset module (needs cv2, Lambda only)
    _, val, _, _ = v3data.build(Path(root), spec.datasets, spec.split_seed, spec.max_val, spec.nyu_guard, 0)
    out = []
    for s in val:
        if s.meta.get('official_eval'):
            raise DataIntegrityError(f'{s.path} is official_eval and cannot be a development split')
        dom = 'outdoor' if s.name.endswith('outdoor') else ('indoor' if s.name.endswith('indoor') else _domain_of('', s.meta))
        out.append(EvalSet(s.name, 'dev', s.meta['dataset'], s.path.name, s.path, s.meta, np.asarray(s.indices), list(s.scenes), dom, False))
    return out


def test_sets(root: Path) -> List[EvalSet]:
    out = []
    for name, (ds, sp) in TEST_SPLITS.items():
        path = split_dir(root, ds, sp)
        ok, why = split_ready(path)
        if not ok:
            continue
        meta = read_meta(path)
        if not meta.get('official_eval'):
            raise DataIntegrityError(f'{path} is not marked official_eval')
        rows = read_manifest(path)
        scenes = [str(r.get('scene', r.get('index'))) for r in rows]
        out.append(EvalSet(name, 'test', ds, sp, path, meta, np.arange(meta['count']), scenes, _domain_of(scenes[0], meta), True))
    return out


# ---------------------------------------------------------------------------
# Image hashing and leakage checks (pure numpy)
# ---------------------------------------------------------------------------

def dhash(images: np.ndarray) -> np.ndarray:
    """64-bit difference hash of uint8 (N, H, W, 3) images (block means on an 8 x 9 grid): (N,) uint64."""
    n, h, w, _ = images.shape
    g = images.astype(np.float32).mean(-1)
    bh, bw = h // 8, w // 9
    g = g[:, :bh * 8, :bw * 9].reshape(n, 8, bh, 9, bw).mean((2, 4))
    bits = (g[:, :, 1:] > g[:, :, :-1]).reshape(n, 64).astype(np.uint8)
    return np.packbits(bits, axis=1).view('>u8').reshape(n).astype(np.uint64)


def hamming(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distance of uint64 hash arrays: (len(a), len(b)) uint8."""
    x = np.bitwise_xor(a[:, None], b[None, :])
    if hasattr(np, 'bitwise_count'):
        return np.bitwise_count(x).astype(np.uint8)
    table = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)
    return table[x.view(np.uint8).reshape(*x.shape, 8)].sum(-1).astype(np.uint8)


def hash_rows(path: Path, rows: Sequence[int], chunk: int = 256) -> np.ndarray:
    """dHash of the given cache rows, in the order given."""
    rgb = np.load(Path(path) / 'rgb.npy', mmap_mode='r')
    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) == 0:
        return np.zeros(0, np.uint64)
    return np.concatenate([dhash(np.asarray(rgb[rows[i:i + chunk]])) for i in range(0, len(rows), chunk)])


def thumb(path: Path, row: int, size: int = 32) -> np.ndarray:
    """size x size grayscale block-mean thumbnail of one cache row (float32, 0-255)."""
    img = np.asarray(np.load(Path(path) / 'rgb.npy', mmap_mode='r')[int(row)], dtype=np.float32).mean(-1)
    h, w = img.shape
    return img[:h // size * size, :w // size * size].reshape(size, h // size, size, w // size).mean((1, 3))


def confirm_duplicate(a: np.ndarray, b: np.ndarray, tol: float = 1.5) -> bool:
    """Two thumbnails are the same picture when their mean absolute difference is below ``tol`` grey levels. A dHash hit alone is
    NOT enough: structured indoor frames collide, and a false 'duplicate' would block the whole campaign."""
    return bool(np.abs(a - b).mean() < tol)


def near_duplicates(train: np.ndarray, other: np.ndarray, max_dist: int = 2, chunk: int = 512) -> List[Tuple[int, int, int]]:
    """(train_pos, other_pos, distance) of every pair within ``max_dist`` bits (chunked: bounded memory)."""
    out: List[Tuple[int, int, int]] = []
    for i in range(0, len(train), chunk):
        d = hamming(train[i:i + chunk], other)
        ti, oi = np.nonzero(d <= max_dist)
        out += [(int(i + a), int(b), int(d[a, b])) for a, b in zip(ti, oi)]
    return out


def nyu_guard_violations(train_idx: Sequence[int], dev_idx: Sequence[int], guard: int) -> int:
    """Number of training frames whose recording index is within ``guard`` of a development frame (must be 0)."""
    tr, dv = np.asarray(train_idx), np.asarray(dev_idx)
    if len(tr) == 0 or len(dv) == 0 or guard <= 0:
        return 0
    return int(sum(np.min(np.abs(dv - t)) <= guard for t in tr))


def check_leakage(manifest: Dict[str, Any]) -> List[str]:
    """Hard errors (empty list = clean) over a split manifest (see ``build_split_manifest``)."""
    errs: List[str] = []
    train = manifest['train']
    for kind in ('train', 'dev'):
        for name, s in manifest[kind].items():
            if s.get('official'):
                errs.append(f'{kind} split {name} is an official evaluation split')
    for name, d in manifest['dev'].items():
        t = train.get(d['dataset'])
        if t is None:
            continue
        shared = set(t['scenes']) & set(d['scenes'])
        if shared:
            errs.append(f'dev split {name} shares scenes with training ({sorted(shared)[:3]} ...)')
        src = set(t['sources']) & set(d['sources'])
        if src:
            errs.append(f'dev split {name} shares {len(src)} source files with training')
        if d['dataset'] == 'nyu' and manifest.get('nyu_guard_violations'):
            errs.append(f'{manifest["nyu_guard_violations"]} NYU training frames lie inside the guard band of a dev frame')
    for name, d in manifest['test'].items():
        t = train.get(d['dataset'])
        if t is not None and d.get('scene_overlap_checked', True):
            shared = set(t['scenes']) & set(d['scenes'])
            if shared and d['dataset'] != 'nyu':       # NYU test uses different 'block' names from a different index space
                errs.append(f'test split {name} shares scene names with training ({sorted(shared)[:3]})')
    if 'nyu' in train and not manifest.get('nyu_guard_verified', True):
        errs.append('the NYU guard band could not be verified (manifest source names carry no recording index)')
    for pair, hits in manifest.get('exact_duplicates', {}).items():
        if hits:
            errs.append(f'{len(hits)} exact image duplicates between {pair}')
    return errs


def build_split_manifest(root: Path, spec, hash_images: bool = True) -> Dict[str, Any]:
    """Train / dev / test identifiers and counts, plus the leakage evidence. Needs the V2/V3 data code (Lambda)."""
    from ..v3 import data as v3data
    train, val, _, info = v3data.build(Path(root), spec.datasets, spec.split_seed, spec.max_val, spec.nyu_guard, 0)
    man: Dict[str, Any] = {'created': now(), 'spec': {k: getattr(spec, k) for k in ('datasets', 'nyu_guard', 'max_val', 'split_seed')},
                           'train': {}, 'dev': {}, 'test': {}, 'info': info.get('splits')}
    hashes: Dict[str, np.ndarray] = {}
    train_rows: Dict[str, np.ndarray] = {}
    for s in train:
        rows = read_manifest(s.path)
        idx = np.asarray(s.indices)
        man['train'][s.name] = {'dataset': s.name, 'count': int(len(idx)), 'path': str(s.path), 'official': bool(s.meta.get('official_eval')),
                                'scenes': sorted({str(s.scenes[int(r)]) for r in idx}),
                                'sources': sorted(str(rows[int(r)].get('source', r)) for r in idx),
                                'cache_meta_hash': json_hash(s.meta)}
        train_rows[s.name] = idx
        if hash_images:
            hashes[f'train:{s.name}'] = hash_rows(s.path, idx)
    for s in val:
        rows = read_manifest(s.path)
        idx = np.asarray(s.indices)
        man['dev'][s.name] = {'dataset': s.meta['dataset'], 'count': int(len(idx)), 'path': str(s.path), 'official': False,
                              'scenes': sorted({str(s.scenes[int(r)]) for r in idx}),
                              'sources': sorted(str(rows[int(r)].get('source', r)) for r in idx)}
        if hash_images:
            hashes[f'dev:{s.name}'] = hash_rows(s.path, idx)
    for name, es in ((e.name, e) for e in test_sets(Path(root))):
        rows = read_manifest(es.path)
        man['test'][name] = {'dataset': es.dataset, 'count': int(len(es.rows)), 'path': str(es.path), 'official': True,
                             'scenes': sorted(set(es.scenes)), 'sources': sorted(str(r.get('source', i)) for i, r in enumerate(rows))}
        if hash_images:
            hashes[f'test:{name}'] = hash_rows(es.path, es.rows)
    import re
    pat = re.compile(r'(\d+)(?=\.[A-Za-z]+$)')
    if 'nyu' in train_rows:
        def idxs(path, rows):
            m = [pat.search(str(r.get('source', ''))) for r in read_manifest(path)]
            return None if any(x is None for x in m) else np.array([int(x.group(1)) for x in m])
        tr_i = idxs(Path(man['train']['nyu']['path']), None)
        dv = [v for v in val if v.name == 'nyu']
        if tr_i is not None and dv and dv[0].path == Path(man['train']['nyu']['path']):
            dv_i = idxs(dv[0].path, None)
            man['nyu_guard_violations'] = nyu_guard_violations(tr_i[train_rows['nyu']], dv_i[np.asarray(dv[0].indices)], spec.nyu_guard)
            man['nyu_guard_verified'] = True
        else:
            man['nyu_guard_verified'] = False
    dup: Dict[str, List] = {}
    near: Dict[str, int] = {}
    where: Dict[str, Tuple[Path, np.ndarray]] = {f'train:{s.name}': (s.path, np.asarray(s.indices)) for s in train}
    where.update({f'dev:{s.name}': (s.path, np.asarray(s.indices)) for s in val})
    where.update({f'test:{e.name}': (e.path, np.asarray(e.rows)) for e in test_sets(Path(root))})
    for k, h in hashes.items():
        if not k.startswith('train:'):
            continue
        for k2, h2 in hashes.items():
            if k2.startswith('train:') or len(h) == 0 or len(h2) == 0:
                continue
            hits = near_duplicates(h, h2, 2)
            exact = []
            for ti, oi, dist in [x for x in hits if x[2] == 0][:5000]:          # candidates: dHash identical, then confirmed on pixels
                if confirm_duplicate(thumb(where[k][0], where[k][1][ti]), thumb(where[k2][0], where[k2][1][oi])):
                    exact.append((ti, oi, dist))
            dup[f'{k}~{k2}'] = exact
            near[f'{k}~{k2}'] = len(hits)
    man['exact_duplicates'] = {k: v[:20] for k, v in dup.items()}
    man['near_duplicate_counts_le2_bits'] = near
    man['problems'] = check_leakage(man)
    return man


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------

def audit_caches(root: Path, sample: int = 8) -> Dict[str, Any]:
    """Per-cache integrity, units, ranges and calibration. Reads headers and a few images only."""
    rep: Dict[str, Any] = {'root': str(root), 'time': now(), 'caches': {}, 'issues': [], 'notes': []}
    for ds, sp in KNOWN:
        path = split_dir(root, ds, sp)
        ok, why = split_ready(path)
        key = f'{ds}/{sp}'
        if not ok:
            rep['caches'][key] = {'ready': False, 'why': why}
            continue
        meta = read_meta(path)
        rows = read_manifest(path)
        scenes = {str(r.get('scene', r.get('index'))) for r in rows}
        K = intrinsics_for(meta)
        e = {'ready': True, 'count': meta['count'], 'hw': [meta['height'], meta['width']], 'domain': meta['domain'],
             'official_eval': bool(meta.get('official_eval')), 'scenes': len(scenes), 'license': meta.get('license'),
             'source': meta.get('source'), 'depth_units': meta.get('depth_units'), 'range_m': [meta['min_depth'], meta['max_depth']],
             'intrinsics_cache_res': [round(v, 2) for v in K] if K else None, 'intrinsics_quality': quality_for(meta),
             'manifest_sha256': sha256_file(path / 'manifest.jsonl'), 'meta_sha256': sha256_file(path / 'meta.json')}
        depth = np.load(path / 'depth.npy', mmap_mode='r')
        idx = np.unique(np.linspace(0, meta['count'] - 1, min(sample, meta['count'])).astype(int))
        d = np.asarray(depth[idx], dtype=np.float32)
        rgb = np.asarray(np.load(path / 'rgb.npy', mmap_mode='r')[idx])
        v = d[d > 0]
        if not np.isfinite(d).all():
            rep['issues'].append(f'{key}: non-finite depth values')
        if v.size:
            e['sampled_depth_m'] = {'p1': float(np.percentile(v, 1)), 'median': float(np.median(v)), 'p99': float(np.percentile(v, 99)),
                                    'max': float(v.max()), 'valid_fraction': float((d > 0).mean())}
            if np.median(v) > 500 or v.max() > 1000:
                rep['issues'].append(f'{key}: sampled depths look like millimetres/centimetres, not meters')
            if v.min() < meta['min_depth'] * 0.999 or v.max() > meta['max_depth'] * 1.001:
                rep['issues'].append(f'{key}: sampled depth outside the declared range')
        else:
            rep['issues'].append(f'{key}: sampled depth is entirely invalid')
        if (rgb.reshape(len(idx), -1).std(1) < 1).any():
            rep['issues'].append(f'{key}: a sampled RGB image is constant (unwritten?)')
        if ds == 'nyu' and sp == 'test' and (meta['height'], meta['width']) != (480, 640):
            rep['issues'].append(f'nyu/test is {meta["height"]}x{meta["width"]}, the Eigen crop and calibration assume 480x640')
        if not meta.get('official_eval') and (ds, sp) in (('nyu', 'test'), ('diode', 'val_indoor'), ('diode', 'val_outdoor')):
            rep['issues'].append(f'{key}: held-out split is not marked official_eval')
        e['float16_depth_step_at_max_range_m'] = float(np.spacing(np.float16(meta['max_depth'])))
        rep['caches'][key] = e
    rep['notes'].append('Training and development-validation caches are stored at ~384 px short side (V2 prepare); '
                        'official test caches are native (NYU 480x640, DIODE 768x1024).')
    return rep


# ---------------------------------------------------------------------------
# Bounded preparation (download ledger)
# ---------------------------------------------------------------------------

def ledger_path(P: Paths) -> Path:
    return P.state / 'download_ledger.json'


def ledger_total_gb(P: Paths) -> float:
    return sum(e.get('gb', 0.0) for e in (read_json(ledger_path(P), {}) or {}).get('entries', []))


def record_download(P: Paths, what: str, gb: float, **extra: Any) -> None:
    led = read_json(ledger_path(P), {}) or {'entries': []}
    led['entries'].append({'what': what, 'gb': round(float(gb), 3), 'time': now(), **extra})
    write_json(ledger_path(P), led)


def plan_prepare(P: Paths, datasets: Sequence[str], max_download_gb: float, include_diode_train: bool = True,
                 hypersim: bool = True, vkitti2: bool = True) -> Dict[str, Any]:
    """What is missing and what it would cost. Nothing already prepared is ever planned for download."""
    root = P.data
    wanted: List[Tuple[str, str, float]] = []        # (dataset, label, GB), highest priority first
    need = lambda ds, sp: not split_ready(split_dir(root, ds, sp))[0]
    if 'nyu' in datasets and (need('nyu', 'train') or need('nyu', 'test')):
        wanted.append(('nyu', 'NYU Depth V2 (Ultralytics PNG conversion)', DOWNLOAD_ESTIMATE_GB['nyu']))
    if 'diode' in datasets:
        if need('diode', 'val_indoor') or need('diode', 'val_outdoor'):
            wanted.append(('diode', 'DIODE val (held-out evaluation)', DOWNLOAD_ESTIMATE_GB['diode_val']))
        if include_diode_train and need('diode', 'train'):
            wanted.append(('diode_train', 'DIODE train (streamed, never extracted)', DOWNLOAD_ESTIMATE_GB['diode_train']))
    if 'hypersim' in datasets and hypersim and need('hypersim', 'train'):
        wanted.append(('hypersim', 'Hypersim selected frames (HTTP Range)', DOWNLOAD_ESTIMATE_GB['hypersim']))
    if 'vkitti2' in datasets and vkitti2 and need('vkitti2', 'train'):
        wanted.append(('vkitti2', 'Virtual KITTI 2 RGB+depth', DOWNLOAD_ESTIMATE_GB['vkitti2']))
    budget = max_download_gb - ledger_total_gb(P)
    chosen, skipped, total = [], [], 0.0
    for ds, label, gb in wanted:
        if total + gb <= budget:
            chosen.append({'dataset': ds, 'label': label, 'est_gb': gb})
            total += gb
        else:
            skipped.append({'dataset': ds, 'label': label, 'est_gb': gb, 'why': f'would exceed the {max_download_gb:g} GB download cap'})
    return {'budget_gb': max_download_gb, 'already_used_gb': round(ledger_total_gb(P), 2), 'planned_gb': round(total, 2),
            'download': chosen, 'skipped': skipped, 'nothing_to_do': not wanted}


def prepare(P: Paths, datasets: Sequence[str], max_download_gb: float, hypersim_scenes: int = 40, hypersim_frames: int = 50,
            vkitti_stride: int = 5, dry_run: bool = False) -> Dict[str, Any]:
    """Prepare missing caches inside the download budget (V2 preparation code, idempotent and resumable)."""
    plan = plan_prepare(P, datasets, max_download_gb)
    if dry_run or plan['nothing_to_do']:
        return {'plan': plan, 'done': []}
    from ..v2.data import diode, hypersim, nyu, vkitti2    # lazy: needs cv2/h5py (Lambda)
    P.data.mkdir(parents=True, exist_ok=True)
    done, failed = [], {}
    for item in plan['download']:
        ds = item['dataset']
        t0 = time.time()
        try:
            cap = max(0.0, max_download_gb - ledger_total_gb(P))
            from .storage import require_space
            require_space(P.data, int(item['est_gb'] * 2**30))
            if ds == 'nyu':
                nyu.prepare(P.data, max_gb=cap)
            elif ds == 'diode':
                diode.prepare(P.data, include_train=False, max_gb=cap)
            elif ds == 'diode_train':
                diode.prepare(P.data, include_train=True, max_gb=cap)
            elif ds == 'hypersim':
                hypersim.prepare(P.data, hypersim_scenes, hypersim_frames, max_gb=cap)
            elif ds == 'vkitti2':
                vkitti2.prepare(P.data, vkitti_stride, max_gb=cap)
            record_download(P, ds, item['est_gb'], seconds=round(time.time() - t0), note='estimated size of the archives fetched')
            done.append(ds)
        except Exception as error:  # noqa: BLE001  one dataset failing must not stop the others
            failed[ds] = f'{type(error).__name__}: {error}'
            event(P, 'prepare_failed', f'{ds}: {failed[ds]}')
    return {'plan': plan, 'done': done, 'failed': failed}
