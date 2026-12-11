"""V5 phase manifests over V4 caches, added TartanAir data and reserved benchmarks."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import zipfile
from pathlib import Path, PurePosixPath

from ..v4.common import DataIntegrityError, FileLock, read_json, sha256_file, write_json
from .config import DATA, DEV_DOMAINS, HISTORICAL_DOMAINS, NOVEL_DOMAINS, TEACHER, TEACHER_DATA, digest

FINAL_SOURCE = 'Ruicheng/monocular-geometry-evaluation'
FINAL_REVISION = '574610d77c0cc14d911a1ff46ec529ba934c8960'
TARTAN_SOURCE = 'theairlabcmu/tartanair'
TARTAN_REVISION = '242e8c57c8ee611eb1520719f8a79fd3da57fa8b'
FINAL_FILES = {'ibims_final': ('iBims-1.zip', (0.1, 10.)), 'eth3d_final': ('ETH3D.zip', (0.1, 100.))}
TARTAN = {'office': 'indoor', 'neighborhood': 'outdoor'}
CACHE_FILES = ('meta.json', 'manifest.jsonl', 'rgb.npy', 'depth.npy')
TEACHER_SHARDS = 2


def _signature(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _file_entry(path, sha=None):
    sig = _signature(path)
    identity = {'path': str(path.resolve()), 'stat': sig, 'sha256': sha or sha256_file(path)}
    if _signature(path) != sig:
        raise DataIntegrityError(f'{path} changed during verification')
    return identity


def _dataset_archive(paths, repo, revision, name, allowance):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from ..v2.data.common import download

    url = hf_hub_url(repo, name, repo_type='dataset', revision=revision)
    local = paths.data / 'sources' / 'v5' / repo.replace('/', '--') / revision / name
    identity_path = local.with_name(local.name + '.source.json')
    memo = read_json(identity_path)
    if memo and local.is_file() and memo.get('stat') == _signature(local) and memo.get('url') == url:
        return memo, 0
    metadata = get_hf_file_metadata(url)
    if metadata.commit_hash != revision or not metadata.size or not re.fullmatch(r'[a-f0-9]{64}', metadata.etag or ''):
        raise DataIntegrityError(f'{url}: missing pinned revision, size, or LFS SHA-256')
    fetch_bytes = 0 if local.is_file() else metadata.size
    if fetch_bytes > allowance:
        raise RuntimeError(f'{name}: download exceeds the remaining preparation allowance')
    download(url, local, expected_size=metadata.size, max_gb=allowance / 2**30)
    result = _file_entry(local)
    if result['sha256'] != metadata.etag:
        raise DataIntegrityError(f'{local}: archive differs from upstream SHA-256')
    result.update(url=url, repo=repo, revision=revision)
    write_json(identity_path, result)
    return result, fetch_bytes


def prepare_shared_data(paths, allowance):
    from ..v4.datasets import ledger_total_gb, prepare, split_ready

    required = {'nyu': ('train', 'test'), 'diode': ('train', 'val_indoor', 'val_outdoor'),
                'hypersim': ('train',), 'vkitti2': ('train',)}
    missing = [ds for ds, parts in required.items() if any(not split_ready(paths.data / ds / p)[0] for p in parts)]
    if not missing:
        return
    lock = FileLock(paths.runs / '_v4' / 'prepare-datasets.lock')
    if not lock.acquire():
        raise RuntimeError('shared V4/V5 dataset preparation is already running')
    try:
        for ds in missing:
            base = paths.data / ds
            for path in base.iterdir() if base.exists() else []:
                if path.is_dir() and '.tmp-' not in path.name and '.invalid-' not in path.name and not split_ready(path)[0]:
                    raise DataIntegrityError(f'existing incomplete shared cache requires inspection: {path}')
        report = prepare(paths, missing, allowance / 2**30 + ledger_total_gb(paths))
        absent = [f'{ds}/{p}' for ds in missing for p in required[ds] if not split_ready(paths.data / ds / p)[0]]
        if absent:
            raise RuntimeError(f'missing required dataset caches {absent}: {report}')
    finally:
        lock.release()


def _tartan_rows(archive, modality):
    result = {}
    pattern = re.compile(r'^(\d+)_(left|left_depth|depth_left)\.(png|npy)$')
    for filename in archive.namelist():
        path = PurePosixPath(filename)
        item = pattern.fullmatch(path.name)
        if item is None or path.parent.name != modality:
            continue
        trajectory = next((x for x in reversed(path.parts[:-2]) if re.fullmatch(r'P\d+', x)), None)
        if trajectory is None:
            raise DataIntegrityError(f'TartanAir archive has no trajectory in {filename}')
        key = (trajectory, int(item.group(1)))
        if key in result:
            raise DataIntegrityError(f'TartanAir archive has multiple {modality} entries for {key}')
        result[key] = filename
    return result


def prepare_tartan(paths, allowance):
    import cv2
    import numpy as np
    from ..v2.data.common import DatasetInfo, validate_split, write_split
    from ..v4.storage import require_space

    root = paths.state / 'data'
    destination = root / 'tartanair/train'
    existing = read_json(root / 'tartanair_sources.json')
    if destination.is_dir():
        ready, reason = validate_split(destination, quick=True)
        if not ready or not existing:
            raise DataIntegrityError(f'{destination}: invalid prepared TartanAir cache: {reason}')
        return existing, 0
    archives = {}
    charged = 0
    for scene in TARTAN:
        archives[scene] = {}
        for modality in ('image_left', 'depth_left'):
            name = f'{scene}/Easy/{modality}.zip'
            entry, used = _dataset_archive(paths, TARTAN_SOURCE, TARTAN_REVISION, name, allowance - charged)
            archives[scene][modality] = entry
            charged += used
    selections = []
    for scene, sources in archives.items():
        with zipfile.ZipFile(sources['image_left']['path']) as rgb, zipfile.ZipFile(sources['depth_left']['path']) as depth:
            rgb_rows, depth_rows = _tartan_rows(rgb, 'image_left'), _tartan_rows(depth, 'depth_left')
            if not rgb_rows or set(rgb_rows) != set(depth_rows):
                raise DataIntegrityError(f'TartanAir {scene}: RGB and depth frame manifests differ')
            # Sample every fifth frame, then cap each environment uniformly.
            keys = [key for key in sorted(rgb_rows) if key[1] % 5 == 0]
            if len(keys) > 1800:
                keys = [keys[i] for i in np.linspace(0, len(keys) - 1, 1800, dtype=int)]
            if not keys:
                raise DataIntegrityError(f'TartanAir {scene}: no sampled rows')
            selections.append((scene, [(key, rgb_rows[key], depth_rows[key]) for key in keys]))

    def images():
        for scene, rows in selections:
            with zipfile.ZipFile(archives[scene]['image_left']['path']) as rgb, zipfile.ZipFile(archives[scene]['depth_left']['path']) as depth:
                for (trajectory, frame), color_name, depth_name in rows:
                    bgr = cv2.imdecode(np.frombuffer(rgb.read(color_name), dtype=np.uint8), cv2.IMREAD_COLOR)
                    d = np.load(io.BytesIO(depth.read(depth_name)), allow_pickle=False).astype(np.float32)
                    if bgr is None or bgr.shape != (480, 640, 3) or d.shape != (480, 640):
                        raise DataIntegrityError(f'TartanAir {scene} {trajectory}/{frame}: unexpected frame dimensions')
                    valid = np.isfinite(d) & (d >= .1) & (d <= 80.)
                    yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), np.where(valid, d, 0), valid, {
                        'source': f'{scene}/Easy/{trajectory}/{frame}', 'scene': scene, 'trajectory': trajectory, 'domain': TARTAN[scene]}

    count = sum(len(rows) for _, rows in selections)
    require_space(paths.state, count * 384 * 512 * 5)
    write_json(root / 'tartanair_sources.json', archives)  # provenance before publishing the cache
    info = DatasetInfo('tartanair', 'mixed', .1, 80., f'https://huggingface.co/datasets/{TARTAN_SOURCE}', 'BSD-3-Clause (release card)')
    write_split(root, info, 'train', (384, 512), images(), count)
    return archives, charged


def _zip_records(path):
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        indices = sorted(x for x in names if PurePosixPath(x).name == '.index.txt' and not x.startswith('__MACOSX/'))
        if len(indices) != 1:
            raise DataIntegrityError(f'{path}: expected one official .index.txt')
        parent = PurePosixPath(indices[0]).parent
        rows = []
        for line in archive.read(indices[0]).decode('utf-8-sig').splitlines():
            if not line.strip():
                continue
            raw = PurePosixPath(line.strip())
            if raw.is_absolute() or '..' in raw.parts:
                raise DataIntegrityError(f'{path}: unsafe archive index entry {line!r}')
            root = parent / raw
            if str(root / 'image.jpg') not in names and str(raw / 'image.jpg') in names:
                root = raw
            files = [str(root / f) for f in ('image.jpg', 'depth.png', 'meta.json')]
            if not set(files).issubset(names):
                raise DataIntegrityError(f'{path}: missing official indexed image/depth/meta files for {line!r}')
            meta = json.loads(archive.read(files[2]))
            # Archive keeps the official normalized pinhole matrix. Pixels are computed from decoded dimensions.
            k = meta.get('intrinsics')
            if k is not None and (len(k) != 3 or any(len(row) != 3 for row in k)):
                raise DataIntegrityError(f'{path}: unsupported calibration in {root}')
            relative = root.relative_to(parent) if root.is_relative_to(parent) else raw
            # ETH3D scene is usually the first path component. Group conservatively if only opaque IDs exist.
            scene = meta.get('scene') or meta.get('scene_name') or (relative.parts[0] if len(relative.parts) > 1 else 'single_scene')
            rows.append({'source': str(relative), 'scene': str(scene), 'files': files[:2], 'normalized_k': k})
    if not rows or len({r['source'] for r in rows}) != len(rows):
        raise DataIntegrityError(f'{path}: empty or duplicate official entries')
    return rows


def prepare_final_data(paths, allowance):
    final, charged = {}, 0
    for name, (archive, depth_range) in FINAL_FILES.items():
        entry, cost = _dataset_archive(paths, FINAL_SOURCE, FINAL_REVISION, archive, allowance - charged)
        final[name] = {'archive': entry, 'rows': _zip_records(entry['path']), 'depth_range': depth_range,
                       'depth_convention': 'MoGe archive log-coded planar metric z; 0/65535 invalid',
                       'previously_used_for_decisions': False}
        charged += cost
    return final, charged


def _splits(paths):
    import numpy as np
    from ..v3 import data as v3
    from ..v2.data.dataset import Split, _load

    t, v, _, info = v3.build(paths.data, TEACHER_DATA.datasets, DATA.split_seed, DATA.max_val, DATA.nyu_guard)
    tartan_path = paths.state / 'data' / 'tartanair' / 'train'
    meta, scenes, domains = _load(tartan_path)
    if meta.get('official_eval') or set(domains.tolist()) != set(TARTAN.values()):
        raise DataIntegrityError('TartanAir training data must contain both planned environments')
    tartan = Split('tartanair', tartan_path, meta, scenes, np.arange(meta['count']), domains)
    # Trajectories through one synthetic environment share geometry. Keep both chosen
    # environments entirely on the training side instead of calling those trajectories held out.
    return t + [tartan], v, {**info['splits'], 'tartanair': {'train': len(domains), 'environments': dict(TARTAN)}}


def _verify_no_overlap(groups):
    """Exact RGB identities and per-dataset scene IDs across campaign roles."""
    seen_scene, seen_image = {}, {}
    for role, records in groups.items():
        for entry in records:
            namespace = entry['dataset']
            # NYU's published test recordings are independent of synthetic 25-frame train block IDs.
            if namespace == 'nyu' and entry['split'] == 'test':
                namespace = 'nyu-official-test'
            for scene in entry['scenes']:
                key = (namespace, scene)
                prior = seen_scene.setdefault(key, role)
                if prior != role:
                    raise DataIntegrityError(f'{key}: scene overlap between {prior} and {role}')
            for row, sha in zip(entry['rows'], entry['rgb_sha256']):
                prior = seen_image.setdefault(sha, role)
                if prior != role:
                    raise DataIntegrityError(f'{namespace} row {row}: same RGB in {prior} and {role}')


def freeze(paths, final, tartan_sources, preparation):
    import cv2
    import numpy as np
    from ..v4 import datasets as v4_data, teacher
    from ..v2.data.common import validate_split
    from ..v3 import data as v3

    train, dev, summary = _splits(paths)
    historical = v4_data.test_sets(paths.data)
    if {s.name for s in historical} != set(HISTORICAL_DOMAINS):
        raise DataIntegrityError('the complete historical NYU/DIODE benchmarks are required')
    old_train = [x for x in train if x.name != 'tartanair']
    old_dev = [x for x in dev if x.meta['dataset'] != 'tartanair']
    teacher_rows = teacher.training_subsets(old_train, old_dev, TEACHER_DATA)
    if 'nyu' not in summary or 'note' in summary['nyu'].get('guard_band', {}):
        raise DataIntegrityError('could not verify the NYU chronological guard band')
    expected = teacher.expected_shards(paths, TEACHER, old_train, old_dev, TEACHER_DATA, TEACHER_SHARDS)
    allocation = teacher.allocate({s.name: len(s.indices) for s in train}, v3.parse_weights(DATA.datasets),
                                  DATA.max_cache_images)
    teacher_sources = {}
    for name, shards in expected.items():
        teacher_sources[name] = {}
        for shard, identity in shards.items():
            old = paths.runs / '_v4' / 'teacher_cache' / TEACHER / name / shard
            dest = paths.teacher_cache / TEACHER / name / shard
            selected = dest
            if (old / 'COMPLETE').is_file():
                try:
                    teacher.verify_shard(old, identity)
                except DataIntegrityError as error:
                    print(f'Preserving incompatible V4 teacher shard {name}/{shard}: {error}', flush=True)
                else:
                    selected = old
            if (selected / 'COMPLETE').is_file() and selected == dest:
                teacher.verify_shard(selected, identity)
            teacher_sources[name][shard] = {'path': str(selected), 'identity': identity}
    cache, fingerprints = {}, {}

    def image_ids(imgs, name):
        sums, mini = [], []
        for image in imgs:
            sums.append(hashlib.sha256(image.tobytes()).hexdigest())
            mini.append(cv2.resize(image, (36, 32), interpolation=cv2.INTER_AREA))
        thumbnails = np.asarray(mini)
        fingerprints[name] = (v4_data.dhash(thumbnails), thumbnails)
        return sums
    def record(split, rows, role):
        path = split.path.resolve()
        dataset = split.meta['dataset']
        if role != 'historical' and split.meta.get('official_eval'):
            raise DataIntegrityError(f'{path}: official data appeared in {role}')
        if path not in cache:
            ok, reason = validate_split(path, quick=False)
            if not ok:
                raise DataIntegrityError(f'{path}: {reason}')
            cache[path] = {name: _file_entry(path / name) for name in CACHE_FILES}
        rgb, _ = split.open()
        manifest = v4_data.read_manifest(path)
        idx = list(map(int, rows))
        domain = [str(split.domain_of(row)) if hasattr(split, 'domain_of') else split.domain for row in idx]
        depth_conventions = {'nyu': 'planar meters from NYU millimeter PNG conversion',
                             'diode': 'official DIODE reprojection depth in meters with supplied validity mask',
                             'hypersim': 'V4 Euclidean-to-planar conversion with nominal camera (approximate)',
                             'vkitti2': 'planar meters from Virtual KITTI 2 centimeter PNG',
                             'tartanair': 'official left-camera planar meters, sky/far depth excluded above 80m'}
        return {'name': split.name, 'dataset': dataset, 'split': path.name, 'path': str(path), 'rows': idx,
                'scenes': sorted({split.scenes[row] for row in idx}), 'domains': {d: domain.count(d) for d in sorted(set(domain))},
                'image_ids': [str(manifest[row].get('source', row)) for row in idx],
                'rgb_sha256': image_ids((rgb[row] for row in idx), (role, split.name)),
                'depth_convention': depth_conventions[dataset], 'depth_range': split.depth_range if role == 'historical' else
                [split.meta['min_depth'], split.meta['max_depth']], 'files': cache[path], 'role': role}

    # Union old teacher rows with a larger deterministic domain-aware subset.
    entries = {'train': [], 'dev': [], 'historical': [], 'final': []}
    for split in train:
        keep = set(map(int, teacher_rows.get(split.name, [])))
        for domain in sorted({split.domain_of(int(row)) for row in split.indices}):
            rows = [int(row) for row in split.indices if split.domain_of(int(row)) == domain]
            per_domain = math.ceil(allocation[split.name] * len(rows) / len(split.indices))
            keep.update(teacher.select_rows(np.asarray(rows), per_domain).tolist())
        entries['train'].append(record(split, sorted(keep), 'train'))
    entries['dev'] = [record(s, s.indices, 'dev') for s in dev]
    if not set(DEV_DOMAINS).issubset(s['name'] for s in entries['dev']):
        raise DataIntegrityError(f'development data misses designated domains: {[s["name"] for s in entries["dev"]]}')
    entries['historical'] = [record(s, s.rows, 'historical') for s in historical]
    for name, entry in final.items():
        with zipfile.ZipFile(entry['archive']['path']) as archive:
            from moge.utils.io import read_image
            hashes = image_ids((read_image(io.BytesIO(archive.read(item['files'][0]))) for item in entry['rows']), ('final', name))
        entries['final'].append({'name': name, 'dataset': name, 'path': entry['archive']['path'], 'split': 'reserved',
                                 'rows': list(range(len(entry['rows']))), 'image_ids': [r['source'] for r in entry['rows']],
                                 'scenes': sorted({r['scene'] for r in entry['rows']}), 'rgb_sha256': hashes,
                                 'depth_range': entry['depth_range'], 'depth_convention': entry['depth_convention']})
    _verify_no_overlap(entries)
    near_counts = {}
    for role, sources in entries.items():
        if role != 'train':
            continue
        for first in sources:
            h_first, thumbs_first = fingerprints[(role, first['name'])]
            for target_role in ('dev', 'historical', 'final'):
                for second in entries[target_role]:
                    h_second, thumbs_second = fingerprints[(target_role, second['name'])]
                    hits = v4_data.near_duplicates(h_first, h_second, max_dist=2)
                    key = f'{first["name"]} train vs {second["name"]} {target_role}'
                    near_counts[key] = len(hits)
                    for i, j, bits in hits:
                        # A perceptual hash match alone is weak evidence. Check RGB thumbnails at a common resolution.
                        if bits == 0 and v4_data.confirm_duplicate(thumbs_first[i].astype(np.float32),
                                                                   thumbs_second[j].astype(np.float32), tol=.75):
                            raise DataIntegrityError(f'{key}: near-identical RGB rows {first["rows"][i]} and {second["rows"][j]}')
    frozen = {'schema': 1, 'splits': entries, 'teacher': teacher_sources, 'final': final, 'tartanair_sources': tartan_sources,
              'selection_domains': list(DEV_DOMAINS), 'novel_domains': list(NOVEL_DOMAINS),
              'train_weights': v3.parse_weights(DATA.datasets), 'summary': summary, 'preparation': preparation,
              'pretraining_overlap': {
                  'MoGe-2': {'source': 'https://arxiv.org/html/2507.02546v1', 'known_intersection': ['Hypersim'],
                             'exact_scene_overlap': 'not established from the public training table'},
                  'MoGe-3': {'source': 'https://arxiv.org/abs/2607.17967', 'risk': 'initialized from MoGe-2; inherited overlap'},
                  'UniDepthV2': {'source': 'https://arxiv.org/html/2502.20110v1', 'known_intersection': ['TartanAir'],
                                 'exact_scene_overlap': 'not established from the public training list'},
                  'DA3 and Metric3D': {'risk': 'pretraining and adaptation frame identities are not fully available'},
                  'scope': 'NYU and DIODE previously informed project decisions. External sets are unused by V5 training and selection. '
                           'Pretraining contamination of the external sets cannot be ruled out.'},
              'near_duplicate_hash_candidates': near_counts,
              'leakage_policy': 'Separate dataset-scene and exact decoded RGB identities across roles, official cache exclusion, NYU guard band, '
                                'and V4 perceptual-hash checks with conservative RGB verification. Near duplicates under larger image transforms '
                                'and overlapping unlabeled upstream corpora cannot be ruled out.'}
    # Normalize tuples before freezing to make runtime identity comparisons identical.
    frozen = json.loads(json.dumps(frozen, allow_nan=False))
    manifest = {'digest': digest(frozen), 'manifest': frozen}
    write_json(paths.frozen_data, manifest)
    return manifest


def load_frozen(paths, expected_digest=None):
    entry = read_json(paths.frozen_data)
    if not entry or digest(entry['manifest']) != entry['digest'] or (expected_digest and expected_digest != entry['digest']):
        raise DataIntegrityError('V5 frozen data manifest missing or changed')
    data = entry['manifest']
    seen = set()
    for rows in data['splits'].values():
        for split in rows:
            for file in split.get('files', {}).values():
                if file['path'] not in seen and _signature(Path(file['path'])) != file['stat']:
                    raise DataIntegrityError(f'frozen dataset file changed: {file["path"]}')
                seen.add(file['path'])
    for item in data['final'].values():
        file = item['archive']
        if _signature(Path(file['path'])) != file['stat']:
            raise DataIntegrityError(f'frozen final archive changed: {file["path"]}')
    return data


def _load_split(record):
    import numpy as np
    from ..v2.data import dataset

    path = Path(record['path'])
    meta, scenes, domains = dataset._load(path)
    return dataset.Split(record['name'], path, meta, scenes, np.asarray(record['rows'], np.int64), domains)


def training_splits(frozen):
    return [_load_split(r) for r in frozen['splits']['train']]


def eval_sets(paths, frozen, role):
    import numpy as np
    from ..v4.datasets import EvalSet

    if role == 'final':
        return [ArchiveSet(s, frozen['final'][s['name']]) for s in frozen['splits'][role]]
    result = []
    for r in frozen['splits'][role]:
        split = _load_split(r)
        domain = split.domain_of(int(split.indices[0]))
        eset = EvalSet(split.name, 'dev' if role == 'dev' else 'test', r['dataset'], r['split'],
                       split.path, split.meta, np.asarray(r['rows'], np.int64), split.scenes, domain, role != 'dev')
        result.append(eset)
    return result


def _archive_camera(k, h, w):
    """Convert a supported normalized camera to the evaluation pixel convention."""
    if k is None or not all(math.isfinite(value) for row in k for value in row):
        return None
    if max(abs(k[0][1]), abs(k[1][0]), abs(k[2][0]), abs(k[2][1]), abs(k[2][2] - 1)) > 1e-6:
        return None
    fx, fy, cx, cy = float(k[0][0] * w), float(k[1][1] * h), float(k[0][2] * w - .5), float(k[1][2] * h - .5)
    if all(map(math.isfinite, (fx, fy, cx, cy))) and fx > 0 and fy > 0 and 0 <= cx <= w and 0 <= cy <= h:
        return fx, fy, cx, cy
    return None


class ArchiveSet:
    """MoGe publisher's benchmark format, streamed at original pixel resolution."""
    def __init__(self, record, info):
        self.name = self.score_key = record['name']
        self.depth_range = tuple(record['depth_range'])
        self.kind, self.eigen_crop = 'final', False
        self.path = Path(record['path'])
        self.rows = record['rows']
        self.info = info
        self.scenes = [r['scene'] for r in info['rows']]
        self._identity = {'name': self.name, 'archive_sha256': info['archive']['sha256'],
                          'rows_hash': digest(record['image_ids']), 'count': len(self.rows)}

    def identity(self):
        return self._identity

    def sample(self, row, archive):
        from moge.utils.io import read_depth, read_image

        info = self.info['rows'][row]
        color, depth = info['files']
        rgb = read_image(io.BytesIO(archive.read(color)))
        d = read_depth(io.BytesIO(archive.read(depth)))
        if d.shape != rgb.shape[:2]:
            raise DataIntegrityError(f'{self.name}/{info["source"]}: RGB/GT shapes differ')
        # The RGB and GT still support unknown-camera scoring. Known-camera
        # scoring and depth-derived normals require representable calibration.
        return rgb, d, _archive_camera(info['normalized_k'], *d.shape)


def teacher_complete(paths, data):
    return all((Path(shard['path']) / 'COMPLETE').is_file() for splits in data['teacher'].values() for shard in splits.values())


def _teacher_view(paths, data):
    """Use the V4 reader against a V5 directory of immutable shard references."""
    root = paths.teacher_cache / 'verified'
    expected = {}
    for name, shards in data['teacher'].items():
        expected[name] = {}
        for shard, entry in shards.items():
            link = root / TEACHER / name / shard
            target = Path(entry['path']).resolve()
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                link.symlink_to(target, target_is_directory=True)
            except FileExistsError:
                if not link.is_symlink() or link.resolve() != target:
                    raise DataIntegrityError(f'{link}: frozen teacher source changed')
            expected[name][shard] = entry['identity']
    return root, expected


def open_teacher(paths, data):
    from ..v4.teacher import TeacherReader
    root, expected = _teacher_view(paths, data)
    return TeacherReader(root, TEACHER, list(expected), expected)


def train_dataset(paths, frozen, teacher, crop):
    import numpy as np
    from ..v4.integrity import augmentation_seed
    from ..v4.student_data import StudentTrainDataset
    from ..v2.camera import scale

    class ExpandedDataset(StudentTrainDataset):
        def __getitem__(self, index):
            out = super().__getitem__(index)
            i, seed, epoch, draw = index if isinstance(index, tuple) else (index, 0, 0, index)
            split_id, row = self.locate(i)
            split = self.splits[split_id]
            out['training_index'] = i
            out['teacher_available'] = False
            out.pop('teacher_normal')
            if teacher is None or row not in teacher.index.get(split.name, {}):
                return out
            rgb, _ = self._arrays[split_id]
            teacher_depth, _ = teacher.get(split.name, row, rgb[row])
            rng = np.random.default_rng(augmentation_seed(seed, epoch, draw, i))
            h, w = teacher_depth.shape
            ch, cw = self.crop
            padded_h, padded_w = max(h, ch), max(w, cw)
            y, x = int(rng.integers(0, padded_h - ch + 1)), int(rng.integers(0, padded_w - cw + 1))
            if (padded_h, padded_w) != (h, w):
                teacher_depth = np.pad(teacher_depth, ((0, padded_h - h), (0, padded_w - w)))
            teacher_depth = teacher_depth[y:y + ch, x:x + cw]
            if self.flip and rng.random() < .5:
                teacher_depth = teacher_depth[:, ::-1]
            out['teacher'].copy_(out['teacher'].new_tensor(np.ascontiguousarray(teacher_depth)))
            out['teacher_available'] = bool((teacher_depth > 0).any())
            return out

    splits = training_splits(frozen)
    ds = ExpandedDataset(splits, crop, None, DATA.flip)
    for i, split in enumerate(splits):
        if split.name == 'tartanair':
            ds.intrinsics[i] = scale((320., 320., 320., 240.), split.meta['width'] / 640, split.meta['height'] / 480)
            ds.calibration_quality[i] = 'exact'
    weights = [frozen['train_weights'][s.name] for s in splits]
    coverage = {r['name']: r['domains'] for r in frozen['splits']['train']}
    return ds, weights, {'unique_rows': coverage, 'dataset_draw_weights': frozen['train_weights'], 'balance_domains_within_dataset': True}
