"""VOD-E038 data: plan -> fetch -> index -> check (VOD-PREREG Amendment 38 items 4 and 7, Amendment 39 items 3 and 4, G38b).

  python -m research_reset.hyb_gpu.data plan  --root R --accept-licences     once, before any shard starts
  python -m research_reset.hyb_gpu.data fetch --root R --accept-licences --shard i/n     resumable; exit 0 all done, 1 some groups failed, 3 stopped
  python -m research_reset.hyb_gpu.data index --root R
  python -m research_reset.hyb_gpu.data check --root R                       G38b; exit 1 on failure

Under R: plan.json, raw/ (deleted per group), prepared/<Dataset>/<group>/<frame>/ (training only), holdout/<Dataset>/<group>/<frame>/,
state/, holdout.txt (paths relative to R/holdout), data_config.json, failures.jsonl, provenance.jsonl, download_state.json.
Readers are those of research_reset/prep; the listing they see is filtered first, so an excluded group cannot be picked, and fetch() refuses one."""
from __future__ import annotations

import argparse
import collections
import contextlib
import fcntl
import importlib
import json
import os
import re
import shutil
import signal
import socket
import time
import traceback
from pathlib import Path

import numpy as np

from research_reset.hyb_gpu import config
from research_reset.prep import common as C
from research_reset.prep import net
from research_reset.prep.arkit import ARKitScenes
from research_reset.prep.av2 import BUCKET, RING, Argoverse2
from research_reset.prep.taskonomy import BASE as TASKONOMY_URL
from research_reset.prep.taskonomy import Taskonomy
from research_reset.vodepth import cohort

FAMILIES = ('ARKitScenes', 'Argoverse2', 'Taskonomy')
INDEX = '.index.e038.txt'
CAP_GB = 80.0
MIN_COVERAGE = 0.8
AREA_RANGE = [200000, 500000]
AV2_MIN_VALID = 0.001       # one raw LiDAR sweep covers 0.5 % of the image: the loader's default 0.01 redraws ordinary views
# Amendment 38 item 4.  Training ARKitScenes: every remaining visit.
POLICY = {
    'holdout_groups': {'ARKitScenes': 80, 'Argoverse2': 80, 'Taskonomy': 32}, 'holdout_frames': 4,
    'train_groups': {'ARKitScenes': None, 'Argoverse2': 150, 'Taskonomy': 90},
    'arkit_videos': 2, 'arkit_frames': 12, 'av2_sweeps': 6, 'taskonomy_frames': 80, 'taskonomy_max_rgb': 3.0e9,
}
LISTINGS = ('arkitscenes/metadata.csv', 'av2/logs.json', 'taskonomy/links.txt')


def allowed(dataset, group, video=None) -> bool:
    """Item 4 rule for one group.  An ARKitScenes group without its video id is refused (the rule needs both)."""
    if dataset not in FAMILIES or not group or (dataset == 'ARKitScenes' and not video):
        return False
    return cohort.bucket_of(dataset, group) <= 79 and cohort.firewall(dataset, group, {'video': video}) is None


# ---------------------------------------------------------------- downloads
class SharedStore(net.Store):
    """prep Store whose byte budget is one file shared by all shards."""

    def __init__(self, root, cap_bytes):
        super().__init__(root, cap_bytes)
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        # Only Argoverse2._ls calls the session directly, without Store._get's retries. Retries on top of those of _get
        # would make every group of an unreachable server take minutes, so nothing else gets them.
        self.session.mount(BUCKET + '?', HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504))))

    def charge(self, n):
        with open(self.root / 'download.lock', 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.state_path.exists():
                self.state = json.loads(self.state_path.read_text())
            super().charge(n)


def _guard(group):
    if not allowed(group.dataset, group.scene, group.info.get('video')):
        raise PermissionError(f'{group.dataset}/{group.scene}: excluded by Amendment 38 item 4')


class E038ARKit(ARKitScenes):
    def _meta(self):
        return [r for r in super()._meta() if r['fold'] == 'Training' and allowed(self.name, r['visit_id'], r['video_id'])]

    def fetch(self, group):
        _guard(group)
        super().fetch(group)


class E038AV2(Argoverse2):
    def _ls(self, prefix, delim='/'):
        self.store.charge(500_000)          # listings bypass the Store; bounded estimate as in vodepth/assets.py
        return super()._ls(prefix, delim)

    def _logs(self):
        return [(s, log) for s, log in super()._logs() if s == 'train' and allowed(self.name, log)]

    def fetch(self, group):
        _guard(group)
        super().fetch(group)


class E038Taskonomy(Taskonomy):
    def _index(self):
        names = super()._index()
        md5 = self.raw / 'taskonomy' / 'md5sum.txt'
        if not md5.exists():                # prep fetches it only together with links.txt
            self.store.get_file(TASKONOMY_URL + 'md5sum.txt', md5, note='taskonomy md5 list')
        return [b for b in names if allowed(self.name, b)]

    def size(self, building, domain) -> int:
        """Archive size, cached on disk so that an interrupted plan does not ask again."""
        path = self.raw / 'taskonomy' / 'sizes.json'
        cache = json.loads(path.read_text()) if path.exists() else {}
        key = f'{building}_{domain}'
        if key not in cache:
            n = self.store.size_of(f'{TASKONOMY_URL}{key}.tar')
            if n <= 0:
                raise IOError(f'{key}: no size reported')
            cache[key] = n
            _write_json(path, cache)
        return cache[key]

    def fetch(self, group):
        _guard(group)
        super().fetch(group)


READERS = {'ARKitScenes': E038ARKit, 'Argoverse2': E038AV2, 'Taskonomy': E038Taskonomy}


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def require_licences(root, accept: bool) -> None:
    """Records the owner's acceptance (same file as deploy/prepare_data.sh accept) or refuses."""
    path = Path(root) / 'LICENCES_ACCEPTED.json'
    if accept:
        if not path.exists():
            _write_json(path, {'accepted_by_owner_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'datasets': list(FAMILIES), 'host': socket.gethostname()})
    elif not path.exists() or not set(FAMILIES) <= set(json.loads(path.read_text()).get('datasets', [])):
        raise PermissionError((config.REPO / 'research_reset/deploy/licences.txt').read_text() + '\nNothing is fetched until the owner passes --accept-licences.')


def check_deps() -> None:
    """Fail before the first download, not at the first conversion."""
    missing = []
    for m in ('requests', 'pandas', 'pyarrow', 'PIL', 'cv2', 'typing_extensions'):
        try:
            importlib.import_module(m)
        except ImportError:
            missing.append(m)
    if missing:
        raise RuntimeError(f'missing Python packages for data preparation: {missing}')


# ---------------------------------------------------------------- plan
def _native_rows(native_dir, role):
    return [r for r in map(json.loads, (Path(native_dir or config.NATIVE) / 'frames.jsonl').read_text().splitlines()) if r['role'] == role]


def _estimate(ds, info) -> float:
    if ds == 'ARKitScenes':
        return 2.9e6 * info['per_group']
    if ds == 'Argoverse2':
        return 1.0e6 * info['sweeps'] + 0.33e6 * info['sweeps'] * len(info['cams']) + 0.5e6 * (len(info['cams']) + 1)
    s = info['sizes']                       # prep's prefix rule: 2 sqrt(need * rgb * depth), views from the rgb size
    need = min(1.0, 2 * info['per_group'] / (s['rgb'] / cohort.EST['Taskonomy']['view']))
    a = min(1.0, (need * s['rgb'] / s['depth_zbuffer']) ** 0.5)
    return a * s['depth_zbuffer'] + min(1.0, need / a) * s['rgb'] + s['point_info']


def plan(out_json, root=None, native_dir=None, accept_licences=False, store=None, policy=None) -> dict:
    """Pick groups once (holdout first) and write the plan; an existing plan is returned unchanged."""
    out_json, policy = Path(out_json), policy or POLICY
    root = Path(root or out_json.parent)
    if out_json.exists():
        old = json.loads(out_json.read_text())
        if old['policy'] != json.loads(json.dumps(policy)):
            raise RuntimeError(f'{out_json} was made with another policy')
        return old
    require_licences(root, accept_licences)
    check_deps()
    store = store or SharedStore(root, CAP_GB * 1e9)
    readers = {n: c(store, root / 'raw') for n, c in READERS.items()}
    build = collections.defaultdict(set)
    for r in _native_rows(native_dir, 'train'):
        build[r['dataset']].add(str(r['group']))
    if set(build) != set(FAMILIES):
        raise RuntimeError(f'build frames cover only {sorted(build)}')

    videos = collections.defaultdict(list)
    for r in readers['ARKitScenes']._meta():
        videos[r['visit_id']].append(r)
    groups_of = {'ARKitScenes': sorted(videos), 'Argoverse2': sorted(log for _, log in readers['Argoverse2']._logs()), 'Taskonomy': readers['Taskonomy']._index()}
    tk, skipped = readers['Taskonomy'], []

    def infos(ds, g, role):
        """Fetch descriptions of one group; [] = unusable, take the next candidate."""
        hold = role == 'holdout'
        if ds == 'ARKitScenes':
            vids = net.deterministic_pick(videos[g], lambda r: r['video_id'], 1 if hold else policy['arkit_videos'], 'e038video')
            n = policy['holdout_frames'] if hold else policy['arkit_frames']
            return [{'video': r['video_id'], 'fold': r['fold'], 'sky': r['sky_direction'], 'per_group': n} for r in vids]
        if ds == 'Argoverse2':
            if hold:                        # one sweep, the four cameras of dev_select
                return [{'split': 'train', 'sweeps': 1, 'cams': list(cohort.AV2_CAMERAS)[:policy['holdout_frames']]}]
            return [{'split': 'train', 'sweeps': policy['av2_sweeps'], 'cams': list(RING)}]
        try:
            rgb = tk.size(g, 'rgb')
            if not hold and rgb > policy['taskonomy_max_rgb']:
                skipped.append([ds, g, f'rgb tar {rgb} B'])
                return []
            sizes = {'rgb': rgb, **{d: tk.size(g, d) for d in ('depth_zbuffer', 'point_info')}}
        except OSError as e:                # Store._get turns its 403/404 into a plain IOError after its retries
            if not re.search(r'HTTP 40[34]', str(e)):
                raise                       # a network fault: run plan again, known sizes are kept
            skipped.append([ds, g, str(e)])
            return []
        return [{'sizes': sizes, 'per_group': policy['holdout_frames'] if hold else policy['taskonomy_frames']}]

    entries, taken = [], {ds: set() for ds in FAMILIES}
    for role, salt in (('holdout', 'e038hold'), ('train', 'e038train')):
        for ds in FAMILIES:
            banned = taken[ds] | (build[ds] if role == 'holdout' else set())
            cand = [g for g in groups_of[ds] if g not in banned]
            want = policy[f'{role}_groups'][ds]
            got = 0
            for g in net.deterministic_pick(cand, lambda x: f'{ds}:{x}', len(cand), salt):
                if want is not None and got >= want:
                    break
                found = infos(ds, g, role)
                if found:
                    got += 1
                    taken[ds].add(g)
                    entries += [{'role': role, 'dataset': ds, 'scene': g, 'info': i} for i in found]
    # Training groups are mixed over the datasets, so that shards are even and a run cut short by the cap is short everywhere.
    entries = [e for e in entries if e['role'] == 'holdout'] + net.deterministic_pick(
        [e for e in entries if e['role'] == 'train'], lambda e: f"{e['dataset']}:{e['scene']}:{e['info'].get('video')}", len(entries), 'e038order')
    est = sum(_estimate(e['dataset'], e['info']) for e in entries)
    counts = {role: {ds: len({e['scene'] for e in entries if (e['role'], e['dataset']) == (role, ds)}) for ds in FAMILIES} for role in ('holdout', 'train')}
    p = {'spec': 'VOD-PREREG Amendment 38', 'policy': policy, 'counts_groups': counts, 'allowed_groups': {ds: len(g) for ds, g in groups_of.items()},
         'build_groups': {ds: sorted(build[ds]) for ds in FAMILIES}, 'skipped': skipped, 'estimated_download_bytes': int(est),
         'listings_sha256': {f: net.sha256_file(root / 'raw' / f) for f in LISTINGS if (root / 'raw' / f).exists()}, 'groups': entries}
    _write_json(out_json, p)
    return json.loads(out_json.read_text())


# ---------------------------------------------------------------- fetch
class Watchdog(Exception):
    """Not a TimeoutError: that is an OSError, which Store._get would catch and retry."""


@contextlib.contextmanager
def _watchdog(seconds, what):
    def fire(signum, frame):
        raise Watchdog(f'{what} exceeded {seconds} s')
    old = signal.signal(signal.SIGALRM, fire)
    signal.setitimer(signal.ITIMER_REAL, seconds, 30)        # repeats, in case a library swallows the first one
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _state_path(root, e) -> Path:
    video = e['info'].get('video')
    return Path(root) / 'state' / e['dataset'] / (e['scene'] + (f'_{video}' if video else '') + '.json')


def _tree(root, role) -> Path:
    return Path(root) / ('holdout' if role == 'holdout' else 'prepared')


def _has_files(d) -> bool:
    return all((d / f).is_file() and (d / f).stat().st_size > 0 for f in ('image.jpg', 'depth.png', 'meta.json'))


def _read_state(path) -> dict:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def _is_done(root, e) -> bool:
    s = _read_state(_state_path(root, e))
    return s.get('status') == 'done' and all(_has_files(_tree(root, e['role']) / r) for r in s['instances'])


def _raw_dir(root, e) -> Path:
    sub = {'ARKitScenes': 'arkitscenes', 'Argoverse2': 'av2', 'Taskonomy': 'taskonomy'}[e['dataset']]
    return Path(root) / 'raw' / sub / (e['info'].get('video') or e['scene'])


def _prepare_group(root, e, reader) -> dict:
    g = C.Group(e['dataset'], e['scene'], [], dict(e['info']))
    reader.fetch(g)
    done, bad = [], []
    for it in g.items:
        try:
            s, ex = reader.load(it)
            C.write_instance(_tree(root, e['role']), it, s, jpeg=ex.get('jpeg'), extra={'role': e['role'], 'group': e['scene'], 'video': e['info'].get('video'), 'source': s.meta})
            done.append(f'{it.dataset}/{it.rel}')
        except (ValueError, AssertionError) as err:          # one unusable frame does not cost the group
            bad.append([it.rel, f'{type(err).__name__}: {err}'])
    if not done:
        raise ValueError(f'no usable frame ({len(bad)} rejected: {bad[:2]})')
    return {'status': 'done', 'instances': done, 'rejected_frames': bad}


def fetch(plan_json, root, shard=0, nshards=1, accept_licences=False, cap_gb=CAP_GB, group_timeout=1200, passes=3, min_free_gb=15.0, readers=None) -> dict:
    """Fetch and convert this shard's groups.  Finished groups are skipped; failed ones are tried again in each pass and in the next run."""
    root = Path(root)
    require_licences(root, accept_licences)
    check_deps()
    entries = [e for i, e in enumerate(json.loads(Path(plan_json).read_text())['groups']) if i % nshards == shard]
    if readers is None:
        store = SharedStore(root, cap_gb * 1e9)
        readers = {n: c(store, root / 'raw') for n, c in READERS.items()}
    stop, failed = None, []
    for k in range(passes):
        todo, failed = [e for e in entries if not _is_done(root, e)], []
        for n, e in enumerate(todo):
            name = f"{e['dataset']} {_state_path(root, e).stem}"
            free = shutil.disk_usage(root).free / 1e9
            if free < min_free_gb:
                stop = f'only {free:.1f} GB of disk free'
                break
            path, raw = _state_path(root, e), _raw_dir(root, e)
            last = _read_state(path)
            attempts = last.get('attempts', 0)
            # An interrupted ARKitScenes fetch leaves some of the intrinsics files, and prep would then silently use the nearest one.
            # Elsewhere the partial files are resumable, unless they failed twice for another reason than time.
            if e['dataset'] == 'ARKitScenes' or (attempts >= 2 and not last.get('error', '').startswith('Watchdog')):
                shutil.rmtree(raw, ignore_errors=True)
            try:
                with _watchdog(group_timeout, name):
                    state = _prepare_group(root, e, readers[e['dataset']])
                _write_json(path, {**state, 'attempts': attempts + 1})
                shutil.rmtree(raw, ignore_errors=True)
            except net.BudgetExceeded as err:
                stop = str(err)
                break
            except Exception as err:
                failed.append(name)
                _write_json(path, {'status': 'failed', 'attempts': attempts + 1, 'error': f'{type(err).__name__}: {err}'})
                with open(root / 'failures.jsonl', 'a') as f:
                    f.write(json.dumps({'t': time.time(), 'group': name, 'trace': traceback.format_exc()}) + '\n')
                print(f'[FAIL] {name}: {type(err).__name__}: {err}', flush=True)
            if (n + 1) % 10 == 0:
                print(f'{time.strftime("%H:%M:%S")} shard {shard}/{nshards} pass {k + 1}: {n + 1}/{len(todo)} groups, {len(failed)} failed', flush=True)
        if stop or not failed:
            break
        if k + 1 < passes:
            time.sleep(min(20, group_timeout))
    out = {'shard': shard, 'planned': len(entries), 'done': sum(_is_done(root, e) for e in entries), 'failed': failed, 'stopped': stop}
    print(json.dumps(out), flush=True)
    return out


# ---------------------------------------------------------------- index and gate
def _data_config(tree, names) -> dict:
    pub = json.loads(C.PUBLISHED_UPSTREAM_CONFIG.read_text())['data']
    weights = C.published_weights(names)
    datasets = []
    for d in pub['datasets']:
        if d['name'] in weights:
            d = {**d, 'path': str(Path(tree).resolve() / d['name']), 'index': INDEX, 'weight': weights[d['name']], 'depth_unit': 1, 'finite_depth_mask': 'only_known'}
            d.pop('depth')                  # raw labels in depth.png, stored in metres; not the published depth_completed.png
            if d['name'] == 'Argoverse2':
                d['min_valid_after_warp'] = AV2_MIN_VALID
            datasets.append(d)
    return {**pub, 'area_range': AREA_RANGE, 'datasets': datasets}


def _identity(rel):
    """(dataset, group, video) of 'Dataset/group/frame'; the ARKitScenes frame name starts with the video id."""
    ds, group, frame = rel.split('/')
    return ds, group, frame.split('_')[0] if ds == 'ARKitScenes' else None


def write_index(root, plan_json) -> dict:
    """Write the training index, holdout.txt and data_config.json from the finished groups."""
    root, rels = Path(root), {'train': [], 'holdout': []}
    for e in json.loads(Path(plan_json).read_text())['groups']:
        if _is_done(root, e):
            rels[e['role']] += _read_state(_state_path(root, e))['instances']
    held = {_identity(r)[:2] for r in rels['holdout']}
    for r in rels['train'] + rels['holdout']:
        if not allowed(*_identity(r)):
            raise RuntimeError(f'{r}: excluded by Amendment 38 item 4')
    for r in rels['train']:
        if _identity(r)[:2] in held:
            raise RuntimeError(f'{r}: holdout group in the training set')
    counts = {}
    for ds in FAMILIES:
        mine = sorted(r.split('/', 1)[1] for r in rels['train'] if r.startswith(ds + '/'))
        if not mine:
            raise RuntimeError(f'{ds}: no training frame')
        (root / 'prepared' / ds / INDEX).write_text('\n'.join(mine) + '\n')
        counts[ds] = {'train_frames': len(mine), 'train_groups': len({m.split('/')[0] for m in mine}),
                      'holdout_frames': sum(r.startswith(ds + '/') for r in rels['holdout']), 'holdout_groups': sum(d == ds for d, _ in held)}
    (root / 'holdout.txt').write_text('\n'.join(sorted(rels['holdout'])) + '\n')
    _write_json(root / 'data_config.json', _data_config(root / 'prepared', FAMILIES))
    _write_json(root / 'index_summary.json', counts)
    return {'data_config': str(root / 'data_config.json'), 'holdout_root': str(root / 'holdout'), 'holdout_list': str(root / 'holdout.txt'), 'counts': counts}


def gate_g38b(root, plan_json):
    """G38b on the files the loader and the holdout read will use, not on the fetch state."""
    root, problems = Path(root), []
    p = json.loads(Path(plan_json).read_text())
    planned = {r: {(e['dataset'], e['scene']) for e in p['groups'] if e['role'] == r} for r in ('train', 'holdout')}
    build = {(ds, g) for ds, gs in p['build_groups'].items() for g in gs}
    rels = {'train': [], 'holdout': (root / 'holdout.txt').read_text().split()}
    datasets = json.loads((root / 'data_config.json').read_text())['datasets']
    if sorted(d['name'] for d in datasets) != sorted(FAMILIES):
        problems.append(f"data_config datasets {[d['name'] for d in datasets]}")
    for d in datasets:
        if Path(d['path']).resolve() != (root / 'prepared' / d['name']).resolve() or d['index'] != INDEX:
            problems.append(f"{d['name']}: data_config does not use the E038 index")
        rels['train'] += [f"{d['name']}/{r}" for r in Path(d['path'], d['index']).read_text().splitlines()]
    groups = {}
    for role, tree in (('train', root / 'prepared'), ('holdout', root / 'holdout')):
        groups[role] = set()
        if len(set(rels[role])) != len(rels[role]):
            problems.append(f'{role}: duplicate instances')
        for r in rels[role]:
            try:
                ds, g, video = _identity(r)
            except ValueError:
                problems.append(f'{role} {r}: malformed path')
                continue
            groups[role].add((ds, g))
            if not allowed(ds, g, video):
                problems.append(f'{role} {r}: excluded by item 4')
            if not _has_files(tree / r):
                problems.append(f'{role} {r}: files missing')
                continue
            m = json.loads((tree / r / 'meta.json').read_text())
            source = m['sample_id'].split('/')[:2]           # ARKitScenes/<video> or Dataset/<group>
            if (m['dataset'], m['scene'], m['role']) != (ds, g, role) or source != [ds, video or g]:
                problems.append(f'{role} {r}: meta.json names another source')
        extra = groups[role] - planned[role]
        if extra:
            problems.append(f'{role}: groups not in the plan {sorted(extra)[:5]}')
    shared = groups['train'] & groups['holdout']
    if shared:
        problems.append(f'groups in both sets {sorted(shared)[:5]}')
    if groups['holdout'] & build:
        problems.append(f"HYB221 build groups in the holdout {sorted(groups['holdout'] & build)[:5]}")
    counts = {}
    for ds in FAMILIES:
        c = counts[ds] = {}
        for role in ('train', 'holdout'):
            c[role] = {'groups': sum(d == ds for d, _ in groups[role]), 'planned': sum(d == ds for d, _ in planned[role]), 'frames': sum(r.startswith(ds + '/') for r in rels[role])}
            have, want = c[role]['groups'], c[role]['planned']
            c[role]['coverage'] = have / want if want else 0.0
            if c[role]['coverage'] < MIN_COVERAGE:
                problems.append(f'{ds} {role}: {have} of {want} planned groups have a frame')
        have, want = (sum(c[r][k] for r in ('train', 'holdout')) for k in ('groups', 'planned'))
        c['coverage'] = have / want if want else 0.0
        if c['coverage'] < MIN_COVERAGE:
            problems.append(f'{ds}: {have} of {want} planned groups have a frame')
        if not c['train']['frames'] or not c['holdout']['frames']:
            problems.append(f'{ds}: an empty split')
    return not problems, {'counts': counts, 'n_problems': len(problems), 'problems': problems[:50]}


# ---------------------------------------------------------------- shipped frames
def native_to_moge(native_dir, out_root, role='train') -> dict:
    """Convert the shipped native npz frames of one role to the MoGe format (used by G38c); returns the data config, also written to out_root."""
    from research_reset.data import interface as DI
    out_root, index = Path(out_root), collections.defaultdict(list)
    for r in _native_rows(native_dir, role):
        if role == 'train' and not allowed(r['dataset'], r['group'], r['info'].get('video')):
            raise RuntimeError(f"{r['id']}: excluded by Amendment 38 item 4")
        with np.load(Path(native_dir or config.NATIVE) / r['npz']) as z:
            valid = z['valid'].astype(bool)
            s = DI.DepthSample(rgb=z['rgb'], depth=np.where(valid, z['depth'], 0).astype(np.float32), valid=valid, K=z['K'].astype(np.float64), dataset=r['dataset'], scene=r['group'],
                               camera=r['camera'], sample_id=r['sample_id'], gt_source=r['gt_source'], split=role, exposure='training' if role == 'train' else role)
        it = C.Item(r['dataset'], r['group'], r['frame'])
        C.write_instance(out_root, it, s, extra={'role': role, 'group': r['group'], 'video': r['info'].get('video'), 'native_id': r['id']})
        index[r['dataset']].append(it.rel)
    for ds, rels in index.items():
        (out_root / ds / INDEX).write_text('\n'.join(sorted(rels)) + '\n')
    cfg = _data_config(out_root, [ds for ds in FAMILIES if ds in index])
    _write_json(out_root / 'data_config.json', cfg)
    return cfg


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(prog='hyb_gpu.data', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['plan', 'fetch', 'index', 'check'])
    ap.add_argument('--root', type=Path, default=config.HOME / 'data')
    ap.add_argument('--plan', type=Path, help='default ROOT/plan.json')
    ap.add_argument('--native', type=Path, help='shipped native frames (default $HYB_NATIVE or the repository copy)')
    ap.add_argument('--accept-licences', action='store_true', help='the owner accepts the ARKitScenes, Argoverse 2 and Taskonomy terms (research_reset/deploy/licences.txt)')
    ap.add_argument('--shard', default='0/1', help='i/n')
    ap.add_argument('--cap-gb', type=float, default=CAP_GB, help='download cap over all shards and runs')
    ap.add_argument('--group-timeout', type=int, default=1200)
    a = ap.parse_args(argv[1:])
    plan_json = a.plan or a.root / 'plan.json'
    try:
        if a.cmd == 'plan':
            p = plan(plan_json, a.root, a.native, a.accept_licences)
            print(json.dumps({k: p[k] for k in ('counts_groups', 'allowed_groups', 'estimated_download_bytes')}))
            print(f'free disk {shutil.disk_usage(a.root).free / 1e9:.0f} GB')
        elif a.cmd == 'fetch':
            i, n = map(int, a.shard.split('/'))
            r = fetch(plan_json, a.root, i, n, a.accept_licences, a.cap_gb, a.group_timeout)
            return 3 if r['stopped'] else 1 if r['failed'] else 0
        elif a.cmd == 'index':
            print(json.dumps(write_index(a.root, plan_json)))
        else:
            ok, details = gate_g38b(a.root, plan_json)
            print(json.dumps({'gate': 'G38b', 'ok': ok, **details}, indent=1))
            return 0 if ok else 1
    except PermissionError as e:
        print(e)
        return 2
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
