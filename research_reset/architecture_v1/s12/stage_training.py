"""Prepare only the frozen training samples, using the existing calibrated adapters."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

from research_reset.architecture_v1.s6.cache import inputs
from research_reset.architecture_v1.s10.acquire import sha, write_member
from research_reset.architecture_v1.s11.coverage import describe
from research_reset.prep import net
from research_reset.prep.arkit import ARKitScenes, BASE as ARKIT_BASE
from research_reset.prep.av2 import Argoverse2
from research_reset.prep.common import Group, Item
from research_reset.prep.hypersim import Hypersim
from research_reset.prep.taskonomy import BASE as TASKONOMY_BASE, Taskonomy
from research_reset.prep.tartanair import DEP, IMG, TartanAir
from .probe import HERE, SCRATCH, save, scratch_headroom
from .real_plan import freeze
from .stream import MAX_BODY, SelectiveStore, read_member

CAPS = dict(replay=430_000_000, taskonomy=2_400_000_000, hypersim=260_000_000, tartanair=240_000_000)
TARTAN_ENVS = ('amusement', 'endofworld', 'gascola', 'japanesealley', 'neighborhood',
               'oldtown', 'seasidetown', 'seasonsforest', 'soulcity', 'westerndesert')
TASKONOMY_KINDS = ('rgb', 'depth_zbuffer', 'point_info')
TASKONOMY_COUNT = 16


class TaskonomyStore(SelectiveStore):
    """The existing prefix adapter requests contiguous slices; split them on the wire."""

    def get_range(self, url, start, end):
        if not 0 <= start < end or end - start > 160_000_000:
            raise net.BudgetExceeded('Taskonomy prefix increment exceeds 160 MB')
        fetch = super().get_range
        return b''.join(fetch(url, offset, min(offset + MAX_BODY, end))
                        for offset in range(start, end, MAX_BODY))


def freeze_groups(name, groups):
    target = HERE / f'{name}_plan.json'
    rows = [asdict(group) for group in groups]
    if target.exists() and json.loads(target.read_text()) != rows:
        raise ValueError(f'Frozen {name} group plan changed')
    save(target, rows)


def taskonomy_plan(reader):
    names = set(reader._index()) - {'lovilia', 'denmark'}
    order = net.deterministic_pick(names, str, 72, 's12-taskonomy-v1')
    groups = []
    for name in order:
        sizes = {}
        try:
            for kind, limit in zip(TASKONOMY_KINDS, (1_250_000_000, 500_000_000, 12_000_000)):
                size = reader.store.size_of(f'{TASKONOMY_BASE}{name}_{kind}.tar')
                if size > limit:
                    break
                sizes[kind] = size
        except OSError:
            # A building without range support in all three modalities is ineligible.
            continue
        if len(sizes) == len(TASKONOMY_KINDS):
            groups.append(Group('Taskonomy', name, [], dict(sizes=sizes, per_group=8)))
        if len(groups) == TASKONOMY_COUNT:
            freeze_groups('taskonomy', groups)
            return groups
    raise ValueError(f'Found only {len(groups)} rangeable, bounded Taskonomy buildings')


def hypersim_plan(reader):
    groups = reader.plan(24 * 8, 'pilot', seed=12017)
    for group in groups:
        group.items = net.deterministic_pick(group.items, lambda it: it.frame, 3, 's12-hypersim-frames')
        if len(group.items) != 3:
            raise ValueError(f'Insufficient released Hypersim frames: {group.scene}')
    freeze_groups('hypersim', groups)
    return groups


def tartan_plan(reader):
    groups = []
    for env in TARTAN_ENVS:
        level = 'Easy'
        images = reader._dir(env, level, 'image_left')
        labels = set(reader._dir(env, level, 'depth_left'))
        by_route = {}
        for name in images:
            _, _, traj, _, leaf = name.split('/')
            frame = int(leaf.split('_')[0])
            if name == IMG.format(env=env, level=level, traj=traj, f=frame) and (
                    DEP.format(env=env, level=level, traj=traj, f=frame) in labels):
                by_route.setdefault(traj, []).append(frame)
        eligible = [traj for traj, frames in by_route.items() if len(frames) >= 20]
        traj = net.deterministic_pick(eligible, str, 1, f's12-tartan-route-{env}')[0]
        scene = f'{env}/{level}/{traj}'
        strata = np.array_split(sorted(by_route[traj]), 5)
        picks = [int(net.deterministic_pick(part, str, 1, f's12-tartan-{scene}')[0]) for part in strata]
        items = [Item('TartanAir', scene, f'{f:06d}', dict(env=env, level=level, traj=traj, frame=f)) for f in picks]
        groups.append(Group('TartanAir', scene, items, dict(env=env, level=level)))
    freeze_groups('tartanair', groups)
    return groups


def load_replay(store, row):
    raw = store.root / 'raw'
    spec = row['info']
    group = Group(row['dataset'], row['scene'], [], dict(spec, split=row['origin']))
    if row['dataset'] == 'ARKitScenes':
        dataset = ARKitScenes(store, raw)
        video, stamp, fold = (spec[k] for k in ('video', 'stamp', 'fold'))
        base = raw / 'arkitscenes' / video
        needed = [f'{kind}/{video}_{stamp}.png' for kind in ('wide', 'highres_depth')]
        if not all((base / name).exists() for name in needed):
            archive = net.RemoteZip(store, dataset._zip_url(group))
            for name in needed:
                if not (base / name).exists():
                    write_member(base / name, read_member(archive, f'{video}/{name}'))
        intr = base / 'wide_intrinsics'
        if not any(intr.glob('*.pincam')):
            url = f'{ARKIT_BASE}/raw/{fold}/{video}/wide_intrinsics.zip'
            cameras = net.RemoteZip(store, url)
            filename = min((n for n in cameras.names() if n.endswith('.pincam')),
                           key=lambda n: abs(float(Path(n).stem.split('_')[-1]) - float(stamp)))
            write_member(intr / Path(filename).name, read_member(cameras, filename, 1024))
    else:
        dataset = Argoverse2(store, raw)
        base = raw / 'av2' / row['scene']
        camera, clock, sweep = (spec[k] for k in ('cam', 'cam_ts', 'lidar_ts'))
        for name in ('calibration/intrinsics.feather', 'calibration/egovehicle_SE3_sensor.feather',
                     'city_SE3_egovehicle.feather'):
            store.get_file(dataset._url(group, name), base / name)
        for name in (f'cameras/{camera}/{clock}.jpg', f'lidar/{sweep}.feather'):
            store.get_file(dataset._url(group, 'sensors/' + name), base / name)
    return dataset.load(Item(row['dataset'], row['scene'], row['frame'], spec))[0]


def prepare_frame(directory, row, load, replay=False):
    sid = row['id']
    dest = directory / f'{sid}.npz'
    marker = dest.with_suffix('.json')
    if marker.exists():
        record = json.loads(marker.read_text())
        if any(record[k] != v for k, v in row.items()) or net.sha256_file(dest) != record['staged_sha256']:
            raise ValueError(f'Prepared sample or metadata changed: {sid}')
        return record
    sample = load()
    rgb, depth, k = (value.numpy() for value in inputs(sample))
    h = sha(sample.rgb.tobytes())
    if replay and (h != row['rgb_sha256'] or sha(depth.tobytes()) != row['z_sha256']):
        raise ValueError(f'S7 digest mismatch: {sid}')
    # For dense labels s6.inputs marks no-hit as +inf. Only TartanAir has a
    # separate verified sky convention; retain it from the native validity raster.
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float32)
    if sample.dataset == 'TartanAir':
        raw = np.load(directory.parent / 'raw' / 'tartanair' / DEP.format(
            env=row['info']['env'], level=row['info']['level'], traj=row['info']['traj'],
            f=row['info']['frame']), mmap_mode='r', allow_pickle=False)
        sky = cv2.resize((raw >= 10_000).astype(np.uint8), depth.shape[::-1],
                         interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)
        depth[sky & ~np.isfinite(depth)] = np.inf
    if int(np.isfinite(depth).sum()) < 256:
        raise ValueError(f'Insufficient metric labels: {sid}')
    part = dest.with_suffix('.part')
    with part.open('wb') as handle:
        np.savez_compressed(handle, rgb=rgb, z=depth, intrinsics=k)
    part.replace(dest)
    coverage = describe(sid, row['dataset'], 'train', depth, k[0, 0])
    record = dict(row, rgb_sha256=h, staged_sha256=net.sha256_file(dest), bytes=dest.stat().st_size,
                  coverage={key: float(v) for key, v in coverage.items() if key not in ('id', 'dataset', 'role')})
    if sample.dataset == 'Hypersim':
        record['original_skew_px'] = sample.meta['original_skew_px']
    save(marker, record)
    return record


def stage_replay(store):
    rows = json.loads((HERE / 'real_plan.json').read_text())
    if rows != freeze():
        raise ValueError('Real-data replay plan no longer matches eligible S7 inputs')
    groups = ((r['scene'], [(r, lambda r=r: load_replay(store, r))]) for r in rows)
    return stage_groups(store, groups, len(rows), replay=True)


def group_frames(reader, groups):
    for group in groups:
        scratch_headroom(400_000_000)
        reader.fetch(group)
        records = []
        for item in group.items:
            sid = sha(f'{item.dataset}/{item.scene}/{item.frame}'.encode())[:16]
            row = dict(role='train', id=sid, dataset=item.dataset, stream=item.dataset,
                       scene=group.scene, frame=item.frame, info=item.info)
            records.append((row, lambda it=item: reader.load(it)[0]))
        if not records or ('per_group' in group.info and len(records) != group.info['per_group']):
            raise ValueError(f'Missing training frames for {group.dataset}/{group.scene}')
        yield group.scene, records


def stage_groups(store, groups, expected, replay=False):
    directory = store.root / 'prepared'
    directory.mkdir(exist_ok=True)
    seen_rgb = set()
    output = []
    for scene, records in groups:
        scratch_headroom(120_000_000)
        for row, load in records:
            record = prepare_frame(directory, row, load, replay)
            if record['rgb_sha256'] in seen_rgb:
                raise ValueError(f'Duplicate training image: {record["id"]}')
            seen_rgb.add(record['rgb_sha256'])
            output.append(record)
        save(store.root / 'manifest.json', dict(complete=len(output) == expected, samples=output,
                                                charged_bytes=store.state['bytes']))
        print(json.dumps(dict(group=scene, frames=len(output), target=expected,
                              charged_bytes=store.state['bytes'])), flush=True)
    return len(output) == expected


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=CAPS)
    parser.add_argument('--approved-bytes', type=int)
    args = parser.parse_args(argv[1:])
    if args.approved_bytes is None:
        if args.source == 'taskonomy':
            store = SelectiveStore(SCRATCH / 'taskonomy_metadata', 8_000_000)
            taskonomy_plan(Taskonomy(store, store.root))
        elif args.source == 'hypersim':
            store = SelectiveStore(SCRATCH / 'catalogs', 14_000_000)
            hypersim_plan(Hypersim(store, store.root))
        else:
            parser.error('This source requires an approved data allowance')
        return 0
    if not 0 < args.approved_bytes <= CAPS[args.source]:
        parser.error(f'Budget exceeds the frozen source ceiling: {CAPS[args.source]}')
    cv2.setNumThreads(1)
    if args.source == 'hypersim':
        # Reuse the local audit install, without modifying the shared environment.
        sys.path.insert(0, str(SCRATCH / 'synthetic_audit' / 'dependencies'))
        import h5py  # noqa: F401

    kind = TaskonomyStore if args.source == 'taskonomy' else SelectiveStore
    store = kind(SCRATCH / args.source, args.approved_bytes)
    if args.source == 'replay':
        return 0 if stage_replay(store) else 2
    path = HERE / f'{args.source}_plan.json'
    reader_class, planner, count = {
        'taskonomy': (Taskonomy, taskonomy_plan, TASKONOMY_COUNT * 8),
        'hypersim': (Hypersim, hypersim_plan, 24 * 3),
        'tartanair': (TartanAir, tartan_plan, len(TARTAN_ENVS) * 5),
    }[args.source]
    reader = reader_class(store, store.root / 'raw')
    if args.source == 'hypersim':
        reader.rectify_skew = True
    catalogs = {
        'taskonomy': (SCRATCH / 'taskonomy_metadata' / 'taskonomy', ('links.txt', 'md5sum.txt')),
        'hypersim': (SCRATCH / 'catalogs' / 'hypersim',
                     ('split.csv', 'traj.csv', 'metadata_camera_parameters.csv')),
    }
    if args.source in catalogs:
        directory, names = catalogs[args.source]
        for name in names:
            src = directory / name
            dst = reader.raw / args.source / name
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                part = dst.with_name(dst.name + '.part')
                shutil.copyfile(src, part)
                part.replace(dst)
    if path.exists():
        rows = json.loads(path.read_text())
        groups = [Group(r['dataset'], r['scene'], [Item(**i) for i in r['items']], r['info']) for r in rows]
        if args.source == 'taskonomy':
            reader._index()
    else:
        groups = planner(reader)
    return 0 if stage_groups(store, group_frames(reader, groups), count) else 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
