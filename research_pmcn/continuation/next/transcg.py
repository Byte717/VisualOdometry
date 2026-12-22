"""Bounded two-camera material stress cohort from publisher-designated TransCG test scenes."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import PurePosixPath
import zipfile

import cv2
import numpy as np
import requests

from research_reset.data.remote_zip import Budget
from ..run import RUNS, save
from .fresh import SafeRange, decode

OUT = RUNS / 'fresh_transcg_v1'
MIRROR = 'https://huggingface.co/datasets/kronecker0122/transcg/resolve/1c061df'
INITIAL_CAP = 32_000_000
CAP = 60_000_000
GROUPS = 6
SENSORS = ('D435', 'L515')
UNITS = (1000., 4000.)
ARCHIVE_RULE = 'Descending official test-scene count, then archive number. Open at most two image archives.'
SCENE_RULE = 'Hash-order test scene IDs. One hash-ordered publisher-valid shared perspective per scene.'


def limit_member(archive, name, limit):
    entry = archive.getinfo(name)
    if not (0 < entry.compress_size <= limit and 0 < entry.file_size <= limit):
        raise ValueError(f'Member exceeds the permitted size: {name}')
    return archive.read(entry)


def named_member(archive, suffix):
    wanted = PurePosixPath(suffix).parts
    names = [name for name in archive.namelist() if PurePosixPath(name).parts[-len(wanted):] == wanted]
    if len(names) != 1:
        raise ValueError(f'Expected one metadata member ending in {suffix}. Found {len(names)}.')
    return names[0]


def metadata(archive):
    names = ('metadata.json', '1-camIntrinsics-D435.npy', '2-camIntrinsics-L515.npy')
    items = [limit_member(archive, named_member(archive, name), 80_000) for name in names]
    official = json.loads(items[0])
    test = sorted(set(int(scene) for scene in official['test']))
    if not test or set(test) & {int(scene) for scene in official['train']}:
        raise ValueError('TransCG publisher scene partitions overlap or are absent')
    K = [np.load(BytesIO(blob), allow_pickle=False) for blob in items[1:]]
    if any(k.shape != (3, 3) or not np.isfinite(k).all() or not np.all(np.diag(k) > 0) for k in K):
        raise ValueError('Unexpected camera intrinsics')
    return test, K, [sha256(blob).hexdigest() for blob in items]


def frame_plan(opened, test, parts):
    groups = sorted((scene for scene in test if (scene - 1)//10 + 1 in parts),
                    key=lambda s: sha256(f'PMCN-TransCG-scene-v1:{s}'.encode()).digest())
    frames = []
    for scene in groups:
        part = (scene - 1)//10 + 1
        archive = opened[part]
        folder = f'scene{scene}'
        name = named_member(archive, f'{folder}/metadata.json')
        raw_descriptor = limit_member(archive, name, 80_000)
        descriptor = json.loads(raw_descriptor)
        if descriptor['split'] != 'test':
            raise ValueError(f'{folder} differs from the official split')
        shared = set(descriptor['D435_valid_perspective_list']) & set(descriptor['L515_valid_perspective_list'])
        perspectives = sorted(shared, key=lambda p: sha256(f'PMCN-TransCG-view-v1:{scene}:{p}'.encode()).digest())
        root = PurePosixPath(name).parent
        for p in perspectives:
            rows = []
            for slot, sensor in enumerate(SENSORS, start=1):
                directory = root / str(p)
                members = dict(rgb=str(directory/f'rgb{slot}.png'), depth=str(directory/f'depth{slot}-gt.png'),
                               material=str(directory/f'depth{slot}-gt-mask.png'), raw=str(directory/f'depth{slot}.png'))
                rows.append(dict(id=f'transcg_{scene}_{p}_{sensor.lower()}', group=folder, sensor=sensor,
                                 part=part, camera_slot=slot-1, perspective=p, scene_type=descriptor['type'],
                                 publisher_split='test', metadata_sha256=sha256(raw_descriptor).hexdigest(),
                                 members=members))
            if all(item in archive.NameToInfo for row in rows for item in row['members'].values()):
                frames.extend(rows)
                break
        if len(frames) == 2*GROUPS:
            break
    if len(frames) != 2*GROUPS:
        raise ValueError(f'Only {len(frames)//2} paired test scenes are available in the preselected archives')
    return frames


def frame_payload(archive, row, camera):
    files = {key: limit_member(archive, name, 4_000_000) for key, name in row['members'].items()}
    rgb = decode(files['rgb'], cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    z = decode(files['depth'], cv2.IMREAD_UNCHANGED)
    raw = decode(files['raw'], cv2.IMREAD_UNCHANGED)
    material = decode(files['material'], cv2.IMREAD_UNCHANGED)
    if material.ndim == 3 and np.all(material == material[:, :, :1]):
        material = material[:, :, 0]
    if not rgb.shape[:2] == z.shape == raw.shape == material.shape or z.dtype != np.uint16 or raw.dtype != np.uint16:
        raise ValueError(f'Mismatched native RGB, depth or material grids in {row["id"]}')
    h, w = z.shape
    if not 0 < camera[0, 2] < w or not 0 < camera[1, 2] < h:
        raise ValueError(f'Inconsistent camera intrinsics in {row["id"]}')
    z = z.astype(np.float32) / UNITS[row['camera_slot']]
    raw = raw.astype(np.float32) / UNITS[row['camera_slot']]
    material = material > 0
    full = (z >= .3) & (z <= 1.5)
    present = full & ~material & (raw >= .3) & (raw <= 1.5)
    if present.any():
        opaque_agreement = float(np.median(np.abs(raw[present] - z[present])))
    else:
        opaque_agreement = None
    return dict(rgb=rgb, gt=z, raw=raw, material=material, K=camera), dict(
        member_hashes={key: sha256(blob).hexdigest() for key, blob in files.items()},
        rgb_sha256=sha256(rgb.tobytes()).hexdigest(), valid=int(full.sum()),
        valid_material=int((full & material).sum()), raw_overlap=int(present.sum()),
        raw_refined_complement_median_m=opaque_agreement)


def acquire():
    OUT.mkdir(exist_ok=True)
    if (OUT/'manifest.json').is_file():
        return
    request = dict(source=MIRROR, maximum_charged_bytes=INITIAL_CAP, scene_groups=GROUPS,
                   selection=SCENE_RULE, archives=ARCHIVE_RULE, licence='CC BY-NC-SA 4.0',
                   purpose='Local monocular material diagnostics using RGB-only model inputs.')
    original = OUT/'acquisition_protocol.json'
    if original.is_file() and json.loads(original.read_text()) != request:
        raise ValueError('Original TransCG acquisition protocol changed')
    if not original.is_file():
        save(original, request)
    budget = Budget(OUT/'transfer.json', CAP)
    retry = OUT/'range_retry.json'
    if not retry.is_file():
        save(retry, dict(cumulative_cap=CAP, charged_prior=budget.state['bytes'],
                         reason='Original preflight stopped before image requests. Reuse identical frozen scene and member choices.'))
    with requests.Session() as session:
        info = SafeRange(f'{MIRROR}/transcg-info.zip', budget, session)
        with zipfile.ZipFile(info) as archive:
            test, cameras, checksums = metadata(archive)
        counts = {p: sum((s-1)//10+1 == p for s in test) for p in range(1, 14)}
        parts = sorted(counts, key=lambda p: (-counts[p], p))[:2]
        opened = {p: zipfile.ZipFile(SafeRange(f'{MIRROR}/transcg-data-{p}.zip',budget,session)) for p in parts}
        try:
            plan = frame_plan(opened, test, parts)
            protocol = dict(cases=plan, parts=parts, publisher_test_scene_counts=counts,
                            metadata_sha256=checksums, acquisition=request)
            path = OUT/'frozen_plan.json'
            if path.is_file() and json.loads(path.read_text()) != json.loads(json.dumps(protocol)):
                raise ValueError('Frozen TransCG selection changed')
            if not path.is_file():
                save(path, protocol)
            rows = []
            outstanding = [row for row in plan if not (OUT/f'{row["id"]}.json').is_file()]
            estimate = 0
            for row in outstanding:
                for member in row['members'].values():
                    file = opened[row['part']].getinfo(member)
                    begin = file.header_offset // SafeRange.BLOCK
                    end = (file.header_offset + 131100 + file.compress_size)//SafeRange.BLOCK
                    estimate += (end-begin+1)*SafeRange.BLOCK
            if estimate > CAP - budget.state['bytes']:
                raise ValueError(f'TransCG projected remaining bytes exceed cap: {estimate}')
            for row in plan:
                file = OUT/f'{row["id"]}.npz'
                card = file.with_suffix('.json')
                if not card.is_file():
                    arrays, measures = frame_payload(opened[row['part']], row, cameras[row['camera_slot']])
                    with file.with_suffix('.part').open('wb') as stream:
                        np.savez_compressed(stream, **arrays)
                    file.with_suffix('.part').replace(file)
                    save(card, dict(row, **measures, sha256=sha256(file.read_bytes()).hexdigest()))
                record = json.loads(card.read_text())
                if record['sha256'] != sha256(file.read_bytes()).hexdigest():
                    raise ValueError(f'Changed staged frame {row["id"]}')
                print(f'TransCG {row["id"]} valid={record["valid"]}, material={record["valid_material"]}',flush=True)
                rows.append(record)
        finally:
            for archive in opened.values():
                archive.close()
    save(OUT/'manifest.json', dict(rows=rows, plan_sha256=sha256(path.read_bytes()).hexdigest(),
                                  charged_bytes=budget.state['bytes'], publisher='https://graspnet.net/transcg',
                                  licence=request['licence'], source=MIRROR, focal='Published diagnostic only',
                                  depth='Native refined axial z in metres, raw depth retained for label audit.',
                                  exposure='Project holdout. Pretraining exposure and physical scene recurrence unknown.'))


def main(argc: int, *argv: str) -> int:
    if argc != 1:
        raise ValueError('TransCG uses the frozen acquisition protocol')
    acquire()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
