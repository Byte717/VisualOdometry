"""Selective, calibrated RGB-depth preparation for the fresh outdoor panel."""

import argparse
import csv
import io
import json

import cv2
import numpy as np
import yaml

from research_reset.prep.net import RemoteZip, deterministic_pick, sha256_file
from research_reset.training.moge_format import normalized_intrinsics
from .probe import HERE, SCRATCH, METADATA_CAP, save, scratch_headroom
from .stream import SelectiveStore, read_member

BASE = 'https://litis-spectra.univ-rouen.fr/data/v1.0/'
AUDIT_SEQUENCE = '2024-11-29-11-27-15'  # already shown on the dataset front page
AUDIT_CAP = 12_000_000
FINAL_CAP = 110_000_000
LAYERS = ('sparse', 'dense', 'support')


def inventory():
    store = SelectiveStore(SCRATCH / 'metadata', METADATA_CAP)
    catalog = store.get_file(BASE + 'FILES.json', store.root / 'spectra_files.json')
    files = json.loads(catalog.read_text())['files']
    record = next(r for r in files if r['path'] == 'sequences.csv')
    metadata = store.get_file(BASE + record['path'], store.root / 'spectra_sequences.csv',
                              expect_size=record['size'], sha256=record['sha256'])
    rows = list(csv.DictReader(io.StringIO(metadata.read_text())))
    return rows, {(r['sequence'], r['type']): r for r in files if 'sequence' in r}


def panel_plan(rows):
    """Reserve the entire family; sample across recording days without looking at imagery."""
    days = {}
    for row in rows:
        if row['id'] != AUDIT_SEQUENCE and int(row['depth_frames_with_depth']) > 100:
            days.setdefault(row['recording_date'], []).append(row)
    plan = []
    for date, candidates in sorted(days.items()):
        # Reserve all SPECTRA for final use. Group potentially overlapping
        # routes within each recording day for conservative summaries.
        for row in deterministic_pick(candidates, lambda r: r['id'], 2, 's12-spectra-panel-v1'):
            plan.append(dict(sequence=row['id'], group=date, lighting=row['lighting'],
                             tags=row['scene_tags'], role='final', frames=3))
    return plan


def open_archive(store, files, seq, kind):
    item = files[seq, kind]
    archive = RemoteZip(store, BASE + item['path'])
    if archive.f.size != item['size']:
        raise ValueError(f'SPECTRA catalog size mismatch: {seq}/{kind}')
    return archive


def decode(archive, name, flag):
    body = read_member(archive, name)
    image = cv2.imdecode(np.frombuffer(body, np.uint8), flag)
    if image is None:
        raise ValueError(f'Cannot decode {name}')
    return image


def pack_frame(calibration, rgb, sparse, dense, support):
    """Rectify only RGB. Keep measured depth distinct from densified labels."""
    if sparse.dtype != np.uint16 or dense.dtype != np.uint16 or support.dtype != np.uint8:
        raise ValueError('Unexpected SPECTRA depth/support encodings')
    if not (rgb.shape[:2] == sparse.shape == dense.shape == support.shape):
        raise ValueError('SPECTRA raster mismatch')
    cam = calibration['cameras']['rgb_left']
    rectification = calibration['stereo_rectification']
    fx, fy, cx, cy = cam['intrinsics_fu_fv_cu_cv']
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]], dtype=float)
    p = np.asarray(rectification['P_rect_left'], dtype=float)
    r = np.asarray(rectification['R_rect_left'], dtype=float)
    h, w = sparse.shape
    if list(cam['resolution']) != [w, h] or not np.isfinite(p).all() or p[0, 0] <= 0 or p[1, 1] <= 0:
        raise ValueError('SPECTRA rectified camera mismatch')
    maps = cv2.initUndistortRectifyMap(k, np.asarray(cam['distortion'], float), r, p, (w, h), cv2.CV_32FC1)
    x, y = maps
    inside = (x >= 0) & (x <= w-1) & (y >= 0) & (y <= h-1)
    rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
    return dict(rgb=rgb, z=np.where(inside & (sparse > 0), sparse.astype(np.float32)/256., np.nan),
                dense=np.where(inside & (dense > 0), dense.astype(np.float32)/256., np.nan),
                support=support, intrinsics=normalized_intrinsics(p[:, :3], h, w))


def frame_names(rgb, depth, selection, prefix):
    images = {n.split('/')[-1] for n in rgb.names() if n.startswith(prefix + 'rgb/left/') and n.endswith('.png')}
    labels = [{n.split('/')[-1] for n in depth.names() if n.startswith(prefix + f'depth/{layer}/') and n.endswith('.png')}
              for layer in LAYERS]
    candidates = sorted(images.intersection(*labels))
    # Temporal strata to avoid drawing neighboring frames, without inspecting labels.
    batches = np.array_split(candidates, selection['frames'])
    salt = f's12-spectra-{selection["sequence"]}'
    chosen = [deterministic_pick(block, str, 1, salt)[0] for block in batches if len(block)]
    if len(chosen) != selection['frames']:
        raise ValueError(f'Missing paired frame IDs: {selection["sequence"]}')
    return chosen


def cost_panel(plan, files, store):
    result = []
    for row in plan:
        seq = row['sequence']
        prefix = f'sequences/{seq}/'
        rgb = open_archive(store, files, seq, 'rgb')
        depth = open_archive(store, files, seq, 'depth')
        for stamp in frame_names(rgb, depth, row, prefix):
            sizes = [rgb.z.getinfo(prefix + 'rgb/left/' + stamp).compress_size]
            sizes += [depth.z.getinfo(prefix + f'depth/{layer}/' + stamp).compress_size for layer in LAYERS]
            result.append(dict(row, timestamp=stamp[:-4], compressed_bytes=sum(sizes)))
    return result


def stage_sequence(store, files, selection, root, frozen_frames=None):
    seq = selection['sequence']
    cal = open_archive(store, files, seq, 'calib')
    rgb = open_archive(store, files, seq, 'rgb')
    depth = open_archive(store, files, seq, 'depth')
    # Release 1.0 archives omit the download tool's surrounding SPECTRA directory.
    prefix = f'sequences/{seq}/'
    chosen = frame_names(rgb, depth, selection, prefix)
    if frozen_frames is not None and [stamp[:-4] for stamp in chosen] != frozen_frames:
        raise ValueError(f'Frozen SPECTRA selection changed: {seq}')
    calibration = yaml.safe_load(read_member(cal, prefix + 'calib.yaml', 200_000))
    output = root / seq
    output.mkdir(parents=True, exist_ok=True)
    plan = [dict(selection, timestamp=stamp[:-4]) for stamp in chosen]
    plan_path = output / 'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError(f'Sequence selection changed: {seq}')
    save(plan_path, plan)
    result = []
    for stamp, record in zip(chosen, plan):
        scratch_headroom(50_000_000)
        dest = output / (stamp[:-4] + '.npz')
        marker = dest.with_suffix('.json')
        if marker.exists():
            prior = json.loads(marker.read_text())
            if any(prior[k] != v for k, v in record.items()) or sha256_file(dest) != prior['sha256']:
                raise ValueError(f'Cached SPECTRA frame changed: {dest}')
            result.append(prior)
            continue
        color = cv2.cvtColor(decode(rgb, prefix + 'rgb/left/' + stamp, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        arrays = pack_frame(calibration, color, *[
            decode(depth, prefix + f'depth/{layer}/' + stamp, cv2.IMREAD_UNCHANGED)
            for layer in LAYERS
        ])
        measured = np.isfinite(arrays['z'])
        filled = np.isfinite(arrays['dense'])
        if (measured.any() and arrays['z'][measured].max() > 50.01
                or filled.any() and arrays['dense'][filled].max() > 50.01):
            raise ValueError(f'Out-of-range SPECTRA frame: {seq}/{stamp}')
        part = dest.with_suffix('.part')
        with part.open('wb') as handle:
            np.savez_compressed(handle, **arrays)
        part.replace(dest)
        record.update(sha256=sha256_file(dest), bytes=dest.stat().st_size, measured_pixels=int(measured.sum()),
                      dense_pixels=int(filled.sum()), measured_range_m=(
                          np.quantile(arrays['z'][measured], [.05, .5, .95]).tolist() if measured.any() else None),
                      reference_status='ok' if measured.any() and filled.any() else 'empty_reference')
        save(marker, record)
        result.append(record)
    return result


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--stage-final', type=int, metavar='APPROVED_BYTES')
    action.add_argument('--plan-final', action='store_true', help='Read headers only and freeze timestamps')
    args = parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    rows, files = inventory()
    plan = panel_plan(rows)
    target = HERE / 'spectra_plan.json'
    if target.exists() and json.loads(target.read_text()) != plan:
        raise ValueError('Final SPECTRA plan already frozen')
    save(target, plan)
    frames_path = HERE / 'spectra_frames.json'
    if args.plan_final:
        store = SelectiveStore(SCRATCH / 'spectra_metadata', 16_000_000)
        frames = cost_panel(plan, files, store)
        if frames_path.exists() and json.loads(frames_path.read_text()) != frames:
            raise ValueError('Frozen SPECTRA timestamps or member sizes changed')
        save(frames_path, frames)
        print(json.dumps(dict(frames=len(frames), compressed_bytes=sum(r['compressed_bytes'] for r in frames),
                              metadata_bytes=store.state['bytes'])), flush=True)
        return 0
    if args.stage_final is not None:
        if not 0 < args.stage_final <= FINAL_CAP:
            parser.error(f'Expected a cumulative byte allowance of at most {FINAL_CAP}')
        frames = json.loads(frames_path.read_text())
        store = SelectiveStore(SCRATCH / 'spectra_final', args.stage_final)
        accumulated = []
        for selection in plan:
            stamps = [row['timestamp'] for row in frames if row['sequence'] == selection['sequence']]
            accumulated.extend(stage_sequence(store, files, selection, store.root / 'prepared', stamps))
            save(store.root / 'manifest.json', dict(complete=len(accumulated) == sum(r['frames'] for r in plan),
                                                    samples=accumulated, charged_bytes=store.state['bytes']))
        print(json.dumps(dict(final_frames=len(accumulated), charged_bytes=store.state['bytes'])), flush=True)
        return 0
    store = SelectiveStore(SCRATCH / 'spectra_audit', AUDIT_CAP)
    audit = stage_sequence(store, files, dict(sequence=AUDIT_SEQUENCE, group='audit_only', role='audit', frames=1),
                           store.root / 'prepared')
    result = dict(plan=plan, audit=audit, charged_bytes=store.state['bytes'], cap_bytes=AUDIT_CAP)
    save(HERE / 'spectra_audit.json', result)
    print(json.dumps(dict(audit=audit, final_sequences=len(plan), charged_bytes=store.state['bytes'])), flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
