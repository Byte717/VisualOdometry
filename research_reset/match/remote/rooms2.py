"""The second round of real ARKit rooms (PREREG stage 17), added to the lists of the runs so far.

    python -m research_reset.match.remote.rooms2 --verify              # check the new rooms; verify.json beside them
    python -m research_reset.match.remote.rooms2 --make                # write the lists (only after --verify passed)
    python -m research_reset.match.remote.rooms2 --run NAME ...        # train.py's own arguments, on the larger lists

The rendered-room list and both confirmation sets are those of the runs so far, unchanged; the development photos are not
in any training list.  New rooms are the visits `more_data.py` fetched into more_rooms_20261231 (one video each, 50
photos): none may share a visit with a development, test, confirmation or earlier training photo.  ARKit has no building
identifier in these records, so scene-level separation is by visit id (and by the cohort firewall `more_data.py` applied).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from research_reset.match import bench, data
from research_reset.match.remote import train_more, train_tilt

SCRATCH = bench.REPO / 'DepthModelMax_Research/.scratch'
NEW = SCRATCH / 'more_rooms_20261231/arkit_vga'
BASE = train_tilt.MERGED                                     # the lists of the runs so far (merged_train_20261230)
FIRST_ROUND = SCRATCH / 'more_data_20261228/arkit_vga'
MERGED = SCRATCH / 'merged_train_20261231'
SAMPLE_IMAGES = 2000


def read(path) -> list:
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def frozen_rows(root: Path = None) -> list:
    root = root or NEW
    frozen = root / 'frames.jsonl.frozen'
    if not frozen.exists():
        shutil.copyfile(root / 'frames.jsonl', frozen)     # the list the fetcher wrote when it finished
    return read(frozen)


def known_groups() -> dict:
    """Every ARKit visit already used, by role."""
    old = read(data.SOURCES['arkit'] / 'frames.jsonl')
    base = read(BASE / 'arkit/frames.jsonl')
    summary = json.loads((BASE / 'summary.json').read_text())
    return {'development_or_test': {r['group'] for r in old if r['split'] != 'train'},
            'first_training': {r['group'] for r in old if r['split'] == 'train'},
            'training_so_far': {r['group'] for r in base},
            'confirmation': set(summary['arkit']['held_out_scenes']) | {r['group'] for r in read(BASE / 'arkit/holdout.jsonl')},
            'first_round': {r['group'] for r in read((FIRST_ROUND / 'frames.jsonl.frozen') if (FIRST_ROUND / 'frames.jsonl.frozen').exists()
                                                     else (FIRST_ROUND / 'frames.jsonl'))}}


def intrinsics(rows: list) -> np.ndarray:
    return np.array([[r['K'][0][0], r['K'][1][1], r['K'][0][2], r['K'][1][2]] for r in rows])


def photo_stats(root: Path, row: dict) -> dict:
    from PIL import Image
    depth = np.asarray(Image.open(root / row['depth']))
    image = Image.open(root / row['image'])
    metres = depth.astype(np.float64) / 1000
    valid = (metres >= bench.MIN_DEPTH) & (metres <= bench.MAX_DEPTH)
    return {'dtype': str(depth.dtype), 'depth_shape': tuple(depth.shape), 'image_size': image.size[::-1],
            'valid': float(valid.mean()), 'median_m': float(np.median(metres[valid])) if valid.any() else float('nan')}


def verify(sample: int = SAMPLE_IMAGES) -> dict:
    status = json.loads((NEW.parent / 'status_arkit.json').read_text())
    assert status['finished'], 'the download has not finished'
    rows = frozen_rows()
    problems, groups = [], {r['group'] for r in rows}
    ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)):
        problems.append('a photo id is listed twice')
    if any(r['split'] != 'train' for r in rows):
        problems.append('a row that is not split=train')
    known = known_groups()
    clash = {name: sorted(groups & g)[:5] for name, g in known.items() if groups & g}
    if clash:
        problems.append('new rooms share a visit with: %s' % clash)
    missing = [r['id'] for r in rows if not ((NEW / r['image']).is_file() and (NEW / r['depth']).is_file())]
    if missing:
        problems.append('%d photos have a missing file, e.g. %s' % (len(missing), missing[:3]))
    k_old, k_new = intrinsics(read(BASE / 'arkit/frames.jsonl')), intrinsics(rows)
    lo, hi = k_old.min(0), k_old.max(0)
    spread = hi - lo
    outside = int(((k_new < lo - 0.1 * spread) | (k_new > hi + 0.1 * spread)).any(1).sum())
    if outside:
        problems.append('%d photos have intrinsics outside the training range (+10 %% of its spread)' % outside)
    if np.abs(k_new[:, 0] - k_new[:, 1]).max() > 1.0:
        problems.append('fx and fy differ by more than 1 px somewhere')
    rng = np.random.default_rng(0)
    gone = set(missing)
    probe = [rows[i] for i in rng.choice(len(rows), min(sample, len(rows)), replace=False) if rows[i]['id'] not in gone]
    stats = [photo_stats(NEW, r) for r in probe]
    base_rows = read(BASE / 'arkit/frames.jsonl')
    old_stats = [photo_stats(Path('/'), base_rows[i]) for i in rng.choice(len(base_rows), min(300, len(base_rows)), replace=False)]
    for what in ('dtype', 'depth_shape', 'image_size'):
        new_values, old_values = {str(s[what]) for s in stats}, {str(s[what]) for s in old_stats}
        if new_values != old_values:
            problems.append('%s differs from the training photos: %s against %s' % (what, sorted(new_values), sorted(old_values)))
    med_new, med_old = np.array([s['median_m'] for s in stats]), np.array([s['median_m'] for s in old_stats])
    val_new, val_old = np.array([s['valid'] for s in stats]), np.array([s['valid'] for s in old_stats])
    good_new, good_old = med_new[np.isfinite(med_new)], med_old[np.isfinite(med_old)]
    if not len(good_new):
        problems.append('no sampled photo has a valid depth in [%.1f, %.0f] m (units?)' % (bench.MIN_DEPTH, bench.MAX_DEPTH))
    elif not 0.5 < np.median(good_new) / np.median(good_old) < 2.0:
        problems.append('median depth %.2f m against %.2f m in the training photos (units?)' % (np.median(good_new), np.median(good_old)))
    report = {'rooms': len(groups), 'photos': len(rows), 'rooms_failed_to_fetch': status['failed'], 'bytes': status['bytes'],
              'sampled_for_pixels': len(probe), 'intrinsics_new_min': k_new.min(0).tolist(), 'intrinsics_new_max': k_new.max(0).tolist(),
              'intrinsics_old_min': lo.tolist(), 'intrinsics_old_max': hi.tolist(),
              'median_depth_m_new': float(np.median(good_new)) if len(good_new) else None, 'median_depth_m_old': float(np.median(good_old)),
              'valid_fraction_mean_new': float(val_new.mean()), 'valid_fraction_mean_old': float(val_old.mean()),
              'photos_under_10pct_valid_new': int((val_new < 0.1).sum()), 'photos_under_10pct_valid_old': int((val_old < 0.1).sum()),
              'overlap_with': {name: len(groups & g) for name, g in known.items()}, 'problems': problems, 'passed': not problems,
              'ids_sha256': hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()}
    (NEW.parent / 'verify.json').write_text(json.dumps(report, indent=1) + '\n')
    return report


def make() -> int:
    report = json.loads((NEW.parent / 'verify.json').read_text())
    assert report['passed'], ('verify has not passed', report['problems'])
    new_rows = frozen_rows()
    assert hashlib.sha256(json.dumps(sorted(r['id'] for r in new_rows)).encode()).hexdigest() == report['ids_sha256'], 'the list changed since verify'
    base = json.loads((BASE / 'summary.json').read_text())
    summary = {}
    for source in ('arkit', 'hypersim'):
        rows = read(BASE / source / 'frames.jsonl')
        if source == 'arkit':
            seen = {r['group'] for r in rows}
            for r in new_rows:
                assert r['split'] == 'train' and r['group'] not in seen, r['id']
                rows.append({**r, 'image': str(NEW / r['image']), 'depth': str(NEW / r['depth'])})
        ids = [r['id'] for r in rows]
        assert len(ids) == len(set(ids)), 'a photo is listed twice'
        out = MERGED / source
        out.mkdir(parents=True, exist_ok=True)
        (out / 'frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        (out / 'holdout.jsonl').write_text((BASE / source / 'holdout.jsonl').read_text())
        summary[source] = {**base[source], 'photos': len(rows), 'scenes': len({r['group'] for r in rows}),
                           'ids_sha256': hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()}
    (MERGED / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: {'photos': v['photos'], 'scenes': v['scenes']} for k, v in summary.items()}))
    return 0


def main(argc: int, *argv: str) -> int:
    args = list(argv[1:])
    if args == ['--verify']:
        report = verify()
        print(json.dumps({k: v for k, v in report.items() if k not in ('intrinsics_new_min', 'intrinsics_new_max', 'intrinsics_old_min', 'intrinsics_old_max')}, indent=1))
        return 0 if report['passed'] else 1
    if args == ['--make']:
        return make()
    train_more.MERGED = MERGED
    assert (MERGED / 'summary.json').exists(), 'run --make first'
    return train_more.main(argc, *argv)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
