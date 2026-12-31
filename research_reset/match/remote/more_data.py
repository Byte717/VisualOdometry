"""Extra training photos for the level field, kept apart from the set the current runs read (which is not touched).

    python -m research_reset.match.remote.more_data arkit|hypersim [--limit N]

Writes under DepthModelMax_Research/.scratch/more_data_20261228/: arkit_vga/ and hypersim_work/hypersim_vga/, each
with a frames.jsonl whose rows are all 'train', and status_<source>.json for ./progress.  Resumable; each source has a
hard byte cap.  Only scenes that no evaluation holds out:
  ARKit     one video per new visit, from the vod1 train buckets 0-79, outside V6 confirm/final, and none of VOD-E038's
            holdout (a superset of it is skipped)
  Hypersim  official train scenes not used yet, none sharing a volume with a development scene
This file lives in remote/ so that it does not change the code fingerprint of the training runs.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
# A later round reads and writes a different folder (MORE_DATA_ROOT), skips every visit already listed in the
# frames.jsonl files named by MORE_DATA_SKIP (os.pathsep-separated), and may set a smaller byte cap (MORE_DATA_ARKIT_CAP).
# With none of the three set, this is the first round exactly as it ran.
ROOT = Path(os.environ.get('MORE_DATA_ROOT') or REPO / 'DepthModelMax_Research/.scratch/more_data_20261228')
SKIP = [Path(p) for p in os.environ.get('MORE_DATA_SKIP', '').split(os.pathsep) if p]
os.environ['JEPA_SCRATCH'] = str(ROOT)              # the shared download ledger goes with the data

import cv2  # noqa: E402

from research_reset.jepa import data as small       # noqa: E402
from research_reset.match import bench, frames, hypersim  # noqa: E402
from research_reset.prep import net                 # noqa: E402
from research_reset.vodepth import cohort           # noqa: E402

ARKIT_VISITS, ARKIT_FRAMES = 400, 50
ARKIT_CAP = int(os.environ.get('MORE_DATA_ARKIT_CAP') or 12_000_000_000)
HYPERSIM_SCENES, HYPERSIM_CAP = 150, 4_000_000_000
HOLDOUT_SKIP = 150          # VOD-E038 holds out 80 ARKit visits (after dropping some build visits): the first 150 cover them
SEED = 'more-data-20261228'


def existing(name: str) -> list:
    path = bench.SCRATCH / name / 'frames.jsonl'
    return [json.loads(line) for line in path.read_text().splitlines()]


def save(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def status(source: str, **numbers) -> None:
    save(ROOT / ('status_%s.json' % source), json.dumps({'source': source, 'pid': os.getpid(), 'updated': time.time(), **numbers}))


# ---------------------------------------------------------------- ARKitScenes

def listing(store, url: str, name: str) -> list:
    path = ROOT / name
    if not path.exists():
        save(path, store.get_bytes(url, note=name).decode())
    with open(path) as f:
        return list(csv.DictReader(f))


def arkit_jobs(store) -> list:
    raw = listing(store, small.ARKIT + '/raw/metadata.csv', 'arkit_raw_metadata.csv')
    upsampling = listing(store, small.ARKIT + '/upsampling/metadata.csv', 'arkit_upsampling_metadata.csv')

    def trainable(r):
        visit = r['visit_id']
        return (r['fold'] == 'Training' and visit.isdigit() and cohort.bucket_of('ARKitScenes', visit) <= 79
                and cohort.firewall('ARKitScenes', visit, {'video': r['video_id']}) is None)

    listed = sorted({r['visit_id'] for r in upsampling if trainable(r)})
    held = set(net.deterministic_pick(listed, lambda g: 'ARKitScenes:%s' % g, HOLDOUT_SKIP, 'e038hold'))
    used = {r['group'] for r in existing('arkit_vga')}
    for path in SKIP:                                       # an earlier round's rooms (its confirmation rooms included)
        used |= {json.loads(line)['group'] for line in path.read_text().splitlines()}
    visits = collections.defaultdict(list)
    for r in raw:
        if trainable(r) and r['sky_direction'] in small.ROLL and r['visit_id'] not in held and r['visit_id'] not in used:
            visits[r['visit_id']].append(r)
    jobs = []
    for visit in net.deterministic_pick(sorted(visits), str, len(visits), SEED):
        r = net.deterministic_pick(visits[visit], lambda x: x['video_id'], 1, SEED + '-video')[0]
        jobs.append({'video': r['video_id'], 'fold': r['fold'], 'split': 'train', 'visit': visit,
                     'sky': r['sky_direction'], 'n': ARKIT_FRAMES})
    print('%d visits eligible (%d held out for another study, %d already used)' % (len(jobs), len(held), len(used)), flush=True)
    return jobs


def arkit(limit, plan=False) -> int:
    frames.DATA, frames.CAP = ROOT / 'arkit_vga', ARKIT_CAP       # the fetcher reads these when it runs
    store = frames.make_store()
    jobs = arkit_jobs(store)
    target = min(limit or ARKIT_VISITS, len(jobs))
    if plan:                                                # count only: no photo is fetched
        print('plan: %d videos would be fetched, cap %.2f GB, into %s' % (target, ARKIT_CAP / 1e9, frames.DATA), flush=True)
        return 0
    rows, good, failed, started, start_bytes = [], 0, [], time.time(), store.state['bytes']
    queue, running, full = iter(jobs), {}, False

    def report(finished=False):
        save(frames.DATA / 'frames.jsonl', ''.join(json.dumps(r) + '\n' for r in rows))
        status('arkit', done=good, planned=target, failed=len(failed), frames=len(rows), bytes=store.state['bytes'],
               cap=ARKIT_CAP, started=started, finished=finished, start_bytes=start_bytes, full=full)

    report()
    with ThreadPoolExecutor(8) as pool:
        def add():
            job = next(queue, None)
            if job is not None:
                running[pool.submit(frames.fetch_video, store, job)] = job
        for _ in range(min(target, 8)):
            add()
        while running:
            for task in wait(running, return_when=FIRST_COMPLETED)[0]:
                job = running.pop(task)
                try:
                    rows.extend(task.result())
                    good += 1
                except net.BudgetExceeded as error:
                    full = True
                    print('byte cap reached: %s' % error, flush=True)
                except Exception as error:                  # one bad video must not stop the rest
                    failed.append(job['video'])
                    print('video %s failed: %r' % (job['video'], error), flush=True)
                if not full and good + len(running) < target:
                    add()
                if good % 10 == 0:
                    print('%d/%d videos, %d frames, %.2f GB, %d failed' % (good, target, len(rows), store.state['bytes'] / 1e9,
                                                                        len(failed)), flush=True)
                report()
    report(finished=True)
    print('done: %d videos, %d frames, %.2f GB, %d failed' % (good, len(rows), store.state['bytes'] / 1e9, len(failed)), flush=True)
    return 0 if good >= target or full else 1


# ---------------------------------------------------------------- Hypersim

def volume(scene: str) -> str:
    return scene.rsplit('_', 1)[0]          # scenes of one volume can share a building


def hyper(limit) -> int:
    import h5py
    work = ROOT / 'hypersim_work'
    root = work / 'hypersim_vga'
    root.mkdir(parents=True, exist_ok=True)
    hypersim.DOWNLOAD_CAP = HYPERSIM_CAP
    disk = hypersim.DiskBudget(root, work, 0)
    disk.refresh()
    store = hypersim.RangeStore(root, disk)
    old = existing('hypersim_vga')
    used = {r['group'] for r in old}
    dev_volumes = {volume(r['group']) for r in old if r['split'] == 'dev'}
    target = limit or HYPERSIM_SCENES
    rows, good, failed, started, start_bytes, full = [], 0, [], time.time(), store.state['bytes'], False

    def report(finished=False):
        save(root / 'frames.jsonl', ''.join(json.dumps(r, allow_nan=False) + '\n' for r in rows))
        status('hypersim', done=good, planned=target, failed=len(failed), frames=len(rows), bytes=store.state['bytes'],
               cap=HYPERSIM_CAP, started=started, finished=finished, start_bytes=start_bytes, full=full)

    report()
    with store.session:
        public = hypersim.train_frames(hypersim.metadata(store, disk, hypersim.SPLIT))
        cameras = {r['scene_name']: r for r in hypersim.metadata(store, disk, hypersim.CAMERAS)}
        for scene in net.deterministic_pick(public, str, len(public), hypersim.SCENE_SALT):
            if good >= target:
                break
            if scene in used or volume(scene) in dev_volumes or len(public[scene]) < hypersim.PER_SCENE:
                continue
            try:
                width, height, K = hypersim.calibration(cameras.get(scene))
            except (ValueError, KeyError) as error:          # a camera model the preparation does not handle
                print('scene %s excluded: %s' % (scene, error), flush=True)
                continue
            try:
                got = hypersim.fetch_scene(store, disk, h5py, scene, public[scene], width, height, K)
            except net.BudgetExceeded as error:
                full = True
                print('cap reached: %s' % error, flush=True)
                break
            except (OSError, RuntimeError, ValueError, KeyError, zipfile.BadZipFile) as error:
                failed.append(scene)
                print('scene %s skipped: %r' % (scene, error), flush=True)
                if len(failed) > 30:
                    print('too many failures: stopping', flush=True)
                    break
                continue
            if got:
                rows.extend(got)
                good += 1
                print('%d/%d scenes, %d frames, %.2f GB' % (good, target, len(rows), store.state['bytes'] / 1e9), flush=True)
                report()
    report(finished=True)
    print('done: %d scenes, %d frames, %.2f GB, %d skipped' % (good, len(rows), store.state['bytes'] / 1e9, len(failed)), flush=True)
    return 0 if good >= target or full else 1


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('source', choices=('arkit', 'hypersim'))
    ap.add_argument('--limit', type=int, default=None, help='only this many videos or scenes (a trial)')
    ap.add_argument('--plan', action='store_true', help='ARKit only: list how many videos would be fetched, then stop')
    a = ap.parse_args(argv[1:])
    cv2.setNumThreads(1)
    if a.plan and a.source != 'arkit':
        ap.error('--plan is for arkit only')
    return arkit(a.limit, a.plan) if a.source == 'arkit' else hyper(a.limit)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
