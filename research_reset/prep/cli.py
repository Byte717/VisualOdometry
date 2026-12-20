"""Reproducible data-preparation CLI for the six MoGe-2 pilot datasets.

    python -m research_reset.prep.cli plan     --root R --mode pilot   [--datasets a,b] [--frames 30000]
    python -m research_reset.prep.cli run      --root R --mode sample|pilot [--cap-gb 2] [--keep-raw]      # fetch -> convert -> (delete raw), resumable
    python -m research_reset.prep.cli verify   --root R                                                   # integrity + decode + sanity; corrupted instances are removed
    python -m research_reset.prep.cli manifest --root R                                                   # corpus manifest + upstream data config
    python -m research_reset.prep.cli status   --root R
    python -m research_reset.prep.cli validate --root R --datasets ...                                    # real-sample checks + figures (checks.py)

Layout under R:  raw/ (disposable downloads), prepared/<Dataset>/<scene>/<frame>/{image.jpg,depth.png,meta.json}, state/, manifests/, logs/, download_state.json,
provenance.jsonl.  Every command is idempotent; `run` skips groups whose state file says `done`.  Modes: `sample` (2 scenes x 3 frames per dataset: adapter
validation, a few MB each) and `pilot` (published weights x total frames, scene-diverse).  Nothing is fetched from a gated source that the owner has not accepted;
IRS is manual (place the owner-downloaded archive under R/raw/irs)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from research_reset.prep import common as C
from research_reset.prep import net

ROOT_REPO = Path(__file__).resolve().parents[2]


def registry():
    from research_reset.prep.arkit import ARKitScenes
    from research_reset.prep.av2 import Argoverse2
    from research_reset.prep.hypersim import Hypersim
    from research_reset.prep.irs import IRS
    from research_reset.prep.taskonomy import Taskonomy
    from research_reset.prep.tartanair import TartanAir
    return {c.name: c for c in (Hypersim, TartanAir, IRS, ARKitScenes, Taskonomy, Argoverse2)}


def git_rev() -> str:
    try:
        r = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT_REPO, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'research_reset'], cwd=ROOT_REPO, capture_output=True, text=True).stdout.strip()
        return r + ('+dirty' if dirty else '')
    except Exception:
        return 'unknown'


class Ctx:
    def __init__(self, a):
        self.root = Path(a.root)
        self.shard_i, self.shard_n = (int(v) for v in str(a.shard).split('/'))
        self.cap = int(float(a.cap_gb) * 1e9)
        self.store = net.Store(self.root, self.cap // self.shard_n, shard='' if self.shard_n == 1 else f'_{self.shard_i}of{self.shard_n}')
        self.raw = self.root / 'raw'
        self.prepared = self.root / 'prepared'
        self.state = self.root / 'state'
        for d in (self.raw, self.prepared, self.state, self.root / 'manifests', self.root / 'logs'):
            d.mkdir(parents=True, exist_ok=True)
        reg = registry()
        names = [n for n in (a.datasets.split(',') if a.datasets else list(reg))]
        names = [next((k for k in reg if k.lower() == n.lower()), n) for n in names]
        bad = [n for n in names if n not in reg]
        if bad:
            raise SystemExit(f'unknown dataset(s): {bad}; known: {list(reg)}')
        self.names = names
        self.ds = {n: reg[n](self.store, self.raw) for n in names}
        self.mode = a.mode
        if a.mode == 'sample' and 'Hypersim' in self.ds:
            self.ds['Hypersim'].validation_extras = True     # GT normals / entity ids are fetched only for validation
        self.frames = int(a.frames)
        self.seed = int(a.seed)
        self.keep_raw = a.keep_raw
        self.group_timeout = a.group_timeout
        self.log_path = self.root / 'logs' / f'prep_{time.strftime("%Y%m%d_%H%M%S")}.log'

    def log(self, *m):
        line = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in m)
        print(line, flush=True)
        with open(self.log_path, 'a') as f:
            f.write(line + '\n')

    def available(self):
        """Datasets that can run now (manual datasets need their files)."""
        out = []
        for n, d in self.ds.items():
            if d.manual and not (self.raw / n.lower()).exists():
                self.log(f'[skip] {n}: manual dataset, nothing under {self.raw / n.lower()}')
                continue
            out.append(n)
        return out

    def targets(self, names):
        if self.mode == 'sample':
            return {n: 0 for n in names}
        return C.frames_per_dataset(names, self.frames)


def cmd_plan(x: Ctx):
    names = x.available()
    t = x.targets(names)
    w = C.published_weights(names)
    tot = 0
    for n in names:
        groups = x.ds[n].plan(t[n], x.mode, x.seed)
        nf = sum(len(g.items) for g in groups) or (t[n] if x.mode == 'pilot' else sum(g.info.get('per_group', 3) for g in groups))
        est = nf * x.ds[n].est_bytes_per_frame()
        tot += est
        x.log(f'{n:12s} weight {w[n]:.4f}  groups {len(groups):4d}  target frames {t[n]:6d}  ~download {est / 1e9:6.2f} GB  licence: {x.ds[n].licence}')
    x.log(f'TOTAL estimated download {tot / 1e9:.2f} GB (cap {x.cap / 1e9:.1f} GB); free disk {shutil.disk_usage(x.root).free / 1e9:.0f} GB')


def _state_file(x: Ctx, g):
    return x.state / g.dataset / (hashlib.sha1(g.scene.encode()).hexdigest()[:12] + '.json')


def convert_item(x: Ctx, ds, item, rec):
    s, ex = ds.load(item)
    d = C.write_instance(x.prepared, item, s, sky=ex.get('sky'), jpeg=ex.get('jpeg'), extra={'tool': C.TOOL_VERSION})
    rec.append({'rel': f'{item.dataset}/{item.rel}', 'image_sha256': net.sha256_file(d / 'image.jpg'), 'depth_sha256': net.sha256_file(d / 'depth.png'),
                'valid_fraction': float(s.valid.mean()), 'hw': list(s.hw)})


def _arm_watchdog(seconds: int, what: str) -> None:
    """Abort a group that makes no progress (a stalled connection must not burn paid GPU-host time); the group is logged as failed and retried by the next run."""
    import signal
    if not hasattr(signal, 'setitimer'):
        return
    if seconds <= 0:
        signal.setitimer(signal.ITIMER_REAL, 0)
        return

    def _h(signum, frame):
        raise TimeoutError(f'watchdog: {what} exceeded {seconds} s')
    signal.signal(signal.SIGALRM, _h)
    signal.setitimer(signal.ITIMER_REAL, seconds)


def cmd_run(x: Ctx):
    names = x.available()
    t = x.targets(names)
    free = shutil.disk_usage(x.root).free
    for n in names:
        ds = x.ds[n]
        groups = ds.plan(t[n], x.mode, x.seed)
        need = sum(len(g.items) or g.info.get('per_group', 3) for g in groups) * ds.est_bytes_per_frame()
        if need * 1.3 > free:
            raise SystemExit(f'{n}: needs ~{need / 1e9:.1f} GB, only {free / 1e9:.1f} GB free')
        x.log(f'== {n}: {len(groups)} groups, mode {x.mode}')
        n_ok = n_fail = 0
        for gi, g in enumerate(groups):
            if gi % x.shard_n != x.shard_i:
                continue
            sf = _state_file(x, g)
            if sf.exists() and json.loads(sf.read_text()).get('status') == 'done':
                n_ok += 1
                continue
            try:
                _arm_watchdog(int(x.group_timeout), f'{n} {g.scene}')
                ds.fetch(g)
                recs = []
                for it in g.items:
                    convert_item(x, ds, it, recs)
                sf.parent.mkdir(parents=True, exist_ok=True)
                sf.write_text(json.dumps({'status': 'done', 'scene': g.scene, 'frames': [i.frame for i in g.items], 'items': [{'scene': i.scene, 'frame': i.frame, 'info': i.info} for i in g.items], 'instances': recs, 'time': time.time()}))
                with open(x.root / 'manifests' / f'instances_{n}.jsonl', 'a') as f:
                    for r in recs:
                        f.write(json.dumps(r) + '\n')
                if not x.keep_raw and not ds.manual:
                    ds.cleanup(g)
                n_ok += 1
                _arm_watchdog(0, '')
            except net.BudgetExceeded as e:
                x.log(f'[STOP] {e}')
                raise SystemExit(2)
            except Exception as e:
                n_fail += 1
                x.log(f'[FAIL] {n} {g.scene}: {type(e).__name__}: {e}')
                with open(x.root / 'logs' / 'failures.log', 'a') as f:
                    f.write(f'{n} {g.scene}\n{traceback.format_exc()}\n')
            if (gi + 1) % 25 == 0:
                x.log(f'   {n}: {gi + 1}/{len(groups)} groups, {x.store.state["bytes"] / 1e6:.0f} MB downloaded')
        _arm_watchdog(0, '')
        info = C.finalize_dataset(x.prepared, n, {}) if x.shard_n == 1 else {'note': 'shard: indices are written by `manifest`'}
        x.log(f'== {n} done: {n_ok} ok, {n_fail} failed; {info}; shard downloaded {x.store.state["bytes"] / 1e6:.0f} MB')


def cmd_verify(x: Ctx):
    import cv2
    compat_ok = None
    from research_reset.training import compat
    compat.install()
    from moge.utils.io import read_depth
    bad = 0
    for n in x.names:
        p = x.root / 'manifests' / f'instances_{n}.jsonl'
        if not p.exists():
            continue
        recs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        n_bad = 0
        for r in recs:
            d = x.prepared / r['rel']
            why = None
            try:
                if net.sha256_file(d / 'image.jpg') != r['image_sha256'] or net.sha256_file(d / 'depth.png') != r['depth_sha256']:
                    why = 'checksum mismatch'
                else:
                    im = cv2.imread(str(d / 'image.jpg'))
                    dep = read_depth(d / 'depth.png')
                    meta = json.loads((d / 'meta.json').read_text())
                    import numpy as np
                    if im is None or im.shape[:2] != dep.shape:
                        why = 'image/depth shape mismatch'
                    elif not np.isfinite(dep).any():
                        why = 'no finite depth'
                    elif np.nanmin(np.where(np.isfinite(dep), dep, np.nan)) <= 0:
                        why = 'non-positive depth'
                    elif not np.isfinite(np.array(meta['intrinsics'])).all():
                        why = 'bad intrinsics'
            except Exception as e:
                why = f'{type(e).__name__}: {e}'
            if why:
                n_bad += 1
                x.log(f'[CORRUPT] {r["rel"]}: {why} -> removed (re-run `run` to refetch)')
                shutil.rmtree(d, ignore_errors=True)
                for sf in (x.state / n).glob('*.json'):
                    sj = json.loads(sf.read_text())
                    if r['rel'].split('/', 1)[1].startswith(sj.get('scene', '\0') + '/'):
                        sf.unlink()
        x.log(f'verify {n}: {len(recs) - n_bad}/{len(recs)} ok')
        bad += n_bad
    if bad:
        for n in x.names:
            C.finalize_dataset(x.prepared, n, {})
    raise SystemExit(1 if bad else 0)


def cmd_manifest(x: Ctx):
    from research_reset.training import compat
    for n in x.names:
        if (x.prepared / n).exists():
            C.finalize_dataset(x.prepared, n, {})                  # (re)write the indices after sharded runs
    names = [n for n in x.names if (x.prepared / n / '.index.txt').exists()]
    weights = C.published_weights(names)
    pub = json.loads(C.PUBLISHED_UPSTREAM_CONFIG.read_text())
    cfg_ds = {d['name']: d for d in pub['data']['datasets']}
    man = {'tool': C.TOOL_VERSION, 'tool_code_digest': C.code_digest(), 'repo_commit': git_rev(), 'mode': x.mode, 'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           'upstream_config_sha256': hashlib.sha256(C.PUBLISHED_UPSTREAM_CONFIG.read_bytes()).hexdigest(), 'datasets': {}, 'weights_renormalised': weights,
           'bytes_downloaded': sum(json.loads(p.read_text())['bytes'] for p in x.root.glob('download_state*.json')), 'provenance_file_sha256': net.sha256_file(x.root / 'provenance.jsonl') if (x.root / 'provenance.jsonl').exists() else None,
           'excluded_by_rule': 'V6 confirm/final buckets of ARKitScenes (visit_id/video_id) and Argoverse2 (log_id) are never fetched; ETH3D locked scenes are not part of the corpus'}
    data_cfg = []
    for n in names:
        info = C.finalize_dataset(x.prepared, n, {})
        scenes = sorted({l.rsplit('/', 1)[0] for l in (x.prepared / n / '.index.txt').read_text().split()})
        man['datasets'][n] = {**info, 'published_weight': C.SPECS[n].weight, 'renormalised_weight': weights[n], 'label_type': C.SPECS[n].label_type, 'licence': x.ds[n].licence,
                              'licence_ref': x.ds[n].licence_ref, 'conventions': x.ds[n].conventions(), 'scene_ids_sha256': hashlib.sha256('\n'.join(scenes).encode()).hexdigest(),
                              'index_files': {k: hashlib.sha256((x.prepared / n / f'.index.{k}.txt').read_bytes()).hexdigest() for k in ('train', 'dev', 'held') if (x.prepared / n / f'.index.{k}.txt').exists()}}
        d = dict(cfg_ds[n]); d['path'] = f'${{DATA_ROOT}}/{n}'; d['weight'] = C.SPECS[n].weight; d['index'] = '.index.train.txt'
        if n in ('ARKitScenes', 'Argoverse2'):                 # raw labels have unknown pixels (holes / sparse LiDAR): they must be IGNORED by the mask loss, not taught as sky or as valid
            d['finite_depth_mask'] = 'only_known'
        d['depth_unit'] = 1                                    # we store metres (the published ARKit entry reads millimetres: 0.001)
        d.pop('depth', None)                                   # published configs read the refined `depth_completed.png`; our labels are `depth.png` (documented deviation)
        data_cfg.append(d)
    (x.root / 'manifests' / 'corpus_manifest.json').write_text(json.dumps(man, indent=1))
    (x.root / 'manifests' / 'data_config.json').write_text(json.dumps({**{k: v for k, v in pub['data'].items() if k != 'datasets'}, 'datasets': data_cfg}, indent=1))
    x.log(f'manifest written for {names}; weights {weights}')


def cmd_status(x: Ctx):
    tot = 0
    for n in x.names:
        p = x.prepared / n
        inst = len(list(p.rglob('meta.json'))) if p.exists() else 0
        size = sum(f.stat().st_size for f in p.rglob('*') if f.is_file()) if p.exists() else 0
        groups = len(list((x.state / n).glob('*.json'))) if (x.state / n).exists() else 0
        tot += size
        x.log(f'{n:12s} instances {inst:6d}  groups done {groups:5d}  prepared {size / 1e9:6.2f} GB')
    raw = sum(f.stat().st_size for f in x.raw.rglob('*') if f.is_file()) if x.raw.exists() else 0
    dl = sum(json.loads(p.read_text())['bytes'] for p in x.root.glob('download_state*.json'))
    x.log(f'prepared total {tot / 1e9:.2f} GB, raw {raw / 1e9:.2f} GB, downloaded (cumulative, all shards) {dl / 1e9:.3f} GB of cap {x.cap / 1e9:.1f} GB; free disk {shutil.disk_usage(x.root).free / 1e9:.0f} GB')


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(prog='prepare_data', description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=['plan', 'run', 'verify', 'manifest', 'status', 'validate'])
    ap.add_argument('--root', required=True)
    ap.add_argument('--mode', default='sample', choices=['sample', 'pilot'])
    ap.add_argument('--datasets', default='')
    ap.add_argument('--frames', default=30000)
    ap.add_argument('--seed', default=0)
    ap.add_argument('--cap-gb', default=2.0, help='cumulative download cap in GB (persisted across runs)')
    ap.add_argument('--keep-raw', action='store_true')
    ap.add_argument('--shard', default='0/1', help='i/n: process groups with index %% n == i (run n processes in parallel, then `manifest`)')
    ap.add_argument('--group-timeout', default=600, help='watchdog seconds per scene group (fetch + convert)')
    a = ap.parse_args(argv[1:])
    x = Ctx(a)
    if a.cmd == 'validate':
        from research_reset.prep import checks
        return checks.run(x)
    {'plan': cmd_plan, 'run': cmd_run, 'verify': cmd_verify, 'manifest': cmd_manifest, 'status': cmd_status}[a.cmd](x)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
