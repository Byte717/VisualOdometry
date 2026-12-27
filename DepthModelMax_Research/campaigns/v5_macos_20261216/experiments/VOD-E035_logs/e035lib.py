"""VOD-E035 (Amendment 35) shared helpers of the driver: paths, pins, folds, guards, records.

The driver lives in <campaign>/experiments/VOD-E035_logs/ (or anywhere, with --repo / E035_REPO).  Nothing under
research_reset/ is changed.  Exit codes: 0 pass, 1 check failed, 2 usage, 3 HOLD (needs a person), 4 memory stop (run
the same command again to continue; run_e035.sh does so itself after memory has recovered), 5 disk stop, 6 not done yet
(only from "stages_e035.py check STAGE").

Command line:
  python e035lib.py code-event [--repo R]     prints the events.jsonl line with the driver sha256s.  The lead appends it;
                                              the driver never writes it, and no registered stage runs without it.
      [--accept-core ID ...]                  finished work of these older driver versions stays valid (core ids are in
                                              the done markers); without it such work gives a HOLD.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

AMENDMENT = 35
EXPERIMENT = 'VOD-E035'
FAMILIES = ('ARKitScenes', 'Argoverse2', 'Taskonomy')
TOKENS = 1200
SEED = 20261224
DRAWS = 10_000
N_OUTER, N_INNER = 3, 3
N_TRAIN, N_GROUPS, N_DEV = 132, 33, 104
PAIRS = tuple(f'{a}-{a + 1}' for a in range(1, 18, 2))
REFIT_BLOCKS = tuple(range(5, 19))
EPS_GRID = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, float('inf'))
CLS_WEIGHT = 50.0
BUDGET = 37_129_728
SOLVE_BUDGET = 37_128_192       # BUDGET would allow 1,536 more parameters than H0; section 4 also says "H0's count or fewer"
BUDGET_NOTE = ('the constrained knapsack is solved with budget 37,128,192, not the 37,129,728 of Amendment 35 section 4: '
               'the same section requires H0\'s parameter count or fewer (220,907,008), and 37,129,728 allows 220,908,544')
STATS_NOTE = ('The 48 closed-form statistics frames are train frames and are the same in every fold, H0 included; some '
              'come from held-out groups.  Held out applies to the SW weights and the O3 refit, not to those statistics.')
TRUNK_CAP = 220_908_544
H0_BACKBONE_PARAMS = 220_907_008
TOTAL_CAP = 248_176_158
WIDTH_CREDIT = 7_343_616
ARMS = ('P', 'A', 'W')
LABELS = {'P': 'e035P', 'A': 'e035A', 'W': 'e035W'}
H0_LABEL = 'hyb221pkg'

IDENTITY = '5191b9f7b90afa7139a49ea807b74719df09cb7659365bc4f69b5c3686e6438f'
PACKAGE_SHA = 'd4700c602faaf0394ef18bdaf9012cf6db36bfce75deadcc24fd5a7deebebcaa'
PACKAGE_BYTES = 989_942_965
H0_DIGEST = '13b3f2688ee528382194c60b1d0fd984818c563230b3cb7e07a3df1f9cfddda2'
MLP_PLAN_DIGEST = '4236ae27d8790c90e569f772cce632eca4f53f7a0822d83b045d6b933d20b318'
RANK_MAP_DIGEST = '1d9abaa5e22eba94f5b613bc2139662b797a035504c446617c0a109997330e15'
VERIFY_SHA = '5add719c2f60b7d3f6d0dac244edbabf10912e05084735ff1cb3463b2700ee7c'
BUILD_SHA = '21826521b884fcfa8dc39dcc40c282b875930bd27a6b0cf312fa5b1e058d2bbd'
E024_CSV_SHA = '2f02388535cac9312b83523a2bf7317a8fed0d092619eb29aba6abb78cea88b6'
ROWS_EQ_SHA = 'db6ce06bb562c8d644ce3d3c6214bf9a43ec90852f6d6e8284c09183f6099dba'
MANIFEST_SHA = '1c17052f0912f4bb7275d60480bb90d4c79cb4ad990695157ce1334695f88673'
SPECTRA_SHA = '979d4b1372a2e6866d423a3bd6c3c2765e60b638c87674d6ea11b19e8ca265fb'
COMPOSED_SHA = '568c469d74110630446f8804ba23c4d07c7eece6030b7b406b7f4ac1a490420a'
COMPOSED_PAIR_SHA = {
    '5-6': '1ce5f3f9592f46b23d53c4822cbe577dfff332fca63692e03a1a28c72f9af102',
    '7-8': '096fe8cd8f2def3b15b2d33773e87d41ed0b6b46fa8d9d9c189d2ecbc0b4b6e9',
    '9-10': '8ba7a5c810cefec14b73ffc22a3fd432e505e250954af8311c8aed6e24545fbc',
    '11-12': '7bf1936fc826030a06f0fe5d49692ff9e8ddce25c31e4050edc24771b4cc736d',
    '13-14': '29841d7b20b29915deb83555e70315205e543a0603a511a17212abb1b9b5709e',
    '15-16': '2cec0f9223d5d1f715d3ab3040b38627088a8a4c7bb7cc6ea94063c03cc5b261',
    '17-18': '49e9ccafa931ac1b693f2d2a46afac4a9de4a0a6ac067d0ed28ce423f55531f0'}

E024_ROW = 'vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev'
DRIVER_FILES = ('e035lib.py', 'e035model.py', 'e035sw.py', 'e035o3.py', 'e035stats.py', 'stages_e035.py',
                'run_e035.sh', 'monitor_e035.sh')
CORE_FILES = tuple(n for n in DRIVER_FILES if n.endswith('.py'))        # what computes and judges the results
CAMPAIGN_REL = Path('DepthModelMax_Research/campaigns/v5_macos_20261216')
SCRATCH_REL = Path('DepthModelMax_Research/.scratch/v5_macos_20261216')

DISK_CAP = 25_000_000_000
MIN_FREE_PCT = 20
MAX_SWAP_GROWTH_MIB = 768.0
BUILD_BYTES = 8_000_000_000             # room asked for before a HYB build, teacher already loaded (measured: 6 GB more)
RESTART_FREE_PCT = 55                   # run_e035.sh restarts a stopped stage at this level: build room plus the teacher

EXIT_OK, EXIT_FAIL, EXIT_USAGE, EXIT_HOLD, EXIT_GUARD, EXIT_DISK, EXIT_NOT_DONE = 0, 1, 2, 3, 4, 5, 6


class Hold(RuntimeError):
    """Stop and leave the decision to a person (exit 3)."""


class CheckFailed(RuntimeError):
    """A registered check failed (exit 1)."""


class GuardStop(RuntimeError):
    """A memory limit was reached (exit 4); finished work is kept."""


class DiskStop(GuardStop):
    """The scratch limit was reached (exit 5); waiting does not help."""


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def check_sha(path, want: str) -> str:
    try:
        got = sha256_file(path)
    except OSError as e:
        raise CheckFailed(f'{path} is unreadable ({type(e).__name__})')
    if got != want:
        raise CheckFailed(f'{path}: sha256 {got} != {want}')
    return got


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str) + '\n')
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


# ------------------------------------------------------------------------------------------------ repo and paths
def valid_repo(p) -> bool:
    return (Path(p) / 'research_reset' / 'vodepth').is_dir() and (Path(p) / CAMPAIGN_REL).is_dir()


def repo_root(explicit=None) -> Path:
    for label, value in (('--repo', explicit), ('E035_REPO', os.environ.get('E035_REPO'))):
        if value:
            p = Path(value).resolve()
            if not valid_repo(p):
                raise Hold(f'{label} {p} lacks research_reset/vodepth or {CAMPAIGN_REL}')
            return p
    for p in Path(__file__).resolve().parents:
        if valid_repo(p):
            return p
    raise Hold('repository root not found: pass --repo or set E035_REPO')


class Paths:
    """Inputs (read only) and outputs.  With smoke=True every output lies under SMOKE_NOT_REGISTERED."""

    def __init__(self, repo, smoke: bool = False):
        self.repo, self.smoke = Path(repo), bool(smoke)
        self.campaign = self.repo / CAMPAIGN_REL
        self.x = self.campaign / 'experiments'
        self.scratch = self.repo / SCRATCH_REL
        self.vod = self.scratch / 'vod'
        self.native = self.vod / 'data' / 'native' / 'frames.jsonl'
        self.package = self.vod / 'exports' / 'HYB221_opencheck_20261225' / 'hyb221.pt'
        self.export_check = self.campaign / 'session_reports' / 'hyb221_export_check'
        self.events = self.campaign / 'events.jsonl'
        self.spectra = self.x / 'VOD-E020_wf_ps' / 'spectra.json'
        self.composed = self.x / 'VOD-E024_composed_cap' / 'composed.json'
        self.composed_pairs = self.x / 'VOD-E024_composed_cap' / 'composed_pairs'
        self.wridge_plan = self.x / 'VOD-E018_wridge_plan'
        self.h0_row = self.x / 'VOD-E034_g34b_device' / 'hyb221pkg_dev'
        self.h0_gate = self.x / 'VOD-E034_g34b_device' / 'g34b.json'
        self.e024_row = self.x / 'VOD-E024_eval' / E024_ROW
        self.rows_eq = self.x / 'VOD-A26merge_logs' / 'rows_eq.py'
        if smoke:
            base = Path(os.environ.get('E035_SMOKE_DIR') or Path(__file__).resolve().parent / 'smoke')
            base = base / 'SMOKE_NOT_REGISTERED'
            self.logs, prefix, scratch_out = base / 'logs', 'SMOKE_', base
            out = base
        else:
            self.logs, prefix = self.x / 'VOD-E035_logs', 'VOD-E035_'
            out, scratch_out = self.x, self.vod
        self.folds = self.logs / 'folds.json'
        self.knockin = out / f'{prefix}knockin'
        self.sw = out / f'{prefix}sw'
        self.gate = out / f'{prefix}gate'
        self.reads = out / f'{prefix}reads'
        self.trainread = out / f'{prefix}trainread'
        self.analysis = out / f'{prefix}analysis'
        self.preds = scratch_out / 'cache' / 'e035_heldout_predictions'
        self.resume = scratch_out / 'cache' / 'e035_resume'         # temporary: cleared when a stage has finished
        self.export = scratch_out / 'exports' / f'{prefix}primary'
        self.smoke_data = out / 'SMOKE_synthetic_labels' if smoke else None

    def composed_file(self, tag: str) -> Path:
        return self.sw / f'composed_{tag}.json'

    @property
    def decision(self) -> Path:
        return self.gate / 'decision.json'


def use_repo(repo) -> None:
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


# ------------------------------------------------------------------------------------------------ frames and folds
def split_frames(P: Paths):
    """(train frames, dev ids, dev groups) from the native manifest; the split and the bucket are recomputed by
    teacher_eval.read_frames, which refuses a mislabelled frame.  Only manifest metadata is read here."""
    from research_reset.vodepth import teacher_eval as TE
    check_sha(P.native, MANIFEST_SHA)
    recs = TE.read_frames(P.native, 'error')
    train = [dict(id=r['id'], family=r['family'], group=r['group'], bucket=int(r['bucket']),
                  path=str(P.native.parent / r['npz'])) for r in recs if r['split'] == 'train']
    other = [r for r in recs if r['split'] != 'train']
    dev_ids, dev_groups = {r['id'] for r in other}, {(r['family'], r['group']) for r in other}
    if len(train) != N_TRAIN or len({(f['family'], f['group']) for f in train}) != N_GROUPS \
            or {f['family'] for f in train} != set(FAMILIES):
        raise CheckFailed(f'native manifest: {len(train)} train frames, not the registered {N_TRAIN} in {N_GROUPS} groups')
    require_train(train, dev_ids, dev_groups)
    return sorted(train, key=lambda f: (f['family'], f['group'], f['id'])), dev_ids, dev_groups


def require_train(frames, dev_ids, dev_groups) -> None:
    """Every fitting, weighting and gate set passes here: no dev frame id, dev group or non-train bucket."""
    for f in frames:
        if f['id'] in dev_ids or (f['family'], f['group']) in dev_groups or not 0 <= int(f['bucket']) < 80:
            raise CheckFailed(f'frame {f["id"]} ({f["family"]}/{f["group"]}) is not a train frame; refusing')


def round_robin(groups, tag: str, n: int) -> dict:
    """{(family, group): fold}: per family, groups in sha256('<tag>:<family>:<group>') order, assigned 0, 1, .. n-1, 0, .."""
    out = {}
    for fam in sorted({f for f, _ in groups}):
        own = sorted({g for f, g in groups if f == fam}, key=lambda g: sha256_text(f'{tag}:{fam}:{g}'))
        for i, g in enumerate(own):
            out[(fam, g)] = i % n
    return out


def make_folds(frames) -> dict:
    """The frozen fold record: 3 outer folds, and 3 inner folds inside each fit set (outer fold f left out, or 'final')."""
    groups = {(f['family'], f['group']) for f in frames}
    outer = round_robin(groups, 'vod-e035-fold', N_OUTER)
    inner = {}
    for tag in [*map(str, range(N_OUTER)), 'final']:
        fit = {g for g in groups if tag == 'final' or outer[g] != int(tag)}
        inner[tag] = {'/'.join(k): v for k, v in sorted(round_robin(fit, 'vod-e035-inner', N_INNER).items())}
    return dict(outer={'/'.join(k): v for k, v in sorted(outer.items())}, inner=inner,
                frames={f['id']: '/'.join((f['family'], f['group'])) for f in frames})


def check_folds(doc: dict, frames) -> None:
    outer, key = doc['outer'], {f['id']: f'{f["family"]}/{f["group"]}' for f in frames}
    if doc['frames'] != key or set(outer) != set(key.values()):
        raise CheckFailed('folds.json does not describe the present train frames')
    for tag, inner in doc['inner'].items():
        want = {g for g, f in outer.items() if tag == 'final' or f != int(tag)}
        if set(inner) != want:
            raise CheckFailed(f'folds.json: inner folds of {tag} are not its fit groups')


def fold_sets(doc: dict, frames, tag: str):
    """(fit frames, held-out frames, {frame id: inner fold}) of fold tag '0' / '1' / '2' / 'final'; group-disjoint."""
    g = {f['id']: f'{f["family"]}/{f["group"]}' for f in frames}
    held = [f for f in frames if tag != 'final' and doc['outer'][g[f['id']]] == int(tag)]
    fit = [f for f in frames if tag == 'final' or doc['outer'][g[f['id']]] != int(tag)]
    if {g[f['id']] for f in held} & {g[f['id']] for f in fit}:
        raise CheckFailed(f'fold {tag}: fit and held-out groups overlap')
    return fit, held, {f['id']: int(doc['inner'][tag][g[f['id']]]) for f in fit}


def smoke_folds(frames) -> tuple:
    """Smoke only: one frame per family in outer folds 0 and 1 (6 frames); inner fold = family index."""
    outer = round_robin({(f['family'], f['group']) for f in frames}, 'vod-e035-fold', N_OUTER)
    pick = []
    for fam in FAMILIES:
        for k in (0, 1):
            pick.append(next(f for f in frames if f['family'] == fam and outer[(fam, f['group'])] == k))
    o = {f'{f["family"]}/{f["group"]}': outer[(f['family'], f['group'])] for f in pick}
    inner = {tag: {g: FAMILIES.index(g.split('/')[0]) for g, k in o.items() if tag == 'final' or k != int(tag)}
             for tag in ('0', '1', '2', 'final')}
    return pick, dict(outer=o, inner=inner, frames={f['id']: f'{f["family"]}/{f["group"]}' for f in pick}, smoke=True)


# ------------------------------------------------------------------------------------------------ guards
def mac_memory():
    """(swap used MiB, system free %)."""
    swap = subprocess.check_output(['sysctl', '-n', 'vm.swapusage'], text=True)
    pres = subprocess.check_output(['memory_pressure', '-Q'], text=True)
    return float(re.search(r'used = ([0-9.]+)M', swap)[1]), int(re.search(r'free percentage: (\d+)%', pres)[1])


def guard_reason(free_pct, swap, swap0, footprint):
    if free_pct < MIN_FREE_PCT:
        return f'free memory {free_pct}% < {MIN_FREE_PCT}%'
    if swap - swap0 > MAX_SWAP_GROWTH_MIB:
        return f'swap grew {swap - swap0:.0f} MiB > {MAX_SWAP_GROWTH_MIB:.0f} MiB'
    if footprint is not None and footprint > DISK_CAP:
        return f'scratch footprint {footprint} B > {DISK_CAP} B'
    return None


class Guard:
    """guard(label): stops with GuardStop on the registered limits.  Memory is read at most every 5 s and the scratch
    folder walked at most every 60 s (force=True: now).  Swap growth counts from E035_SWAP0_MIB: the driver's start, or
    its last restart after a memory stop."""

    def __init__(self, P: Paths):
        self.P = P
        swap, free = mac_memory()
        env = os.environ.get('E035_SWAP0_MIB')
        self.swap0 = min(swap, float(env)) if env else swap
        self.t_mem = self.t_disk = 0.0
        self('start', force=True)
        log(f'guard: free {free}%, swap {swap:.0f} MiB (baseline {self.swap0:.0f}), footprint {self.footprint}')

    def __call__(self, label: str, extra: int = 0, force: bool = False) -> None:
        from research_reset.vodepth import assets as A
        t = time.time()
        if t - self.t_disk > 60 or force:
            self.footprint = A.footprint(self.P.scratch, cap=None, min_free=None)
            self.t_disk = t
        if t - self.t_mem > 5 or force:
            swap, free = mac_memory()
            self.t_mem = t
            why = guard_reason(free, swap, self.swap0, self.footprint + extra)
            if why:
                raise (DiskStop if 'footprint' in why else GuardStop)(f'{label}: {why}')

    def headroom(self, label: str, need: int) -> None:
        """Before a large allocation: stop now if `need` bytes would take free memory under the limit."""
        ram, free = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True)), mac_memory()[1]
        if free - 100 * need / ram < MIN_FREE_PCT:
            raise GuardStop(f'{label}: free memory {free}% is not enough for {need / 1e9:.1f} GB above the '
                            f'{MIN_FREE_PCT}% limit')

    def room_for(self, size: int, reserve: int = 1_500_000_000) -> bool:
        """Whether an optional temporary file fits under the disk cap with `reserve` bytes left for the real outputs."""
        from research_reset.vodepth import assets as A
        self.footprint = A.footprint(self.P.scratch, cap=None, min_free=None)
        return self.footprint + size + reserve <= DISK_CAP

    def watch(self, label: str, every: float = 5.0) -> 'Watch':
        return Watch(self, label, every)


class Watch:
    """with guard.watch(label): the memory limits are also checked every few seconds inside a long call that has no check
    of its own (the HYB build).  A breach stops the call with GuardStop.  Main thread only."""

    def __init__(self, guard: Guard, label: str, every: float):
        self.guard, self.label, self.every, self.why, self.done = guard, label, every, None, threading.Event()

    def _run(self) -> None:
        while not self.done.wait(self.every):
            swap, free = mac_memory()
            self.why = guard_reason(free, swap, self.guard.swap0, None)
            if self.why:
                signal.pthread_kill(threading.main_thread().ident, signal.SIGUSR1)
                return

    def _stop(self, *_):
        raise GuardStop(f'{self.label}: {self.why}')

    def __enter__(self):
        self.old = signal.signal(signal.SIGUSR1, self._stop)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.done.set()
        try:
            self.thread.join()
            signal.signal(signal.SIGUSR1, self.old)
        except GuardStop:           # the signal arrived only now
            signal.signal(signal.SIGUSR1, self.old)
        if self.why and not isinstance(exc, GuardStop):     # e.g. the call turned the stop into another error
            raise GuardStop(f'{self.label}: {self.why}')
        return False


class Store:
    """Temporary resume files of one stage, so that a memory stop costs minutes and not a build plus a refit.  Every file
    is bound to `key` (code, inputs) and to its own sha256; anything else is ignored.  clear() removes them: no fold
    model stays on disk."""

    def __init__(self, folder: Path, key: dict, guard=None):
        self.dir, self.key, self.guard = Path(folder), json.dumps(key, sort_keys=True, default=str), guard

    def save(self, name: str, obj: dict, size: int) -> bool:
        import torch
        if self.guard is not None and not self.guard.room_for(size):
            log(f'resume file {name} not written: no room under the disk cap (a stop would repeat this part)')
            return False
        self.dir.mkdir(parents=True, exist_ok=True)
        p, tmp = self.dir / f'{name}.pt', self.dir / f'{name}.pt.tmp'
        torch.save(obj, tmp)
        self.dir.joinpath(f'{name}.json').unlink(missing_ok=True)
        os.replace(tmp, p)
        write_json(self.dir / f'{name}.json', dict(key=self.key, sha256=sha256_file(p)))
        return True

    def load(self, name: str):
        import torch
        p, j = self.dir / f'{name}.pt', self.dir / f'{name}.json'
        if not (p.is_file() and j.is_file()):
            return None
        rec = read_json(j)
        if rec['key'] != self.key or rec['sha256'] != sha256_file(p):
            log(f'resume file {name} belongs to other inputs or is damaged: ignored')
            return None
        return torch.load(p, map_location='cpu', weights_only=True)

    def clear(self, prefix: str = '') -> None:
        if self.dir.is_dir():
            for p in sorted(self.dir.iterdir()):
                if p.name.startswith(prefix) and p.is_file() and not p.is_symlink():
                    p.unlink()
            if not any(self.dir.iterdir()):
                self.dir.rmdir()


# ------------------------------------------------------------------------------------------------ records
def driver_shas(folder=None) -> dict:
    folder = Path(folder or Path(__file__).resolve().parent)
    return {n: (sha256_file(folder / n) if (folder / n).is_file() else 'missing') for n in DRIVER_FILES}


def core_shas(folder=None) -> dict:
    return {k: v for k, v in driver_shas(folder).items() if k in CORE_FILES}


def core_id(core: dict) -> str:
    return sha256_text(json.dumps(core, sort_keys=True))


def last_code_event(events):
    last = None
    if Path(events).is_file():
        for line in Path(events).read_text().splitlines():
            try:
                j = json.loads(line)
            except ValueError:
                continue
            if j.get('experiment') == EXPERIMENT and 'driver_sha256' in j:
                last = j
    return last


def code_event_status(events, shas: dict) -> str:
    """'match' | 'mismatch' | 'absent' against the last VOD-E035 event that carries driver_sha256."""
    last = last_code_event(events)
    if last is None:
        return 'absent'
    return 'match' if last['driver_sha256'] == shas else 'mismatch'


def accepted_cores(P: Paths) -> set:
    """Core ids whose finished work is valid: the present driver, and older ones named by the matching code event."""
    ok = {core_id(core_shas())}
    if not P.smoke and code_event_status(P.events, driver_shas()) == 'match':
        ok |= set(last_code_event(P.events).get('accept_core_ids') or [])
    return ok


def require_code_event(P: Paths) -> None:
    status = code_event_status(P.events, driver_shas())
    if status != 'match':
        raise Hold(f'code event {status}: the lead must append the line printed by "python e035lib.py code-event" to '
                   f'{P.events} before any knock-in, build or read (Amendment 35 section 10)')


def assert_identity() -> str:
    from research_reset.vodepth import harness as HA
    got = HA.code_identity()
    if got != IDENTITY:
        raise CheckFailed(f'vodepth identity {got} != {IDENTITY}')
    return got


def stage_inputs(path, doc: dict, accepted=()) -> None:
    """A partly finished stage continues only with the inputs it started with (doc['core']: or an accepted older one)."""
    path = Path(path)
    doc = json.loads(json.dumps(doc, default=str))
    if path.is_file():
        old = read_json(path)
        if old != doc:
            diff = sorted(k for k in set(old) | set(doc) if old.get(k) != doc.get(k))
            if diff == ['core'] and core_id(old['core']) in accepted:
                return
            raise Hold(f'{path} records other inputs (differs in {diff}); its partial results are not mixed with new ones. '
                       'Move the stage folder aside to start it again')
    else:
        write_json(path, doc)


def read_jsonl_tolerant(path) -> list:
    """Complete lines only: an interrupted last line is ignored."""
    out = []
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                log(f'{path}: an incomplete line was ignored')
    return out


def rewrite_jsonl(path, rows) -> None:
    tmp = Path(path).with_name(Path(path).name + '.tmp')
    tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    os.replace(tmp, path)


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(prog='e035lib.py')
    ap.add_argument('cmd', choices=('code-event',))
    ap.add_argument('--repo', default=None)
    ap.add_argument('--accept-core', nargs='*', default=[])
    a = ap.parse_args(list(argv[1:argc]))
    print(json.dumps(dict(t=now(), event='code_event', experiment=EXPERIMENT, driver_sha256=driver_shas(),
                          core_id=core_id(core_shas()), accept_core_ids=a.accept_core, solve_budget=SOLVE_BUDGET,
                          note=BUDGET_NOTE)))
    return EXIT_OK


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
