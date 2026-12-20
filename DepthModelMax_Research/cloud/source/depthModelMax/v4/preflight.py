"""Lambda preflight: every cheap check that must pass before any GPU hour is committed. ``cli preflight``.

Each check records status (pass | fail | warn | skip), whether it is critical, a detail string and its duration in
``runs/_v4/preflight.json``. ``run`` refuses to start unless every CRITICAL check passed and the V4 source digest still
matches the one preflight saw. Measured step / validation times are written to the same file; the campaign plans its step
counts from them.
"""

from __future__ import annotations

import hashlib
import base64
import json
import importlib.metadata
import importlib.util
import math
import os
import signal
import subprocess
import sys
import time
import traceback
import uuid
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import config as C
from .common import Paths, disk_free_gib, git_identity, now, read_json, write_json

V4 = Path(__file__).resolve().parent

REQUIRED_CHECKS = frozenset({
    'upstream source and metric-depth contracts', 'full intended evaluation coverage',
    'wrapper parity: cameras and aspect ratios', 'two simultaneous GPU workers',
    'supervisor crash and process cleanup', 'clean-process export parity',
    'enforced disk and deadline budgets', 'risk-gate gradient and collapse',
    'checkpoint save/resume + SIGTERM recovery + foreign-config refusal',
    'teacher cache build + read (8 images)', 'GPU lock refuses a second owner',
    'train step: finite grads, VRAM, s/step, validation time (ViT-B, default microbatch)',
    'enabled checkpoint and pinned source identity', 'preflight identity unchanged throughout checks',
    'configuration validates', 'CUDA', 'disk space', 'dataset caches readable and audited',
    'split integrity (scene, source, hash, NYU guard band)', 'GPU ownership verified', 'report generation',
})


def required_checks(ccfg: C.CampaignConfig) -> set:
    checks = set(REQUIRED_CHECKS)
    if 'moge2_vits_normal' in ccfg.enabled_models:
        checks.add('train step (ViT-S)')
    return checks | {f'candidate {cid}' for cid in ccfg.enabled_models}


def code_digest() -> str:
    h = hashlib.sha256()
    root = V4.parents[1]
    paths = [p for folder in ('v2', 'v3', 'v4') for p in (root / 'depthModelMax' / folder).rglob('*.py')]
    paths.append(root / 'scripts' / 'train_v4.sh')
    for p in sorted(paths):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def runtime_identity(P: Paths, ccfg: C.CampaignConfig) -> Dict[str, Any]:
    """Bind preflight to actual datasets, checkpoint contents, source packages, and campaign configuration."""
    from dataclasses import asdict
    from . import cache_integrity as CI, registry
    from .datasets import KNOWN
    packages = {}
    for name in ('torch', 'torchvision', 'numpy', 'opencv-python', 'moge', 'huggingface-hub'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    sources = {}
    for module in sorted({registry.get(cid).module for cid in ccfg.enabled_models}):
        found = importlib.util.find_spec(module)
        if found and found.submodule_search_locations:
            base = Path(next(iter(found.submodule_search_locations)))
            sources[module] = {p.relative_to(base).as_posix(): CI.sha256_file(p) for p in sorted(base.rglob('*'))
                               if p.is_file() and p.suffix in ('.py', '.so', '.pyd') and '__pycache__' not in p.parts}
        else:
            sources[module] = None
    checkpoints = {}
    for name in ccfg.enabled_models:
        st = registry.verify(name, P.hf, compute_hash=True)
        checkpoints[name] = {'state': st.state, 'sha256': st.sha256}
        if st.path:
            checkpoints[name]['extras'] = {f: CI.sha256_file(Path(st.path).parent / f) if (Path(st.path).parent / f).is_file() else None
                                             for f in registry.get(name).hf_extra}
    datasets = {}
    for ds, split in KNOWN:
        path = P.data / ds / split
        if path.is_dir() and all((path / f).is_file() for f in ('meta.json', 'manifest.jsonl', 'rgb.npy', 'depth.npy')):
            datasets[f'{ds}/{split}'] = CI.dataset_files_identity(path)
    return {'code': code_digest(), 'packages': packages, 'sources': sources, 'checkpoints': checkpoints, 'datasets': datasets,
            'data_config': asdict(C.DataSpec()), 'campaign_config': ccfg.to_dict()}


class Checks:
    def __init__(self, P: Paths) -> None:
        self.P, self.rows, self.timings = P, [], {}

    def run(self, name: str, fn: Callable[[], Any], critical: bool = True) -> Any:
        t0 = time.time()
        print(f'[preflight] RUNNING {name}', flush=True)
        row: Dict[str, Any] = {'name': name, 'critical': critical}
        out = None
        try:
            out = fn()
            if isinstance(out, tuple) and len(out) == 2 and out[0] in ('pass', 'warn', 'skip', 'fail'):
                row['status'], row['detail'] = out
                out = None
            else:
                row['status'], row['detail'] = 'pass', ''
        except Exception as error:  # noqa: BLE001  a check failing is data, not a crash
            row['status'] = 'fail'
            row['detail'] = f'{type(error).__name__}: {error}'
            row['traceback'] = traceback.format_exc()[-1500:]
        row['seconds'] = round(time.time() - t0, 1)
        self.rows.append(row)
        mark = {'pass': 'PASS', 'fail': 'FAIL', 'warn': 'WARN', 'skip': 'SKIP'}[row['status']]
        print(f'[preflight] {mark}{" (critical)" if critical and row["status"] == "fail" else ""} {name}: {str(row["detail"])[:200]}', flush=True)
        return out

    @property
    def passed(self) -> bool:
        return not any(r['status'] != 'pass' and r['critical'] for r in self.rows)


def _device():
    import torch
    return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def check_cuda() -> Any:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available')
    n = torch.cuda.device_count()
    names = [torch.cuda.get_device_name(i) for i in range(n)]
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('bf16 is not supported on this GPU')
    return 'pass', f'torch {torch.__version__}, CUDA {torch.version.cuda}, {n} GPU(s): {names}'


def check_disk(P: Paths, ccfg: C.CampaignConfig) -> Any:
    free = disk_free_gib(P.runs)
    need = ccfg.max_checkpoint_gb + ccfg.max_teacher_cache_gb
    need += 10.0  # export and atomic-write reserve
    if free < need:
        return 'fail', f'{free:.0f} GiB free on {P.runs}; need at least {need:.0f} GiB for caps and export reserve'
    for path in (P.data, P.hf):
        if disk_free_gib(path) < 10:
            return 'fail', f'less than 10 GiB free on {path}'
    return 'pass', f'{free:.0f} GiB free'


def check_budget_policies() -> Any:
    """Exercise disk-exhaustion and finalization policies on small standard-library fixtures."""
    from unittest.mock import patch
    from . import scheduler, storage
    from .integrity import finalization_status
    with tempfile.TemporaryDirectory(prefix='v4-budget-check-') as temp:
        root = Path(temp)
        with patch.object(storage.shutil, 'disk_usage', return_value=type('Usage', (), {'free': 1})()):
            try:
                storage.require_space(root, 1, reserve_bytes=1)
            except OSError as error:
                if error.errno != 28:
                    raise
            else:
                raise RuntimeError('disk reserve exhaustion was not refused')
        jobs, cache = root / 'jobs', root / 'cache'
        (jobs / 'fixture' / 'ckpt').mkdir(parents=True)
        cache.mkdir()
        (jobs / 'fixture' / 'ckpt' / 'latest.pt').write_bytes(b'1234')
        (cache / 'entry').write_bytes(b'12345')
        with patch.object(storage, 'require_space'):
            storage.check_campaign_budget(root, jobs, cache, 1, 1)
            for ck_limit, cache_limit in ((1 / storage.GIB, 1), (1, 1 / storage.GIB)):
                try:
                    storage.check_campaign_budget(root, jobs, cache, ck_limit, cache_limit)
                except OSError as error:
                    if error.errno != 28:
                        raise
                else:
                    raise RuntimeError('campaign storage cap was not enforced')
        P = Paths(root / 'runs')
        cfg = C.CampaignConfig()
        state = scheduler.new_state(P, cfg, C.StepPlan(), 100, [], {})
        scheduler.add_job(state, 'bench', 'fixture', 100)
        state['jobs']['bench:fixture'].update(state='running', pid=123, gpu=0)
        effects = scheduler.decide(P, state, {'resource_error': 'fixture disk full'}, 101)
        if state['phase'] != 'incomplete' or not any(e['op'] == 'kill' and e['job'] == 'bench:fixture' for e in effects):
            raise RuntimeError('resource exhaustion did not stop owned work with an incomplete outcome')
        for selection, jobs in ((None, {}), ({'accuracy': 'A', 'efficiency': 'A'}, {'test:A': {'kind': 'test', 'state': 'running'}}),
                                ({'accuracy': 'A', 'efficiency': 'A'}, {'export:accuracy:A': {'kind': 'export', 'state': 'running'}})):
            if finalization_status({'deadline_ts': 100, 'selection': selection, 'jobs': jobs}, 100)['phase'] != 'incomplete':
                raise RuntimeError('deadline was incorrectly treated as a completed campaign')
        final = {'deadline_ts': 100, 'selection': {'accuracy': 'A', 'efficiency': 'A'},
                 'jobs': {name: {'kind': name.split(':')[0], 'state': 'done'}
                          for name in ('test:A', 'export:accuracy:A', 'export:efficiency:A')},
                 'tests': {'A': {'status': 'ok'}},
                 'exports': {f'{role}:A': {'path': str(root), 'verify': {'passed': True}} for role in ('accuracy', 'efficiency')},
                 'time_limited': True}
        with patch('depthModelMax.v4.integrity.export_is_verified', return_value=True):
            if finalization_status(final, 50)['phase'] != 'incomplete':
                raise RuntimeError('time-limited fallback was incorrectly treated as complete')
        final['exports']['accuracy:A']['verify']['passed'] = False
        if finalization_status(final, 50)['phase'] != 'failed':
            raise RuntimeError('failed winner export was incorrectly accepted')
    return 'pass', 'disk exhaustion stops work; deadline in selection, test and export cannot finalize successfully'


def verify_installed_source(module: str, commit: str) -> None:
    """Require pinned VCS provenance and verify installed Python/native source against its wheel RECORD."""
    package_map = getattr(importlib.metadata, 'packages_distributions', None)
    if package_map is not None:
        names = package_map().get(module) or []
    else:  # Python 3.9 has no packages_distributions helper.
        names = [d.metadata['Name'] for d in importlib.metadata.distributions()
                 if module in (d.read_text('top_level.txt') or '').splitlines()]
    location = importlib.util.find_spec(module)
    if not names or not location or not location.submodule_search_locations:
        raise RuntimeError(f'{module}: installed package or distribution metadata missing')
    root = Path(next(iter(location.submodule_search_locations))).resolve()
    actual = {p.resolve() for p in root.rglob('*') if p.is_file() and p.suffix in ('.py', '.so', '.pyd') and '__pycache__' not in p.parts}
    if not actual:
        raise RuntimeError(f'{module}: no inspectable installed source files')
    errors = []
    for name in names:
        dist = importlib.metadata.distribution(name)
        try:
            origin = json.loads(dist.read_text('direct_url.json') or '{}')
            if origin.get('vcs_info', {}).get('commit_id') != commit or origin.get('dir_info', {}).get('editable'):
                raise RuntimeError('pinned VCS provenance is absent or differs')
            records = {Path(dist.locate_file(entry)).resolve(): entry for entry in (dist.files or [])}
            if not actual.issubset(records):
                raise RuntimeError('installed source is not fully covered by distribution RECORD')
            for path in actual:
                record = records[path].hash
                if record is None or record.mode != 'sha256':
                    raise RuntimeError(f'{path.name}: missing SHA-256 RECORD')
                digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).rstrip(b'=').decode('ascii')
                if digest != record.value:
                    raise RuntimeError(f'{path.name}: source differs from installed RECORD')
            return
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(f'{name}: {error}')
    raise RuntimeError(f'{module}: no verified pinned source distribution: {errors}')


def check_source_contracts(P: Paths, enabled_models: Optional[Any] = None) -> Any:
    """Verify pinned source provenance and checkpoint content before any adapter is loaded."""
    from . import registry
    enabled = tuple(enabled_models) if enabled_models is not None else C.CampaignConfig().enabled_models
    specs = [registry.get(cid) for cid in enabled]
    for spec in specs:
        if spec.family == 'da3':
            raise RuntimeError('DA3 adapter remains intentionally disabled; its upstream metric-depth contract is unverified')
        if spec.family != 'moge':
            raise RuntimeError(f'{spec.id}: enabled adapter has no verified official numerical parity check')
    for spec in specs:
        ck = registry.verify(spec.id, P.hf, compute_hash=True)
        if not ck.ok:
            raise RuntimeError(f'{spec.id}: checkpoint {ck.state}: {ck.reason}')
    for module in sorted({s.module for s in specs}):
        matching = [s for s in specs if s.module == module]
        commits = {s.code_commit for s in matching}
        if len(commits) != 1:
            raise RuntimeError(f'{module}: inconsistent or missing pinned commits')
        verify_installed_source(module, commits.pop())
    return 'pass', f'pinned source and checkpoint SHA-256 verified for {list(enabled)}; runtime parity is checked separately'


def check_process_recovery(pf: Path) -> Any:
    """Exercise PID identity, adoption, graceful termination and child cleanup with a private Linux process group."""
    from . import lifecycle
    if not sys.platform.startswith('linux'):
        raise RuntimeError('real process recovery check requires Linux /proc')
    directory = pf / 'process_recovery'
    directory.mkdir(parents=True, exist_ok=True)
    ready = directory / 'ready.json'
    code = '''import json, os, signal, subprocess, sys, time
from pathlib import Path
from depthModelMax.v4.lifecycle import linux_identity
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
def stop(*args):
    child.terminate()
    child.wait(timeout=5)
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
Path(sys.argv[1]).write_text(json.dumps({'identity': linux_identity(os.getpid()), 'child': child.pid}))
while True:
    time.sleep(0.1)
'''
    proc = subprocess.Popen([sys.executable, '-c', code, str(ready)], env=sub_env(), start_new_session=True,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        until = time.monotonic() + 15
        while not ready.is_file() and proc.poll() is None and time.monotonic() < until:
            time.sleep(0.1)
        if not ready.is_file():
            raise RuntimeError('private process group failed to register')
        info = json.loads(ready.read_text())
        identity = info['identity']
        job = {'pid': proc.pid, 'launch_token': 'fixture', 'started_ts': time.time()}
        receipt = {'identity': identity, 'token': 'fixture'}
        current = lifecycle.linux_identity(proc.pid)
        if identity != current or lifecycle.reconcile_launch(job, receipt, current, lifecycle.group_alive(proc.pid), time.time()) != 'alive':
            raise RuntimeError('registered worker could not be safely adopted')
        if lifecycle.reconcile_launch(job, receipt, {**current, 'start_ticks': current['start_ticks'] + 1}, True, time.time()) != 'uncertain':
            raise RuntimeError('reused process identity was not rejected')
        if lifecycle.reconcile_launch(job, receipt, None, True, time.time()) != 'uncertain':
            raise RuntimeError('unattributed surviving process group was not held for manual recovery')
        proc.send_signal(signal.SIGTERM)
        if proc.wait(timeout=10) != 0 or lifecycle.group_alive(proc.pid):
            raise RuntimeError('private leader or descendant survived graceful cleanup')
        if lifecycle.reconcile_launch(job, receipt, None, False, time.time()) != 'exited':
            raise RuntimeError('fully exited group was not recognized')
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)  # only our still-unreaped child and its private session
            proc.wait(timeout=10)
    check_supervisor_crash(pf)
    return 'pass', 'owned process and child cleaned up; actual isolated supervisor crash and worker adoption verified'


def check_supervisor_crash(pf: Path) -> None:
    """Crash a fixture V4 supervisor, adopt its CPU-only worker, and stop that verified worker."""
    from unittest.mock import patch
    from . import gpu, lifecycle, scheduler
    from .common import write_json
    root = pf / 'supervisor_crash_runs'
    P = Paths(root)
    cfg = C.CampaignConfig(gpus=(0,))
    state = scheduler.new_state(P, cfg, C.StepPlan(), time.time(), [], {})
    scheduler.add_job(state, 'bench', 'fixture', time.time())
    write_json(P.campaign, state)
    worker = '''import time
from depthModelMax.v4.common import register_worker_launch
register_worker_launch()
end = time.monotonic() + 90
while time.monotonic() < end:
    time.sleep(0.1)
'''
    supervisor = '''import sys
from pathlib import Path
from depthModelMax.v4 import scheduler as s
from depthModelMax.v4.common import Paths
for name in ('h_start', 'h_teacher', 'h_stage2', 'h_stage3', 'h_stage4', 'h_stage5', 'h_select', 'h_finish'):
    setattr(s, name, lambda *args: None)
s.job_command = lambda *args: [sys.executable, '-c', sys.argv[2]]
s.gpu.snapshot = lambda ids, *args: {int(i): {'status': 'free', 'reason': 'fixture', 'uuid': 'fixture'} for i in ids}
s.v2_claims = s.v3_claims = lambda p: {}
s.check_campaign_budget = lambda *args: None
s.Supervisor.compare_fn = lambda *args: None
s.POLL_S = 0.1
raise SystemExit(s.Supervisor(Paths(Path(sys.argv[1]))).run())
'''
    env = {**sub_env(), 'MAX_RUNS': str(root)}
    with (pf / 'supervisor_crash.log').open('wb') as log:
        proc = subprocess.Popen([sys.executable, '-c', supervisor, str(root), worker], env=env,
                                cwd=str(V4.parents[1]), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        recovered = None
        owner = scheduler.Supervisor(P)
        try:
            until = time.monotonic() + 20
            while time.monotonic() < until and proc.poll() is None:
                recovered = read_json(P.campaign) or {}
                job = recovered.get('jobs', {}).get('bench:fixture', {})
                token = job.get('launch_token')
                receipt = read_json(P.job('bench_fixture') / f'launch-{token}.json') if token else None
                if job.get('state') == 'running' and job.get('pid') and receipt:
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError('fixture supervisor did not launch and register its worker')
            proc.kill()  # this Popen object is the private supervisor, not a GPU user process
            proc.wait(timeout=10)
            if not owner.lock.acquire():
                raise RuntimeError('supervisor lock was not released after crash')
            owner.lock.release()
            with patch.object(scheduler, 'check_campaign_budget'), patch.object(scheduler, 'v2_claims', return_value={}), \
                    patch.object(scheduler, 'v3_claims', return_value={}), \
                    patch.object(gpu, 'snapshot', return_value={0: {'status': 'free', 'reason': 'fixture'}}):
                observed = owner.observe(recovered)
                if observed['finished'] or observed['unresolved']:
                    raise RuntimeError(f'crashed supervisor worker was not adopted: {observed}')
                pid = recovered['jobs']['bench:fixture']['pid']
                if lifecycle.linux_identity(pid) != receipt.get('identity'):
                    raise RuntimeError('adopted worker identity is not the registered identity')
                owner.kill('bench:fixture', 'preflight cleanup', recovered)
                until = time.monotonic() + 15
                while time.monotonic() < until:
                    observed = owner.observe(recovered)
                    if 'bench:fixture' in observed['finished']:
                        break
                    time.sleep(0.1)
                else:
                    raise RuntimeError('adopted worker or process group did not exit; manual inspection required')
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            if recovered and recovered.get('jobs', {}).get('bench:fixture', {}).get('pid'):
                owner.kill('bench:fixture', 'preflight final cleanup', recovered)


def capture_moge_adapter_call(estimator: Any, image: Any, intrinsics: Any) -> Any:
    """Capture the actual official result used by the adapter, without an extra model execution."""
    from unittest.mock import patch
    original = estimator.model.infer
    calls = []

    def capture(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        mask = result.get('mask')
        calls.append({'args': args, 'kwargs': dict(kwargs), 'depth': result['depth'].detach().clone(),
                      'mask': mask.detach().clone() if mask is not None else None})
        return result

    with patch.object(estimator.model, 'infer', new=capture):
        prediction = estimator.predict(image, intrinsics)
    if len(calls) != 1:
        raise RuntimeError(f'adapter must call the official inference exactly once; called {len(calls)} times')
    return prediction, calls[0]


def classify_moge3_repeatability(stats: Dict[str, Any]) -> str:
    """Keep 0.2% strict for parity; warn only for tightly bounded, localized official-run differences.

    Lambda diagnostics on one image with known and unknown intrinsics observed at most
    9/196608 pixels above 0.2%, p99 below 0.000164, and a 0.010015 maximum. The warning
    limits give about 2x headroom and do not establish stability on other images or devices.
    """
    fields = ('max', 'median', 'mean', 'p99', 'fraction_gt_0_2_percent', 'fraction_gt_1_percent')
    if any(not isinstance(stats.get(k), (int, float)) or not math.isfinite(stats[k]) or stats[k] < 0 for k in fields):
        return 'fail'
    if (stats['median'] > stats['p99'] or stats['p99'] > stats['max'] or stats['mean'] > stats['max'] or
            not 0 <= stats['fraction_gt_1_percent'] <= stats['fraction_gt_0_2_percent'] <= 1 or
            not isinstance(stats.get('pixels'), int) or stats['pixels'] <= 0):
        return 'fail'
    if stats['max'] <= 0.002:
        return 'pass'
    if stats['max'] <= 0.02 and stats['p99'] <= 0.002 and stats['fraction_gt_0_2_percent'] <= 0.0001:
        return 'warn'
    return 'fail'


def adapter_parity_valid(relative_error: float) -> bool:
    """Adapter parity stays independently fail-closed at the original 0.2% limit."""
    return math.isfinite(relative_error) and 0 <= relative_error <= 0.002


def check_models(P: Paths, device: Any, ids: List[str]) -> Dict[str, Any]:
    """Verify each enabled MoGe adapter against official known/unknown-camera inference and metric GT scale."""
    import numpy as np
    import torch
    from . import bench
    from .estimators import to_rgb01
    from ..v2.camera import quality_for
    from .config import DataSpec
    from .datasets import dev_sets
    sets = dev_sets(P.data, DataSpec())
    es = next((s for s in sets if quality_for(s.meta) in ('calibrated', 'exact') and s.intrinsics() is not None), None)
    if es is None:
        raise RuntimeError('adapter parity needs a development image with calibrated intrinsics')
    rgb_arr, depth_arr = es.open()
    img = np.asarray(rgb_arr[int(es.rows[0])])
    gt = torch.as_tensor(np.asarray(depth_arr[int(es.rows[0])], dtype=np.float32), device=device)
    out: Dict[str, Any] = {}
    for cid in ids:
        from . import registry
        spec = registry.get(cid)
        ld = bench.load_candidate(P, cid, device)
        if not ld.ok:
            out[cid] = ld.exclusion
            continue
        try:
            if spec.family != 'moge':
                raise RuntimeError('enabled adapter has no implemented official numerical parity check')
            estimator = ld.estimator
            details = {}
            for known in (False, True):
                K = es.intrinsics() if known else None
                image = to_rgb01(img, device)
                fov = math.degrees(2 * math.atan(image.shape[-1] / (2 * K[0]))) if K else None
                pred, call = capture_moge_adapter_call(estimator, img, K)
                errs = bench.sanity(pred)
                if len(call['args']) != 1 or not torch.equal(call['args'][0], image) or call['kwargs'] != {'fov_x': fov, **estimator.kw}:
                    raise RuntimeError('adapter did not pass the expected image, camera and options to official inference')
                same_ref = call['depth']
                same_valid = torch.isfinite(same_ref) & (same_ref > 0)
                if call['mask'] is not None:
                    same_valid &= call['mask']
                if tuple(same_ref.shape) != tuple(pred.depth.shape) or not bool(torch.equal(same_valid, pred.valid)) or not bool(same_valid.any()):
                    raise RuntimeError('adapter output differs from its own official inference shape or mask')
                same_rel = float(((pred.depth[same_valid] - same_ref[same_valid]).abs() / same_ref[same_valid].clamp_min(1e-6)).max())
                if not adapter_parity_valid(same_rel):
                    raise RuntimeError(f'adapter differs from its own official inference: max relative {same_rel}')
                with torch.no_grad():
                    official = estimator.model.infer(image, fov_x=fov, **estimator.kw)
                ref = official['depth']
                valid = torch.isfinite(ref) & (ref > 0)
                if official.get('mask') is not None:
                    valid &= official['mask']
                if errs or tuple(ref.shape) != tuple(pred.depth.shape) or not bool(torch.equal(valid, pred.valid)) or not bool(valid.any()):
                    raise RuntimeError(f'official output shape/mask or adapter validity mismatch: {errs}')
                rel = float(((pred.depth[valid] - ref[valid]).abs() / ref[valid].clamp_min(1e-6)).max())
                if not math.isfinite(rel):
                    raise RuntimeError('adapter-to-repeat relative error is non-finite')
                common = valid & torch.isfinite(gt) & (gt >= es.depth_range[0]) & (gt <= es.depth_range[1])
                if int(common.sum()) < 10:
                    raise RuntimeError('not enough shared valid ground-truth pixels for a metric-unit check')
                scale = float(torch.median(pred.depth[common] / gt[common]))
                if not math.isfinite(scale) or not 0.05 < scale < 20:
                    raise RuntimeError(f'metric scale failed: median ratio {scale}')
                if cid == 'moge3_vitl':
                    from .repeatability import summarize_relative
                    repeat_tensor = ((same_ref[valid] - ref[valid]).abs() / ref[valid].clamp_min(1e-6)).float()
                    stats = summarize_relative(repeat_tensor.cpu().tolist())
                    status = classify_moge3_repeatability(stats)
                    stats['status'] = status
                    camera_mode = 'known' if known else 'unknown'
                    details[camera_mode] = {'max_relative_error': rel, 'same_call_relative_error': same_rel,
                                            'median_depth_to_gt_ratio': scale, 'official_repeatability': stats}
                    if status == 'fail':
                        raise RuntimeError(f'official MoGe-3 repeatability ({camera_mode} camera) is too large or widespread: {stats}')
                    if status == 'warn':
                        print(f'[preflight] WARN official MoGe-3 repeatability ({camera_mode} camera): {stats}', flush=True)
                elif not math.isfinite(rel) or rel > 2e-3:
                    repeat = float(((same_ref[valid] - ref[valid]).abs() / ref[valid].clamp_min(1e-6)).max())
                    raise RuntimeError(f'official numerical parity or metric scale failed ({"known" if known else "unknown"} camera): '
                                       f'adapter vs same call {same_rel}, official repeat {repeat}, '
                                       f'adapter vs second call {rel}, median ratio {scale}')
                else:
                    details['known' if known else 'unknown'] = {'max_relative_error': rel, 'same_call_relative_error': same_rel,
                                                                 'median_depth_to_gt_ratio': scale}
            out[cid] = 'loaded'
            out[cid + '_meta'] = details
        except Exception as error:  # noqa: BLE001
            out[cid] = f'forward pass failed: {type(error).__name__}: {error}'
        del ld
        torch.cuda.empty_cache()
    return out


def check_identity(P: Paths, device: Any) -> Any:
    """Zero-init identity: fresh GPSD (all heads) == unmodified student, exactly; and the differentiable depth path == official infer."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from moge.model.v2 import MoGeModel
    from . import registry
    from .config import DataSpec, ModelSpec
    from .datasets import dev_sets
    from .evaluation import feed_image
    from .gpsd import GPSDStudent, cam_features_batch
    from ..v2.camera import scale as scale_K
    st = registry.verify('moge2_vitb_normal', P.hf, compute_hash=True)
    if not st.ok:
        raise RuntimeError(f'baseline checkpoint is not verified: {st.reason}')
    base = MoGeModel.from_pretrained(st.path).to(device).eval()
    es = dev_sets(P.data, DataSpec())[0]
    rgb_arr, _ = es.open()
    img, K = feed_image(np.asarray(rgb_arr[int(es.rows[0])]), 'common', es.intrinsics(), device)
    if K is None:
        raise RuntimeError('known-camera identity test needs calibrated intrinsics')
    student = GPSDStudent(base, ModelSpec(global_calib=True, local='gated'))
    variants = [(img, K)]
    h, w = img.shape[-2:]
    w2 = max(1, round(w * 0.75))
    variants.append((F.interpolate(img[None], (h, w2), mode='bilinear', align_corners=False)[0], scale_K(K, w2 / w, 1.0)))
    max_rel = 0.0
    for image, camera in variants:
        for known in (False, True):
            with torch.no_grad():
                cam, fovs = cam_features_batch([camera if known else None], image.shape[-2], image.shape[-1], device)
                fov = fovs[0] if fovs else None
                o = student(image[None], 1800, fov_x=fov, cam=cam, autocast_dtype=torch.float16)
                ref = base.infer(image, num_tokens=1800, use_fp16=True, fov_x=fov)
            exact = bool(torch.equal(o['log_depth'], o['log_depth_base'])) and float(o['delta_global'].abs().max()) == 0.0 and float(o['delta_local'].abs().max()) == 0.0
            d_new = o['log_depth_base'][0].exp()
            v = ref['mask'] & torch.isfinite(ref['depth']) & (ref['depth'] > 0)
            if not exact or not bool(v.any()) or not bool(torch.equal(o['valid'][0], v)):
                raise RuntimeError('zero-init identity or official validity-mask agreement failed')
            rel = float(((d_new - ref['depth']).abs() / ref['depth'].clamp_min(1e-6))[v].max())
            if not math.isfinite(rel) or rel > 2e-3:
                raise RuntimeError(f'differentiable depth path differs from official infer by {rel:.2e}')
            max_rel = max(max_rel, rel)
    return 'pass', f'known/unknown camera, two aspect ratios, masks and zero-init depth agree; max relative error {max_rel:.2e}'


def check_train_step(P: Paths, device: Any, student_id: str, tokens: int = 1800) -> Dict[str, Any]:
    """Real forward/backward through every loss on a real batch: finite grads, VRAM, seconds per step; one mini validation time."""
    import numpy as np
    import torch
    from moge.model.v2 import MoGeModel
    from . import losses as L, registry
    from .config import DataSpec, LossWeights, ModelSpec, TrainSpec
    from .datasets import dev_sets
    from .evaluation import evaluate_sets
    from .gpsd import GPSDEstimator, GPSDStudent, cam_features_batch
    st = registry.verify(student_id, P.hf, compute_hash=True)
    if not st.ok:
        raise RuntimeError(f'{student_id} checkpoint is not verified: {st.reason}')
    base = MoGeModel.from_pretrained(st.path).to(device)
    student = GPSDStudent(base, ModelSpec(global_calib=True, local='gated'))
    base.enable_mixed_precision(torch.bfloat16)
    base.train()
    rep = student.configure_trainable(TrainSpec(steps=1, val_every=1, train_groups=('heads', 'calib', 'local'), encoder_blocks=2))
    params = [p for g in rep['param_groups'] for p in g['params']]
    opt = torch.optim.AdamW(rep['param_groups'], lr=1e-5)
    sets = dev_sets(P.data, DataSpec())
    es = sets[0]
    rgb_arr, depth_arr = es.open()
    B = C.TrainSpec().batch  # actual default microbatch, not a smaller proxy
    rows = es.rows[:B]
    rgb = torch.stack([torch.from_numpy(np.asarray(rgb_arr[int(r)])).permute(2, 0, 1) for r in rows]).to(device).float() / 255
    hmin = min(r.shape[-2] for r in rgb)
    gt = torch.stack([torch.from_numpy(np.asarray(depth_arr[int(r)], dtype=np.float32)) for r in rows]).to(device)
    K = es.intrinsics()
    batch = {'gt': gt, 'gt_mask': gt > 0, 'teacher': gt * 1.02, 'teacher_normal': None, 'K': torch.tensor([K] * B, device=device, dtype=torch.float32),
             'k_ok': torch.ones(B, dtype=torch.bool, device=device)}
    w = LossWeights(gt=1, teacher=0.5, structure=0.25, edge=0.25, normal=0.1, calib=0.5, risk=0.25, reg=0.02)
    cam, fovs = cam_features_batch([K] * B, rgb.shape[-2], rgb.shape[-1], device)
    torch.cuda.reset_peak_memory_stats(device)
    times, finite, risk_gradient, nonzero_residual = [], True, False, False
    active_groups = {g['name']: False for g in rep['param_groups']}
    for i in range(6):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = student(rgb, tokens, fov_x=fovs, cam=cam)
        total, parts, bad = L.compute(out, batch, w)
        residual = out.get('delta_local')
        residual_active = residual is not None and bool(torch.isfinite(residual).all()) and bool((residual != 0).any())
        nonzero_residual |= residual_active
        if i > 0 and residual_active and parts['risk'].requires_grad:
            gradients = torch.autograd.grad(parts['risk'], list(student.heads.local.gate.parameters()), retain_graph=True, allow_unused=True)
            risk_gradient |= any(g is not None and bool(torch.isfinite(g).all()) and bool((g != 0).any()) for g in gradients)
        total.backward()
        for group in rep['param_groups']:
            active_groups[group['name']] |= any(p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool((p.grad != 0).any()) for p in group['params'])
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        finite &= bool(torch.isfinite(gn)) and not bad
        opt.step()
        torch.cuda.synchronize()
        if i >= 2:
            times.append(time.perf_counter() - t0)
    if not finite:
        raise RuntimeError(f'non-finite loss/gradient in the smoke step (bad terms {bad}, grad norm {float(gn)})')
    if not nonzero_residual or not risk_gradient or not all(active_groups.values()):
        raise RuntimeError(f'missing residual or nonzero gradient after zero initialization: residual={nonzero_residual}, risk={risk_gradient}, groups={active_groups}')
    gate_mean = float(out['gate'].detach().float().mean())
    correction_mean = float((out['gate'] * out['delta_local']).detach().float().abs().mean())
    vram = torch.cuda.max_memory_allocated(device) / 2**30
    base.eval()
    for h in getattr(base, '_autocast_handles', []):
        h.remove()
    t0 = time.perf_counter()
    est = GPSDEstimator(student, device, num_tokens=tokens)
    evaluate_sets(est, [s for s in sets if s.score_key in ('nyu', 'diode_indoor', 'diode_outdoor')], 'common', 'unknown', device, max_images=100, keep_per_image=False, extra=False)
    val_s = time.perf_counter() - t0
    del student, base, opt
    torch.cuda.empty_cache()
    return {'step_s_batch': float(np.median(times)), 'vram_gib_batch': vram, 'batch': B, 'val_s_100_per_set': val_s, 'hmin': hmin, 'parameters': rep['total_parameters'],
            'trainable': rep['trainable_parameters'], 'new_module_parameters': rep['new_module_parameters'],
            'nonzero_residual': nonzero_residual, 'risk_gradient': risk_gradient, 'finite_gradients': finite,
            'gate_mean': gate_mean, 'mean_abs_log_correction': correction_mean}


def check_splits(P: Paths) -> Any:
    from .config import DataSpec
    from .datasets import build_split_manifest
    man = build_split_manifest(P.data, DataSpec())
    write_json(P.state / 'splits.json', man)
    if man['problems']:
        raise RuntimeError(f'split leakage: {man["problems"]}')
    return 'pass', f'train {sum(s["count"] for s in man["train"].values())}, dev {sum(s["count"] for s in man["dev"].values())}, test {sum(s["count"] for s in man["test"].values())}; no leakage found'


def check_dataset_reads(P: Paths) -> Any:
    import numpy as np
    from .datasets import audit_caches
    rep = audit_caches(P.data)
    write_json(P.state / 'dataset_audit.json', rep)
    ready = {k: v for k, v in rep['caches'].items() if v.get('ready')}
    train_datasets = [part.partition(':')[0].strip() for part in C.DataSpec().datasets.split(',') if part.strip()]
    # Match the datasets the teacher and training workers require, not just the evaluation caches.
    need = list(dict.fromkeys([*(f'{name}/train' for name in train_datasets),
                               'nyu/test', 'diode/val_indoor', 'diode/val_outdoor']))
    missing = [k for k in need if k not in ready]
    if missing:
        raise RuntimeError(f'required caches missing: {missing} (run: cli prepare)')
    if rep['issues']:
        raise RuntimeError(f'cache audit issues: {rep["issues"]}')
    for k in ready:
        ds, sp = k.split('/')
        d = np.load(P.data / ds / sp / 'depth.npy', mmap_mode='r')
        np.asarray(d[0]), np.asarray(d[-1])
    return 'pass', f'{len(ready)} caches readable: {sorted(ready)}'


def check_teacher_cache(P: Paths, device: Any, teacher: str, pf: Path) -> Any:
    """Build a tiny teacher shard (8 images), read it back, check shapes / validity / metadata."""
    import numpy as np
    from . import bench, teacher as T
    from ..v3 import data as v3data
    from .config import DataSpec
    ld = bench.load_candidate(P, teacher, device)
    if not ld.ok:
        return 'warn', f'teacher {teacher} unavailable: {ld.exclusion}'
    spec = replace(DataSpec(), max_cache_images=8)
    train, val, _, _ = v3data.build(P.data, spec.datasets, spec.split_seed, spec.max_val, spec.nyu_guard, 0)
    expected = T.expected_shards(P, teacher, train, val, spec, 1)
    for s in train:
        identity = expected[s.name]['shard0of1']
        rows = np.asarray(identity['row_selection'], dtype=np.int64)
        T.build_shard(ld.estimator, s, rows, pf / 'teacher_cache' / teacher / s.name / 'shard0of1', identity, device)
    rd = T.TeacherReader(pf / 'teacher_cache', teacher, list(expected), expected)
    for s in train:
        d, n = rd.get(s.name, int(rd.rows(s.name)[0]))
        if d.shape != (int(s.meta['height']), int(s.meta['width'])) or not np.isfinite(d).all() or (d > 0).mean() < 0.3:
            raise RuntimeError(f'{s.name}: teacher cache entry is invalid')
    return 'pass', 'identity-bound teacher shards built and re-read for every configured dataset'


def sub_env() -> Dict[str, str]:
    root = str(V4.parents[1])
    return {**os.environ, 'PYTHONPATH': root + os.pathsep + os.environ.get('PYTHONPATH', ''), 'PYTHONUNBUFFERED': '1'}


def trainer_cmd(P: Paths, cfg_path: Path, run: Path, extra: Optional[List[str]] = None) -> List[str]:
    py = str(P.python) if P.python.exists() else sys.executable
    return [py, '-m', 'depthModelMax.v4.train', '--config', str(cfg_path), '--run-dir', str(run), '--workers', '2', '--val-images', '6', '--log-every', '2', '--diag-every', '0',
            *(extra or [])]


def wait_preflight_process(proc: subprocess.Popen, timeout: float) -> int:
    """Bound an owned child and fail closed if descendants remain after its leader exits."""
    from . import lifecycle
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)  # a private session with an unreaped child leader
        proc.wait(timeout=10)
        raise
    if lifecycle.group_alive(proc.pid):
        raise RuntimeError(f'preflight process group {proc.pid} survived its leader; manual inspection required')
    return code


def resume_gpu_environment(assigned: Optional[int], configured: Any, inventory: Any) -> Dict[str, str]:
    """Use the other configured device so the preflight's own CUDA context is never treated as a foreign job."""
    from .common import gpu_env
    alternatives = [index for index in configured if index != assigned]
    devices = {row['index']: row for row in inventory}
    if assigned not in configured or len(alternatives) != 1:
        raise RuntimeError('resume check needs the other one of the two configured physical GPUs')
    index = alternatives[0]
    uuid = (devices.get(index) or {}).get('uuid')
    if not uuid:
        raise RuntimeError(f'resume-check GPU {index} is missing from the physical GPU inventory')
    return gpu_env(index, uuid)


def check_resume(P: Paths, pf: Path, teacher: Optional[str]) -> Any:
    """Interrupt a real training run with SIGTERM mid-way, assert a resumable checkpoint (exit 75), resume, finish (exit 0),
    assert step continuity and that a changed config digest is refused."""
    import json
    cfg = C.CandidateConfig(id='PF', title='preflight', hypothesis='smoke', stage=2, baseline=None, teacher=teacher,
                            data=replace(C.DataSpec(), max_cache_images=8) if teacher else C.DataSpec(),
                            model=C.ModelSpec(global_calib=True, local='gated', hidden=16),
                            loss=C.LossWeights(gt=1.0, teacher=0.5 if teacher else 0.0, structure=0.25, edge=0.25, normal=0.1, calib=0.5, risk=0.25, reg=0.02),
                            train=C.TrainSpec(steps=40, batch=2, accum=1, train_groups=('calib', 'local'), val_every=20, warmup=2, tokens_train=(900, 900), tokens_eval=900))
    path = C.freeze(pf / 'configs', cfg)
    run = pf / 'run_PF'
    from . import gpu
    from .common import nvidia_inventory
    other_gpu = resume_gpu_environment(gpu.assigned_index(), C.CampaignConfig().gpus, nvidia_inventory())
    env = {**sub_env(), **other_gpu, 'MAX_RUNS': str(P.runs), 'MAX_HOME': str(P.home), 'HF_HOME': str(P.hf),
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
    cmd = trainer_cmd(P, path, run, ['--teacher-cache', str(pf / 'teacher_cache'), '--teacher-shards', '1'] if teacher else [])
    with (pf / 'pf_run1.log').open('wb') as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=str(V4.parents[1]))
        try:
            deadline = time.monotonic() + 600
            ckpt = run / 'ckpt' / 'latest.pt'
            reached = False
            while time.monotonic() < deadline and proc.poll() is None:
                rows = [json.loads(x) for x in (run / 'metrics.jsonl').read_text().splitlines()] if (run / 'metrics.jsonl').exists() else []
                if any(r.get('kind') == 'train' and r.get('step', 0) >= 6 for r in rows):
                    reached = True
                    break
                time.sleep(2)
            if not reached or proc.poll() is not None:
                raise RuntimeError(f'trainer did not reach the interruption point: exit {proc.returncode}; see {pf / "pf_run1.log"}')
            proc.send_signal(signal.SIGTERM)               # the leader only (as the scheduler does)
            code = wait_preflight_process(proc, 300)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
    if code != 75 or not ckpt.exists():
        raise RuntimeError(f'interrupted trainer exited {code} (expected 75 with a checkpoint)')
    import torch
    step1 = torch.load(ckpt, map_location='cpu', weights_only=False)['step']
    with (pf / 'pf_run2.log').open('wb') as log:
        p2 = subprocess.Popen(cmd, env=env, cwd=str(V4.parents[1]), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        code2 = wait_preflight_process(p2, 1200)
    if code2 != 0:
        raise RuntimeError(f'resumed trainer exited {code2}: see {pf / "pf_run2.log"}')
    res = read_json(run / 'result.json', {})
    if res.get('step') != 40 or step1 >= 40:
        raise RuntimeError(f'resume continuity broken: interrupted at {step1}, final {res.get("step")}')
    status = read_json(run / 'status.json', {})
    if not status.get('resumed'):
        raise RuntimeError('second run did not report resuming from the checkpoint')
    bad = replace(cfg, train=replace(cfg.train, lr_new=2e-3))
    bad_path = pf / 'configs' / 'PF_bad.json'
    (pf / 'configs').mkdir(exist_ok=True)
    write_json(bad_path, {'config': bad.to_dict(), 'digest': bad.digest(), 'schema': 1})
    import shutil
    shutil.copytree(run / 'ckpt', pf / 'run_PF_bad' / 'ckpt', dirs_exist_ok=True)
    with (pf / 'pf_run3.log').open('wb') as log:
        p3 = subprocess.Popen(trainer_cmd(P, bad_path, pf / 'run_PF_bad', ['--teacher-cache', str(pf / 'teacher_cache'), '--teacher-shards', '1'] if teacher else []),
                              env=env, cwd=str(V4.parents[1]), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        code3 = wait_preflight_process(p3, 600)
    from .common import EXIT_DATA
    failure = read_json(pf / 'run_PF_bad' / 'failure.json') or {}
    if code3 != EXIT_DATA or 'config' not in str(failure.get('message', '')).lower():
        raise RuntimeError('foreign-config resume did not fail specifically as a data-integrity/config error')
    return 'pass', f'GPU {other_gpu["MAX_GPU_IDS"]}: SIGTERM at step {step1} -> exit 75 + checkpoint -> resumed to step 40 (exit 0); foreign-digest resume refused (exit {code3})'


def check_gpu_lock(P: Paths) -> Any:
    """A second job on an owned GPU must fail immediately (EXIT_GPU_BUSY), not share it."""
    from . import gpu
    assigned = os.environ.get('MAX_GPU_IDS', '0')
    env = {**sub_env(), 'MAX_GPU_IDS': assigned, 'MAX_GPU_UUIDS': '', 'MAX_RUNS': str(P.runs)}
    py = str(P.python) if P.python.exists() else sys.executable
    flag = P.state / 'preflight_work' / f'gpu_lock_holder-{uuid.uuid4().hex}.flag'
    code = ('import time; from pathlib import Path; from depthModelMax.v4 import gpu; from depthModelMax.v4.common import Paths; '
            f'l,_=gpu.acquire(Paths()); Path({str(flag)!r}).write_text("held"); time.sleep(12)')
    hold = subprocess.Popen([py, '-c', code], env=env, cwd=str(V4.parents[1]))
    try:
        end = time.time() + 90
        while not flag.exists() and time.time() < end and hold.poll() is None:
            time.sleep(0.5)
        if not flag.exists():
            raise RuntimeError('the lock-holder subprocess never acquired the GPU lock')
        previous = os.environ.get('MAX_GPU_IDS')
        os.environ['MAX_GPU_IDS'] = assigned
        try:
            lock, _ = gpu.acquire(P)
            if lock:
                lock.release()
            raise RuntimeError('a second process acquired the same GPU lock')
        except gpu.GpuBusy:
            return 'pass', f'second owner of GPU {assigned} refused (GpuBusy)'
        finally:
            if previous is None:
                os.environ.pop('MAX_GPU_IDS', None)
            else:
                os.environ['MAX_GPU_IDS'] = previous
    finally:
        hold.terminate()
        hold.wait()


def check_report(P: Paths) -> Any:
    from . import report as R
    state = {'started_ts': time.time(), 'deadline_ts': time.time() + 3600, 'train_end_ts': time.time() + 1800, 'phase': 'running', 'campaign': C.CampaignConfig().to_dict(),
             'jobs': {}, 'candidates': {'A0': {'status': 'evaluated'}}, 'bench': {}, 'dev': {}, 'comparisons': {}, 'decisions': [], 'gpus': {}, 'tests': {}, 'exports': {}}
    text = R.build(P, state)
    for h in ('## Candidates', '## Winners', '## Budget', '## Limitations'):
        if h not in text:
            raise RuntimeError(f'report is missing section {h}')
    return 'pass', f'report builds ({len(text)} chars)'


def check_full_coverage(P: Paths, device: Any) -> Any:
    from . import bench
    from .integrity import paired_manifest
    from .config import DataSpec
    from .datasets import dev_sets
    from .evaluation import evaluate_sets
    from .worker import selection_sets
    sets = selection_sets(dev_sets(P.data, DataSpec()))
    results = []
    for cid in ('moge2_vitb_normal', 'moge3_vitl'):
        loaded = bench.load_candidate(P, cid, device)
        if not loaded.ok:
            raise RuntimeError(f'{cid} unavailable: {loaded.exclusion}')
        result = evaluate_sets(loaded.estimator, sets, 'common', 'unknown', device, extra=False)
        if not math.isfinite(result['score']):
            problems = {name: s.get('coverage', s.get('why')) for name, s in result['sets'].items() if s.get('status') != 'ok'}
            raise RuntimeError(f'{cid} has incomplete evaluation coverage: {problems}')
        results.append(result)
        del loaded
    for es in sets:
        a, b = (r['sets'][es.name] for r in results)
        pair = paired_manifest(*[{'expected_ids': d.get('expected_ids'), 'identity': d.get('identity'),
                                  'records': d.get('per_image', []), 'failures': (d.get('coverage') or {}).get('failures', [])}
                                 for d in (a, b)])
        if not pair['ok']:
            raise RuntimeError(f'{es.name}: candidate coverage differs: {pair["why"]}')
    return 'pass', f'two actual baselines have complete identical GT-defined coverage for {[s.name for s in sets]}'


def check_export_parity(P: Paths, device: Any, pf: Path) -> Any:
    from . import export
    isolated = Paths(pf / 'export_runs')
    ctx = {'candidates': {}, 'campaign': C.CampaignConfig().to_dict(), 'parents': {}, 'dev': {}, 'tests': {}}
    result = export.export_candidate(isolated, 'A0', 'preflight', ctx, device)
    if not result.get('verify', {}).get('passed'):
        raise RuntimeError('clean-process baseline export parity failed')
    return 'pass', f'baseline export and clean-process parity verified at {result["path"]}'


def validate_gpu_probe_receipts(indices: Any, inventory: Dict[int, Any], receipts: Dict[int, Any]) -> None:
    from .common import norm_uuid
    observed = set()
    for index in indices:
        receipt = receipts.get(index) or {}
        info = receipt.get('lock') or {}
        uid = norm_uuid(info.get('uuid'))
        if (receipt.get('gpu') != index or info.get('gpu') != index or not uid or
                uid != norm_uuid(inventory[index]['uuid']) or receipt.get('value') != 1024.0):
            raise RuntimeError(f'GPU {index} probe did not verify the expected device, lock and CUDA result')
        observed.add(uid)
    if len(observed) != len(indices):
        raise RuntimeError('GPU probe identities are not distinct')


def check_two_gpu_workers(P: Paths, pf: Path, ccfg: C.CampaignConfig) -> Any:
    """Hold both actual V4 GPU locks at once in independent CUDA processes."""
    from .common import gpu_env, nvidia_inventory
    inventory = {g['index']: g for g in nvidia_inventory()}
    if len(ccfg.gpus) != 2 or any(g not in inventory for g in ccfg.gpus):
        raise RuntimeError(f'configured two physical GPUs are not visible: {ccfg.gpus}')
    directory = pf / 'two_gpu_probe'
    directory.mkdir(parents=True, exist_ok=True)
    processes = []
    try:
        for index in ccfg.gpus:
            env = {**sub_env(), **gpu_env(index, inventory[index]['uuid']), 'MAX_RUNS': str(P.runs)}
            log = (directory / f'gpu{index}.log').open('wb')
            cmd = [str(P.python) if P.python.exists() else sys.executable, '-m', 'depthModelMax.v4.preflight_probe',
                   '--directory', str(directory), '--gpu', str(index)]
            processes.append(subprocess.Popen(cmd, env=env, cwd=str(V4.parents[1]), stdout=log, stderr=subprocess.STDOUT,
                                              start_new_session=True))
            log.close()
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if all((directory / f'gpu{index}.ready.json').is_file() for index in ccfg.gpus):
                break
            if any(proc.poll() is not None for proc in processes):
                raise RuntimeError(f'a GPU probe exited before both locks were held; see {directory}')
            time.sleep(0.5)
        else:
            raise TimeoutError(f'two-GPU ownership probe timed out; see {directory}')
        if any(proc.poll() is not None for proc in processes):
            raise RuntimeError('a GPU probe exited before simultaneous ownership was verified')
        receipts = {index: read_json(directory / f'gpu{index}.ready.json') for index in ccfg.gpus}
        validate_gpu_probe_receipts(ccfg.gpus, inventory, receipts)
        (directory / 'release').write_text('release')
        codes = [proc.wait(timeout=15) for proc in processes]
        if any(code != 0 for code in codes):
            raise RuntimeError(f'GPU probes failed during release: {codes}; see {directory}')
        return 'pass', f'two workers simultaneously held distinct GPU locks: {ccfg.gpus}'
    finally:
        (directory / 'release').write_text('release')
        for proc in processes:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def check_config(ccfg: C.CampaignConfig) -> Any:
    bad = {c.id: C.problems(c) for c in C.standard_candidates().values() if C.problems(c)}
    camp = C.validate_campaign(ccfg)
    if bad or camp:
        raise RuntimeError(f'invalid configuration: candidates {bad}, campaign {camp}')
    return 'pass', f'{len(C.standard_candidates())} standard candidates and the campaign config validate'


def measure(P: Paths, device: Any, ch: Checks, student: str) -> Any:
    res = check_train_step(P, device, student)
    ch.timings[student] = res
    return 'pass', f'{res["step_s_batch"]:.2f} s/microbatch ({res["batch"]}), {res["vram_gib_batch"]:.1f} GiB peak, validation {res["val_s_100_per_set"]:.0f} s, {res["trainable"]:,} trainable of {res["parameters"]:,} parameters'


def check_risk_gate(ch: Checks) -> Any:
    from .integrity import gate_collapsed
    sample = ch.timings.get('moge2_vitb_normal') or {}
    if not all(sample.get(k) is True for k in ('nonzero_residual', 'risk_gradient', 'finite_gradients')):
        raise RuntimeError('real forward/backward has not demonstrated finite risk-gate gradients after nonzero residual')
    gate_mean, correction = sample.get('gate_mean'), sample.get('mean_abs_log_correction')
    if not isinstance(gate_mean, (int, float)) or not isinstance(correction, (int, float)) or gate_collapsed(gate_mean, correction):
        raise RuntimeError(f'smoke-step gate or correction is collapsed: mean={gate_mean}, correction={correction}')
    if not all(gate_collapsed(m, c) for m, c in ((float('nan'), 1.0), (0.5, float('inf')), (0.0, 0.1), (1.0, 0.1), (0.5, 0.0))):
        raise RuntimeError('collapse policy accepted invalid or degenerate gate behavior')
    if gate_collapsed(0.5, 0.01):
        raise RuntimeError('collapse policy rejected a non-degenerate fixture')
    return 'pass', 'nonzero residual and finite risk-gate gradient observed; collapse policy rejects degenerate values'


def run(P: Paths, quick: bool = False, teacher: str = 'moge3_vitl', models: Optional[List[str]] = None) -> Dict[str, Any]:
    from . import registry
    from . import gpu, scheduler
    if not sys.platform.startswith('linux'):
        raise RuntimeError('V4 preflight requires Linux; no GPU or model checks are run on macOS')
    if scheduler.supervisor_alive(P):
        raise SystemExit('a campaign supervisor is running: preflight would compete for its GPUs. `stop` it first.')
    ccfg = C.CampaignConfig()
    ch = Checks(P)
    pf = P.state / 'preflight_work' / f'session-{uuid.uuid4().hex}'
    pf.mkdir(parents=True, exist_ok=True)
    os.environ['MAX_GPU_IDS'] = os.environ.get('MAX_GPU_IDS') or '0'
    initial_identity = ch.run('initial code, data, checkpoint, package and configuration identity', lambda: runtime_identity(P, ccfg))
    ch.run('configuration validates', lambda: check_config(ccfg))
    ch.run('disk space', lambda: check_disk(P, ccfg))
    ch.run('dataset caches readable and audited', lambda: check_dataset_reads(P))
    ch.run('split integrity (scene, source, hash, NYU guard band)', lambda: check_splits(P))
    ch.run('report generation', lambda: check_report(P))
    ch.run('enabled checkpoint and pinned source identity', lambda: check_source_contracts(P, ccfg.enabled_models))
    ch.run('supervisor crash and process cleanup', lambda: check_process_recovery(pf))
    ch.run('enforced disk and deadline budgets', check_budget_policies)
    if (models is not None and tuple(models) != ccfg.enabled_models) or teacher != ccfg.teacher_order[0]:
        ch.run('campaign model scope', lambda: ('fail', 'preflight model and teacher arguments must match the immutable campaign scope'))
    if quick:
        ch.run('complete preflight mode', lambda: ('fail', 'quick mode cannot qualify a campaign'))
    for cid in registry.REGISTRY:
        if cid not in ccfg.enabled_models:
            ch.rows.append({'name': f'candidate {cid}', 'critical': False, 'status': 'excluded',
                            'detail': 'EXCLUDED by immutable campaign model scope', 'seconds': 0})
    lock = None
    model_metrics: Dict[str, Any] = {}
    if ch.passed:
        ch.run('GPU lock refuses a second owner', lambda: check_gpu_lock(P))
    # Probe both physical GPUs before this process creates its own CUDA context on the selected device.
    if ch.passed:
        ch.run('two simultaneous GPU workers', lambda: check_two_gpu_workers(P, pf, ccfg))
    if ch.passed:
        def take_gpu():
            nonlocal lock
            lock, _ = gpu.acquire(P)
            if lock is None:
                raise RuntimeError('no physical GPU lock was acquired')
            return 'pass', 'physical GPU lock acquired before CUDA initialization'
        ch.run('GPU ownership verified', take_gpu)
    try:
        if ch.passed:
            ch.run('CUDA', check_cuda)
        if ch.passed:
            import torch
            device = torch.device('cuda:0')
            ids = list(ccfg.enabled_models)
            res = ch.run('pretrained candidates: checkpoint hash, load, one-image forward, output validity', lambda: check_models(P, device, ids), critical=False) or {}
            loaded = {k: v for k, v in res.items() if not k.endswith('_meta')}
            for cid in ids:
                status = loaded.get(cid, 'not run')
                model_metrics[cid] = res.get(cid + '_meta')
                ch.rows.append({'name': f'candidate {cid}', 'critical': True, 'status': 'pass' if status == 'loaded' else 'fail',
                                'detail': status if status != 'loaded' else str(res.get(cid + '_meta')), 'seconds': 0})
                for camera_mode in ('unknown', 'known'):
                    repeat = ((model_metrics[cid] or {}).get(camera_mode) or {}).get('official_repeatability')
                    if repeat:
                        ch.rows.append({'name': f'official repeatability {cid} {camera_mode} camera', 'critical': False,
                                        'status': repeat['status'], 'detail': str(repeat), 'metrics': repeat, 'seconds': 0})
            ch.run('upstream source and metric-depth contracts',
                   lambda: ('pass', 'every enabled adapter passed official known/unknown-camera numerical and metric-scale checks')
                   if all(loaded.get(cid) == 'loaded' for cid in ids) else ('fail', 'an enabled adapter failed its runtime contract'))
            if ch.passed:
                ch.run('full intended evaluation coverage', lambda: check_full_coverage(P, device))
                ch.run('wrapper parity: cameras and aspect ratios', lambda: check_identity(P, device))
                ch.run('train step: finite grads, VRAM, s/step, validation time (ViT-B, default microbatch)', lambda: measure(P, device, ch, 'moge2_vitb_normal'))
                ch.run('risk-gate gradient and collapse', lambda: check_risk_gate(ch))
                if 'moge2_vits_normal' in ccfg.enabled_models:
                    ch.run('train step (ViT-S)', lambda: measure(P, device, ch, 'moge2_vits_normal'))
                tok = teacher if loaded.get(teacher) == 'loaded' else None
                ch.run('teacher cache build + read (8 images)', lambda: check_teacher_cache(P, device, tok, pf) if tok else ('fail', 'configured teacher did not pass its forward check'))
                ch.run('clean-process export parity', lambda: check_export_parity(P, device, pf))
                torch.cuda.empty_cache()
                lock.release()
                lock = None
                has_cache = bool(tok) and (pf / 'teacher_cache' / tok / 'nyu' / 'shard0of1' / 'COMPLETE').exists()
                ch.run('checkpoint save/resume + SIGTERM recovery + foreign-config refusal', lambda: check_resume(P, pf, tok if has_cache else None))
    finally:
        if lock is not None:
            lock.release()
    timings = {k: {'step_s': v['step_s_batch'] * C.TrainSpec().accum, 'val_s': v['val_s_100_per_set'],
                   'vram_gib_default_microbatch': v['vram_gib_batch']} for k, v in ch.timings.items()}
    identity = ch.run('final code, data, checkpoint, package and configuration identity', lambda: runtime_identity(P, ccfg))
    ch.run('preflight identity unchanged throughout checks', lambda: ('pass', 'identity unchanged') if initial_identity is not None and initial_identity == identity else ('fail', 'identity missing or changed during preflight'))
    expected = required_checks(ccfg)
    present = {row['name'] for row in ch.rows}
    for name in sorted(expected - present):
        ch.rows.append({'name': name, 'critical': True, 'status': 'skip', 'detail': 'blocked by an earlier critical check', 'seconds': 0})
    result = {'created': now(), 'passed': ch.passed, 'code_digest': code_digest(), 'runtime_identity': identity,
              'git': git_identity(), 'checks': ch.rows, 'timings': timings, 'model_metrics': model_metrics,
              'note': 'step_s is measured default-microbatch time times the configured accumulation count'}
    write_json(P.state / 'preflight.json', result)
    from . import report
    try:
        report_ok = report.write_preflight(P)
    except Exception:  # noqa: BLE001  report failure must never leave a passing preflight
        report_ok = False
    if not report_ok:
        result['passed'] = False
        result['checks'].append({'name': 'preflight repeatability report written', 'critical': True, 'status': 'fail',
                                 'detail': 'could not safely update report.md', 'seconds': 0})
        write_json(P.state / 'preflight.json', result)
    return result


def valid(P: Paths, ccfg: Optional[C.CampaignConfig] = None) -> Dict[str, Any]:
    """{'ok', 'why'} for ``run``: preflight exists, passed, and the V4 sources are unchanged since."""
    r = read_json(P.state / 'preflight.json')
    if not r:
        return {'ok': False, 'why': 'no preflight result: run `cli preflight` first'}
    if not r.get('passed'):
        failed = [c['name'] for c in r['checks'] if c['status'] == 'fail' and c['critical']]
        return {'ok': False, 'why': f'preflight failed critical checks: {failed}'}
    from . import registry
    ccfg = ccfg or C.CampaignConfig()
    errors = C.validate_campaign(ccfg)
    if errors:
        return {'ok': False, 'why': 'invalid campaign model scope: ' + '; '.join(errors)}
    required = required_checks(ccfg)
    passed = {row.get('name') for row in r.get('checks', []) if row.get('critical') and row.get('status') == 'pass'}
    if not required.issubset(passed):
        return {'ok': False, 'why': f'preflight lacks required passing checks: {sorted(required - passed)}'}
    excluded = {row.get('name') for row in r.get('checks', []) if not row.get('critical') and row.get('status') == 'excluded'}
    expected_excluded = {f'candidate {cid}' for cid in registry.REGISTRY if cid not in ccfg.enabled_models}
    if not expected_excluded.issubset(excluded):
        return {'ok': False, 'why': 'preflight does not record every disabled adapter as EXCLUDED'}
    if r.get('code_digest') != code_digest():
        return {'ok': False, 'why': 'V4 sources changed since the preflight passed: rerun `cli preflight`'}
    if not r.get('runtime_identity') or r['runtime_identity'] != runtime_identity(P, ccfg):
        return {'ok': False, 'why': 'code, data, checkpoints, packages, upstream sources, or campaign configuration changed since preflight'}
    return {'ok': True, 'why': 'preflight passed', 'timings': r.get('timings', {})}
