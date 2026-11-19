"""Lambda preflight: every cheap check that must pass before any GPU hour is committed. ``cli preflight``.

Each check records status (pass | fail | warn | skip), whether it is critical, a detail string and its duration in
``runs/_v4/preflight.json``. ``run`` refuses to start unless every CRITICAL check passed and the V4 source digest still
matches the one preflight saw. Measured step / validation times are written to the same file; the campaign plans its step
counts from them.
"""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import config as C
from .common import Paths, disk_free_gib, git_identity, now, read_json, write_json

V4 = Path(__file__).resolve().parent


def code_digest() -> str:
    h = hashlib.sha256()
    for p in sorted(V4.glob('*.py')):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


class Checks:
    def __init__(self, P: Paths) -> None:
        self.P, self.rows, self.timings = P, [], {}

    def run(self, name: str, fn: Callable[[], Any], critical: bool = True) -> Any:
        t0 = time.time()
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
        return not any(r['status'] == 'fail' and r['critical'] for r in self.rows)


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
    if free < need:
        return 'warn', f'{free:.0f} GiB free on {P.runs}; the configured checkpoint + teacher-cache caps allow {need:.0f} GiB'
    return 'pass', f'{free:.0f} GiB free'


def check_models(P: Paths, device: Any, ids: List[str]) -> Dict[str, Any]:
    """Load every registry candidate, run one real image through it, assert valid output. Returns {id: loaded|reason}."""
    import numpy as np
    from . import bench
    from .config import DataSpec
    from .datasets import dev_sets
    sets = dev_sets(P.data, DataSpec())
    es = next(s for s in sets if s.score_key == 'diode_indoor') if any(s.score_key == 'diode_indoor' for s in sets) else sets[0]
    rgb_arr, _ = es.open()
    img = np.asarray(rgb_arr[int(es.rows[0])])
    out: Dict[str, Any] = {}
    for cid in ids:
        from . import registry
        spec = registry.get(cid)
        ld = bench.load_candidate(P, cid, device)
        if not ld.ok:
            out[cid] = ld.exclusion
            continue
        try:
            K = es.intrinsics() if spec.requires_intrinsics else None
            pred = ld.estimator.predict(img, K)
            errs = bench.sanity(pred)
            out[cid] = 'loaded' if not errs else f'invalid output: {errs}'
            out[cid + '_meta'] = {'conversions': pred.meta.get('conversions'), 'camera': pred.meta.get('camera'), 'median_m': float(pred.depth[pred.valid].median())}
        except Exception as error:  # noqa: BLE001
            out[cid] = f'forward pass failed: {type(error).__name__}: {error}'
        del ld
        import torch
        torch.cuda.empty_cache()
    return out


def check_identity(P: Paths, device: Any) -> Any:
    """Zero-init identity: fresh GPSD (all heads) == unmodified student, exactly; and the differentiable depth path == official infer."""
    import numpy as np
    import torch
    from moge.model.v2 import MoGeModel
    from . import registry
    from .config import DataSpec, ModelSpec
    from .datasets import dev_sets
    from .evaluation import feed_image
    from .gpsd import GPSDStudent, cam_features_batch
    st = registry.verify('moge2_vitb_normal', P.hf, compute_hash=False)
    base = MoGeModel.from_pretrained(st.path).to(device).eval()
    es = dev_sets(P.data, DataSpec())[0]
    rgb_arr, _ = es.open()
    img, _ = feed_image(np.asarray(rgb_arr[int(es.rows[0])]), 'common', None, device)
    student = GPSDStudent(base, ModelSpec(global_calib=True, local='gated'))
    with torch.no_grad():
        cam, _ = cam_features_batch([None], img.shape[-2], img.shape[-1], device)
        o = student(img[None], 1800, fov_x=None, cam=cam, autocast_dtype=torch.float16)
        ref = base.infer(img, num_tokens=1800, use_fp16=True)
    exact = bool(torch.equal(o['log_depth'], o['log_depth_base'])) and float(o['delta_global'].abs().max()) == 0.0 and float(o['delta_local'].abs().max()) == 0.0
    d_new = o['log_depth_base'][0].exp()
    v = ref['mask'] & torch.isfinite(ref['depth'])
    rel = float(((d_new - ref['depth']).abs() / ref['depth'].clamp_min(1e-6))[v].max())
    if not exact:
        raise RuntimeError('zero-initialised GPSD does not reproduce its base prediction exactly')
    if rel > 2e-3:
        raise RuntimeError(f'differentiable depth path differs from MoGeModel.infer by {rel:.2e} (relative, max over valid pixels)')
    return 'pass', f'fresh GPSD == base exactly (delta_global=delta_local=0); base path vs official infer max rel diff {rel:.2e}'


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
    st = registry.verify(student_id, P.hf, compute_hash=False)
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
    B = 4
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
    times, finite = [], True
    for i in range(6):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = student(rgb, tokens, fov_x=fovs, cam=cam)
        total, parts, bad = L.compute(out, batch, w)
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        finite &= bool(torch.isfinite(gn)) and not bad
        opt.step()
        torch.cuda.synchronize()
        if i >= 2:
            times.append(time.perf_counter() - t0)
    if not finite:
        raise RuntimeError(f'non-finite loss/gradient in the smoke step (bad terms {bad}, grad norm {float(gn)})')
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
    return {'step_s_batch4': float(np.median(times)), 'vram_gib_batch4': vram, 'val_s_100_per_set': val_s, 'hmin': hmin, 'parameters': rep['total_parameters'],
            'trainable': rep['trainable_parameters'], 'new_module_parameters': rep['new_module_parameters']}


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
    need = ('nyu/train', 'diode/train', 'nyu/test', 'diode/val_indoor', 'diode/val_outdoor')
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
    spec = DataSpec()
    train, _, _, _ = v3data.build(P.data, spec.datasets, spec.split_seed, spec.max_val, spec.nyu_guard, 0)
    s = next(x for x in train if x.name == 'nyu')
    rows = T.select_rows(s.indices, 8)
    res = T.build_shard(ld.estimator, s, rows, pf / 'teacher_cache' / teacher / 'nyu' / 'shard0of1', {'teacher': teacher, 'checkpoint_sha256': (ld.status or {}).get('sha256')}, device)
    rd = T.TeacherReader(pf / 'teacher_cache', teacher, ['nyu'])
    d, n = rd.get('nyu', int(rows[0]))
    if d.shape != (int(s.meta['height']), int(s.meta['width'])) or not np.isfinite(d).all() or (d > 0).mean() < 0.3:
        raise RuntimeError('teacher cache entry is invalid')
    return 'pass', f'{res["entries"]} entries, camera policy {res["camera_policy"]}, valid fraction {(d > 0).mean():.2f}, normals {"yes" if n is not None else "no"}'


def sub_env() -> Dict[str, str]:
    root = str(V4.parents[1])
    return {**os.environ, 'PYTHONPATH': root + os.pathsep + os.environ.get('PYTHONPATH', ''), 'PYTHONUNBUFFERED': '1'}


def trainer_cmd(P: Paths, cfg_path: Path, run: Path, extra: Optional[List[str]] = None) -> List[str]:
    py = str(P.python) if P.python.exists() else sys.executable
    return [py, '-m', 'depthModelMax.v4.train', '--config', str(cfg_path), '--run-dir', str(run), '--workers', '2', '--val-images', '6', '--log-every', '2', '--diag-every', '0',
            *(extra or [])]


def check_resume(P: Paths, pf: Path, teacher: Optional[str]) -> Any:
    """Interrupt a real training run with SIGTERM mid-way, assert a resumable checkpoint (exit 75), resume, finish (exit 0),
    assert step continuity and that a changed config digest is refused."""
    import json
    cfg = C.CandidateConfig(id='PF', title='preflight', hypothesis='smoke', stage=2, baseline=None, teacher=teacher,
                            model=C.ModelSpec(global_calib=True, local='gated', hidden=16),
                            loss=C.LossWeights(gt=1.0, teacher=0.5 if teacher else 0.0, structure=0.25, edge=0.25, normal=0.1, calib=0.5, risk=0.25, reg=0.02),
                            train=C.TrainSpec(steps=40, batch=2, accum=1, train_groups=('calib', 'local'), val_every=20, warmup=2, tokens_train=(900, 900), tokens_eval=900))
    import shutil
    for stale in ('run_PF', 'run_PF_bad', 'configs'):
        shutil.rmtree(pf / stale, ignore_errors=True)      # a rerun must never resume the previous run's checkpoint
    path = C.freeze(pf / 'configs', cfg)
    run = pf / 'run_PF'
    env = sub_env()
    cmd = trainer_cmd(P, path, run, ['--teacher-cache', str(pf / 'teacher_cache')] if teacher else [])
    proc = subprocess.Popen(cmd, env=env, stdout=open(pf / 'pf_run1.log', 'wb'), stderr=subprocess.STDOUT, start_new_session=True, cwd=str(V4.parents[1]))
    deadline = time.time() + 600
    ckpt = run / 'ckpt' / 'latest.pt'
    while time.time() < deadline and proc.poll() is None:
        rows = [json.loads(x) for x in (run / 'metrics.jsonl').read_text().splitlines()] if (run / 'metrics.jsonl').exists() else []
        if any(r.get('kind') == 'train' and r.get('step', 0) >= 6 for r in rows):
            break
        time.sleep(2)
    if proc.poll() is not None:
        raise RuntimeError(f'trainer exited early with {proc.returncode}: see {pf / "pf_run1.log"}')
    proc.send_signal(signal.SIGTERM)                       # the leader only (as the scheduler does)
    code = proc.wait(timeout=300)
    if code != 75 or not ckpt.exists():
        raise RuntimeError(f'interrupted trainer exited {code} (expected 75 with a checkpoint)')
    import torch
    step1 = torch.load(ckpt, map_location='cpu', weights_only=False)['step']
    p2 = subprocess.run(cmd, env=env, cwd=str(V4.parents[1]), stdout=open(pf / 'pf_run2.log', 'wb'), stderr=subprocess.STDOUT, timeout=1200)
    if p2.returncode != 0:
        raise RuntimeError(f'resumed trainer exited {p2.returncode}: see {pf / "pf_run2.log"}')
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
    p3 = subprocess.run(trainer_cmd(P, bad_path, pf / 'run_PF_bad', ['--teacher-cache', str(pf / 'teacher_cache')] if teacher else []), env=env, cwd=str(V4.parents[1]),
                        stdout=open(pf / 'pf_run3.log', 'wb'), stderr=subprocess.STDOUT, timeout=600)
    if p3.returncode == 0:
        raise RuntimeError('a trainer with a different config digest resumed from foreign checkpoint (must refuse)')
    return 'pass', f'SIGTERM at step {step1} -> exit 75 + checkpoint -> resumed to step 40 (exit 0); foreign-digest resume refused (exit {p3.returncode})'


def check_gpu_lock(P: Paths) -> Any:
    """A second job on an owned GPU must fail immediately (EXIT_GPU_BUSY), not share it."""
    from . import gpu
    env = {**sub_env(), 'MAX_GPU_IDS': '0', 'MAX_GPU_UUIDS': '', 'MAX_RUNS': str(P.runs)}
    py = str(P.python) if P.python.exists() else sys.executable
    flag = P.state / 'gpu_lock_holder.flag'
    flag.unlink(missing_ok=True)
    code = ('import time; from pathlib import Path; from depthModelMax.v4 import gpu; from depthModelMax.v4.common import Paths; '
            f'l,_=gpu.acquire(Paths()); Path({str(flag)!r}).write_text("held"); time.sleep(12)')
    hold = subprocess.Popen([py, '-c', code], env=env, cwd=str(V4.parents[1]))
    try:
        end = time.time() + 90
        while not flag.exists() and time.time() < end and hold.poll() is None:
            time.sleep(0.5)
        if not flag.exists():
            raise RuntimeError('the lock-holder subprocess never acquired the GPU lock')
        os.environ['MAX_GPU_IDS'] = '0'
        try:
            lock, _ = gpu.acquire(P)
            if lock:
                lock.release()
            raise RuntimeError('a second process acquired the same GPU lock')
        except gpu.GpuBusy:
            return 'pass', 'second owner of GPU 0 refused (GpuBusy)'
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


def check_config(ccfg: C.CampaignConfig) -> Any:
    bad = {c.id: C.problems(c) for c in C.standard_candidates().values() if C.problems(c)}
    camp = C.validate_campaign(ccfg)
    if bad or camp:
        raise RuntimeError(f'invalid configuration: candidates {bad}, campaign {camp}')
    return 'pass', f'{len(C.standard_candidates())} standard candidates and the campaign config validate'


def measure(P: Paths, device: Any, ch: Checks, student: str) -> Any:
    res = check_train_step(P, device, student)
    ch.timings[student] = res
    return 'pass', f'{res["step_s_batch4"]:.2f} s/step (batch 4), {res["vram_gib_batch4"]:.1f} GiB peak, validation {res["val_s_100_per_set"]:.0f} s, {res["trainable"]:,} trainable of {res["parameters"]:,} parameters'


def run(P: Paths, quick: bool = False, teacher: str = 'moge3_vitl', models: Optional[List[str]] = None) -> Dict[str, Any]:
    from . import registry
    from . import gpu, scheduler
    if scheduler.supervisor_alive(P):
        raise SystemExit('a campaign supervisor is running: preflight would compete for its GPUs. `stop` it first.')
    ccfg = C.CampaignConfig()
    ch = Checks(P)
    pf = P.state / 'preflight_work'
    pf.mkdir(parents=True, exist_ok=True)
    os.environ['MAX_GPU_IDS'] = os.environ.get('MAX_GPU_IDS') or '0'
    ch.run('configuration validates', lambda: check_config(ccfg))
    ch.run('CUDA', check_cuda)
    cuda_ok = ch.rows[-1]['status'] == 'pass'
    ch.run('disk space', lambda: check_disk(P, ccfg), critical=False)
    ch.run('dataset caches readable and audited', lambda: check_dataset_reads(P))
    ch.run('split integrity (scene, source, hash, NYU guard band)', lambda: check_splits(P))
    ch.run('GPU lock refuses a second owner', lambda: check_gpu_lock(P))
    ch.run('report generation', lambda: check_report(P))
    lock = None
    if cuda_ok:
        import torch
        lock, _ = gpu.acquire(P)                          # in-process GPU checks own the GPU like any worker
        device = torch.device('cuda:0')
        ids = models or list(registry.REGISTRY)
        res = ch.run('pretrained candidates: checkpoint hash, load, one-image forward, output validity', lambda: check_models(P, device, ids), critical=False) or {}
        loaded = {k: v for k, v in res.items() if not k.endswith('_meta')}
        for cid in ids:
            status = loaded.get(cid, 'not run')
            row = {'name': f'candidate {cid}', 'critical': cid == 'moge2_vitb_normal', 'status': 'pass' if status == 'loaded' else ('fail' if cid == 'moge2_vitb_normal' else 'warn'),
                   'detail': status if status != 'loaded' else str(res.get(cid + '_meta')), 'seconds': 0}
            ch.rows.append(row)
            print(f'[preflight] {row["status"].upper()} {row["name"]}: {str(row["detail"])[:200]}', flush=True)
        ch.run('zero-initialised GPSD reproduces the student; differentiable path == official infer', lambda: check_identity(P, device))
        ch.run('train step: finite grads, VRAM, s/step, validation time (ViT-B, batch 4)', lambda: measure(P, device, ch, 'moge2_vitb_normal'))
        if not quick:
            ch.run('train step (ViT-S)', lambda: measure(P, device, ch, 'moge2_vits_normal'), critical=False)
        tok = teacher if loaded.get(teacher) == 'loaded' else None
        if tok:
            ch.run('teacher cache build + read (8 images)', lambda: check_teacher_cache(P, device, tok, pf), critical=False)
        torch.cuda.empty_cache()
        if lock is not None:
            lock.release()                                 # the trainer subprocesses below take the lock themselves
        has_cache = bool(tok) and (pf / 'teacher_cache' / tok / 'nyu' / 'shard0of1' / 'COMPLETE').exists()
        ch.run('checkpoint save/resume + SIGTERM recovery + foreign-config refusal', lambda: check_resume(P, pf, tok if has_cache else None))
    else:
        ch.rows.append({'name': 'GPU checks', 'critical': True, 'status': 'fail', 'detail': 'CUDA unavailable: GPU checks cannot run', 'seconds': 0})
    per_step = C.TrainSpec().batch * C.TrainSpec().accum / 4.0
    timings = {k: {'step_s': v['step_s_batch4'] * per_step, 'val_s': v['val_s_100_per_set'], 'vram_gib_batch4': v['vram_gib_batch4']} for k, v in ch.timings.items()}
    result = {'created': now(), 'passed': ch.passed, 'code_digest': code_digest(), 'git': git_identity(), 'checks': ch.rows, 'timings': timings,
              'note': 'step_s is the measured batch-4 step scaled to the configured effective batch (batch x accum)'}
    write_json(P.state / 'preflight.json', result)
    return result


def valid(P: Paths) -> Dict[str, Any]:
    """{'ok', 'why'} for ``run``: preflight exists, passed, and the V4 sources are unchanged since."""
    r = read_json(P.state / 'preflight.json')
    if not r:
        return {'ok': False, 'why': 'no preflight result: run `cli preflight` first'}
    if not r.get('passed'):
        failed = [c['name'] for c in r['checks'] if c['status'] == 'fail' and c['critical']]
        return {'ok': False, 'why': f'preflight failed critical checks: {failed}'}
    if r.get('code_digest') != code_digest():
        return {'ok': False, 'why': 'V4 sources changed since the preflight passed: rerun `cli preflight`'}
    return {'ok': True, 'why': 'preflight passed', 'timings': r.get('timings', {})}
