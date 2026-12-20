"""``./scripts/train_v3.sh``: preflight, tests, GPU checks, benchmark, plan, start the detached scheduler, summary.

    ./scripts/train_v3.sh                        everything (safe to run again at any time)
    ./scripts/train_v3.sh --check                checks only (no benchmark, nothing started)
    ./scripts/train_v3.sh --status               print the experiment summary
    ./scripts/train_v3.sh --authorize-extra-hours H   explicitly extend the running budget by H hours

Re-running is idempotent: if an experiment exists, nothing is re-planned, reset or relaunched by this script; it
restarts the scheduler only if the scheduler is not alive (the scheduler then resumes failed or interrupted runs
from their checkpoints under the original deadline). Two concurrent invocations are serialised by a lock.

Fresh start, in order (nothing is created before every check passed):
  1. Linux, venv, torch + CUDA, both GPUs: nvidia-smi index <-> torch device <-> UUID (CUDA_DEVICE_ORDER=PCI_BUS_ID)
  2. GPUs free: no V2 run (scripts/max claims), no V3 run, no foreign compute process; never stops anything
  3. dataset caches + audit; cached DINOv2-L weights load offline (HF_HUB_OFFLINE=1: nothing is downloaded)
  4. disk space; existing V3 run directories are never overwritten
  5. V3 unit tests on the CPU (tiny models), then the CUDA tests on each GPU
  6. bounded benchmark on both GPUs in parallel (correctness at full size, stage-3 memory, configuration search),
     DataLoader workers, optional GPU-sharing probe
  7. plan (budget.plan), state.json (atomic), detached scheduler, wait for the first runs, summary
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import budget as B
from . import procs as Pr
from . import report as RP
from . import scheduler as S
from .config import EXPERIMENTS, SHARED

BUDGET_HOURS = 20.0
RESERVE_HOURS = 0.75
PREFLIGHT_LIMIT_S = 50 * 60
BENCH_LIMIT_S = 24 * 60
MIN_DISK_GIB = 60.0
REQUIRED_DATA = (('nyu', 'train'), ('diode', 'train'))
OPTIONAL_DATA = (('hypersim', 'train'), ('vkitti2', 'train'), ('nyu', 'test'), ('diode', 'val_indoor'), ('diode', 'val_outdoor'))
UNIT_TESTS = ('test_config', 'test_budget', 'test_scheduler', 'test_launch', 'test_monitor', 'test_report', 'test_shell',
              'test_camera_aug', 'test_geometry', 'test_model', 'test_refine_normal', 'test_train')
GPU_TESTS = ('test_gpu',)
GPU_SPLIT = (('geometry', 'direct'), ('scale',))

C_OK, C_BAD, C_WARN, C_DIM, C_B, C_0 = '\033[32m', '\033[31m', '\033[33m', '\033[2m', '\033[1m', '\033[0m'
if not sys.stdout.isatty():
    C_OK = C_BAD = C_WARN = C_DIM = C_B = C_0 = ''


def say(msg: str = '') -> None:
    print(msg, flush=True)


def ok(msg: str) -> None:
    say(f'  {C_OK}✓{C_0} {msg}')


def warn(msg: str) -> None:
    say(f'  {C_WARN}!{C_0} {msg}')


def bad(msg: str) -> None:
    say(f'  {C_BAD}✗{C_0} {msg}')


class Refuse(SystemExit):
    pass


# Context of the preflight in progress, for _v3/report.md: which stage runs and which command / log it uses.
_CTX: dict = {}


def begin(name: str) -> None:
    _CTX.update(stage=name, command=None, log=None)
    RP.stage(_CTX.get('pre'), name, 'running')
    refresh_report(f'preflight stage started: {name}')


def done(name: str, status: str = 'pass', detail: str = '') -> None:
    RP.stage(_CTX.get('pre'), name, status, detail, _CTX.get('command'), _CTX.get('log'))
    refresh_report(f'preflight stage {name}: {status}')


def refresh_report(trigger: str) -> None:
    """Rewrite _v3/report.md (atomic, never raises). Skipped when no preflight is in progress (e.g. --status)."""
    if _CTX.get('P') is not None:
        RP.write(_CTX['P'], None, trigger, force=True)


def refuse(msg: str, code: int = 2, log: Path | None = None, command=None) -> None:
    bad(msg)
    say(f'\n{C_BAD}Nothing was started.{C_0} Fix the problem above and run ./scripts/train_v3.sh again.')
    P, stage = _CTX.get('P'), _CTX.get('stage')
    if P is not None and stage:
        cmd = command if command is not None else _CTX.get('command')
        lg = log if log is not None else _CTX.get('log')
        RP.stage(_CTX.get('pre'), stage, 'fail', msg, cmd, lg)
        RP.record_failure(P.state, f'preflight: {stage}', msg, cmd, lg)
        RP.write(P, None, f'preflight failure in stage {stage}', force=True)
    raise Refuse(code)


def venv_python(P: Pr.Paths) -> str:
    if os.environ.get('_V3_TEST_PYTHON'):
        return os.environ['_V3_TEST_PYTHON']
    if not P.python.exists():
        refuse(f'no Python at {P.python}; set MAX_VENV or create the environment with ./scripts/max setup')
    return str(P.python)


def run_py(P: Pr.Paths, args: list[str], timeout: float, env: dict | None = None, log: Path | None = None):
    e = S.child_env(P, None)
    e.update(env or {})
    _CTX['command'] = [str(venv_python(P)), *(a if len(a) < 120 else a[:117] + '...' for a in args)]
    _CTX['log'] = log
    try:
        r = subprocess.run([venv_python(P), *args], capture_output=True, text=True, timeout=timeout, env=e, cwd=str(Pr.REPO))
    except subprocess.TimeoutExpired as error:
        if log:
            log.write_text(f'timeout after {timeout:.0f} s\n{error.stdout or ""}\n{error.stderr or ""}')
        return None
    if log:
        log.write_text(r.stdout + '\n--- stderr ---\n' + r.stderr)
    return r


PROBE = r'''
import json, os, sys
out = {'python': sys.executable}
try:
    import torch
    out.update(torch=torch.__version__, cuda=torch.version.cuda, available=torch.cuda.is_available())
    out['count'] = torch.cuda.device_count() if out['available'] else 0
    out['devices'] = []
    for i in range(out['count']):
        p = torch.cuda.get_device_properties(i)
        out['devices'].append({'index': i, 'name': p.name, 'uuid': str(getattr(p, 'uuid', '')).lower().replace('gpu-', ''),
                               'total_gib': p.total_memory / 2**30, 'cc': f'{p.major}.{p.minor}'})
    out['bf16'] = bool(out['available'] and torch.cuda.is_bf16_supported())
except Exception as e:
    out['torch_error'] = f'{type(e).__name__}: {e}'
try:
    import timm
    out['timm'] = timm.__version__
    if os.environ.get('V3_PROBE_WEIGHTS') == '1':
        m = timm.create_model('vit_large_patch14_dinov2.lvd142m', pretrained=True, num_classes=0, dynamic_img_size=True)
        out['dinov2_params'] = sum(p.numel() for p in m.parameters())
        out['dinov2_ok'] = all(bool(p.isfinite().all()) for p in m.parameters())
except Exception as e:
    out['timm_error'] = f'{type(e).__name__}: {e}'
print('PROBE ' + json.dumps(out))
'''


def parse_tagged(text: str, tag: str):
    for line in (text or '').splitlines()[::-1]:
        if line.startswith(tag + ' '):
            return json.loads(line[len(tag) + 1:])
    return None


# ----------------------------------------------------------------------------
# Summary (also used by --status and every re-run)
# ----------------------------------------------------------------------------

def summary(P: Pr.Paths, st: dict, sup) -> None:
    dl = float(st['deadline_epoch'])
    left = max(0.0, dl - time.time()) / 3600
    say(f'\n{C_B}DepthModelMax V3 experiment{C_0}  (state {P.state / "state.json"})')
    say(f'  budget {st["budget_hours"]:g} h'
        + (f' + {st["authorized_extra_hours"]:g} h authorised' if st.get('authorized_extra_hours') else '')
        + f', deadline {time.strftime("%Y-%m-%d %H:%M", time.localtime(dl))} ({left:.2f} h left); '
        f'preflight took {st.get("preflight_minutes", 0):.1f} min')
    say(f'  scheduler: {"running (pid %s)" % sup.get("pid") if sup else "not running"}'
        + ('; experiment finished' if st.get('finished') else ''))
    pl = st.get('plan', {})
    say(f'  plan: {pl.get("steps")} steps per architecture ({pl.get("step_plan", {}).get("stage2_steps")} frozen + '
        f'{pl.get("step_plan", {}).get("stage3_steps")} fine-tuning), 16 images/step, validation every {pl.get("val_every")}')
    for gi, q in enumerate(st.get('queues', [])):
        g = st['gpus'][gi]
        say(f'  physical GPU {g["index"]} ({g.get("name", "?")}):')
        for n in q:
            j = st['jobs'][n]
            span = pl.get('estimated_spans_h', {}).get(j['arch'])
            est = f'est. {span[0]:.1f}-{span[1]:.1f} h' if span and j.get('kind') == 'initial' else ''
            say(f'    {j.get("title", n):26s} {j["status"]:14s} micro {j["micro"]} x {j["accum"]}'
                f'{" ckpt" if j.get("grad_ckpt") else ""}{" CL" if j.get("channels_last") else ""}'
                f'{" compile" if j.get("compile") else ""}  {est}  {j.get("reason") or ""}')
    ev = [j for j in st.get('jobs', {}).values() if j.get('kind') == 'eval']
    if ev:
        say('  official-split evaluations: ' + ', '.join(f'{j["of"]} {j["status"]}' for j in ev))
    for e in (st.get('events') or [])[-5:]:
        say(f'  {C_DIM}{e["time"]} {e["text"]}{C_0}')
    say(f'\n  Watch:  ./scripts/monitor_v3.sh      Report: {P.state / "report.md"}')
    say('  Training continues in the background; you can log out.')


# ----------------------------------------------------------------------------
# Preflight
# ----------------------------------------------------------------------------

def preflight_platform(P: Pr.Paths, pre: Path) -> dict:
    say(f'{C_B}1. Platform, environment, GPUs{C_0}')
    begin('platform, environment, GPUs')
    if platform.system() != 'Linux' and not os.environ.get('_V3_TEST_ALLOW_NONLINUX'):
        refuse(f'this is {platform.system()}: GPU training runs only on the Linux workstation (never on the Mac)')
    ok(f'{platform.system()} {platform.release()}, repository {Pr.REPO}')
    r = run_py(P, ['-c', PROBE], 600, {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'V3_PROBE_WEIGHTS': '1'}, pre / 'probe.log')
    probe = parse_tagged(r.stdout if r else '', 'PROBE') if r else None
    if not probe or probe.get('torch_error'):
        refuse(f'PyTorch probe failed in {P.venv}: {(probe or {}).get("torch_error") or "see " + str(pre / "probe.log")}')
    ok(f'venv {P.venv}: torch {probe["torch"]} (CUDA {probe["cuda"]}), timm {probe.get("timm", "missing")}')
    if not probe.get('available') or probe.get('count', 0) < 1:
        refuse('torch.cuda.is_available() is False in the venv')
    inv = Pr.nvidia_inventory()
    if not inv:
        refuse('nvidia-smi reports no GPUs')
    by_uuid = {d['uuid']: d for d in probe['devices']}
    gpus = []
    for g in inv:
        d = by_uuid.get(g['uuid'])
        if d is None or d['index'] != g['index']:
            refuse(f'GPU identity mismatch: nvidia-smi GPU {g["index"]} ({g["uuid"]}) is torch device '
                   f'{d["index"] if d else "missing"} under CUDA_DEVICE_ORDER=PCI_BUS_ID')
        gpus.append({'index': g['index'], 'uuid': g['uuid'], 'name': g['name'], 'total_gib': d['total_gib']})
        ok(f'physical GPU {g["index"]}: {g["name"]} {d["total_gib"]:.1f} GiB, uuid {g["uuid"]} '
           f'(= torch cuda:{d["index"]}), {g["temp"] or 0:.0f} C, {g["power"] or 0:.0f} W')
    if len(gpus) < 2:
        warn(f'{len(gpus)} GPU(s) found; the plan adapts to one GPU (all runs sequential)')
    gpus = gpus[:2]
    if probe.get('timm_error') or not probe.get('dinov2_ok'):
        refuse('cached DINOv2-L weights did not load offline (HF_HUB_OFFLINE=1, HF_HOME=' f'{P.hf}): '
               f'{probe.get("timm_error") or "non-finite weights"}. Nothing is downloaded automatically.')
    ok(f'DINOv2-L loads from the local cache ({probe["dinov2_params"]:,} parameters, finite)')
    # GPUs must be free: V2 claims, V3 claims, foreign compute processes. Nothing is stopped automatically.
    v2c, v3c = Pr.v2_claims(P), Pr.v3_claims(P)
    apps = Pr.foreign_gpu_use(inv, Pr.compute_apps(), set())
    problems = []
    for g in gpus:
        i = g['index']
        if i in v2c:
            problems.append(f'GPU {i} is used by the V2 run {v2c[i]}: stop it gracefully (it checkpoints) with '
                            f'./scripts/max stop --run {v2c[i]}')
        elif i in v3c:
            problems.append(f'GPU {i} is used by the V3 run {v3c[i]} without a V3 experiment state (unexpected)')
        elif i in apps:
            problems.append(f'GPU {i} has other compute processes: ' + ', '.join(f'pid {a["pid"]} {a["mib"]:.0f} MiB'
                                                                              for a in apps[i]))
    if problems:
        for p in problems:
            bad(p)
        refuse('the GPUs are not free; train_v3.sh never stops or kills other jobs: ' + ' | '.join(problems), 3)
    ok('both GPUs are free (no V2/V3 run, no foreign compute process)')
    done('platform, environment, GPUs', 'pass', f'torch {probe["torch"]}, {len(gpus)} GPU(s) free, DINOv2-L loads offline')
    return {'probe': probe, 'gpus': gpus}


def preflight_data(P: Pr.Paths, pre: Path) -> dict:
    say(f'{C_B}2. Datasets, disk, run directories{C_0}')
    begin('datasets, disk, run directories')
    sys.path.insert(0, str(Pr.REPO))
    from ..v2.data.common import split_dir, validate_split
    for ds, sp in REQUIRED_DATA:
        good, why = validate_split(split_dir(P.data, ds, sp), quick=True)
        if not good:
            refuse(f'required cache {ds}/{sp} under {P.data} is not ready ({why}); prepare it with ./scripts/max data '
                   '(train_v3.sh never downloads datasets)')
        ok(f'{ds}/{sp} ready')
    for ds, sp in OPTIONAL_DATA:
        good, why = validate_split(split_dir(P.data, ds, sp), quick=True)
        (ok if good else warn)(f'{ds}/{sp} {"ready" if good else "not available (" + why + "); continuing without it"}')
    r = run_py(P, ['-m', 'depthModelMax.v3.launch', '_audit', str(pre / 'data_audit.json')], 600, log=pre / 'audit.log')
    audit = Pr.read_json(pre / 'data_audit.json', None)
    if r is None or r.returncode != 0 or audit is None:
        refuse(f'data audit failed; see {pre / "audit.log"}')
    for issue in audit.get('issues', []):
        warn(f'audit: {issue}')
    g = ((audit.get('training_splits') or {}).get('nyu') or {}).get('guard_band') if isinstance(
        (audit.get('training_splits') or {}).get('nyu'), dict) else None
    ok(f'audit written ({pre / "data_audit.json"}); validation images: {audit.get("validation")}'
       + (f'; NYU guard band removes {g.get("removed")} training frames next to held-out frames' if g else ''))
    free = Pr.disk_free_gib(P.runs)
    if free < MIN_DISK_GIB:
        refuse(f'{free:.0f} GiB free under {P.runs}; V3 needs at least {MIN_DISK_GIB:.0f} GiB for checkpoints')
    ok(f'{free:.0f} GiB free under {P.runs}')
    for e in EXPERIMENTS:
        for name in (e.name, e.name + '_ext'):
            run = P.run(name)
            if run.exists() and any(run.iterdir()):
                refuse(f'{run} already exists but there is no V3 experiment state ({P.state / "state.json"}); '
                       'it is never overwritten. Move it aside to start a new experiment.')
    ok('V3 run directories are new; V2 runs and checkpoints are only read')
    issues = audit.get('issues') or []
    done('datasets, disk, run directories', 'warn' if issues else 'pass',
         f'{free:.0f} GiB free; ' + (f'{len(issues)} audit issue(s)' if issues else 'audit clean'))
    return audit


def preflight_tests(P: Pr.Paths, pre: Path, gpus: list[dict]) -> None:
    say(f'{C_B}3. Unit tests (CPU, tiny models) and CUDA tests on each GPU{C_0}')
    begin('unit and CUDA tests')
    mods = [f'depthModelMax.v3.tests.{t}' for t in UNIT_TESTS]
    r = run_py(P, ['-m', 'unittest', *mods], 1200, {'CUDA_VISIBLE_DEVICES': '', 'V3_LAMBDA_TESTS': '1'}, pre / 'unit_tests.log')
    unit_cmd = list(_CTX.get('command') or [])
    if r is None:
        refuse(f'unit tests timed out; see {pre / "unit_tests.log"}', log=pre / 'unit_tests.log', command=unit_cmd)
    tail = [ln for ln in (r.stderr or '').splitlines() if ln.startswith(('Ran ', 'OK', 'FAILED'))]
    if r.returncode != 0:
        refuse(f'unit tests failed ({" ".join(tail)}); see {pre / "unit_tests.log"}', log=pre / 'unit_tests.log', command=unit_cmd)
    ok(f'unit tests: {" ".join(tail)}')
    results = {}

    def one(g):
        results[g['index']] = run_py(P, ['-m', 'unittest', *[f'depthModelMax.v3.tests.{t}' for t in GPU_TESTS]], 900,
                                     {**Pr.gpu_env(g['index'], g['uuid']), 'V3_LAMBDA_TESTS': '1'},
                                     pre / f'gpu_tests_gpu{g["index"]}.log')
    th = [threading.Thread(target=one, args=(g,)) for g in gpus]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for g in gpus:
        rr = results.get(g['index'])
        if rr is None or rr.returncode != 0:
            refuse(f'CUDA tests failed on physical GPU {g["index"]}; see {pre / ("gpu_tests_gpu%d.log" % g["index"])}',
                   log=pre / f'gpu_tests_gpu{g["index"]}.log',
                   command=['CUDA_VISIBLE_DEVICES=%d' % g['index'], venv_python(P), '-m', 'unittest', *[f'depthModelMax.v3.tests.{t}' for t in GPU_TESTS]])
        ok(f'CUDA tests passed on physical GPU {g["index"]} (identity, placement, single-GPU training steps)')
    done('unit and CUDA tests', 'pass', f'unit tests: {" ".join(tail)}; CUDA tests passed on {len(gpus)} GPU(s)')


def preflight_bench(P: Pr.Paths, pre: Path, gpus: list[dict], audit: dict) -> dict:
    say(f'{C_B}4. Full-size GPU checks and throughput benchmark (bounded to {BENCH_LIMIT_S // 60} min){C_0}')
    begin('full-size GPU checks and benchmark')
    split = GPU_SPLIT if len(gpus) > 1 else (('geometry', 'direct', 'scale'),)
    outs, threads = {}, []

    def one(g, archs):
        out = pre / f'bench_gpu{g["index"]}.json'
        outs[g['index']] = out
        run_py(P, ['-m', 'depthModelMax.v3.bench', 'gpu', '--archs', ','.join(archs), '--out', str(out),
                   '--time-limit', str(BENCH_LIMIT_S - 180), '--try-compile', '--compile-timeout', '360'], BENCH_LIMIT_S,
               Pr.gpu_env(g['index'], g['uuid']), pre / f'bench_gpu{g["index"]}.log')
    for g, archs in zip(gpus, split):
        th = threading.Thread(target=one, args=(g, archs))
        th.start()
        threads.append(th)
    loader_out = pre / 'bench_loader.json'
    lt = threading.Thread(target=lambda: run_py(P, ['-m', 'depthModelMax.v3.bench', 'loader', '--out', str(loader_out),
                                                     '--workers', ','.join(str(w) for w in loader_workers())], 900,
                                                {'CUDA_VISIBLE_DEVICES': ''}, pre / 'bench_loader.log'))
    lt.start()
    for th in threads:
        th.join()
    lt.join()
    res: dict = {}
    for g in gpus:
        b = Pr.read_json(outs.get(g['index'], Path('/nonexistent')), {}) or {}
        for arch, r in (b.get('archs') or {}).items():
            res[arch] = {**r, 'gpu': g['index'], 'total_gib': (b.get('gpu') or {}).get('total_gib')}
    for e in EXPERIMENTS:
        r = res.get(e.arch)
        if not r:
            refuse(f'{e.title}: no benchmark result (see {pre})', log=pre / 'bench_gpu0.log')
        chk = r.get('checks') or {}
        if not chk.get('ok'):
            refuse(f'{e.title}: full-size check failed on GPU {r["gpu"]}: '
                   + json.dumps({k: chk.get(k) for k in ('error', 'finite_loss', 'nonfinite_grads', 'components_without_grad',
                                                          'depth_finite', 'depth_min', 'camera_dependence', 'predict_ok')}),
                   log=pre / f'bench_gpu{r["gpu"]}.log')
        if not r.get('selected'):
            refuse(f'{e.title}: {r.get("error", "no configuration fits")} (see {pre})', log=pre / f'bench_gpu{r["gpu"]}.log')
        s = r['selected']
        ok(f'{e.title}: checks passed (finite forward/loss/gradients, all branches get gradients'
           + (', camera-dependent' if chk.get('camera_dependence') else '') + f'); {chk["parameters"]["total"]:,} parameters '
           f'({chk["parameters"]["new"]:,} new)')
        ok(f'    selected micro-batch {s["micro"]} x accum {s["accum"]}, checkpointing {"on" if s["grad_ckpt"] else "off"}'
           f'{", channels-last" if s.get("channels_last") else ""}{", compiled blocks" if s.get("compile") else ""}: '
           f'{s["img_s"]:.1f} img/s fine-tuning ({s["t3"]:.2f} s/step), {16 / s["t2"]:.1f} img/s frozen; stage-3 peak '
           f'{s["peak_reserved_gib"]:.1f} of {r["total_gib"]:.1f} GiB reserved')
        tried = ', '.join(f'{c["micro"]}{"c" if c["grad_ckpt"] else ""}:' + (f'{c["img_s"]:.1f}' if c.get('ok') else 'OOM')
                          for c in r.get('configs', []))
        say(f'      {C_DIM}tried (micro[c=ckpt]: img/s): {tried}{C_0}')
    loader = Pr.read_json(loader_out, {}) or {}
    res['_loader'] = loader
    done('full-size GPU checks and benchmark', 'pass', ', '.join(f'{e.arch} {res[e.arch]["selected"]["img_s"]:.1f} img/s' for e in EXPERIMENTS))
    return res


def loader_workers() -> list[int]:
    cpus = os.cpu_count() or 8
    cap = max(2, (cpus - 4) // 2)
    return sorted({w for w in (2, 4, 6, 8, 12) if w <= cap} | {cap})


def choose_workers(loader: dict, need_img_s: float) -> tuple[int, str]:
    rates = {int(k): v for k, v in (loader.get('workers') or {}).items()}
    if not rates:
        return 6, 'loader benchmark missing; using 6 workers'
    good = [w for w, r in sorted(rates.items()) if r >= 1.5 * need_img_s]
    if good:
        return good[0], f'{good[0]} workers give {rates[good[0]]:.0f} img/s (need >= {1.5 * need_img_s:.0f})'
    w = max(rates, key=lambda k: rates[k])
    return w, f'WARNING: data loading peaks at {rates[w]:.0f} img/s with {w} workers (< 1.5 x {need_img_s:.0f}); it may limit throughput'


def sharing_probe(P: Pr.Paths, pre: Path, gpu: dict, bench: dict) -> dict | None:
    """Two concurrent copies vs one on the same GPU (bounded ~3 min). Only if two low-memory copies fit."""
    d = bench.get('direct') or {}
    low = d.get('lowmem') or {}
    total = d.get('total_gib') or 24.0
    if not low or 2 * low.get('peak_reserved_gib', 99) + 3.0 > total:
        return {'tested': False, 'why': f'two low-memory copies need {2 * low.get("peak_reserved_gib", 0) + 3:.1f} GiB '
                                         f'(> {total:.1f} GiB)'}
    say(f'  testing GPU sharing on physical GPU {gpu["index"]} (two concurrent copies vs one, ~3 min)')
    args = ['-m', 'depthModelMax.v3.bench', 'share', '--arch', 'direct', '--micro', str(low['micro']), '--seconds', '45']
    if low.get('grad_ckpt'):
        args.append('--grad-ckpt')
    env = Pr.gpu_env(gpu['index'], gpu['uuid'])
    single = pre / 'share_single.json'
    run_py(P, [*args, '--out', str(single)], 300, env, pre / 'share_single.log')
    outs = [pre / 'share_a.json', pre / 'share_b.json']
    ths = [threading.Thread(target=run_py, args=(P, [*args, '--out', str(o)], 400, env, o.with_suffix('.log'))) for o in outs]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    s1 = (Pr.read_json(single, {}) or {}).get('img_s')
    pair = [(Pr.read_json(o, {}) or {}) for o in outs]
    rates = [p.get('img_s') for p in pair]
    if not s1 or not all(rates):
        return {'tested': True, 'eta': 1.0, 'why': 'sharing probe failed'}
    eta = sum(rates) / s1
    starve = min(rates) / max(rates)
    temps = [((p.get('gpu') or {}).get('temp') or 0) for p in pair]
    res = {'tested': True, 'single_img_s': s1, 'pair_img_s': rates, 'eta': eta, 'starvation_ratio': starve,
           'max_temp': max(temps), 'peak_reserved_gib': [p.get('peak_reserved_gib') for p in pair]}
    accepted = eta >= 1.10 and starve >= 0.7 and max(temps) < 83
    res['accepted'] = accepted
    res['why'] = (f'aggregate {eta:.2f}x single, balance {starve:.2f}, max {max(temps):.0f} C -> '
                  + ('sharing helps' if accepted else 'one run per GPU'))
    return res


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def fresh(P: Pr.Paths, args) -> int:
    t0 = time.time()
    stamp = time.strftime('%Y%m%d-%H%M%S')
    pre = P.state / f'preflight-{stamp}'
    pre.mkdir(parents=True, exist_ok=True)
    _CTX.clear()
    _CTX.update(P=P, pre=pre)
    say(f'{C_B}DepthModelMax V3 (Scale-Geometry Token Transformer): new experiment{C_0}  preflight -> {pre}')
    refresh_report('preflight started (initial report)')
    try:
        return _fresh(P, args, t0, pre)
    except Refuse:
        raise
    except Exception as error:  # noqa: BLE001  an unexpected crash still leaves a useful report
        import traceback
        tb = traceback.format_exc()
        say(tb)
        RP.stage(pre, _CTX.get('stage') or 'preflight', 'fail', f'{type(error).__name__}: {error}', _CTX.get('command'), _CTX.get('log'))
        RP.record_failure(P.state, f'preflight: {_CTX.get("stage") or "unexpected error"}', f'{type(error).__name__}: {error}',
                          _CTX.get('command'), _CTX.get('log'), tb)
        RP.write(P, None, 'preflight crashed', force=True)
        raise


def _fresh(P: Pr.Paths, args, t0: float, pre: Path) -> int:
    plat = preflight_platform(P, pre)
    gpus = plat['gpus']
    audit = preflight_data(P, pre)
    if args.check:
        say(f'\n{C_OK}Checks passed.{C_0} (--check: no tests, benchmark or training were run)')
        refresh_report('preflight check passed')
        return 0
    preflight_tests(P, pre, gpus)
    bench = preflight_bench(P, pre, gpus, audit)
    share = sharing_probe(P, pre, gpus[-1], bench) if len(gpus) > 1 else None
    if share:
        (ok if share.get('tested') else warn)(f'GPU sharing: {share.get("why")}')
    # ---- configs and plan ----
    n_val = sum((audit.get('validation') or {}).values()) or 1200
    n_probe = SHARED['train_probe'] * 4
    configs, timings = {}, {}
    need = 0.0
    for e in EXPERIMENTS:
        s = bench[e.arch]['selected']
        per_img = bench[e.arch].get('eval_s_per_image') or 0.05
        val_s = per_img * (n_val + 0.5 * n_probe + 16 * 6) * 1.5 + 20
        configs[e.arch] = {'micro': s['micro'], 'accum': s['accum'], 'grad_ckpt': s['grad_ckpt'],
                           'channels_last': bool(s.get('channels_last')), 'compile': bool(s.get('compile')),
                           't2': s['t2'], 't3': s['t3'], 'val_s': val_s, 'img_s': s['img_s'],
                           'peak_reserved_gib': s['peak_reserved_gib'], 'lowmem': bench[e.arch].get('lowmem')}
        timings[e.arch] = {'t2': s['t2'], 't3': s['t3'], 'val_s': val_s}
        need = max(need, 16 / s['t2'])
    if any(c['compile'] for c in configs.values()):
        # regional compilation targets the shared ViT blocks: a win measured on one architecture applies to all
        for c in configs.values():
            c['compile'] = True
        ok('torch.compile (regional, ViT blocks) measurably faster: enabled for all three')
    workers, why = choose_workers(bench.get('_loader') or {}, need)
    (warn if why.startswith('WARNING') else ok)(f'DataLoader: {why}')
    for c in configs.values():
        c['workers'] = workers
    sharing = {'eta': share['eta']} if share and share.get('accepted') else None
    budget_h = float(args.budget_hours or BUDGET_HOURS)
    plan = B.plan(timings, SHARED, budget_h, RESERVE_HOURS, len(gpus), sharing, {e.arch: e.risk for e in EXPERIMENTS})
    if plan.get('warning'):
        warn(plan['warning'])
    preflight_min = (time.time() - t0) / 60
    if time.time() - t0 > PREFLIGHT_LIMIT_S:
        warn(f'preflight took {preflight_min:.0f} min (limit {PREFLIGHT_LIMIT_S // 60}); the training budget is unchanged')
    jobs, queues = S.initial_jobs(P, plan, configs, gpus)
    now = time.time()
    st = {'version': 1, 'created': Pr.now(), 'committed_epoch': now, 'deadline_epoch': now + budget_h * 3600,
          'budget_hours': budget_h, 'reserve_hours': RESERVE_HOURS, 'authorized_extra_hours': 0.0,
          'preflight_minutes': round(preflight_min, 1), 'preflight_dir': str(pre), 'plan': plan, 'configs': configs,
          'gpus': gpus, 'jobs': jobs, 'queues': queues, 'extension': None, 'sharing': share, 'events': [],
          'finished': False}
    # atomic creation; refuse if some other process created it meanwhile (the launch lock makes this impossible)
    if (P.state / 'state.json').exists():
        refuse('state.json appeared during preflight; not overwriting it')
    S.event(P, st, f'experiment committed: {plan["steps"]} steps per architecture, layout {plan["layout"]}, '
                   f'deadline {time.strftime("%Y-%m-%d %H:%M", time.localtime(st["deadline_epoch"]))}')
    S.save(P, st)
    begin('plan and commit')
    done('plan and commit', 'pass', f'{plan["steps"]} steps per architecture, layout {plan["layout"]}')
    with contextlib.suppress(OSError):
        (P.state / 'failure.json').unlink()                 # a successful start clears an earlier preflight failure record
    Pr.write_json(pre / 'preflight.json', {'platform': plat, 'bench': bench, 'sharing': share, 'plan': plan,
                                           'configs': configs, 'minutes': preflight_min})
    say(f'{C_B}5. Starting the scheduler{C_0}')
    pid = S.start_detached(P)
    t_wait = time.time()
    first = [q[0] for q in queues if q]
    while time.time() - t_wait < 120:
        cur = S.load(P)
        states = {n: (Pr.read_json(Path(cur['jobs'][n]['run_dir']) / 'status.json', {}) or {}).get('state') for n in first}
        if all(states.values()):
            break
        time.sleep(3)
    for n in first:
        s = (Pr.read_json(Path(S.load(P)['jobs'][n]['run_dir']) / 'status.json', {}) or {}).get('state')
        (ok if s else warn)(f'{n}: {s or "not started yet (the scheduler polls every 30 s)"}')
    summary(P, S.load(P), {'pid': pid})
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog='train_v3.sh', description='DepthModelMax V3 experiments (one command)')
    p.add_argument('--check', action='store_true', help='platform/GPU/data checks only; start nothing')
    p.add_argument('--status', action='store_true', help='print the experiment summary')
    p.add_argument('--budget-hours', type=float, help=f'budget of a NEW experiment (default {BUDGET_HOURS:g}); ignored later')
    p.add_argument('--authorize-extra-hours', type=float, help='explicitly extend the running experiment by H hours')
    args = p.parse_args(argv)
    P = Pr.Paths()
    P.state.mkdir(parents=True, exist_ok=True)
    lock = Pr.FileLock(P.state / 'launch.lock')
    if not lock.acquire():
        say('another ./scripts/train_v3.sh is running (preflight or launch in progress); nothing to do')
        return 0
    try:
        st = S.load(P)
        if st.get('jobs'):
            if args.authorize_extra_hours:
                req = P.state / 'requests'
                req.mkdir(exist_ok=True)
                Pr.write_json(req / f'{time.strftime("%Y%m%d-%H%M%S")}.json',
                              {'kind': 'authorize_extra_hours', 'hours': args.authorize_extra_hours, 'time': Pr.now()})
                ok(f'authorisation for {args.authorize_extra_hours:g} extra hours recorded; the scheduler applies it')
            sup = S.supervisor_alive(P)
            if not sup and not args.status and not (st.get('finished') and not args.authorize_extra_hours):
                pid = S.start_detached(P)
                ok(f'scheduler was not running; restarted it (pid {pid}). It resumes interrupted runs from their '
                   'checkpoints under the ORIGINAL deadline; nothing is reset or re-planned.')
                sup = {'pid': pid}
            elif sup and not args.status:
                ok('the experiment is already running; nothing was started, stopped or changed')
            summary(P, st, sup)
            return 0
        if args.status:
            say('no V3 experiment yet; run ./scripts/train_v3.sh to start one')
            return 0
        if args.authorize_extra_hours:
            refuse('--authorize-extra-hours needs a running experiment')
        return fresh(P, args)
    except Refuse as r:
        return int(r.code or 2)
    finally:
        lock.release()


def audit_main(out: str) -> int:
    from .data import audit
    rep = audit(Pr.Paths().data, SHARED['seed'], SHARED['max_val'], SHARED['datasets'], SHARED['nyu_guard'])
    Pr.write_json(Path(out), rep)
    return 0


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '_audit':
        sys.exit(audit_main(sys.argv[2]))
    sys.exit(main())
