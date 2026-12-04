"""Unified V4 command line (``python -m depthModelMax.v4.cli <command>``; ``./scripts/train_v4.sh <command>`` wraps it).

    audit       dataset caches: integrity, units, calibration; split manifest + leakage proof        (GPU not needed)
    prepare     bounded dataset / checkpoint acquisition (download ledger, resume, free-space checks)
    benchmark   evaluate the pretrained registry on development validation (reproducible baseline)  (1 GPU)
    preflight   every cheap check that must pass before GPU hours are committed                       (1 GPU)
    run         start (or resume) the autonomous campaign, detached; safe to call twice
    status      compact campaign summary
    stop        graceful stop (checkpoints kept; `run` resumes under the original deadline)
    export      standalone artifact of a model (default: the selected winners)
    report      rebuild runs/_v4/report.md from the machine-readable state
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config as C
from .common import Paths, disk_free_gib, event, now, pid_alive, read_json, write_json


def _P(a: argparse.Namespace) -> Paths:
    P = Paths(Path(a.runs) if getattr(a, 'runs', None) else None)
    P.state.mkdir(parents=True, exist_ok=True)
    return P


def _set_gpu(a: argparse.Namespace) -> None:
    if getattr(a, 'gpu', None) is not None:
        os.environ['MAX_GPU_IDS'] = str(a.gpu)
        os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'


# ---------------------------------------------------------------------------

def cmd_audit(a: argparse.Namespace) -> int:
    from .datasets import audit_caches, build_split_manifest
    P = _P(a)
    rep = audit_caches(P.data)
    write_json(P.state / 'dataset_audit.json', rep)
    for k, v in rep['caches'].items():
        print(f'{k:22s} ' + (f'{v["count"]:6d} images {v["hw"]} {v["domain"]:8s} scenes {v["scenes"]:4d} K:{v["intrinsics_quality"]:10s} '
                             f'{"OFFICIAL-TEST" if v["official_eval"] else ""}' if v.get('ready') else f'not ready ({v["why"]})'))
    code = 0
    if rep['issues']:
        print('ISSUES:\n  ' + '\n  '.join(rep['issues']))
        code = 1
    if not a.skip_splits:
        from .config import DataSpec
        man = build_split_manifest(P.data, DataSpec(), hash_images=not a.no_hash)
        write_json(P.state / 'splits.json', man)
        for kind in ('train', 'dev', 'test'):
            print(f'{kind:5s} ' + ', '.join(f'{n}={s["count"]}' for n, s in man[kind].items()))
        print(f'NYU guard-band violations: {man.get("nyu_guard_violations", "n/a")}; exact duplicates: {sum(len(v) for v in man["exact_duplicates"].values())}; '
              f'near-duplicates (<=2 bits): {man["near_duplicate_counts_le2_bits"]}')
        if man['problems']:
            print('LEAKAGE PROBLEMS:\n  ' + '\n  '.join(man['problems']))
            code = 1
    print(f'wrote {P.state / "dataset_audit.json"}')
    return code


def cmd_prepare(a: argparse.Namespace) -> int:
    from . import registry
    enabled = C.CampaignConfig().enabled_models
    model_ids = (list(enabled) if a.models == 'all' else [s.strip() for s in a.models.split(',') if s.strip()]) if a.models else []
    for cid in model_ids:
        try:
            registry.require_enabled(cid, enabled)
        except (ValueError, KeyError) as error:
            print(str(error))
            return 2
    from . import datasets
    P = _P(a)
    names = [x.strip() for x in a.datasets.split(',') if x.strip()]
    res = datasets.prepare(P, names, a.max_download_gb, a.hypersim_scenes, a.hypersim_frames, a.vkitti_stride, dry_run=a.dry_run)
    print(json.dumps(res['plan'], indent=2))
    if res.get('failed'):
        print('FAILED:', res['failed'])
    code = 1 if res.get('failed') else 0
    if a.models:
        remaining = (a.max_download_gb - datasets.ledger_total_gb(P)) * 2**30
        for cid in model_ids:
            st = registry.verify(cid, P.hf)
            if st.ok:
                print(f'{cid}: already verified ({st.path})')
                continue
            if st.state != 'missing':
                print(f'{cid}: {st.state}: {st.reason}; existing checkpoint preserved, not downloaded')
                code = 1
                continue
            spec = registry.get(cid)
            if a.dry_run:
                print(f'{cid}: would download {spec.hf_repo}/{spec.hf_file} ({spec.size_bytes / 2**30:.2f} GiB)')
                continue
            try:
                print(f'{cid}: downloading required checkpoint ({spec.size_bytes / 2**30:.2f} GiB)', flush=True)
                path = registry.download(cid, P.hf, int(remaining))
                st = registry.verify(cid, P.hf)
                print(f'{cid}: {st.state}: {st.reason}')
                if st.ok:
                    datasets.record_download(P, f'model:{cid}', spec.size_bytes / 2**30, path=str(path))
                    remaining -= spec.size_bytes
                else:
                    code = 1
            except Exception as error:  # noqa: BLE001
                print(f'{cid}: download failed: {type(error).__name__}: {error}')
                code = 1
        print('Official code packages (not installed by this command): ' + '; '.join(f'{cid}: {registry.get(cid).pip_hint}' for cid in enabled))
    return code


def cmd_benchmark(a: argparse.Namespace) -> int:
    from . import bench, gpu, registry
    enabled = C.CampaignConfig().enabled_models
    ids = a.candidates.split(',') if a.candidates else list(enabled)
    for cid in ids:
        try:
            registry.require_enabled(cid, enabled)
        except (ValueError, KeyError) as error:
            print(str(error))
            return 2
    if sys.platform == 'darwin':
        print('refusing GPU benchmark on macOS')
        return 2
    import torch
    from .config import DataSpec
    from .datasets import dev_sets
    from .selection import SELECTION_DOMAINS
    P = _P(a)
    _set_gpu(a)
    lock, ginfo = gpu.acquire(P)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    sets = [s for s in dev_sets(P.data, DataSpec()) if s.score_key in SELECTION_DOMAINS]
    out_dir = P.state / 'benchmark'
    results = {}
    for cid in ids:
        print(f'[benchmark] {cid}', flush=True)
        res = bench.benchmark_candidate(P, cid, sets, device, a.max_images)
        write_json(out_dir / f'{cid}.json', res)
        results[cid] = {'excluded': res.get('excluded'), 'evals': {k: {'score': v.get('score'), 'abs_rel_by_domain': v.get('abs_rel_by_domain')} for k, v in (res.get('evals') or {}).items()},
                        'profile': res.get('profile')}
        if res.get('excluded'):
            print(f'  EXCLUDED: {res["excluded"]}')
        for k, v in (results[cid]['evals']).items():
            print(f'  {k:16s} score {v["score"]:.4f}  {v["abs_rel_by_domain"]}')
        torch.cuda.empty_cache()
    write_json(P.state / 'benchmark_summary.json', {'time': now(), 'results': results, 'ranking_common_unknown': bench.rank(results), 'ranking_common_known': bench.rank(results, 'common', 'known'),
                                                    'strongest_eligible': bench.strongest_eligible(results)})
    print('ranking (common, unknown camera):', bench.rank(results))
    print('ranking (common, known camera):  ', bench.rank(results, 'common', 'known'))
    if lock:
        lock.release()
    return 0


def cmd_preflight(a: argparse.Namespace) -> int:
    if not sys.platform.startswith('linux'):
        print('V4 preflight requires Linux; no data, GPU, or model work was started.')
        return 2
    from . import launch, preflight, scheduler
    P = _P(a)
    if launch.lock_is_held(launch.bootstrap_lock(P)) or scheduler.supervisor_alive(P):
        print('V4 startup or campaign is active; cannot prepare data or run another preflight.')
        return 2
    try:
        launch.prepare_required_datasets(P, C.CampaignConfig(), update_status=False)
    except Exception as error:  # noqa: BLE001  a failed preparation must not start GPU checks
        print(f'Dataset preparation failed: {type(error).__name__}: {error}')
        return 1
    _set_gpu(a)
    res = preflight.run(P, quick=a.quick, teacher=a.teacher, models=a.models.split(',') if a.models else None)
    print('PREFLIGHT ' + ('PASSED' if res['passed'] else 'FAILED') + f' ({sum(c["status"] == "fail" for c in res["checks"])} failed, {sum(c["status"] == "warn" for c in res["checks"])} warnings)')
    print(f'timings (for the step plan): {json.dumps(res["timings"])}')
    return 0 if res['passed'] else 1


def _plan_commit(P: Paths, a: argparse.Namespace, timings: Dict[str, Any]) -> Dict[str, Any]:
    from . import plan as PL, scheduler
    ccfg = C.CampaignConfig(budget_hours=a.budget_hours, final_reserve_hours=a.reserve_hours, max_download_gb=a.max_download_gb, max_checkpoint_gb=a.max_checkpoint_gb,
                            max_teacher_cache_gb=a.max_teacher_cache_gb, gpus=tuple(int(x) for x in a.gpus.split(',')), seed=a.seed)
    errs = C.validate_campaign(ccfg)
    if errs:
        raise SystemExit('invalid campaign configuration: ' + '; '.join(errs))
    t = time.time()
    # A second GPU may never become available. Plan against one GPU; the scheduler may use more later.
    n_gpu = 1
    overhead = (len(ccfg.benchmark_candidates) * 25 * 60 / n_gpu) + (C.DataSpec().max_cache_images * 0.45 / n_gpu) + 900
    window = ccfg.budget_hours * 3600 - ccfg.final_reserve_hours * 3600 - overhead
    if window < 2 * 3600:
        raise SystemExit(f'training window of {window / 3600:.1f} h is too small: raise --budget-hours')
    steps = PL.plan_steps(window, timings, ccfg.plan_safety, concurrency=n_gpu)
    teacher_candidates = list(ccfg.teacher_order)
    state = scheduler.new_state(P, ccfg, steps, t, teacher_candidates, timings)
    state['plan'] = {'training_window_h': round(window / 3600, 2), 'overhead_estimate_h': round(overhead / 3600, 2),
                     'planning_gpu_concurrency': n_gpu, 'steps': steps.__dict__}
    return state


def cmd_run(a: argparse.Namespace) -> int:
    from . import preflight, scheduler
    P = _P(a)
    alive = scheduler.supervisor_alive(P)
    if alive:
        print(f'a campaign supervisor is already running (pid {alive.get("pid")}); not starting another. `status` shows progress.')
        return 0
    state = read_json(P.campaign, {}) or {}
    if P.campaign.exists() and not state:
        print(f'refusing to replace unreadable or empty existing campaign state: {P.campaign}')
        return 2
    if state.get('phase') in ('done', 'complete'):
        print('the campaign is complete. See', P.report)
        return 0
    if state.get('phase') in ('aborted', 'failed', 'incomplete'):
        print(f'the campaign is {state.get("phase")}: {state.get("abort_reason")}. Preserve the state and inspect it before starting another campaign.')
        return 3
    if a.skip_preflight:
        print('refusing to start: scientifically essential preflight checks cannot be bypassed')
        return 2
    ccfg = (C.campaign_from_dict(state['campaign']) if state else
            C.CampaignConfig(budget_hours=a.budget_hours, final_reserve_hours=a.reserve_hours, max_download_gb=a.max_download_gb,
                             max_checkpoint_gb=a.max_checkpoint_gb, max_teacher_cache_gb=a.max_teacher_cache_gb,
                             gpus=tuple(int(x) for x in a.gpus.split(',')), seed=a.seed))
    pf = preflight.valid(P, ccfg)
    if not pf['ok']:
        print('refusing to start:', pf['why'])
        return 2
    if disk_free_gib(P.runs) < 100:
        print(f'refusing to start: only {disk_free_gib(P.runs):.0f} GiB free on {P.runs}')
        return 2
    if not state:
        state = _plan_commit(P, a, pf.get('timings', {}))
        if a.dry_run:
            print(json.dumps({'plan': state['plan'], 'steps': state['steps']}, indent=2))
            return 0
        if sys.platform == 'darwin':
            print('refusing to start a GPU campaign on macOS')
            return 2
        P.state.mkdir(parents=True, exist_ok=True)
        write_json(P.campaign, state)
        event(P, 'campaign_created', f'budget {a.budget_hours} h, steps {state["steps"]}')
    elif a.dry_run:
        print('campaign exists; would resume it')
        return 0
    elif sys.platform == 'darwin':
        print('refusing to resume a GPU campaign on macOS')
        return 2
    elif state.get('phase') == 'stopped':
        state['phase'] = 'running'
        write_json(P.campaign, state)
    log = open(P.state / 'supervisor.log', 'ab')
    py = str(P.python) if P.python.exists() else sys.executable
    root = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, 'PYTHONPATH': root + os.pathsep + os.environ.get('PYTHONPATH', ''), 'PYTHONUNBUFFERED': '1', 'MAX_RUNS': str(P.runs),
           'MAX_HOME': str(P.home), 'HF_HOME': str(P.hf), 'HF_HUB_OFFLINE': '1'}
    proc = subprocess.Popen([py, '-m', 'depthModelMax.v4.cli', '_supervise'], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=root, start_new_session=True)
    time.sleep(3)
    if proc.poll() is not None:
        print(f'supervisor exited immediately with {proc.returncode}; see {P.state / "supervisor.log"}')
        return 1
    print(f'campaign supervisor started (pid {proc.pid}); it survives logout. Status: ./scripts/train_v4.sh status   Report: {P.report}')
    return 0


def cmd__supervise(a: argparse.Namespace) -> int:
    if sys.platform == 'darwin':
        print('refusing to run the GPU supervisor on macOS')
        return 2
    from . import scheduler
    return scheduler.Supervisor(_P(a)).run()


def cmd_status(a: argparse.Namespace) -> int:
    from . import scheduler
    P = _P(a)
    st = read_json(P.campaign)
    alive = scheduler.supervisor_alive(P)
    if not st:
        print('no campaign yet (run preflight, then `run`)')
        return 0
    now_ts = time.time()
    if a.json:
        print(json.dumps({'phase': st['phase'], 'supervisor_alive': bool(alive), 'candidates': st['candidates'], 'dev': {k: v.get('score') for k, v in st['dev'].items()}}, indent=2))
        return 0
    print(f'phase {st["phase"]} | supervisor {"running pid " + str(alive.get("pid")) if alive else "NOT running"} | elapsed {(now_ts - st["started_ts"]) / 3600:.2f} h | '
          f'training window left {(st["train_end_ts"] - now_ts) / 3600:.2f} h | global deadline in {(st["deadline_ts"] - now_ts) / 3600:.2f} h')
    if st['phase'] in ('aborted', 'failed', 'incomplete'):
        print(st['phase'].upper() + ':', st.get('abort_reason'))
    for gi, g in st['gpus'].items():
        print(f'  GPU {gi}: {g["job"] or "idle"}')
    print('jobs: ' + ', '.join(f'{k}={sum(j["state"] == k for j in st["jobs"].values())}' for k in ('running', 'queued', 'done', 'failed', 'skipped', 'cancelled')))
    for cid, c in sorted(st['candidates'].items()):
        d = st['dev'].get(cid) or {}
        print(f'  {cid:6s} {c["status"]:11s} dev score {d.get("score", float("nan")):.4f}  {c.get("reason", "")[:70]}')
    if st.get('selection'):
        print(f'selection: accuracy {st["selection"]["accuracy"]}, efficiency {st["selection"]["efficiency"]}')
    print(f'report: {P.report}')
    if st['phase'] == 'running' and not alive:
        print('NOTE: the supervisor is not running: `run` resumes it from the saved state.')
    return 0


def cmd_stop(a: argparse.Namespace) -> int:
    from . import scheduler
    P = _P(a)
    alive = scheduler.supervisor_alive(P)
    if not alive:
        print('no supervisor is running')
        return 0
    P.requests.mkdir(parents=True, exist_ok=True)
    (P.requests / 'stop').write_text(now())
    # The supervisor polls the durable request. Do not signal a possibly stale supervisor PID.
    end = time.time() + a.wait
    while time.time() < end and scheduler.supervisor_alive(P):
        time.sleep(2)
    if scheduler.supervisor_alive(P):
        print('stop requested; the supervisor is still shutting down workers (they get SIGTERM and write checkpoints)')
        return 1
    state = read_json(P.campaign, {}) or {}
    if state.get('phase') != 'stopped':
        print(f'supervisor exited with phase {state.get("phase")}; inspect state and worker cleanup')
        return 1
    print('stopped. `run` resumes from the checkpoints under the original deadline.')
    return 0


def cmd_export(a: argparse.Namespace) -> int:
    from . import gpu, registry, scheduler
    P = _P(a)
    _set_gpu(a)
    st = read_json(P.campaign)
    if not st:
        print('no campaign state: nothing to export')
        return 2
    sel = st.get('selection') or {}
    todo = [(a.role or 'manual', a.tag)] if a.tag else [(r, sel[r]) for r in ('accuracy', 'efficiency') if sel.get(r)]
    if not todo:
        print('no tag given and no frozen selection yet')
        return 2
    ccfg = C.campaign_from_dict(st['campaign'])
    if C.validate_campaign(ccfg) or st.get('model_scope_digest') != scheduler.model_scope_digest(ccfg):
        print('invalid or changed campaign model scope')
        return 2
    for _, tag in todo:
        if tag in ('A0S', 'A7'):
            print(f'{tag}: EXCLUDED by campaign model scope')
            return 2
        if tag in registry.REGISTRY:
            try:
                registry.require_enabled(tag, ccfg.enabled_models)
            except ValueError as error:
                print(str(error))
                return 2
    if sys.platform == 'darwin':
        print('refusing GPU export on macOS')
        return 2
    import torch
    from . import export
    ctx = {k: st[k] for k in ('candidates', 'campaign', 'parents', 'dev', 'tests')}
    lock, _ = gpu.acquire(P)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    code = 0
    for role, tag in todo:
        res = export.export_candidate(P, tag, role, ctx, device)
        print(f'{role}:{tag} -> {res["path"]} ({res["bytes"] / 2**20:.0f} MiB); clean-process inference passed: {res["verify"].get("passed")}')
        code |= 0 if res['verify'].get('passed') else 1
    if lock:
        lock.release()
    return code


def cmd_report(a: argparse.Namespace) -> int:
    from . import report
    P = _P(a)
    st = read_json(P.campaign)
    if not st:
        print('no campaign state')
        return 2
    if not report.write(P, st):
        print('report write failed or another report writer holds the lock')
        return 1
    print(P.report)
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--runs', help='runs directory (default $MAX_RUNS or ~/vo_max/runs); state lives in <runs>/_v4')
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('audit', help='dataset audit + split manifest + leakage checks')
    s.add_argument('--skip-splits', action='store_true')
    s.add_argument('--no-hash', action='store_true', help='skip near-duplicate image hashing')
    s = sub.add_parser('prepare', help='bounded dataset / checkpoint acquisition')
    s.add_argument('--datasets', default='nyu,diode,hypersim,vkitti2')
    s.add_argument('--max-download-gb', type=float, default=150.0)
    s.add_argument('--models', help='"all" or comma list of registry ids whose official checkpoint should be fetched')
    s.add_argument('--hypersim-scenes', type=int, default=40)
    s.add_argument('--hypersim-frames', type=int, default=50)
    s.add_argument('--vkitti-stride', type=int, default=5)
    s.add_argument('--dry-run', action='store_true')
    s = sub.add_parser('benchmark', help='evaluate pretrained candidates on development validation')
    s.add_argument('--candidates')
    s.add_argument('--gpu', type=int, default=0)
    s.add_argument('--max-images', type=int)
    s = sub.add_parser('preflight', help='pre-campaign validation (needs a GPU)')
    s.add_argument('--gpu', type=int, default=0)
    s.add_argument('--quick', action='store_true', help='skip the ViT-S timing')
    s.add_argument('--teacher', default='moge3_vitl')
    s.add_argument('--models', help='exact enabled-model list (default initial campaign scope)')
    s = sub.add_parser('run', help='start or resume the campaign (detached)')
    s.add_argument('--budget-hours', type=float, default=20.0)
    s.add_argument('--reserve-hours', type=float, default=1.75)
    s.add_argument('--max-download-gb', type=float, default=150.0)
    s.add_argument('--max-checkpoint-gb', type=float, default=120.0)
    s.add_argument('--max-teacher-cache-gb', type=float, default=60.0)
    s.add_argument('--gpus', default='0,1')
    s.add_argument('--seed', type=int, default=0)
    s.add_argument('--dry-run', action='store_true', help='print the step plan and exit')
    s.add_argument('--skip-preflight', action='store_true', help='DANGEROUS: start without a passing preflight')
    sub.add_parser('_supervise', help=argparse.SUPPRESS)
    s = sub.add_parser('status', help='campaign summary')
    s.add_argument('--json', action='store_true')
    s = sub.add_parser('stop', help='graceful stop')
    s.add_argument('--wait', type=float, default=240.0)
    s = sub.add_parser('export', help='export a standalone artifact')
    s.add_argument('--tag')
    s.add_argument('--role')
    s.add_argument('--gpu', type=int, default=0)
    sub.add_parser('report', help='rebuild report.md')
    return p


COMMANDS = {'audit': cmd_audit, 'prepare': cmd_prepare, 'benchmark': cmd_benchmark, 'preflight': cmd_preflight, 'run': cmd_run, '_supervise': cmd__supervise,
            'status': cmd_status, 'stop': cmd_stop, 'export': cmd_export, 'report': cmd_report}


def main(argv: Optional[List[str]] = None) -> int:
    a = parser().parse_args(argv)
    return COMMANDS[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
