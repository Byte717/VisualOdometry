"""The ONE consolidated human-readable report: ``runs/_v4/report.md`` (machine-readable state: ``campaign.json``,
``events.jsonl``, per-job ``metrics.jsonl`` / ``result.json``).

Rules: written atomically under a lock (supervisor, ``cli report`` and workers may all call it); every number states its
split, protocol and checkpoint; a metric that does not exist is printed as ``n/a`` / ``not evaluated`` and nothing is
imputed; held-out test numbers appear only after the selection was frozen.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .common import FileLock, Paths, disk_free_gib, now, read_json, tail_jsonl, write_text

LIMITATIONS = [
    'Development-validation images come from the V2 training caches (about 384 px short side); the "native" protocol on them feeds that cached '
    'image, it is not the original sensor resolution. Official held-out caches are native (NYU 480x640, DIODE 768x1024).',
    'Development validation is small for NYU (scene-block holdout of 795 labelled frames): differences below a few percent are inside the noise '
    '(see the bootstrap intervals); near-ties are decided by paired scene-level bootstrap or in favour of the cheaper model.',
    'All depth ground truth is stored as float16 meters (step 0.25 m at 300 m); the effect on AbsRel is below 0.1%.',
    'Hypersim intrinsics are the nominal 60 degree camera (per-scene tilt-shift cameras are not modelled); its camera is therefore never given to a model as known.',
    'Metrics are an internal reproduction of the standard protocols (per-image means, documented depth ranges, Eigen crop for NYU); they are not '
    'leaderboard numbers and must not be compared with other protocols.',
    'GPSD is a research hypothesis. Novelty relative to MoGe-2/3, Depth Anything 3, UniDepthV2, Metric3D v2, FuseDepth, geometry-distillation and '
    'confidence-gated correction work has not been established; a combination of existing ideas is not claimed as a discovery.',
    'FLOPs are measured with torch FlopCounterMode: custom kernels (e.g. the MoGe-3 sparse refiner) are not counted.',
]


def f(x: Any, nd: int = 4) -> str:
    if x is None:
        return 'n/a'
    try:
        return f'{float(x):.{nd}f}'
    except (TypeError, ValueError):
        return str(x)


def hms(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f'{seconds // 3600}h{(seconds % 3600) // 60:02d}m'


def table(headers: List[str], rows: List[List[Any]]) -> str:
    if not rows:
        return '_none_\n'
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join('---' for _ in headers) + '|']
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out) + '\n'


def model_mask_report(state: Dict[str, Any]) -> str:
    """Show the original model mask independently of unmasked scoring."""
    rows = []
    for model, bench in sorted(state.get('bench', {}).items()):
        for protocol, result in sorted((bench.get('evals') or {}).items()):
            for name, metrics in sorted((result.get('sets') or {}).items()):
                rows.append([model, protocol, name, f(metrics.get('model_mask_valid_fraction'))])
    for candidate, result in sorted((state.get('dev') or {}).items()):
        for name, metrics in sorted(((result.get('primary') or {}).get('sets') or {}).items()):
            rows.append([candidate, 'common/unknown', name, f(metrics.get('model_mask_valid_fraction'))])
    for model, result in sorted((state.get('tests') or {}).items()):
        for protocol, evaluation in sorted((result.get('evals') or {}).items()):
            for name, metrics in sorted((evaluation.get('sets') or {}).items()):
                rows.append([model, f'test: {protocol}', name, f(metrics.get('model_mask_valid_fraction'))])
    return ('**Original model-mask coverage:** mean fraction of GT-valid pixels per image; '
            'the mask does not remove pixels from scoring.\n\n' +
            table(['model', 'protocol/camera', 'set', 'mask-valid fraction'], rows))


def dir_size_gb(path: Path) -> float:
    try:
        return sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file()) / 2**30
    except OSError:
        return 0.0


def repeatability_report(P: Paths) -> str:
    """Report measured variability without treating a standalone diagnostic as a passed preflight."""
    rows, provenance = [], []
    for camera, filename in (('unknown', 'moge3_repeatability.json'), ('known', 'moge3_repeatability_known.json')):
        result = read_json(P.state / filename, {}) or {}
        if not isinstance(result, dict) or not result.get('modes'):
            continue
        provenance.append(f'{camera} camera: image SHA-256 `{result.get("image_sha256", "n/a")}`, '
                          f'checkpoint SHA-256 `{result.get("checkpoint_sha256", "n/a")}`, '
                          f'GPU {(result.get("gpu") or {}).get("name", "n/a")}.')
        for mode, data in sorted(result['modes'].items()):
            for pair, stats in sorted((data.get('pairwise') or {}).items()):
                rows.append([camera, mode, pair, stats.get('pixels', 'n/a'), f(stats.get('max'), 6), f(stats.get('median'), 6),
                             f(stats.get('mean'), 6), f(stats.get('p99'), 6), f(stats.get('fraction_gt_0_2_percent'), 8),
                             f(stats.get('fraction_gt_1_percent'), 8)])
    text = '## MoGe-3 official inference repeatability\n\n'
    if rows:
        text += ('Standalone diagnostics on one development image; relative differences are fractions. '
                 'These observations do not establish stability across other images or devices.\n\n'
                 + '\n'.join(provenance) + '\n\n')
        text += table(['camera', 'refine steps', 'runs', 'common pixels', 'max', 'median', 'mean', 'p99', 'fraction >0.2%', 'fraction >1%'], rows)
    else:
        text += '_No standalone diagnostic recorded._\n'
    preflight = read_json(P.state / 'preflight.json', {}) or {}
    for camera in ('unknown', 'known'):
        stats = (((preflight.get('model_metrics') or {}).get('moge3_vitl') or {}).get(camera) or {}).get('official_repeatability')
        if stats:
            text += (f'\nScoped preflight {camera}-camera repeatability: **{stats.get("status", "unknown")}**; '
                     f'max {f(stats.get("max"), 6)}, p99 {f(stats.get("p99"), 6)}, '
                     f'fraction above 0.2% {f(stats.get("fraction_gt_0_2_percent"), 8)}. '
                     'Adapter parity and export verification use separate strict checks.\n')
    return text


def build(P: Paths, state: Dict[str, Any], now_ts: Optional[float] = None) -> str:  # noqa: C901
    now_ts = now_ts or time.time()
    L: List[str] = []
    ccfg = state.get('campaign', {})
    jobs = state.get('jobs', {})
    elapsed = now_ts - state['started_ts']
    L.append('# DepthModelMax V4 report\n')
    L.append(f'_Updated {now()}. Campaign state: **{state["phase"]}**; elapsed {hms(elapsed)} of {ccfg.get("budget_hours")} h; '
             f'training deadline in {hms(state["train_end_ts"] - now_ts)}; global deadline in {hms(state["deadline_ts"] - now_ts)}._\n')
    if state['phase'] == 'aborted':
        L.append(f'> **ABORTED: {state.get("abort_reason")}**\n')
    if state.get('time_limited'):
        L.append('> **Time-limited campaign:** the selected fallback and verified outputs do not mean all planned research completed.\n')
    L.append(repeatability_report(P))
    # ---- phase / processes / GPUs
    L.append('## Current phase and processes\n')
    running = [j for j in jobs.values() if j['state'] == 'running']
    queued = [j for j in jobs.values() if j['state'] == 'queued']
    L.append(f'Running {len(running)}, queued {len(queued)}, done {sum(j["state"] == "done" for j in jobs.values())}, failed '
             f'{sum(j["state"] == "failed" for j in jobs.values())}, skipped/cancelled {sum(j["state"] in ("skipped", "cancelled") for j in jobs.values())}.\n')
    rows = []
    for gi, g in state.get('gpus', {}).items():
        live = g.get('observation') or {}
        rows.append([gi, live.get('name', 'n/a'), g['job'] or 'idle', live.get('status', 'unknown'), f(live.get('util'), 0),
                     f(live.get('mem_used_mib'), 0), f(live.get('mem_total_mib'), 0), live.get('reason', 'not yet observed')])
    L.append('**Sampled GPU availability:**\n\n' + table(['GPU', 'name', 'job', 'state', 'util %', 'mem used MiB', 'mem total MiB', 'reason'], rows))
    rows = []
    for gi, g in state.get('gpus', {}).items():
        times = g.get('availability_seconds') or {}
        rows.append([gi, *[f(times.get(k, 0) / 3600, 2) for k in ('free', 'busy', 'assigned', 'unknown')],
                     f(g.get('estimated_active_seconds', 0) / 3600, 2), f(g.get('util_sample_seconds', 0) / 3600, 2)])
    L.append('Durations and utilization are sampled estimates; long observation gaps are counted as unknown. '\
             'GPU-active hours integrate sampled utilization and are not exact device accounting.\n\n' +
             table(['GPU', 'free h', 'busy h', 'assigned h', 'unknown h', 'estimated active h', 'util sample coverage h'], rows))
    L.append('V4 locks coordinate workers sharing this runs directory. Other software can start between GPU polls; '
             'NVIDIA observations do not reserve the device against uncooperative users.\n')
    changes = [[gi, time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(e['time'])), e['status'], e['reason']]
               for gi, g in state.get('gpus', {}).items() for e in g.get('availability_changes', [])]
    L.append('**Availability changes:**\n\n' + table(['GPU', 'time', 'state', 'reason'], changes))
    L.append(table(['job', 'GPU', 'pid', 'attempt', 'running for'], [[j['id'], j['gpu'], j['pid'], j['attempts'], hms(now_ts - (j['started_ts'] or now_ts))] for j in running]))
    # ---- decisions
    L.append('## Decisions (in order)\n')
    L.append('\n'.join(f'- {d["time"]}: {d["text"]}' for d in state.get('decisions', [])[-40:]) + '\n' if state.get('decisions') else '_none yet_\n')
    # ---- pretrained benchmark
    L.append('## Pretrained baselines (development validation)\n')
    L.append('Protocol: GT never resampled; score finite positive unmasked depth at every GT-valid pixel, while reporting the model mask separately; '
             'incomplete raw predictions disqualify the model. Per-image mean AbsRel per dataset; score = geometric mean of '
             'AbsRel over nyu, diode_indoor, diode_outdoor (lower is better). `median-aligned` is a diagnostic of shape error only.\n')
    rows = []
    for m, b in sorted(state.get('bench', {}).items()):
        if b.get('excluded'):
            rows.append([m, '**excluded**', b['excluded'][:160], '', '', '', ''])
            continue
        for key, e in (b.get('evals') or {}).items():
            ar = e.get('abs_rel_by_domain') or {}
            al = [v.get('aligned_abs_rel') for v in (e.get('sets') or {}).values() if v.get('aligned_abs_rel') is not None]
            rows.append([m, key, f(e.get('score')), f(ar.get('nyu')), f(ar.get('diode_indoor')), f(ar.get('diode_outdoor')),
                         f(sum(al) / len(al)) if al else 'n/a'])
    L.append(table(['model', 'protocol/camera', 'score', 'NYU', 'DIODE in', 'DIODE out', 'mean aligned AbsRel (diag.)'], rows))
    L.append(model_mask_report(state))
    rows = []
    for m, b in sorted(state.get('bench', {}).items()):
        p = b.get('profile') or {}
        if p:
            rows.append([m, p.get('input_hw'), f(p.get('latency_ms_median'), 1), f(p.get('peak_vram_gib'), 2), p.get('parameters'),
                         f(p.get('flops_measured') / 1e9 if p.get('flops_measured') else None, 1), (p.get('flops_note') or '')[:60]])
    L.append('**Compute (batch 1, CUDA-synchronised after warm-up):**\n\n' + table(['model', 'input', 'latency ms', 'peak VRAM GiB', 'parameters', 'GFLOPs', 'note'], rows))
    # ---- candidates
    L.append('## Candidates\n')
    L.append('Development validation, protocol common/unknown camera, checkpoint = the candidate\'s best validated checkpoint (SHA-256 prefix shown).\n')
    rows = []
    for cid in sorted(state.get('candidates', {})):
        c = state['candidates'][cid]
        d = state.get('dev', {}).get(cid) or {}
        ar = d.get('abs_rel_by_domain') or {}
        tr = c.get('train_result') or {}
        sha = ((d.get('provenance') or {}).get('checkpoint_sha256') or '')[:10]
        rows.append([cid, c['status'], f(d.get('score')), f(ar.get('nyu')), f(ar.get('diode_indoor')), f(ar.get('diode_outdoor')),
                     f"{tr.get('step')}/{tr.get('total_steps')}" if tr else '', f((tr.get('gpu_seconds') or 0) / 3600, 2) if tr else '', sha, (c.get('reason') or '')[:90]])
    L.append(table(['id', 'status', 'dev score', 'NYU', 'DIODE in', 'DIODE out', 'steps', 'GPU-h', 'ckpt sha', 'reason'], rows))
    rows = []
    for key, v in sorted(state.get('comparisons', {}).items()):
        if key.startswith('promo:'):
            _, cid, base, _ = key.split(':')
            rows.append([cid, base, f(v.get('relative_improvement') and v['relative_improvement'] * 100, 2) + '%', 'yes' if v.get('promoted') else 'no', '; '.join(v.get('why_not', []))[:140]])
    L.append('**Promotion tests (improvement over the baseline, domain-regression limit, near-tie bootstrap):**\n\n' + table(['candidate', 'baseline', 'improvement', 'promoted', 'why not'], rows))
    rows = []
    for key, v in sorted(state.get('comparisons', {}).items()):
        if key.startswith('boot:') and v.get('ok'):
            _, a, b = key.split(':')
            rows.append([a, b, f(v['point'] * 100, 2) + '%', f'[{v["ci95"][0] * 100:.2f}%, {v["ci95"][1] * 100:.2f}%]', f(v['p_a_better'], 3)])
    L.append('**Paired scene-level bootstrap (score_a / score_b - 1; negative = a better):**\n\n' + table(['a', 'b', 'point', '95% interval', 'P(a better)'], rows))
    # ---- geometry vs scale
    L.append('## Geometry versus metric-scale errors (development validation)\n')
    rows = []
    for cid, d in sorted((state.get('dev') or {}).items()):
        prim = d.get('primary') or {}
        for name, s in (prim.get('sets') or {}).items():
            rows.append([cid, name, f(s.get('abs_rel')), f(s.get('aligned_abs_rel')), f(s.get('scale_bias'), 3), f(s.get('scale_spread_log'), 3), f(s.get('edge_abs_rel')),
                         f(s.get('normal_err_deg'), 2)])
    L.append(table(['candidate', 'set', 'raw AbsRel', 'median-aligned AbsRel', 'scale bias', 'log-scale spread', 'edge AbsRel', 'normal err deg'], rows))
    # ---- training
    L.append('## Training (latest logged values)\n')
    rows = []
    gd_rows = []
    for jid, j in jobs.items():
        if j['kind'] != 'train':
            continue
        jd = P.job(jid.replace(':', '_'))
        tr = [r for r in tail_jsonl(jd / 'metrics.jsonl', 300) if r.get('kind') == 'train']
        gd = [r for r in tail_jsonl(jd / 'metrics.jsonl', 300) if r.get('kind') == 'grad_diag']
        if tr:
            r = tr[-1]
            rows.append([j['spec']['cid'], r['step'], ' '.join(f'{k}={r[k]:.3f}' for k in ('gt', 'teacher', 'structure', 'edge', 'normal', 'calib', 'risk', 'reg') if k in r),
                         f(r.get('grad_norm'), 3), f(r.get('clipped'), 2), f(r.get('lr'), 6), f(r.get('vram_gib'), 1), f(r.get('step_s'), 2), r.get('bad_steps')])
        if gd:
            for name, t in gd[-1]['terms'].items():
                gd_rows.append([j['spec']['cid'], gd[-1]['step'], name, f(t.get('value'), 4), f(t.get('weight'), 3), f(t.get('weighted'), 4), f(t.get('grad_norm'), 4)])
    L.append(table(['cand', 'step', 'loss terms (unweighted)', 'grad norm', 'clip frac', 'lr', 'VRAM GiB', 's/step', 'skipped'], rows))
    L.append('**Gradient diagnostics (per-term gradient norm over the first parameter of each trainable group):**\n\n' + table(['cand', 'step', 'term', 'value', 'weight', 'weighted', 'grad norm'], gd_rows))
    # ---- gate / risk
    rows = []
    for cid, d in sorted((state.get('dev') or {}).items()):
        g = d.get('gate_diagnostics')
        if g and g.get('available') and g.get('pixels'):
            rows.append([cid, g['pixels'], f(g.get('gate_mean'), 3), f(g.get('positive_rate'), 3), f(g['reliability']['ece'], 4), f(g.get('corr_gate_vs_benefit'), 3),
                         f(g['error_vs_coverage_by_gate_confidence']['ause'], 5)])
    if rows:
        L.append('**Gate / risk calibration (dev images, pixels where the residual is non-trivial):**\n\n' + table(['cand', 'pixels', 'gate mean', 'benefit rate', 'ECE', 'corr(gate, benefit)', 'AUSE'], rows))
    # ---- hypothesis
    v = state.get('verdict')
    L.append('## GPSD hypothesis\n')
    if v:
        L.append(f'**Verdict: {v["verdict"]}.** ' + (v.get('why') or f'A5 beat {v.get("wins_of_3")} of 3 required comparisons (A3c always-off, A4 always-on, A6 no risk supervision), each requiring a '
                                                   'paired-bootstrap interval that excludes 0.') + '\n')
        L.append(f'_Claim tested: {v.get("claim", "")}_\n' if v.get('claim') else '')
    else:
        L.append('_Not yet decided (A3c/A4/A5/A6 not all evaluated, or selection not frozen)._\n')
    # ---- selection and held-out
    sel = state.get('selection')
    L.append('## Winners\n')
    if sel:
        L.append(f'Selection frozen {sel.get("frozen_at")} (digest `{sel.get("digest")}`) from DEVELOPMENT data only.\n')
        L.append(f'- **Accuracy winner: {sel.get("accuracy")}**; **efficiency winner: {sel.get("efficiency")}**; Pareto front: {sel.get("pareto_front")}\n')
        L.append(f'- strongest eligible pretrained: {sel.get("strongest_pretrained")}; student baseline: {sel.get("student_baseline")}\n')
        for n in sel.get('notes') or []:
            L.append(f'- note: {n}\n')
        L.append(table(['id', 'eligible', 'dev score', 'why not'], [[k, k in (sel.get('eligible') or []), f((sel.get('dev_scores') or {}).get(k)), (sel.get('ineligible') or {}).get(k, '')[:150]]
                                                                for k in sorted((sel.get('dev_scores') or {}).keys() | (sel.get('ineligible') or {}).keys())]))
    else:
        L.append('_Selection not frozen yet; the held-out test sets stay locked._\n')
    L.append('## Held-out test (official NYU test, DIODE val indoor/outdoor; evaluated once per model after the selection was frozen)\n')
    rows = []
    for tag, t in sorted((state.get('tests') or {}).items()):
        for key, e in (t.get('evals') or {}).items():
            ar = e.get('abs_rel_by_domain') or {}
            rows.append([tag, key, f(e.get('score')), f(ar.get('nyu')), f(ar.get('diode_indoor')), f(ar.get('diode_outdoor')),
                         f(((e.get('sets') or {}).get('nyu_test') or {}).get('abs_rel_zoe_cap')), (t.get('provenance') or {}).get('checkpoint_sha256', '')[:10]])
    L.append(table(['model', 'protocol/camera', 'score', 'NYU', 'DIODE in', 'DIODE out', 'NYU (10 m cap)', 'ckpt sha'], rows) if rows else '_no held-out result yet_\n')
    L.append('Context: V3 official evaluations (different protocol details; not directly comparable): DirectDepth NYU 0.1006 / DIODE in 0.2162 / out 0.4302; '
             'DirectDepth-extended 0.1018 / 0.2151 / 0.4022; ScaleDepth 0.1242 / 0.2136 / 0.4601; GeometryFormer 0.1230 / 0.2111 / 0.4614.\n')
    rows = [[k, e.get('path', ''), (e.get('verify') or {}).get('passed')] for k, e in sorted((state.get('exports') or {}).items())]
    L.append('## Exports\n\n' + table(['artifact', 'path', 'clean-process inference passed'], rows))
    # ---- data, provenance, storage
    L.append('## Datasets and splits\n')
    audit = read_json(P.state / 'dataset_audit.json', None)
    spl = read_json(P.state / 'splits.json', None)
    if spl:
        rows = [[k, name, s['count'], len(s.get('scenes', [])), s.get('official')] for k in ('train', 'dev', 'test') for name, s in spl.get(k, {}).items()]
        L.append(table(['kind', 'split', 'images', 'scenes', 'official eval'], rows))
        L.append(f'Leakage problems: {spl.get("problems") or "none"}; NYU guard-band violations: {spl.get("nyu_guard_violations", "n/a")}; exact duplicates: '
                 f'{ {k: len(v) for k, v in (spl.get("exact_duplicates") or {}).items()} }.\n')
    else:
        L.append('_Split manifest not written yet: run `cli audit`._\n')
    if audit:
        L.append('Audit issues: ' + (', '.join(audit.get('issues') or []) or 'none') + '\n')
    L.append('## Checkpoint provenance and licences\n')
    from . import registry
    rows = []
    for cid, spec in registry.REGISTRY.items():
        b = state.get('bench', {}).get(cid) or {}
        ck = b.get('checkpoint') or {}
        status = 'EXCLUDED' if cid not in ccfg.get('enabled_models', ()) else ck.get('state', 'not checked')
        rows.append([cid, spec.hf_repo, spec.license, spec.sha256[:12], status, spec.camera, spec.output])
    L.append(table(['id', 'source', 'licence', 'official SHA-256', 'verification', 'camera', 'raw output'], rows))
    L.append('## Budget\n')
    gpu_s = sum(j['gpu_seconds'] for j in jobs.values()) + sum(now_ts - (j['started_ts'] or now_ts) for j in running)
    ledger = read_json(P.state / 'download_ledger.json', {}) or {}
    dl = sum(e.get('gb', 0) for e in ledger.get('entries', []))
    ck_gb = sum(dir_size_gb(d / 'ckpt') for d in P.jobs.glob('train_*')) if P.jobs.exists() else 0.0
    tc_gb = dir_size_gb(P.teacher_cache) if P.teacher_cache.exists() else 0.0
    rows = [['elapsed', hms(elapsed)], ['remaining (global)', hms(state['deadline_ts'] - now_ts)], ['remaining (training window)', hms(state['train_end_ts'] - now_ts)],
            ['assigned worker GPU-hours (wall time, including setup)', f(gpu_s / 3600, 2)], ['additional downloads (ledger)', f'{dl:.1f} / {ccfg.get("max_download_gb")} GB'],
            ['checkpoints', f'{ck_gb:.1f} / {ccfg.get("max_checkpoint_gb")} GB'], ['teacher cache', f'{tc_gb:.1f} / {ccfg.get("max_teacher_cache_gb")} GB'],
            ['free disk', f'{disk_free_gib(P.runs):.0f} GiB']]
    L.append(table(['item', 'value'], rows))
    # ---- failures
    L.append('## Failures and retries\n')
    rows = [[j['id'], j['state'], j['attempts'], j.get('exit_code'), (j.get('note') or '')[:150]] for j in jobs.values() if j['state'] in ('failed', 'skipped', 'cancelled') or j['attempts'] > 1]
    L.append(table(['job', 'state', 'attempts', 'last exit', 'note'], rows))
    for j in jobs.values():
        if j['state'] == 'failed':
            fail = read_json(P.job(j['id'].replace(':', '_')) / 'failure.json')
            if fail:
                L.append(f'**{j["id"]}**: `{fail.get("type")}: {str(fail.get("message"))[:400]}`\n')
    L.append('## Limitations and unresolved problems\n')
    L.append('\n'.join(f'- {x}' for x in LIMITATIONS) + '\n')
    return '\n'.join(L)


def write(P: Paths, state: Dict[str, Any]) -> bool:
    """Atomic report update; callers must treat an unsuccessful final write as a failed outcome."""
    lock = FileLock(P.state / 'report.lock')
    if not lock.acquire():
        return False
    try:
        write_text(P.report, build(P, state))
        return True
    except Exception as error:  # noqa: BLE001
        try:
            write_text(P.state / 'report_error.txt', f'{now()}: {type(error).__name__}: {error}\n')
        except OSError:
            pass
        return False
    finally:
        lock.release()


def write_preflight(P: Paths) -> bool:
    """Update the diagnostic section even when a campaign has not yet been created."""
    state = read_json(P.campaign)
    if state:
        return write(P, state)
    if P.campaign.exists():
        return False
    lock = FileLock(P.state / 'report.lock')
    if not lock.acquire():
        return False
    try:
        current = P.report.read_text() if P.report.exists() else '# DepthModelMax V4 report\n\n_Preflight only; no campaign has started._\n'
        heading = '## MoGe-3 official inference repeatability\n'
        start = current.find(heading)
        if start >= 0:
            end = current.find('\n## ', start + len(heading))
            current = current[:start] + (current[end + 1:] if end >= 0 else '')
        write_text(P.report, current.rstrip() + '\n\n' + repeatability_report(P).rstrip() + '\n')
        return True
    except (OSError, ValueError, TypeError):
        return False
    finally:
        lock.release()
