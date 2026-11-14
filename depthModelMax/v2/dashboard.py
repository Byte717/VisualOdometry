"""``./monitor.sh`` / ``./scripts/max watch``: a live, READ-ONLY terminal dashboard for DepthModelMax V2 runs.

    ./monitor.sh                                                    # the three architecture experiments + queue
    ./monitor.sh --once                                             # one plain-text frame (debugging, no TTY)
    ./scripts/max watch --runs query_teacher,query_teacher_v2      # any runs; q / Esc / Ctrl+C quit

Reads only small files the trainer and supervisor already write: ``run_state.json``, ``status.json``,
``config.json``, ``logs/metrics.jsonl``, ``logs/validation.jsonl``, ``checkpoints/*.json``, and the tail of
the log. It never loads a checkpoint, never takes a run lock, never writes a file, and never signals a
process, so opening, closing, or losing the dashboard (e.g. an SSH disconnect) cannot affect training.
GPU numbers come from ``nvidia-smi``; CPU and RAM from ``/proc`` when present.

Standard library only (``curses``). The frame is rendered as plain (text, style) segments by pure
functions (tested without a terminal), then painted with curses: ``erase`` + one ``refresh`` per frame, so
curses sends only the changed cells (no flicker). Colours: RayQuery / first run blue, SpatialQuery /
second purple, GeoSpatialQuery green-cyan; status green healthy, yellow warnings, red failures; without
colour support, bold/reverse stand in. Resizes re-layout: as many panels side by side as fit.
In experiment mode (``--experiments``) a run that has not started yet is shown as QUEUED (from the queue
supervisor's state file), never as running, and the historical V2 runs are listed as the baseline.
"""

from __future__ import annotations

import json
import locale
import os
import shutil
import signal
import sys
import time
from pathlib import Path

from . import cli as C

VAL_SPLITS = (('nyu', 'NYU'), ('diode_indoor', 'DIODE indoor'), ('diode_outdoor', 'DIODE outdoor'))
STAGES = {1: 'smoke test', 2: 'stage 2: backbone frozen', 3: 'stage 3: fine-tuning backbone', 4: 'final evaluation'}
ROLES = ('original', 'experimental')
THEMES = {'blue': 'theme0', 'purple': 'theme1', 'green': 'theme2', 'cyan': 'theme3'}
HEALTHY = {'RUNNING', 'VALIDATING', 'SAVING', 'STARTING', 'EVALUATING', 'FINISHED'}
WARN = {'STOPPING', 'STOPPED', 'STALLED?', 'NOT STARTED'}
TRAINER_STATES = {'validating': 'VALIDATING', 'saving': 'SAVING', 'stopping': 'STOPPING', 'smoke_test': 'STARTING',
                  'starting': 'STARTING', 'final_eval': 'EVALUATING', 'training': 'RUNNING'}


# ----------------------------------------------------------------------------
# Reading (no writes, no locks)
# ----------------------------------------------------------------------------

class JsonlCache:
    """Whole-file JSONL parse, redone only when the file's size or mtime changes."""

    def __init__(self) -> None:
        self.cache: dict[str, tuple] = {}

    def rows(self, path: Path) -> list[dict]:
        try:
            st = path.stat()
        except OSError:
            return []
        key = (st.st_size, st.st_mtime)
        hit = self.cache.get(str(path))
        if hit and hit[0] == key:
            return hit[1]
        out = []
        try:
            with open(path, encoding='utf-8', errors='replace') as f:
                for line in f:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        continue   # a line being written right now
        except OSError:
            return []
        self.cache[str(path)] = (key, out)
        return out


def _age(text: str | None) -> float | None:
    try:
        return time.time() - time.mktime(time.strptime(text or '', '%Y-%m-%d %H:%M:%S'))
    except ValueError:
        return None


def _mtime_age(*paths: Path) -> float | None:
    ages = []
    for p in paths:
        try:
            ages.append(time.time() - p.stat().st_mtime)
        except OSError:
            pass
    return min(ages) if ages else None


def classify(alive: bool, rs: dict, ts: dict, has_ckpt: bool, stop_file: bool) -> str:
    if alive:
        if stop_file:
            return 'STOPPING'
        return TRAINER_STATES.get(ts.get('state'), 'RUNNING' if ts else 'STARTING')
    if rs.get('state') == 'failed':
        return 'FAILED'
    if rs.get('state') in ('finished', 'stopped'):
        return rs['state'].upper()
    if ts.get('state') in ('finished', 'stopped'):
        return ts['state'].upper()
    if rs.get('state') in ('running', 'launching') or ts.get('state') in TRAINER_STATES:
        return 'FAILED'          # the process is gone without recording an outcome
    return 'STOPPED' if has_ckpt else 'NOT STARTED'


def geo_score(row: dict | None) -> float | None:
    """Geometric-mean AbsRel over a validation row's sets (recomputed, so rows with different selection metrics compare)."""
    vals = [v['abs_rel'] for v in (row or {}).values() if isinstance(v, dict) and isinstance(v.get('abs_rel'), (int, float))]
    if not vals:
        return None
    import math
    return math.exp(sum(math.log(max(x, 1e-6)) for x in vals) / len(vals))


def read_run(P: 'C.Paths', name: str, cache: JsonlCache, meta: dict | None = None) -> dict:
    run = P.runs / name
    r: dict = {'name': name, 'exists': run.is_dir() and any(run.iterdir()), 'meta': meta or {}}
    if not r['exists']:
        return r
    rs = C.read_json(run / 'run_state.json', {}) or {}
    ts = C.read_json(run / 'status.json', {}) or {}
    cfg = C.read_json(run / 'config.json', {}) or {}
    latest = C.read_json(run / 'checkpoints' / 'latest.json', {}) or {}
    alive = C.run_alive(run, rs)
    r['state'] = classify(alive, rs, ts, (run / 'checkpoints' / 'latest.pt').exists(), (run / 'STOP').exists())
    r['alive'] = alive
    r['reason'] = rs.get('reason') or ts.get('reason')
    metrics = cache.rows(run / 'logs' / 'metrics.jsonl')
    r['metrics'] = metrics[-60:]
    last = metrics[-1] if metrics else {}
    sched = cfg.get('schedule') or {}
    total = ts.get('total_steps') or latest.get('total_steps') or (
        (sched.get('stage2_steps') or 0) + (sched.get('stage3_steps') or 0)) or None
    r['step'] = ts.get('step') if ts.get('step') is not None else last.get('step', latest.get('step'))
    r['total'] = total
    r['stage'] = ts.get('stage') or last.get('stage') or latest.get('stage')
    r['img_s'] = last.get('img_s')
    r['elapsed_h'] = last.get('elapsed_h') or latest.get('elapsed_hours')
    r['eta_h'] = last.get('eta_h')
    r['budget_left_h'] = last.get('budget_left_h')
    r['budget_h'] = latest.get('budget_hours') or sched.get('budget_hours')
    r['step_images'] = latest.get('step_images') or sched.get('step_images')
    r['world'] = last.get('world') or ts.get('world') or (cfg.get('environment') or {}).get('world_size')
    vals = [v for v in cache.rows(run / 'logs' / 'validation.jsonl') if isinstance(v.get('score'), (int, float))]
    r['last_val'] = vals[-1] if vals else None
    r['best_val'] = min(vals, key=lambda v: v['score']) if vals else None
    gpu = ts.get('gpu') if isinstance(ts.get('gpu'), list) else None
    r['gpu_ids'] = rs.get('gpu_ids') or ([g.get('physical_id') for g in gpu] if gpu else None)
    r['gpu_names'] = rs.get('gpu_names') or ([g.get('name') for g in gpu] if gpu else None)
    r['gpu_verified'] = bool(gpu) and all(g.get('verified') for g in gpu)
    ck_age = _age(latest.get('saved'))
    r['checkpoint'] = (latest.get('step'), latest.get('stage'), ck_age) if latest else None
    beat = _mtime_age(run / 'heartbeat', run / 'status.json')
    r['heartbeat_age'] = beat
    alerts: list[tuple[str, str]] = []
    if r['state'] == 'FAILED':
        alerts.append(('err', str(r['reason'] or 'process exited without recording an outcome')))
    if alive and beat is not None:
        slow = ts.get('state') in ('validating', 'saving', 'smoke_test', 'starting', 'final_eval')
        if beat > (1800 if slow else 600):
            r['state'] = 'STALLED?'
            alerts.append(('warn', f'no heartbeat for {C.ago(beat)}'))
    if r['eta_h'] is not None and r['budget_left_h'] is not None and r['eta_h'] > r['budget_left_h']:
        alerts.append(('warn', 'budget ends before the schedule (resume with --hours)'))
    if (run / 'logs').is_dir() and any((run / 'logs').glob('nccl_trace_rank_*')):
        alerts.append(('warn', 'NCCL trace files present (from an earlier multi-GPU timeout)'))
    log = Path(rs['log']) if rs.get('log') else run / 'logs' / 'current.log'
    lines = C.log_tail(log, 300) if log.exists() else []
    for ln in [x for x in lines if C.ERROR_PATTERNS.search(x) or 'warning:' in x][-3:]:
        alerts.append(('err' if C.ERROR_PATTERNS.search(ln) and 'warning:' not in ln else 'warn', ln.strip()))
    r['alerts'] = alerts[-4:]
    r['two_gpu_ref'] = _two_gpu_reference(metrics, (cfg.get('environment') or {}).get('world_size'))
    return r


def _two_gpu_reference(metrics: list[dict], config_world) -> dict | None:
    """Median img/s of the last 2-GPU DDP rows of this run (rows without 'world' come from the config's world)."""
    rows = [m for m in metrics if isinstance(m.get('img_s'), (int, float))
            and (m.get('world') or config_world) == 2][-20:]
    if not rows:
        return None
    vals = sorted(m['img_s'] for m in rows)
    return {'img_s': vals[len(vals) // 2], 'stage': rows[-1].get('stage'), 'step': rows[-1].get('step')}


class System:
    """GPU (nvidia-smi), CPU and RAM (/proc). Each source is optional."""

    def __init__(self) -> None:
        self.prev_cpu: tuple[int, int] | None = None

    def cpu_percent(self) -> float | None:
        try:
            with open('/proc/stat') as f:
                vals = [int(x) for x in f.readline().split()[1:]]
        except (OSError, ValueError):
            return None
        idle, total = vals[3] + (vals[4] if len(vals) > 4 else 0), sum(vals)
        prev, self.prev_cpu = self.prev_cpu, (idle, total)
        if not prev or total == prev[1]:
            return None
        return 100.0 * (1 - (idle - prev[0]) / (total - prev[1]))

    @staticmethod
    def memory() -> tuple[float, float] | None:
        try:
            info = {}
            with open('/proc/meminfo') as f:
                for line in f:
                    k, v = line.split(':', 1)
                    info[k] = int(v.split()[0]) / 2**20   # kB -> GiB
            return info['MemTotal'] - info.get('MemAvailable', info.get('MemFree', 0)), info['MemTotal']
        except (OSError, ValueError, KeyError):
            return None

    def read(self) -> dict:
        try:
            load = os.getloadavg()
        except OSError:
            load = None
        return {'gpus': C.nvidia_inventory(), 'cpu': self.cpu_percent(), 'mem': self.memory(), 'load': load,
                'cpus': os.cpu_count()}


def collect(P: 'C.Paths', names: list[str], cache: JsonlCache, system: System, experiments: bool = False) -> dict:
    bench = sorted(P.runs.glob('bench/*-summary.json')) if (P.runs / 'bench').is_dir() else []
    model = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'system': system.read(),
             'bench': C.read_json(bench[-1]) if bench else None, 'experiments': experiments}
    if not experiments:
        model['runs'] = [read_run(P, n, cache) for n in names]
        return model
    from . import experiments as X
    qdir = P.runs / '_experiments'
    st = C.read_json(qdir / 'state.json', {}) or {}
    sup = C.read_json(qdir / 'supervisor.json', {}) or {}
    exps = X.enabled(st.get('with_control', False))
    runs = []
    for e in exps:
        r = read_run(P, e.name, cache, {'title': e.title, 'features': e.features, 'theme': THEMES.get(e.colour, 'theme0'),
                                        'gpu': e.gpu})
        if not r['exists']:
            r['state'] = 'QUEUED' if st.get('plan') else 'NOT STARTED'
            r['queue_note'] = (st.get('waiting') or {}).get(e.name) or (
                f'starts on physical GPU {e.gpu}' if e.gpu is not None else 'starts on the first GPU that frees up')
        runs.append(r)
    model['runs'] = runs
    model['legacy'] = [read_run(P, n, cache) for n in X.LEGACY_RUNS if (P.runs / n).is_dir()]
    alive = bool(sup.get('pid')) and C.pid_alive(sup.get('pid'))
    model['queue'] = {'plan': st.get('plan'), 'alive': alive, 'pid': sup.get('pid'),
                      'heartbeat_age': _age(sup.get('heartbeat')), 'ended': sup.get('ended'),
                      'waiting': st.get('waiting') or {}, 'events': (st.get('events') or [])[-4:],
                      'gave_up': (st.get('queue') or {}).get('gave_up', [])}
    return model


# ----------------------------------------------------------------------------
# Rendering: pure functions producing lines of (text, style) segments
# ----------------------------------------------------------------------------

class Glyphs:
    def __init__(self, unicode: bool) -> None:
        if unicode:
            self.h, self.v, self.tl, self.tr, self.bl, self.br = '─', '│', '╭', '╮', '╰', '╯'
            self.full, self.empty, self.spark, self.dot, self.approx = '█', '░', '▁▂▃▄▅▆▇█', '·', '≈'
            self.down, self.up, self.flat, self.delta = '↓', '↑', '→', 'δ1'
        else:
            self.h, self.v, self.tl, self.tr, self.bl, self.br = '-', '|', '+', '+', '+', '+'
            self.full, self.empty, self.spark, self.dot, self.approx = '#', '.', '_.-=+*#@', '-', '~'
            self.down, self.up, self.flat, self.delta = 'v', '^', '>', 'd1'


def fit(segs: list[tuple[str, str]], width: int) -> list[tuple[str, str]]:
    """Truncate/pad segments to exactly ``width`` characters."""
    out, used = [], 0
    for text, style in segs:
        if used >= width:
            break
        text = text[:width - used]
        out.append((text, style))
        used += len(text)
    if used < width:
        out.append((' ' * (width - used), ''))
    return out


def _f(v, digits=4, dash='-') -> str:
    return f'{v:.{digits}f}' if isinstance(v, (int, float)) else dash


def _int(v) -> str:
    return f'{v:,}' if isinstance(v, int) else '-'


def _hours(h) -> str:
    if not isinstance(h, (int, float)):
        return '-'
    return f'{h:.1f} h' if h >= 1 else f'{h * 60:.0f} min'


def state_style(state: str) -> str:
    return 'ok' if state in HEALTHY else 'warn' if state in WARN else 'err' if state == 'FAILED' else 'dim'


def sparkline(values: list[float], g: Glyphs, width: int) -> str:
    vals = [v for v in values if isinstance(v, (int, float))][-width:]
    if len(vals) < 2:
        return ''
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    return ''.join(g.spark[min(len(g.spark) - 1, int((v - lo) / span * (len(g.spark) - 1) + 0.5))] for v in vals)


def trend(values: list[float], g: Glyphs) -> tuple[str, str]:
    vals = [v for v in values if isinstance(v, (int, float))]
    if len(vals) < 6:
        return '', ''
    k = len(vals) // 3
    a, b = sum(vals[:k]) / k, sum(vals[-k:]) / k
    if b < a * 0.98:
        return f'{g.down} falling', 'ok'
    if b > a * 1.02:
        return f'{g.up} rising', 'warn'
    return f'{g.flat} flat', 'dim'


def panel(r: dict, role: str, theme: str, width: int, g: Glyphs) -> list[list[tuple[str, str]]]:
    inner = width - 4
    rows: list[list[tuple[str, str]]] = []
    L = lambda label: (f'{label:<11}', 'label')

    def add(*segs):
        rows.append(list(segs))

    meta = r.get('meta') or {}
    if meta.get('features'):
        add(L('Arch'), (' + '.join(meta['features']), ''))
    if not r.get('exists'):
        if r.get('state') == 'QUEUED':
            add(L('Status'), ('QUEUED', 'warn_bold'), ('   not started', 'dim'))
            add(L('Queue'), (r.get('queue_note') or '', ''))
        else:
            add(('no run directory yet', 'dim'))
            add((f'start it: ./train.sh (experiments) or ./scripts/max train --run {r["name"]}', 'dim'))
    else:
        st = r['state']
        stage = STAGES.get(r.get('stage'), f'stage {r.get("stage")}' if r.get('stage') else '-')
        add(L('Status'), (st, state_style(st) + '_bold'), ('   ' + stage, ''))
        if r.get('gpu_ids'):
            ids = ', '.join(str(i) for i in r['gpu_ids'])
            names = ', '.join(str(n) for n in (r.get('gpu_names') or []) if n) or '?'
            add(L('GPU'), (f'physical {ids}', 'bold'), (f'  {names}', ''),
                ('  verified' if r.get('gpu_verified') else '', 'ok'))
        else:
            add(L('GPU'), ('-', 'dim'))
        step, total = r.get('step'), r.get('total')
        frac = (step / total) if isinstance(step, int) and total else None
        add(L('Step'), (f'{_int(step)} / {_int(total)}', 'bold'), (f'   {100 * frac:.1f}%' if frac is not None else '', ''))
        bar_w = max(4, inner - 2)
        filled = int(round((frac or 0) * bar_w))
        add((g.full * filled, theme), (g.empty * (bar_w - filled), 'dim'))
        losses = [m.get('total') for m in r.get('metrics', [])]
        last_loss = next((v for v in reversed(losses) if isinstance(v, (int, float))), None)
        spark = sparkline(losses, g, max(0, inner - 32))
        tr, trs = trend(losses, g)
        add(L('Loss'), (_f(last_loss), 'bold'), ('  ' + spark + '  ', theme), (tr, trs))
        si = f'   {r["step_images"]} img/step' if r.get('step_images') else ''
        add(L('Speed'), (f'{_f(r.get("img_s"), 1)} img/s' if r.get('img_s') is not None else '-', 'bold'), (si, 'dim'))
        eta = f'{g.approx} {_hours(r.get("eta_h"))} remaining (estimate)' if r.get('eta_h') is not None else 'remaining: -'
        add(L('Time'), (f'{_hours(r.get("elapsed_h"))} trained', ''), ('   ' + eta, 'dim'))
        if r.get('budget_h'):
            left = r.get('budget_left_h')
            late = isinstance(left, (int, float)) and isinstance(r.get('eta_h'), (int, float)) and r['eta_h'] > left
            add(L('Budget'), (f'{r["budget_h"]:g} h', ''), (f'   {_hours(left)} left' if left is not None else '', 'warn' if late else ''))
        best = r.get('best_val')
        if best:
            metric = 'geo-mean' if best.get('score_metric') == 'geomean' else 'mean'
            add(L('Best val'), (_f(best['score']), 'ok_bold'),
                (f'  {metric} AbsRel @ step {_int(best.get("step"))}, {STAGES.get(best.get("stage"), "-")}', 'dim'))
        else:
            add(L('Best val'), ('-', 'dim'), ('  no validation yet', 'dim'))
        lv = r.get('last_val') or {}
        add((f'{"  latest val":<17}', 'label'), (f'{"AbsRel":>8}  {g.delta:>6}  {"fit":>7}', 'label'),
            (f'  @ step {_int(lv.get("step"))}' if lv else '', 'dim'))
        for key, label in VAL_SPLITS:
            v = lv.get(key) if isinstance(lv.get(key), dict) else {}
            add((f'  {label:<15}', ''), (f'{_f(v.get("abs_rel")):>8}  {_f(v.get("d1"), 3):>6}', 'bold' if v else 'dim'),
                (f'  {_f(v.get("fit_abs_rel")):>7}', 'dim'))
        if any(isinstance(v, dict) and 'fit_abs_rel' in v for v in lv.values()):
            add(('  fit = curve-fit AbsRel before the RGB refiner', 'dim'))
        fs = [v.get('focal_sensitivity') for v in lv.values() if isinstance(v, dict) and v.get('focal_sensitivity') is not None]
        if fs:
            add(L('Camera'), (f'focal sensitivity {sum(fs) / len(fs):.2f}', ''), ('  (1 = geometric, 0 = ignored)', 'dim'))
        ck = r.get('checkpoint')
        if ck:
            add(L('Checkpoint'), (f'latest.pt step {_int(ck[0])}', ''),
                (f'  saved {C.ago(ck[2])}' if ck[2] is not None else '', 'dim'))
        else:
            add(L('Checkpoint'), ('none yet', 'warn'))
        alerts = r.get('alerts') or []
        if not alerts:
            add(L('Alerts'), ('none', 'ok'))
        for i, (style, text) in enumerate(alerts):
            add(L('Alerts' if i == 0 else ''), (text, style))
    title = f' {r["name"]} {g.dot} {role} '
    top = [(g.tl + g.h, theme), (title, theme + '_bold'), (g.h * max(0, width - len(title) - 3) + g.tr, theme)]
    out = [fit(top, width)]
    for row in rows:
        out.append([(g.v + ' ', theme)] + fit(row, inner) + [(' ' + g.v, theme)])
    out.append([(g.bl + g.h * (width - 2) + g.br, theme)])
    return out


def comparison(runs: list[dict], g: Glyphs, width: int, baseline: list[dict] | None = None) -> list[list[tuple[str, str]]]:
    rows = runs + list(baseline or [])
    with_val = [r for r in rows if r.get('best_val')]
    metrics = {r['best_val'].get('score_metric', 'mean') for r in with_val}
    same = len(metrics) <= 1
    key = (lambda r: r['best_val']['score']) if same else (lambda r: geo_score(r['best_val']) or float('inf'))
    what = (f'{"geometric" if metrics == {"geomean"} else "arithmetic"} mean AbsRel over validation sets' if same else
            'geometric mean AbsRel over validation sets, recomputed because the runs select on different metrics')
    lines = [[('Comparison', 'head'), (f'  best internal validation, {what} (lower is better); not official test scores',
                                      'dim')]]
    for r in rows:
        b = r.get('best_val')
        tag = '  (historical baseline)' if baseline and r in baseline else ''
        lines.append([(f'  {r["name"]:<22}', 'bold'),
                      (f'{_f(key(r))} @ step {_int(b.get("step"))} ({STAGES.get(b.get("stage"), "-")})' if b else
                       ('queued' if r.get('state') == 'QUEUED' else '-'), '' if b else 'dim'), (tag, 'dim')])
    have = [r for r in runs if r.get('best_val')]
    if len(have) >= 2:
        ranked = sorted(have, key=key)
        a, b = ranked[0], ranked[1]
        sa, sb = key(a), key(b)
        lines.append([('  better now: ', 'label'), (a['name'], 'ok_bold'),
                      (f' is lower by {sb - sa:.4f} ({100 * (sb - sa) / sb:.1f}%)', '')])
        caveats = []
        if a['best_val'].get('stage') != b['best_val'].get('stage'):
            caveats.append('different training stages')
        if a['best_val'].get('step') != b['best_val'].get('step'):
            caveats.append(f'different steps ({_int(a["best_val"].get("step"))} vs {_int(b["best_val"].get("step"))})')
        ka = {k for k, v in a['best_val'].items() if isinstance(v, dict)}
        kb = {k for k, v in b['best_val'].items() if isinstance(v, dict)}
        if ka != kb:
            caveats.append('different validation sets')
        if caveats:
            lines.append([('    not like-for-like: ' + '; '.join(caveats), 'warn')])
        for split, label in VAL_SPLITS:
            parts = [f'{r["name"]} {_f((r["best_val"].get(split) or {}).get("abs_rel"))}' for r in ranked]
            if any((r['best_val'].get(split) or {}) for r in ranked):
                lines.append([(f'    {label:<15}', 'dim'), ('  vs  '.join(parts), '')])
    else:
        lines.append([('  comparison appears once both runs have validated' if len(runs) <= 2 else
                       '  comparison appears once at least two experiments have validated', 'dim')])
    live = [r for r in runs if r.get('alive') and isinstance(r.get('img_s'), (int, float))]
    if live:
        total = sum(r['img_s'] for r in live)
        parts = ' + '.join(f'{r["img_s"]:.1f}' for r in live)
        seg = [('  Throughput ', 'label'), (f'{total:.1f} img/s combined', 'bold'), (f' ({parts})', 'dim')]
        refs = [(r['name'], r['two_gpu_ref']) for r in runs if r.get('two_gpu_ref')]
        if refs:
            n, ref = refs[0]
            seg.append((f'   vs {ref["img_s"]:.1f} img/s on 2-GPU DDP ({n}, stage {ref.get("stage")}, step '
                        f'{_int(ref.get("step"))})', 'dim'))
        lines.append(seg)
        lines.append([('    img/s depend on the stage (stage 3 is slower); compare runs in the same stage', 'dim')])
    return [fit(x, width) for x in lines]


def queue_lines(q: dict, runs: list[dict], width: int) -> list[list[tuple[str, str]]]:
    lines = [[('Queue', 'head'), ('  supervisor ', 'label'),
              (f'running (pid {q.get("pid")}, checked {C.ago(q.get("heartbeat_age"))})' if q.get('alive') else
               ('finished: nothing left to schedule' if q.get('ended') else 'NOT running (./train.sh restarts it)'),
               'ok' if q.get('alive') or q.get('ended') else 'warn')]]
    plan = q.get('plan')
    if plan:
        lines.append([('  plan ', 'label'), (f'{plan["stage2_steps"]:,} + {plan["stage3_steps"]:,} optimizer steps x 16 images '
                                             f'for every experiment; about {plan["estimated_hours"]} h each (estimate), '
                                             f'hard cap {plan["cap_hours"]} h', '')])
    queued = [r['name'] for r in runs if r.get('state') == 'QUEUED']
    lines.append([('  next ', 'label'), (', '.join(queued) + ' (on the first GPU that frees up)' if queued else
                                        'nothing queued', 'bold' if queued else 'dim')])
    for name in q.get('gave_up') or []:
        lines.append([('  gave up ', 'label'), (f'{name}: failed repeatedly; see its log', 'err')])
    for ev in q.get('events') or []:
        lines.append([(f'  {ev.get("time", "")[-8:]} ', 'dim'), (ev.get('text', ''), '')])
    return [fit(x, width) for x in lines]


def system_lines(sysinfo: dict, runs: list[dict], bench: dict | None, width: int) -> list[list[tuple[str, str]]]:
    owners: dict[int, str] = {}
    for r in runs:
        if r.get('alive'):
            for i in r.get('gpu_ids') or []:
                owners[i] = r['name']
    lines = [[('System', 'head')]]
    gpus = sysinfo.get('gpus') or []
    if not gpus:
        lines.append([('  nvidia-smi not available', 'dim')])
    for gpu in gpus:
        util = gpu.get('util')
        used, tot = gpu.get('mem_used_mib'), gpu.get('mem_total_mib')
        temp, pw, pl = gpu.get('temp'), gpu.get('power'), gpu.get('power_limit')
        seg = [(f'  GPU {gpu["index"]} ', 'bold'), (f'{gpu["name"].replace("NVIDIA GeForce ", ""):<10}', ''),
               (f' util {util:>3.0f}%' if util is not None else ' util   -', 'ok' if (util or 0) > 50 else 'dim'),
               (f'  mem {used / 1024:5.1f}/{tot / 1024:4.1f} GiB' if used is not None and tot else '  mem -', ''),
               (f'  {temp:.0f}°C' if temp is not None else '', 'warn' if (temp or 0) >= 83 else ''),
               (f'  {pw:.0f}/{pl:.0f} W' if pw is not None and pl is not None else '', 'dim'),
               (f'  <- {owners[gpu["index"]]}' if gpu['index'] in owners else '  (no run)', 'bold' if gpu['index'] in owners else 'dim')]
        lines.append(seg)
    cpu, mem, load = sysinfo.get('cpu'), sysinfo.get('mem'), sysinfo.get('load')
    seg = [('  CPU ', 'bold'), (f'{cpu:3.0f}%' if cpu is not None else '-', ''),
           (f' of {sysinfo.get("cpus")} cores' if sysinfo.get('cpus') else '', 'dim')]
    if load:
        seg.append((f'   load {load[0]:.1f} {load[1]:.1f} {load[2]:.1f}', 'dim'))
    if mem:
        seg += [('   RAM ', 'bold'), (f'{mem[0]:.1f}/{mem[1]:.1f} GiB', 'warn' if mem[0] > 0.9 * mem[1] else '')]
    lines.append(seg)
    if bench and bench.get('rows'):
        txt = ', '.join(f'{row.get("gpus")} GPU: stage 2 {row.get("img_s_stage2", "-")} / stage 3 '
                        f'{row.get("img_s_stage3", "-")} img/s' for row in bench['rows'])
        lines.append([('  last bench ', 'label'), (txt, 'dim')])
    return [fit(x, width) for x in lines]


def render(model: dict, width: int, height: int, unicode: bool = True) -> list[list[tuple[str, str]]]:
    """The whole frame as lines of (text, style) segments, each line exactly ``width`` wide."""
    g = Glyphs(unicode)
    width = max(40, width)
    runs = model['runs']
    head = [('DepthModelMax V2', 'head'), (f'  {model["time"]}', ''), ('   read-only', 'dim'),
            ('   q quit (training keeps running)', 'dim')]
    frame = [fit(head, width), fit([], width)]
    themes = ['theme0', 'theme1', 'theme2', 'theme3']

    def role(i: int, r: dict) -> str:
        meta = r.get('meta') or {}
        if meta.get('title'):
            return meta['title'] + (f' {g.dot} GPU {meta["gpu"]}' if meta.get('gpu') is not None else f' {g.dot} queued GPU')
        return ROLES[i] if i < 2 and len(runs) <= 2 else 'run'

    def theme(i: int, r: dict) -> str:
        return (r.get('meta') or {}).get('theme') or themes[i % len(themes)]

    cols = max(1, min(len(runs), (width + 1) // 51)) if len(runs) > 1 else 1
    if model.get('experiments') and len(runs) > 1 and cols < len(runs) and (width + 1) // 44 >= len(runs):
        cols = len(runs)      # three narrower panels still fit side by side
    pw = (width - (cols - 1)) // cols if cols > 1 else min(width, 100)
    for start in range(0, len(runs), cols):
        group = runs[start:start + cols]
        panels = [panel(r, role(start + j, r), theme(start + j, r), pw, g) for j, r in enumerate(group)]
        n = max(len(p) for p in panels)
        for k in range(n):
            line: list[tuple[str, str]] = []
            for j, p in enumerate(panels):
                line += p[k] if k < len(p) else [(' ' * pw, '')]
                if j < len(panels) - 1:
                    line.append((' ', ''))
            frame.append(fit(line, width))
    frame.append(fit([], width))
    if model.get('queue'):
        frame += queue_lines(model['queue'], runs, width)
        frame.append(fit([], width))
    if len(runs) >= 2 or model.get('legacy'):
        frame += comparison(runs, g, width, model.get('legacy'))
        frame.append(fit([], width))
    frame += system_lines(model['system'], runs, model.get('bench'), width)
    if len(frame) > height:
        frame = frame[:max(1, height - 1)] + [fit([('(enlarge the terminal to see more)', 'dim')], width)]
    return frame


def plain(frame: list[list[tuple[str, str]]]) -> str:
    return '\n'.join(''.join(t for t, _ in line).rstrip() for line in frame)


# ----------------------------------------------------------------------------
# Terminal
# ----------------------------------------------------------------------------

def _unicode_ok() -> bool:
    enc = (locale.getpreferredencoding(False) or '') + (sys.stdout.encoding or '')
    return 'utf' in enc.lower()


def _styles(curses) -> dict:
    A = curses
    attrs = {'': 0, 'bold': A.A_BOLD, 'dim': A.A_DIM, 'label': A.A_DIM, 'head': A.A_BOLD,
             'ok': 0, 'warn': A.A_BOLD, 'err': A.A_REVERSE, 'theme0': A.A_BOLD, 'theme1': A.A_BOLD,
             'theme2': A.A_BOLD, 'theme3': A.A_BOLD}
    if curses.has_colors():
        try:
            curses.start_color()
            try:
                curses.use_default_colors()
                bg = -1
            except curses.error:
                bg = curses.COLOR_BLACK
            rich = curses.COLORS >= 256
            pairs = {'theme0': 39 if rich else curses.COLOR_BLUE, 'theme1': 141 if rich else curses.COLOR_MAGENTA,
                     'theme2': 43 if rich else curses.COLOR_GREEN, 'theme3': 51 if rich else curses.COLOR_CYAN,
                     'ok': 41 if rich else curses.COLOR_GREEN, 'warn': 220 if rich else curses.COLOR_YELLOW,
                     'err': 203 if rich else curses.COLOR_RED, 'head': 45 if rich else curses.COLOR_CYAN}
            for n, (name, colour) in enumerate(pairs.items(), start=1):
                curses.init_pair(n, colour, bg)
                attrs[name] = curses.color_pair(n) | (A.A_BOLD if name in ('head', 'err') else 0)
        except curses.error:
            pass
    for name in list(attrs):
        attrs[name + '_bold'] = attrs[name] | A.A_BOLD
    return attrs


def run_curses(P: 'C.Paths', names: list[str], interval: float, unicode: bool, experiments: bool = False) -> int:
    import curses
    cache, system = JsonlCache(), System()

    def loop(stdscr) -> None:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        styles = _styles(curses)
        stdscr.timeout(250)
        model, last = None, 0.0
        while True:
            if model is None or time.time() - last >= interval:
                model, last = collect(P, names, cache, system, experiments), time.time()
            h, w = stdscr.getmaxyx()
            frame = render(model, w, h, unicode)
            stdscr.erase()
            for y, line in enumerate(frame[:h]):
                x = 0
                for text, style in line:
                    room = w - x - (1 if y == h - 1 else 0)   # never write the bottom-right cell
                    if room <= 0:
                        break
                    text = text[:room]
                    try:
                        stdscr.addstr(y, x, text, styles.get(style, 0))
                    except curses.error:
                        pass
                    x += len(text)
            stdscr.refresh()
            ch = stdscr.getch()
            if ch in (ord('q'), ord('Q'), 27):
                return
            if ch == curses.KEY_RESIZE:
                try:
                    curses.update_lines_cols()
                except AttributeError:
                    pass
            elif ch in (ord('r'), ord('R')):
                last = 0.0

    def _exit(*_):
        raise SystemExit(0)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, _exit)    # curses.wrapper restores the terminal on the way out
        except (ValueError, OSError):
            pass
    try:
        curses.wrapper(loop)
    except KeyboardInterrupt:
        pass
    return 0


def main(P: 'C.Paths', names: list[str], interval: float = 2.0, once: bool = False, ascii_only: bool = False,
         experiments: bool = False) -> int:
    unicode = not ascii_only and _unicode_ok()
    if once or not sys.stdout.isatty():
        size = shutil.get_terminal_size((140, 60))
        system = System()
        system.cpu_percent()                     # prime the CPU counter so the one frame has a value
        time.sleep(0.2)
        print(plain(render(collect(P, names, JsonlCache(), system, experiments), size.columns, 10_000, unicode)))
        return 0
    locale.setlocale(locale.LC_ALL, '')
    try:
        return run_curses(P, names, interval, unicode, experiments)
    except Exception as error:  # noqa: BLE001  (e.g. TERM without terminfo): fall back to plain frames
        if type(error).__name__ != 'error':
            raise
        print(f'curses unavailable ({error}); printing plain frames every {interval:g} s (Ctrl+C to quit)')
        cache, system = JsonlCache(), System()
        try:
            while True:
                size = shutil.get_terminal_size((140, 60))
                print('\n' + plain(render(collect(P, names, cache, system, experiments), size.columns, 10_000, unicode)),
                      flush=True)
                time.sleep(interval)
        except KeyboardInterrupt:
            return 0
