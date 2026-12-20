"""The ONE human-readable diagnostic report of V3: ``$MAX_HOME/runs/_v3/report.md`` (+ machine-readable
``report.json``). Standard library only (runs on the Mac and on Lambda, with or without torch).

    python -m depthModelMax.v3.report            regenerate the report from the saved data (no training, no GPU)

The report is built ONLY from files the pipeline already writes (state.json, preflight-*/ artefacts, RUN/status.json,
config.json, logs/{metrics,validation,events}.jsonl, train-*.log tails, checkpoints/*.json, eval/official_eval.json,
V2 baseline validation logs). Nothing is recomputed from tensors, checkpoints or data. Every statement carries one
of four labels so that a measurement is never confused with an inference:

  [measured]     a number the pipeline recorded
  [calculated]   derived arithmetically from recorded numbers (the formula is in the text)
  [unavailable]  not recorded by this pipeline / this run; never guessed
  [hypothesis]   a suspected cause, not established by any experiment

Sections: A overall status, B environment and preflight, C dataset audit, D model architecture, E training health,
F actual accuracy (internal validation and official held-out evaluation are separate tables), G architecture-
specific diagnostics, H comparisons and conclusions, I failure investigation.

It is regenerated at meaningful events (preflight stages and failures, validations, checkpoint saves, errors,
completion) plus an hourly/20-minute heartbeat from the scheduler. Writes are atomic (``procs.write_text``): a crash
or an interruption leaves the previous complete report. A section that fails to render is replaced by its own error
and traceback; the remaining sections are still written. Concurrent writers are serialised by a non-blocking lock
(a writer that finds it busy skips: the lock holder writes equivalent content).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import threading
import time
import traceback
from pathlib import Path

from . import CODE_VERSION
from . import procs as Pr
from .budget import improving
from .config import EXPERIMENTS, EXTENSION_SUFFIX, SHARED, preset

MEAS, CALC, NA, HYP = '[measured]', '[calculated]', '[unavailable]', '[hypothesis]'
V2_BASELINES = ('teacher_v2', 'query_teacher', 'query_teacher_v2', 'ray_query', 'spatial_query', 'geospatial_query',
                'query_control')
SETS = (('nyu', 'NYU'), ('diode_indoor', 'DIODE indoor'), ('diode_outdoor', 'DIODE outdoor'))
OFFICIAL = (('nyu/test', 'NYU test'), ('diode/val_indoor', 'DIODE indoor val'), ('diode/val_outdoor', 'DIODE outdoor val'))
DATASETS = (('nyu', 'NYU Depth V2', ('train', 'test')), ('diode', 'DIODE', ('train', 'val_indoor', 'val_outdoor')),
            ('hypersim', 'Hypersim', ('train', 'val', 'test')), ('vkitti2', 'Virtual KITTI 2', ('train', 'val')))
LOSS_META = {'step', 'stage', 'blocks', 'lr_new', 'lr_bb', 'img_s', 'step_s', 'elapsed_h', 'time', 'peak_gib',
             'reserved_gib', 'gpu', 'grad_norm', 'gn', 'clipped', 'n'}
TIME_MARKS_H = (2.0, 4.0, 6.0, 8.0)
MAX_LOG_LINES = 14            # cap of any stdout/stderr excerpt
MAX_TB_LINES = 400            # tracebacks are complete up to this many lines (recursion errors are cut in the middle)
MAX_MILESTONES = 24
VERDICT_ORDER = {'PASS': 0, 'WARN': 1, 'FAIL': 2}
TB_START = re.compile(r'^Traceback \(most recent call last\):')
CHAIN = re.compile(r'^(During handling of the above exception|The above exception was the direct cause)')
NOISE = re.compile(r'\d+(\.\d+)?')


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def f(v, d: int = 4) -> str:
    if v is None:
        return '-'
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return '-' if isinstance(v, float) and not math.isfinite(v) else f'{v:.{d}f}'
    return str(v)


def num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def pct(new, base, lower_is_better: bool = True) -> str:
    """Signed percentage change of ``new`` relative to ``base``; '+x% better' / '-x% worse'. [calculated]"""
    if not num(new) or not num(base) or base == 0:
        return '-'
    ch = 100.0 * (new - base) / abs(base)
    better = ch < 0 if lower_is_better else ch > 0
    return f'{abs(ch):.1f}% {"better" if better else "worse"}' if abs(ch) >= 0.05 else '0.0% (same)'


def hours(v) -> str:
    return f'{v:.2f} h' if num(v) else '-'


def gib(nbytes) -> str:
    return f'{nbytes / 2**30:.2f} GiB' if num(nbytes) else '-'


def med(xs):
    xs = sorted(x for x in xs if num(x))
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else 0.5 * (xs[m - 1] + xs[m])


def pctile(xs, q):
    xs = sorted(x for x in xs if num(x))
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def mean(xs):
    xs = [x for x in xs if num(x)]
    return sum(xs) / len(xs) if xs else None


def md_table(header: list[str], rows: list[list], empty: str = '_no data_') -> list[str]:
    if not rows:
        return [empty, '']
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c).replace('|', '\\|').replace('\n', ' ') for c in r) + ' |' for r in rows]
    return out + ['']


def read_text_tail(path: Path, max_bytes: int = 256 * 1024) -> str:
    try:
        with open(path, 'rb') as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            return fh.read().decode('utf-8', 'replace')
    except OSError:
        return ''


def squash(lines: list[str], cap: int = MAX_LOG_LINES) -> list[str]:
    """Collapse runs of lines that are identical up to their numbers ("loss 0.31 step 25" repeated) into one
    line with a repeat count, then keep the LAST ``cap`` lines (the useful ones are at the end)."""
    out: list[list] = []
    for ln in lines:
        ln = ln.rstrip()
        if not ln.strip():
            continue
        key = NOISE.sub('#', ln)[:160]
        if out and out[-1][0] == key:
            out[-1][2] += 1
            out[-1][1] = ln
        else:
            out.append([key, ln, 1])
    rows = [ln if n == 1 else f'{ln}   (x{n}, last shown)' for _, ln, n in out]
    if len(rows) > cap:
        rows = [f'... ({len(rows) - cap} earlier lines omitted)'] + rows[-cap:]
    return rows


def code_block(lines: list[str]) -> list[str]:
    return ['```text', *[ln.replace('```', "'''") for ln in lines], '```', '']


def extract_tracebacks(text: str, last: int = 2) -> list[str]:
    """The last ``last`` COMPLETE Python tracebacks in a log (incl. chained "During handling..." parts and the
    exception line), each as one string. A traceback longer than MAX_TB_LINES keeps its head and its tail."""
    lines = text.splitlines()
    found, i = [], 0
    while i < len(lines):
        if not TB_START.match(lines[i]):
            i += 1
            continue
        block: list[str] = []
        while i < len(lines) and TB_START.match(lines[i]):
            block.append(lines[i])
            i += 1
            while i < len(lines) and lines[i].startswith((' ', '\t')):
                block.append(lines[i])
                i += 1
            if i < len(lines) and lines[i].strip() and not TB_START.match(lines[i]):
                block.append(lines[i])                         # the exception line, e.g. "ValueError: message"
                i += 1
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and CHAIN.match(lines[j]):       # chained exception: keep going
                block += lines[i:j + 1]
                i = j + 1
                while i < len(lines) and not lines[i].strip():
                    block.append(lines[i])
                    i += 1
        if len(block) > MAX_TB_LINES:
            block = block[:40] + [f'... ({len(block) - 340} lines omitted) ...'] + block[-300:]
        found.append('\n'.join(block))
    return found[-last:]


def parse_unittest(text: str) -> dict:
    """Counts and failing blocks of a ``python -m unittest`` log (stderr part)."""
    out: dict = {'ran': None, 'failures': 0, 'errors': 0, 'skipped': 0, 'ok': None, 'failing': [], 'time_s': None}
    m = re.search(r'^Ran (\d+) tests? in ([\d.]+)s', text, re.M)
    if m:
        out['ran'], out['time_s'] = int(m.group(1)), float(m.group(2))
    m = re.search(r'^(OK|FAILED)(?: \(([^)]*)\))?', text, re.M)
    if m:
        out['ok'] = m.group(1) == 'OK'
        for k, v in re.findall(r'(failures|errors|skipped|expected failures|unexpected successes)=(\d+)', m.group(2) or ''):
            if k in out:
                out[k] = int(v)
    for part in re.split(r'^={60,}\n', text, flags=re.M)[1:]:
        if part.startswith(('ERROR:', 'FAIL:')):
            head, _, rest = part.partition('\n' + '-' * 70)
            out['failing'].append(head + '\n' + rest.split('\nRan ')[0].strip('\n'))
    return out


def git_info() -> dict:
    def run(*a):
        try:
            return subprocess.run(['git', *a], cwd=str(Pr.REPO), capture_output=True, text=True, timeout=6).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ''
    commit = run('rev-parse', 'HEAD')
    if not commit:
        return {}
    return {'commit': commit, 'branch': run('rev-parse', '--abbrev-ref', 'HEAD'),
            'dirty_files': len([ln for ln in run('status', '--porcelain').splitlines() if ln.strip()]),
            'subject': run('log', '-1', '--format=%s')}


def jsonl_rows(path: Path, last: int, max_bytes: int) -> list[dict]:
    return Pr.tail_jsonl(path, last, max_bytes)


# ----------------------------------------------------------------------------
# Preflight stage log and failure records (called by launch.py / train.py)
# ----------------------------------------------------------------------------

def stage(pre: Path | None, name: str, status: str, detail: str = '', command=None, log=None) -> None:
    """Upsert one preflight stage record (pre/stages.json, atomic). status: running | pass | warn | fail. Never raises."""
    if pre is None:
        return
    try:
        path = Path(pre) / 'stages.json'
        rows = Pr.read_json(path, []) or []
        rec = next((r for r in rows if r.get('name') == name), None)
        if rec is None:
            rec = {'name': name, 'started': Pr.now()}
            rows.append(rec)
        rec.update(status=status, detail=detail, ended=None if status == 'running' else Pr.now())
        if command is not None:
            rec['command'] = ' '.join(str(c) for c in command) if isinstance(command, (list, tuple)) else str(command)
        if log is not None:
            rec['log'] = str(log)
        Pr.write_json(path, rows)
    except Exception:  # noqa: BLE001  reporting must never break the pipeline
        pass


def record_failure(state_dir: Path, where: str, message: str, command=None, log=None, tb: str | None = None,
                   extra: dict | None = None) -> None:
    """Structured record of the most recent failure (state_dir/failure.json). Never raises."""
    try:
        rec = {'time': Pr.now(), 'where': where, 'message': message,
               'command': ' '.join(str(c) for c in command) if isinstance(command, (list, tuple)) else command,
               'log': str(log) if log else None, 'traceback': tb, **(extra or {})}
        Pr.write_json(Path(state_dir) / 'failure.json', rec)
    except Exception:  # noqa: BLE001
        pass


# ----------------------------------------------------------------------------
# Collection (read only, bounded reads)
# ----------------------------------------------------------------------------

def val_rows(run: Path) -> list[dict]:
    return [r for r in jsonl_rows(run / 'logs' / 'validation.jsonl', 2000, 32 * 2**20) if 'splits' in r]


def row_metrics(r: dict) -> dict:
    s = r.get('splits', {})
    out = {'step': r.get('step'), 'elapsed_h': r.get('elapsed_h'), 'score': r.get('score'), 'score_core': r.get('score_core')}
    for key, _ in SETS:
        m = s.get(key, {})
        out[f'{key}_abs_rel'], out[f'{key}_d1'], out[f'{key}_rmse'] = m.get('abs_rel'), m.get('d1'), m.get('rmse')
    return out


def v2_best(run: Path) -> dict | None:
    rows = jsonl_rows(run / 'logs' / 'validation.jsonl', 5000, 32 * 2**20)
    best = None
    for r in rows:
        vals = [r.get(k, {}).get('abs_rel') for k in ('nyu', 'diode_indoor', 'diode_outdoor', 'hypersim', 'vkitti2')
                if isinstance(r.get(k), dict)]
        vals = [v for v in vals if isinstance(v, (int, float)) and v > 0]
        if not vals:
            continue
        geo = math.exp(sum(math.log(v) for v in vals) / len(vals))
        if best is None or geo < best['score']:
            best = {'step': r.get('step'), 'score': geo, **{f'{k}_abs_rel': (r.get(k) or {}).get('abs_rel') for k, _ in SETS},
                    **{f'{k}_d1': (r.get(k) or {}).get('d1') for k, _ in SETS}}
    return best


def latest_preflight(P: Pr.Paths, st: dict) -> Path | None:
    dirs = sorted(d for d in P.state.glob('preflight-*') if d.is_dir()) if P.state.is_dir() else []
    want = st.get('preflight_dir')
    if want and Path(want).is_dir():
        return Path(want)
    return dirs[-1] if dirs else None


def run_names(P: Pr.Paths, st: dict) -> list[tuple[str, str]]:
    """(name, kind): the three experiments, their extensions, and any other v3_* run directory (ablations)."""
    out, seen = [], set()
    for e in EXPERIMENTS:
        for name, kind in ((e.name, 'initial'), (e.name + EXTENSION_SUFFIX, 'extension')):
            if P.run(name).is_dir() or name in (st.get('jobs') or {}):
                out.append((name, kind))
                seen.add(name)
    if P.runs.is_dir():
        for d in sorted(P.runs.iterdir()):
            if d.is_dir() and d.name.startswith('v3_') and d.name not in seen:
                out.append((d.name, 'ablation'))
    return out


def title_of(name: str, cfg: dict, kind: str) -> str:
    base = name[:-len(EXTENSION_SUFFIX)] if name.endswith(EXTENSION_SUFFIX) else name
    exp = next((e for e in EXPERIMENTS if e.name == base), None)
    t = exp.title if exp else (cfg.get('title') or name)
    if kind == 'extension':
        t += ' (extension)'
    tag = cfg.get('tag')
    if kind == 'ablation' or tag:
        t += f' [{tag or "ablation"}]'
    if cfg.get('ablation'):
        t += f' [ABLATION {cfg["ablation"]}]'
    return t


def as_dict(x) -> dict:
    return x if isinstance(x, dict) else {}


def clean_rows(rows: list[dict]) -> list[dict]:
    """Historical or hand-edited logs may hold nulls / wrong types: make every nested level a dict."""
    for r in rows:
        r['splits'] = {k: as_dict(v) for k, v in as_dict(r.get('splits')).items()}
        r['generalisation_gap'] = {k: as_dict(v) for k, v in as_dict(r.get('generalisation_gap')).items()}
        r['pooled'] = as_dict(r.get('pooled'))
    return rows


def load_run(P: Pr.Paths, name: str, kind: str, st: dict) -> dict:
    run = P.run(name)
    cfg = as_dict(Pr.read_json(run / 'config.json', {}))
    status = as_dict(Pr.read_json(run / 'status.json', {}))
    if not isinstance(status.get('warnings'), list):
        status['warnings'] = []
    job = as_dict((st.get('jobs') or {}).get(name))
    rows = clean_rows(val_rows(run))
    metrics = jsonl_rows(run / 'logs' / 'metrics.jsonl', 5000, 8 * 2**20)
    events = jsonl_rows(run / 'logs' / 'events.jsonl', 400, 2 * 2**20)
    best = min(rows, key=lambda r: r['score'] if num(r.get('score')) else float('inf')) if rows else None
    logs = sorted((run / 'logs').glob('train-*.log')) if (run / 'logs').is_dir() else []
    R = {'name': name, 'kind': kind, 'dir': run, 'exists': run.is_dir(), 'cfg': cfg, 'status': status, 'job': job,
         'rows': rows, 'metrics': metrics, 'events': events, 'best_row': best,
         'title': title_of(name, cfg, kind), 'arch': cfg.get('arch') or job.get('arch') or status.get('arch'),
         'official': as_dict(Pr.read_json(run / 'eval' / 'official_eval.json', None)) or None,
         'best_json': as_dict(Pr.read_json(run / 'checkpoints' / 'best_infer.json', None)) or None,
         'latest_json': as_dict(Pr.read_json(run / 'checkpoints' / 'latest.json', None)) or None,
         'logs': logs, 'failure': Pr.read_json(run / 'logs' / 'failure.json', None)}
    try:
        R['heartbeat_age'] = time.time() - (run / 'heartbeat').stat().st_mtime
    except OSError:
        R['heartbeat_age'] = None
    return R


def collect(P: Pr.Paths, st: dict | None = None, trigger: str = 'manual') -> dict:
    st = st if st is not None else (Pr.read_json(P.state / 'state.json', {}) or {})
    D: dict = {'P': P, 'st': st, 'trigger': trigger, 'now': time.time(), 'git': git_info()}
    pre = latest_preflight(P, st)
    D['pre_dir'] = pre
    pdata: dict = {}
    if pre:
        pdata['stages'] = Pr.read_json(pre / 'stages.json', []) or []
        pdata['probe_text'] = read_text_tail(pre / 'probe.log', 64 * 1024)
        m = [ln for ln in pdata['probe_text'].splitlines() if ln.startswith('PROBE ')]
        try:
            pdata['probe'] = json.loads(m[-1][6:]) if m else None
        except ValueError:
            pdata['probe'] = None
        pdata['audit'] = Pr.read_json(pre / 'data_audit.json', None)
        pdata['audit_log'] = read_text_tail(pre / 'audit.log', 32 * 1024)
        pdata['preflight'] = Pr.read_json(pre / 'preflight.json', None)
        pdata['unit'] = {'text': read_text_tail(pre / 'unit_tests.log', 600 * 1024)}
        pdata['gpu_tests'] = {p.stem.replace('gpu_tests_', ''): read_text_tail(p, 400 * 1024)
                              for p in sorted(pre.glob('gpu_tests_gpu*.log'))}
        pdata['bench'] = {p.stem.replace('bench_', ''): Pr.read_json(p, None) for p in sorted(pre.glob('bench_gpu*.json'))}
        pdata['bench_logs'] = {p.stem: read_text_tail(p, 24 * 1024) for p in sorted(pre.glob('bench_gpu*.log'))}
        pdata['loader'] = Pr.read_json(pre / 'bench_loader.json', None)
        pdata['share'] = Pr.read_json(pre / 'share_single.json', None)
    D['pre'] = pdata
    D['failure'] = Pr.read_json(P.state / 'failure.json', None)
    D['runs'] = {n: load_run(P, n, k, st) for n, k in run_names(P, st)}
    D['v2'] = {n: b for n in V2_BASELINES if P.run(n).is_dir() for b in [v2_best(P.run(n))] if b}
    D['supervisor'] = Pr.read_json(P.state / 'supervisor.json', {}) or {}
    D['queue_log'] = read_text_tail(P.state / 'queue.log', 48 * 1024).splitlines()
    D['supervisor_log'] = read_text_tail(P.state / 'supervisor.log', 24 * 1024).splitlines()
    return D


# ----------------------------------------------------------------------------
# Status logic shared by several sections
# ----------------------------------------------------------------------------

def job_state(R: dict) -> str:
    j, s = R['job'], R['status']
    js = j.get('status')
    ts = s.get('state')
    if js in ('gave_up',) or ts == 'failed' or js == 'failed':
        return 'FAILED'
    if js == 'finished' or ts == 'finished':
        return 'FINISHED'
    if js in ('stopped_budget', 'stopped_user') or ts == 'stopped':
        return 'STOPPED'
    if js == 'running':
        age = R.get('heartbeat_age')
        return 'STALLED?' if age is not None and age > 1800 else 'RUNNING'
    if js == 'queued':
        return 'QUEUED'
    if ts in ('training', 'validating', 'saving', 'starting', 'smoke_test'):
        return 'RUNNING?'
    return (js or ts or 'NOT STARTED').upper()


def overall_status(D: dict) -> tuple[str, str]:
    st = D['st']
    runs = D['runs']
    if not st.get('jobs'):
        if D.get('failure') and D['failure'].get('where', '').startswith('preflight'):
            return 'PREFLIGHT FAILED', f'{D["failure"].get("where")}: {D["failure"].get("message")}'
        if D['pre_dir']:
            return 'PREFLIGHT IN PROGRESS', 'no experiment committed yet'
        return 'NO EXPERIMENT', 'no state.json and no preflight directory'
    states = {n: job_state(R) for n, R in runs.items()}
    if st.get('finished'):
        failed = [n for n, s in states.items() if s == 'FAILED']
        return ('FINISHED WITH FAILURES' if failed else 'FINISHED'), (
            f'all experiments settled at {st.get("finished_time")}' + (f'; failed: {", ".join(failed)}' if failed else ''))
    if any(s in ('RUNNING', 'RUNNING?', 'STALLED?') for s in states.values()):
        return 'RUNNING', 'training in progress'
    if any(s == 'QUEUED' for s in states.values()):
        return 'QUEUED', 'waiting for a free GPU'
    return 'IDLE', 'no run is active and the experiment is not marked finished (scheduler stopped?)'


def run_checks(D: dict) -> list[tuple[str, str, str]]:
    """(area, PASS|WARN|FAIL, detail) -- every verdict states its evidence."""
    out: list[tuple[str, str, str]] = []
    for s in (D['pre'].get('stages') or []):
        v = {'pass': 'PASS', 'warn': 'WARN', 'fail': 'FAIL', 'running': 'WARN'}.get(s.get('status'), 'WARN')
        out.append((f'preflight: {s.get("name")}', v, s.get('detail') or s.get('status', '')))
    audit = D['pre'].get('audit') or {}
    if audit:
        issues = audit.get('issues') or []
        out.append(('data audit', 'WARN' if issues else 'PASS', '; '.join(issues[:3]) if issues else 'no issue flagged'))
    for n, R in D['runs'].items():
        if not R['exists']:
            continue
        s, js = R['status'], job_state(R)
        if js == 'FAILED':
            out.append((f'run {n}', 'FAIL', f'{s.get("reason") or R["job"].get("reason") or "failed"}'))
            continue
        warns = []
        if (s.get('nonfinite') or 0) > 0:
            warns.append(f'{s["nonfinite"]} skipped non-finite steps')
        if int(R['job'].get('attempts', 1) or 1) > 1:
            warns.append(f'{R["job"]["attempts"]} launch attempts')
        if js in ('STALLED?', 'RUNNING?'):
            warns.append(f'state {js}')
        thermal = [e for e in R['events'] if e.get('kind') == 'warning' and ('temperature' in e.get('text', '') or 'thermal' in e.get('text', ''))]
        if thermal:
            warns.append(f'{len(thermal)} thermal warnings')
        gap = ((R['rows'][-1].get('generalisation_gap') or {}).get('nyu') or {}).get('ratio') if R['rows'] else None
        if num(gap) and gap > 2.0:
            warns.append(f'NYU val/train gap x{gap:.1f}')
        if js == 'STOPPED' and not str(s.get('reason', '')).startswith('budget'):
            warns.append(f'stopped: {s.get("reason")}')
        out.append((f'run {n}', 'WARN' if warns else 'PASS', '; '.join(warns) or f'{js.lower()}, step {s.get("step")}'))
        if js == 'FINISHED' or R['best_json']:
            out.append((f'official evaluation {n}', 'PASS' if R['official'] else 'WARN',
                        'official_eval.json present' if R['official'] else 'best checkpoint exists but no official evaluation recorded'))
    if not out:
        out.append(('report', 'WARN', 'no preflight or run data found yet'))
    return out


def worst(checks) -> str:
    return max((c[1] for c in checks), key=lambda v: VERDICT_ORDER[v], default='WARN')


# ----------------------------------------------------------------------------
# A. Overall status
# ----------------------------------------------------------------------------

def sec_status(D: dict) -> list[str]:
    st = D['st']
    status, why = overall_status(D)
    checks = run_checks(D)
    L = ['## A. Overall status', '']
    created = st.get('committed_epoch')
    end = None
    if st.get('finished') and st.get('finished_time'):
        try:
            end = time.mktime(time.strptime(st['finished_time'], '%Y-%m-%d %H:%M:%S'))
        except ValueError:
            end = None
    elapsed = ((end or D['now']) - created) / 3600 if num(created) else None
    L += [f'**Status: {status}** -- {why}', '', f'**Verdict: {worst(checks)}**', '']
    rows = [['Report generated', f'{Pr.now()} (trigger: {D["trigger"]})', MEAS],
            ['Experiment committed', st.get('created') or '-', MEAS if st.get('created') else NA],
            ['Elapsed since commit', hours(elapsed) + (' (to completion)' if end else ' (to now)'),
             CALC if elapsed is not None else NA],
            ['Budget / deadline', (f'{st.get("budget_hours")} h' + (f' + {st["authorized_extra_hours"]} h authorised'
                                   if st.get('authorized_extra_hours') else '') + ', deadline '
                                   + time.strftime('%Y-%m-%d %H:%M', time.localtime(float(st['deadline_epoch']))))
             if st.get('deadline_epoch') else '-', MEAS if st.get('deadline_epoch') else NA],
            ['Preflight duration', f'{st.get("preflight_minutes")} min' if st.get('preflight_minutes') is not None else '-',
             MEAS if st.get('preflight_minutes') is not None else NA],
            ['Completion reason', completion_reason(D), MEAS]]
    g = D['git']
    rows.append(['Repository commit (at report time)',
                 f'{g["commit"][:12]} on {g.get("branch")}, {g["dirty_files"]} modified/untracked file(s): {g.get("subject")}'
                 if g else 'git unavailable', MEAS if g else NA])
    cv = sorted({R['cfg'].get('code_version') for R in D['runs'].values() if R['cfg'].get('code_version')})
    rows.append(['Code / model-config version', f'code {CODE_VERSION} (now); runs recorded: {", ".join(cv) or "none"}', MEAS])
    commits = sorted({R['cfg'].get('git_commit') for R in D['runs'].values() if R['cfg'].get('git_commit')})
    rows.append(['Commit the runs trained with', ', '.join(c[:12] for c in commits) if commits else
                 'not recorded by runs started before the report upgrade', MEAS if commits else NA])
    L += md_table(['Item', 'Value', 'Kind'], rows)
    act = []
    for n, R in D['runs'].items():
        if not R['exists'] and not R['job']:
            continue
        s, j = R['status'], R['job']
        gpu = j.get('gpu') if j.get('gpu') is not None else (s.get('gpu') or {}).get('physical')
        act.append([n, job_state(R), f'GPU {gpu}' if gpu is not None else '-',
                    f'{s.get("step", "-")}/{s.get("total_steps", "-")}', s.get('elapsed_h', '-'),
                    f'{R["heartbeat_age"]:.0f} s' if R['heartbeat_age'] is not None else '-', R['kind']])
    L += ['**Runs and assigned physical GPUs** ' + MEAS, ''] + md_table(
        ['run', 'state', 'GPU', 'step', 'elapsed h', 'heartbeat age', 'kind'], act, 'no run directories yet')
    evs = [j for j in (st.get('jobs') or {}).values() if j.get('kind') == 'eval']
    if evs:
        L += ['Official-split evaluation jobs: ' + ', '.join(f'{j.get("of")}: {j.get("status")}' for j in evs), '']
    probs = []
    for n, R in D['runs'].items():
        js = job_state(R)
        if js == 'FAILED':
            probs.append(f'**FAILED** {n}: {R["status"].get("reason") or R["job"].get("reason")}')
        elif js not in ('FINISHED',) and st.get('finished'):
            probs.append(f'unfinished at completion: {n} ({js}: {R["status"].get("reason") or R["job"].get("reason") or ""})')
        for w in (R['status'].get('warnings') or [])[-4:]:
            probs.append(f'warning in {n}: {w}')
        nerr = sum(1 for e in R['events'] if e.get('kind') == 'error')
        if nerr:
            probs.append(f'{nerr} error event(s) in {n} (section I)')
    sup_err = [ln for ln in D['queue_log'] if 'error' in ln.lower() or 'failed' in ln.lower()][-4:]
    probs += [f'scheduler log: {ln}' for ln in sup_err]
    if D.get('failure'):
        probs.append(f'last recorded failure: {D["failure"].get("where")} -- {D["failure"].get("message")} (section I)')
    L += ['**Crashes, errors, warnings, unfinished work** ' + MEAS, ''] + ([f'- {p}' for p in probs] or ['- none recorded']) + ['']
    L += ['**PASS / WARN / FAIL summary** (each verdict names its evidence)', ''] + md_table(
        ['area', 'verdict', 'evidence'], [[a, f'**{v}**', d] for a, v, d in checks])
    return L


def completion_reason(D: dict) -> str:
    st = D['st']
    if not st.get('jobs'):
        return 'not applicable (no experiment committed)'
    if st.get('finished'):
        return 'all experiments settled (finished / stopped by budget / failed); final report'
    reasons = [f'{n}: {R["status"].get("reason") or R["job"].get("reason")}' for n, R in D['runs'].items()
               if R['status'].get('reason') or R['job'].get('reason')]
    return 'not completed; ' + ('; '.join(reasons[:4]) if reasons else 'in progress')


# ----------------------------------------------------------------------------
# B. Environment and preflight
# ----------------------------------------------------------------------------

def sec_preflight(D: dict) -> list[str]:
    P, pre = D['P'], D['pre']
    L = ['## B. Environment and preflight', '']
    if not D['pre_dir']:
        return L + ['No preflight directory found: ' + NA, '']
    L += [f'Preflight artefacts: `{D["pre_dir"]}`', '']
    probe = pre.get('probe') or {}
    inv = Pr.nvidia_inventory()
    rows = [['Python', probe.get('python', '-'), MEAS if probe else NA],
            ['PyTorch / CUDA', f'{probe.get("torch", "-")} / CUDA {probe.get("cuda", "-")}' if probe else '-', MEAS if probe else NA],
            ['timm', probe.get('timm', '-'), MEAS if probe else NA],
            ['bf16 supported', probe.get('bf16', '-'), MEAS if probe else NA],
            ['DINOv2-L offline load', (f'{probe.get("dinov2_params", 0):,} parameters, finite={probe.get("dinov2_ok")}'
                                       if probe.get('dinov2_params') else probe.get('timm_error', '-')), MEAS if probe else NA]]
    for d in probe.get('devices', []):
        rows.append([f'GPU {d["index"]} (torch)', f'{d["name"]}, {d["total_gib"]:.1f} GiB total VRAM, cc {d.get("cc")}, uuid {d.get("uuid")}', MEAS])
    for g in inv:
        used, total = g.get('mem_used_mib'), g.get('mem_total_mib')
        free = (total - used) / 1024 if num(total) and num(used) else None
        rows.append([f'GPU {g.get("index")} (nvidia-smi, now)', f'{f(g.get("util"), 0)}% util, {f(used, 0)}/{f(total, 0)} MiB used, '
                     f'{f(free, 1)} GiB available VRAM, {f(g.get("temp"), 0)} C, {f(g.get("power"), 0)} W, SM {f(g.get("sm_mhz"), 0)} MHz',
                     MEAS + ' (at report time)'])
    if not inv:
        rows.append(['nvidia-smi now', 'no GPU inventory (no driver on this machine, e.g. the Mac)', NA])
    L += md_table(['Item', 'Value', 'Kind'], rows)
    # stages
    L += ['**Preflight stages** (stage, status, exact command, log)', '']
    L += md_table(['stage', 'status', 'detail', 'command', 'log'],
                  [[s.get('name'), s.get('status', '').upper(), (s.get('detail') or '')[:160], f'`{s.get("command")}`' if s.get('command') else '-',
                    f'`{s["log"]}`' if s.get('log') else '-'] for s in pre.get('stages', [])],
                  'no stage records (this preflight predates stage logging; see the checks above)')
    # tests
    unit = parse_unittest(pre['unit']['text']) if pre.get('unit', {}).get('text') else None
    trows = []
    if unit and unit['ran'] is not None:
        trows.append(['unit tests (CPU)', unit['ran'], unit['ran'] - unit['failures'] - unit['errors'] - unit['skipped'], unit['failures'] + unit['errors'], unit['skipped'], MEAS])
    elif unit is not None:
        trows.append(['unit tests (CPU)', '-', '-', '-', '-', NA + ' (no summary line in the log)'])
    fails = list(unit['failing']) if unit else []
    for k, text in sorted((pre.get('gpu_tests') or {}).items()):
        u = parse_unittest(text)
        if u['ran'] is not None:
            trows.append([f'CUDA tests ({k})', u['ran'], u['ran'] - u['failures'] - u['errors'] - u['skipped'], u['failures'] + u['errors'], u['skipped'], MEAS])
        fails += [f'[{k}] {x}' for x in u['failing']]
    L += ['**Test counts**', ''] + md_table(['suite', 'ran', 'passed', 'failed', 'skipped', 'kind'], trows, 'no test logs ' + NA)
    if fails:
        L += ['**Failing tests (complete assertion / traceback)**', ''] + code_block(('\n\n'.join(fails)).splitlines()[:MAX_TB_LINES])
    # bench / memory
    brow = []
    for key, b in sorted((pre.get('bench') or {}).items()):
        for arch, r in ((b or {}).get('archs') or {}).items():
            chk, sel = r.get('checks') or {}, r.get('selected') or {}
            brow.append([key, arch, f'{(chk.get("parameters") or {}).get("total", 0):,}', chk.get('ok'),
                         f'{sel.get("micro")}x{sel.get("accum")}' + (' ckpt' if sel.get('grad_ckpt') else '') if sel else '-',
                         f(sel.get('img_s'), 1), f(sel.get('peak_reserved_gib'), 1), f(r.get('eval_s_per_image'), 3),
                         (r.get('error') or '')[:80]])
    L += ['**Full-size GPU checks and benchmark** ' + MEAS, ''] + md_table(
        ['gpu', 'arch', 'parameters', 'checks ok', 'micro x accum', 'train img/s', 'peak reserved GiB', 'eval s/img', 'error'], brow,
        'no benchmark ' + NA)
    ld = pre.get('loader') or {}
    if ld.get('workers'):
        L += ['DataLoader img/s by worker count: ' + ', '.join(f'{k}: {v:.0f}' for k, v in ld['workers'].items()) + f' {MEAS}', '']
    # GPU health during training
    hrow = []
    for n, R in D['runs'].items():
        g = [m.get('gpu') for m in R['metrics'] if isinstance(m.get('gpu'), dict)]
        if not g:
            continue
        temps = [x.get('temp') for x in g]
        thr = sum(1 for x in g if x.get('thermal_throttle'))
        hrow.append([n, f(mean([x.get('util') for x in g]), 0), f(max([t for t in temps if num(t)] or [None]), 0),
                     f(mean([x.get('power_w') for x in g]), 0), f(mean([x.get('sm_mhz') for x in g]), 0),
                     f(max([m.get('reserved_gib') for m in R['metrics'] if num(m.get('reserved_gib'))] or [None]), 1),
                     f'{thr}/{len(g)}'])
    L += ['**GPU health while training** (nvidia-smi samples logged about once a minute)', ''] + md_table(
        ['run', 'mean util %', 'max temp C', 'mean power W', 'mean SM MHz', 'peak reserved GiB', 'throttled samples'], hrow,
        'no GPU samples recorded ' + NA)
    L += ['Dataset readiness and storage: section C. Disk free under the runs directory: '
          f'{Pr.disk_free_gib(P.runs):.0f} GiB {MEAS} (at report time).' if P.runs.exists() else 'Runs directory missing.', '']
    # failure in preflight
    fl = D.get('failure')
    if fl and fl.get('where', '').startswith('preflight'):
        L += [f'**Preflight failure: {fl.get("where")}** -- details in section I.', '']
    return L


# ----------------------------------------------------------------------------
# C. Dataset audit
# ----------------------------------------------------------------------------

def sampling_shares(weights: dict, info: dict) -> dict:
    """Expected share of training draws per dataset (and per domain inside mixed datasets).
    The sampler picks dataset d with probability w_d / sum(w) over the READY datasets, then (domain_balance) a
    domain uniformly, then a row uniformly inside it. [calculated]"""
    ready = {k: w for k, w in weights.items() if isinstance(info.get(k), dict)}
    tot = sum(ready.values()) or 1.0
    out = {}
    for k, w in ready.items():
        doms = (info[k].get('train_by_domain') or {})
        out[k] = {'share': w / tot, 'domains': {d: (w / tot) / len(doms) for d in doms} if len(doms) > 1 else {}}
    return out


def sec_data(D: dict) -> list[str]:
    P = D['P']
    audit = D['pre'].get('audit') or {}
    caches = audit.get('caches') or {}
    L = ['## C. Dataset audit', '']
    if not audit:
        L += ['No data_audit.json found: ' + NA + '. Cache readiness is shown from the file system below.', '']
    root = P.data
    rows = []
    for ds, label, splits in DATASETS:
        src = root / 'sources' / ds
        try:
            raw = 'present' if src.is_dir() and any(src.iterdir()) else 'absent'
        except OSError:
            raw = 'unreadable'
        if ds == 'nyu' and raw == 'absent':
            raw = 'absent in sources/ (legacy roots / an archive may exist; the prepared cache is what training uses)'
        for sp in splits:
            c = caches.get(f'{ds}/{sp}')
            live_ready = (root / ds / sp / 'COMPLETE').is_file()
            if c is None:
                rows.append([label, sp, raw, 'yes (file system)' if live_ready else 'no', '-', '-', '-', '-', '-', '-', '-', NA if not live_ready else NA + ' (not in audit)'])
                continue
            if not c.get('ready'):
                rows.append([label, sp, raw, f'NOT READY: {c.get("why")}', '-', '-', '-', '-', '-', '-', '-', MEAS])
                continue
            vf = c.get('mean_valid_fraction')
            rng = c.get('range_m') or []
            sd = c.get('sampled_depth_m') or {}
            rows.append([label, sp + (' (official)' if c.get('official_eval') else ''), raw, 'yes', c.get('count'),
                         'x'.join(str(x) for x in c.get('hw') or []), c.get('depth_units') or 'metres (cache stores m)',
                         f'{rng[0]:g}-{rng[1]:g} m' if len(rng) == 2 else '-',
                         f'{100 * (1 - vf):.1f}%' if num(vf) else NA,
                         (f'fx={c["intrinsics_at_cache"][0]}, {c.get("intrinsics_quality")}' if c.get('intrinsics_at_cache') else 'none (camera-aware models refuse it)'),
                         f'p1 {sd["p1"]:.2f} / med {sd["median"]:.2f} / p99 {sd["p99"]:.1f} m' if sd else '-'])
    L += ['**Source availability, prepared caches, resolution, units, range** ' + MEAS + ' (invalid fraction = 1 - mean valid fraction ' + CALC + ')', '']
    L += md_table(['dataset', 'split', 'raw source', 'prepared cache', 'images', 'H x W', 'depth units', 'usable range', 'invalid depth', 'intrinsics (cache px)', 'sampled depth'],
                  [r[:11] for r in rows])
    hs = [r for r in rows if r[0] in ('Hypersim', 'Virtual KITTI 2') and r[1] == 'train']
    for r in hs:
        L.append(f'- {r[0]}: prepared train cache {"READY" if str(r[3]).startswith("yes") else "not ready"}. These datasets are never downloaded automatically.')
    L.append('')
    # splits
    cfg = next((R['cfg'] for R in D['runs'].values() if R['cfg'].get('data')), {})
    info = ((cfg.get('data') or {}).get('splits')) or audit.get('training_splits') or {}
    weights = (cfg.get('data') or {}).get('weights') or {}
    srows = []
    for ds, v in info.items():
        if not isinstance(v, dict):
            srows.append([ds, '-', '-', f'**{v}**', '-'])
            continue
        gb = v.get('guard_band') or {}
        srows.append([ds, f'{v.get("train")} ({json.dumps(v.get("train_by_domain"))})', json.dumps(v.get('val')), v.get('val_source'),
                      f'{gb.get("removed")} NYU frames removed (guard {gb.get("guard")})' if gb else '-'])
    L += ['**Train / validation / test split identities** ' + MEAS, '',
          'Training and internal validation come from the SAME cache with scene-disjoint holdouts (hashed scene names, seed '
          f'{SHARED["seed"]}); official test splits (NYU test, DIODE val, Hypersim test) are never used for training or selection.', '']
    L += md_table(['dataset', 'train images used', 'internal validation images', 'validation source', 'guard band'], srows,
                  'no split information recorded ' + NA)
    L += ['Official held-out evaluation sets: NYU test, DIODE indoor val, DIODE outdoor val (section F).', '']
    vs = [s for s in info.values() if isinstance(s, dict) and s.get('val_scenes')]
    if vs:
        L += ['Held-out validation scenes (first 50 per dataset, ' + MEAS + '): ' + '; '.join(
            f'{ds}: {", ".join(v["val_scenes"][:6])}{"..." if len(v["val_scenes"]) > 6 else ""}' for ds, v in info.items()
            if isinstance(v, dict) and v.get('val_scenes')), '']
    iss = audit.get('issues') or []
    L += ['**Scene overlap / leakage warnings** ' + MEAS, ''] + ([f'- WARNING: {i}' for i in iss] or ['- none flagged by the audit (scene names of train vs official splits; NYU has no scene names, see the guard band)']) + ['']
    for n in audit.get('notes') or []:
        L.append(f'- note: {n}')
    L.append('')
    # sampling
    sh = sampling_shares(weights, info) if weights and info else {}
    total_imgs = None
    for R in D['runs'].values():
        p = (R['cfg'].get('plan') or {}).get('total_steps')
        gb = (R['cfg'].get('shared') or {}).get('global_batch')
        if p and gb:
            total_imgs = p * gb
            break
    srows = []
    for k, v in sh.items():
        n_train = (info.get(k) or {}).get('train')
        rep = total_imgs * v['share'] / n_train if total_imgs and n_train else None
        srows.append([k, weights.get(k), f'{100 * v["share"]:.1f}%', ', '.join(f'{d}: {100 * s:.1f}%' for d, s in v['domains'].items()) or '-', n_train,
                      f'{rep:.1f}x' if rep else '-'])
    L += ['**Effective training sampling** ' + CALC + ': share = weight / sum of weights of the datasets whose train cache was READY; domain '
          'balancing splits a mixed dataset equally between its domains; repeats = steps x global batch x share / train images.', '']
    L += md_table(['dataset', 'weight', 'draw share', 'per domain', 'train images', 'expected repeats per image'], srows,
                  'needs a run config.json with data info ' + NA)
    missing = [ds for ds in (weights or {}) if ds not in sh]
    if missing:
        L += [f'- **Datasets requested but NOT used (cache not ready, silently skipped by the loader): {", ".join(missing)}**', '']
    # augmentation
    sharedcfg = next((R['cfg'].get('shared') for R in D['runs'].values() if R['cfg'].get('shared')), None)
    if sharedcfg:
        zoom = next((R['cfg'].get('zoom_mode') for R in D['runs'].values() if R['cfg'].get('zoom_mode')), 'camera')
        L += ['**Augmentation and camera policy** ' + MEAS, '',
              f'- crop {sharedcfg.get("crop")}; random crop + horizontal flip (intrinsics updated exactly); GPU colour jitter (brightness/contrast/saturation x0.8-1.2, gamma 0.9-1.1)',
              f'- zoom: log-uniform s in [max(1 - {sharedcfg.get("scale_aug")}, crop/image), 1 + {sharedcfg.get("scale_aug")}] with probability {sharedcfg.get("scale_aug_prob")}; '
              f'convention **{zoom}** ({"physical camera zoom: K scales, ground-truth Z unchanged" if zoom == "camera" else "scene-scale relabel: depth / s, focal kept (ABLATION)"})',
              f'- camera dropout {sharedcfg.get("camera_dropout")} (camera-aware models only); NYU guard band {sharedcfg.get("nyu_guard")}',
              '- intrinsics: NYU / DIODE calibrated, Virtual KITTI 2 exact, Hypersim nominal (per-scene tilt-shift not modelled) [from `camera.py`]', '']
    L += ['Per-split camera-intrinsics availability is in the table above (column "intrinsics").', '']
    return L


# ----------------------------------------------------------------------------
# D. Model architecture
# ----------------------------------------------------------------------------

BACKBONE_TEXT = {'large': 'DINOv2-L (timm `vit_large_patch14_dinov2.lvd142m`, 24 blocks, taps 5/12/18/24 + class token)',
                 'base': 'DINOv2-B (timm lvd142m)', 'small': 'DINOv2-S (timm lvd142m)', 'giant': 'DINOv2-g (timm lvd142m)',
                 'test_tiny': 'random 4-block test ViT'}


def arch_description(mc: dict) -> list[list[str]]:
    rows = [['decoder', f'DPT-style fusion (width {mc.get("width")}) of 4 ViT taps -> {mc.get("context_layers")} self-attention layers at stride 14 -> stride-2 features ({mc.get("fine_ch")} ch)'],
            ['depth head', '2 conv layers on stride-2 features -> u(x) (float32 output layer)'],
            ['refinement', ('convex x2 upsampling (RAFT) + ' if mc.get('convex_upsample') else 'bilinear x2 + ')
             + f'bounded residual |rho| <= {mc.get("refine_max")} (hidden {mc.get("refine_hidden")})'
             + ('; **learned edge-adaptive residual gate ON**' if mc.get('refine_edge_gate') else '; no residual gate')]]
    rows.append(['scale component', f'camera-aware scale transformer ({mc.get("scale_tokens")} tokens, {mc.get("scale_layers")} layers; local scale '
                 f'{"on" if mc.get("local_scale") else "off"}; focal prior {"on" if mc.get("focal_prior") else "off"})' if mc.get('scale_branch') else 'none (depth scale is learned implicitly by the head)'])
    rows.append(['geometry component', f'{mc.get("surface_tokens")} plane tokens, {mc.get("surface_layers")} layers, gated fusion with the freeform depth' if mc.get('surface_branch') else 'none'])
    out = {'direct': 'log z = R(log z0 + u)', 'scale': 'log z = R(r + g + s)', 'geometry': 'log z = R((1-w)(r+g+s) + w log z_surface)'}[mc.get('arch', 'direct')]
    rows.append(['output representation', f'metric optical-axis log-depth, depth = exp(log z) metres; {out}; R = refinement'])
    return rows


def sec_arch(D: dict) -> list[str]:
    L = ['## D. Model architecture', '']
    seen = {}
    for e in EXPERIMENTS:
        R = D['runs'].get(e.name)
        mc = (R['cfg'].get('model_config') if R else None)
        src = MEAS + ' (config.json)' if mc else '[from code defaults; no run config yet]'
        mc = mc or preset(e.arch).to_dict()
        seen[e.name] = (e, R, mc)
        L += [f'### {e.title}', '', f'Config source: {src}', '']
        rows = [['backbone', BACKBONE_TEXT.get(mc.get('backbone'), mc.get('backbone'))],
                ['pretrained weights', f'{"cached timm lvd142m weights, loaded offline (no download)" if mc.get("pretrained") else "random / loaded from a checkpoint"}'
                 '; third-party depth networks are not used']]
        rows += arch_description(mc)
        L += md_table(['component', 'description'], rows)
        par = (R['cfg'].get('parameters') if R else None) or find_bench_params(D, e.arch)
        if par:
            rows = [[k, f'{v:,}'] for k, v in par.items() if k not in ('trainable',)]
            L += ['Parameters by component ' + MEAS + (' (from run config)' if R and R['cfg'].get('parameters') else ' (from the preflight benchmark)'),
                  '', *md_table(['component', 'parameters'], rows)]
            new = par.get('new')
            ev = [x for x in (R['events'] if R else []) if 'trainable ViT blocks' in x.get('text', '')]
            tr = [f'stage 2: {new:,} (new layers only; backbone frozen)' if new else None]
            for x in ev[-4:]:
                m = re.search(r'step (\d+): trainable ViT blocks (\S+) -> (\S+) \(([\d,]+) parameters\)', x['text'])
                if m and new:
                    tr.append(f'from step {m.group(1)}: top {m.group(3)} ViT blocks trainable -> {int(m.group(4).replace(",", "")) + new:,} trainable (ViT part {m.group(4)}) ' + MEAS)
            L += ['Trainable vs frozen: ' + '; '.join(t for t in tr if t) + '. "trainable" in config.json is counted before the freeze schedule is applied, so it is not used.', '']
        else:
            L += ['Parameter counts: ' + NA, '']
        lat = latency_rows(D, e.name)
        L += ['Inference latency / memory: ' + (lat if lat else NA + ' (no official evaluation or benchmark recorded)'), '']
    # exact differences
    L += ['### Exact differences between experiments ' + CALC + ' (diff of the recorded configs)', '']
    base = next((v for v in seen.values() if v[1] and v[1]['cfg']), None)
    for key, label in (('model_config', 'model'), ('loss_config', 'loss'), ('shared', 'shared settings')):
        diffs = []
        names = [(e.title, (R['cfg'] if R else {}).get(key) or (mc if key == 'model_config' and not (R and R['cfg']) else None))
                 for e, R, mc in seen.values() if (R and R['cfg'].get(key)) or key == 'model_config']
        keys = sorted({k for _, c in names if c for k in c})
        for k in keys:
            vals = [(t, c.get(k) if c else None) for t, c in names]
            if len({json.dumps(v, sort_keys=True, default=str) for _, v in vals}) > 1:
                diffs.append([k] + [str(v) for _, v in vals])
        L += [f'**{label}**', ''] + md_table(['key'] + [t for t, _ in names], diffs, 'identical in all three experiments' if base else NA)
    for n, R in D['runs'].items():
        if R['kind'] == 'ablation':
            mc = R['cfg'].get('model_config') or {}
            L += [f'### Additional experiment `{n}` ({R["title"]})', ''] + md_table(['component', 'description'], arch_description(mc))
            L += [f'Additional run `{n}`: {R["title"]}; tag {R["cfg"].get("tag")}; init from {R["cfg"].get("init_from")}; model-config keys that differ from its baseline are listed in its config.json `matched_check`.', '']
    return L


def find_bench_params(D: dict, arch: str) -> dict | None:
    for b in (D['pre'].get('bench') or {}).values():
        r = ((b or {}).get('archs') or {}).get(arch) or {}
        p = (r.get('checks') or {}).get('parameters')
        if p:
            return p
    return None


def latency_rows(D: dict, name: str) -> str:
    R = D['runs'].get(name)
    parts = []
    if R and R['official']:
        for sp, v in (R['official'].get('splits') or {}).items():
            if isinstance(v, dict) and v.get('latency_ms_median') is not None:
                parts.append(f'{sp}: {v["latency_ms_median"]:.1f} ms median, peak {f(v.get("peak_inference_gib"), 2)} GiB')
    arch = (R or {}).get('arch') or next((e.arch for e in EXPERIMENTS if e.name == name), None)
    for b in (D['pre'].get('bench') or {}).values():
        r = ((b or {}).get('archs') or {}).get(arch) or {}
        if r.get('eval_s_per_image'):
            parts.append(f'preflight benchmark (random 384x512 image, bf16): {1000 * r["eval_s_per_image"]:.0f} ms/image')
    return ('; '.join(parts) + f' {MEAS}') if parts else ''


# ----------------------------------------------------------------------------
# E. Training health
# ----------------------------------------------------------------------------

def window(rows: list[dict], key: str, first: bool, n: int = 8):
    xs = [r.get(key) for r in (rows[:n] if first else rows[-n:]) if num(r.get(key))]
    return mean(xs)


def loss_keys(metrics: list[dict]) -> list[str]:
    keys = []
    for m in metrics[-5:] + metrics[:2]:
        for k, v in m.items():
            if k not in LOSS_META and num(v) and k not in keys:
                keys.append(k)
    order = ['total', 'metric', 'silog', 'grad', 'edge', 'coarse', 'scale', 'rel', 'local', 'camera', 'surface', 'gate', 'balance', 'repel', 'uncertainty']
    return sorted(keys, key=lambda k: (k.startswith('diag_'), order.index(k) if k in order else 99, k))


def sec_training(D: dict) -> list[str]:
    L = ['## E. Training health', '']
    any_run = False
    for n, R in D['runs'].items():
        if not R['exists']:
            continue
        any_run = True
        s, cfg, M = R['status'], R['cfg'], R['metrics']
        sh = cfg.get('shared') or {}
        plan = cfg.get('plan') or {}
        args = cfg.get('args') or {}
        L += [f'### {R["title"]} (`{n}`, {job_state(R)})', '']
        rows = [['step / planned', f'{s.get("step", "-")} / {s.get("total_steps") or plan.get("total_steps", "-")}', MEAS],
                ['stage', f'{s.get("stage", "-")} (frozen backbone = 2, fine-tuning = 3); trainable ViT blocks {s.get("blocks", "-")}', MEAS],
                ['elapsed training time', hours(s.get('elapsed_h')), MEAS],
                ['optimizer', f'AdamW (betas 0.9/0.999, fused on CUDA); new-layer LR {sh.get("lr")}, backbone LR {sh.get("lr_backbone")} x {sh.get("llrd")}^depth, weight decay {sh.get("weight_decay")}',
                 MEAS if sh else NA],
                ['LR schedule', f'warmup {sh.get("warmup")} then cosine to {sh.get("lr_floor")}; stage 3 warmup {sh.get("stage3_warmup")}, x{sh.get("stage3_lr_scale")} on new layers; gradual unfreezing {sh.get("unfreeze")}; now lr_new x{f(s.get("lr_new"), 4)}, lr_bb x{f(s.get("lr_bb"), 4)}',
                 MEAS if sh else NA],
                ['batch size', f'global {sh.get("global_batch")} = micro {s.get("micro_batch")} x accum {s.get("accum")}', MEAS if sh else NA],
                ['EMA / clipping', f'EMA {sh.get("ema")} (validated and selected); gradient clip {sh.get("clip")}', MEAS if sh else NA]]
        L += md_table(['item', 'value', 'kind'], rows)
        if M:
            imgs = [m.get('img_s') for m in M]
            steps_s = [m.get('step_s') for m in M]
            pk = [m.get('peak_gib') for m in M if num(m.get('peak_gib'))]
            rs = [m.get('reserved_gib') for m in M if num(m.get('reserved_gib'))]
            exp = args.get('expected_img_s')
            L += [f'**Throughput** {MEAS}: median {f(med(imgs), 2)} img/s (p10 {f(pctile(imgs, .1), 2)}, p90 {f(pctile(imgs, .9), 2)}), median step {f(med(steps_s), 3)} s, '
                  f'peak allocated {f(max(pk) if pk else None, 2)} GiB, peak reserved {f(max(rs) if rs else None, 2)} GiB'
                  + (f'; benchmark expected {exp} img/s -> {100 * med(imgs) / exp:.0f}% of it {CALC}' if num(exp) and exp and med(imgs) else ''), '']
            keys = loss_keys(M)
            lrows = []
            for k in keys:
                if k.startswith('diag_'):
                    continue
                a, b = window(M, k, True), window(M, k, False)
                mn = min([m[k] for m in M if num(m.get(k))] or [None])
                lrows.append([k, f(a), f(b), f(mn), pct(b, a) if k == 'total' or True else '-'])
            L += ['**Loss components** ' + MEAS + ' (mean of the first / last 8 logged windows of 25 steps; change ' + CALC + '; the factorised-model terms exist only for those architectures)', '']
            L += md_table(['term', 'first windows', 'last windows', 'minimum', 'change'], lrows)
            drows = [[k, f(window(M, k, True)), f(window(M, k, False))] for k in keys if k.startswith('diag_')]
            if drows:
                L += ['Diagnostics logged with the losses (not optimised): ', ''] + md_table(['diagnostic', 'first', 'last'], drows)
            gn = [m.get('grad_norm') for m in M]
            clip = sh.get('clip')
            cl = [m.get('clipped') for m in M if num(m.get('clipped'))]
            if cl:
                clipinfo = f'clipped fraction of logged steps: {f(mean(cl), 3)} {MEAS}'
            elif clip and gn:
                over = sum(1 for g in gn if num(g) and g > clip) / max(1, len([g for g in gn if num(g)]))
                clipinfo = (f'clipping frequency {NA} for this run (not logged); fraction of 25-step windows whose MEAN pre-clip grad norm > {clip}: '
                            f'{over:.2f} {CALC} (a lower bound of the per-step clip frequency)')
            else:
                clipinfo = 'clipping ' + NA
            L += [f'**Gradients** {MEAS}: pre-clip norm median {f(med(gn), 3)}, p95 {f(pctile(gn, .95), 3)}, max {f(max([g for g in gn if num(g)] or [None]), 3)}; {clipinfo}', '']
            comp = [m.get('gn') for m in M if isinstance(m.get('gn'), dict)]
            if comp:
                names = sorted({k for c in comp for k in c})
                L += ['Per-component pre-clip gradient norm (median over logged steps) ' + MEAS, ''] + md_table(
                    ['component', 'median', 'last', 'max'], [[k, f(med([c.get(k) for c in comp]), 4), f(comp[-1].get(k), 4),
                                                              f(max([c.get(k) for c in comp if num(c.get(k))] or [None]), 4)] for k in names])
            else:
                L += ['Per-component gradient norms: ' + NA + ' for this run (added to the trainer afterwards; new runs record them).', '']
        else:
            L += ['No metrics rows recorded yet: ' + NA, '']
        nf = s.get('nonfinite')
        L += [f'**Numerics** {MEAS}: non-finite / skipped optimizer steps {nf if nf is not None else NA}; launch attempts {R["job"].get("attempts", "-")}.', '']
        # gap
        if R['rows']:
            last = R['rows'][-1]
            gaps = last.get('generalisation_gap') or {}
            L += ['**Training vs validation (AbsRel on a fixed un-augmented training probe vs held-out validation)** ' + MEAS + '; ratio ' + CALC, ''] + md_table(
                ['dataset', 'train probe', 'validation', 'ratio'], [[k, f(v.get('train_abs_rel')), f(v.get('val_abs_rel')), f(v.get('ratio'), 2)] for k, v in gaps.items()],
                'no probe recorded ' + NA)
        # checkpoints
        ck = R['dir'] / 'checkpoints'
        crow = []
        for tag in ('best_infer', 'latest', 'final'):
            p = ck / f'{tag}.pt'
            js = Pr.read_json(ck / f'{tag}.json', {}) or {}
            if p.exists():
                try:
                    stt = p.stat()
                    crow.append([tag, f'`{p}`', gib(stt.st_size), time.strftime('%Y-%m-%d %H:%M', time.localtime(stt.st_mtime)), js.get('step', '-')])
                except OSError:
                    pass
        L += ['**Checkpoints** ' + MEAS + f'; best is selected by {sh.get("select", "geomean")} AbsRel of the EMA weights over the internal validation sets (lower is better)', '']
        L += md_table(['checkpoint', 'path', 'size', 'written', 'step'], crow, 'no checkpoints on disk')
        b = R['best_json'] or as_dict(s.get('best'))
        if b:
            L += [f'Best so far: step {b.get("step")}, geomean AbsRel {f(b.get("score"))}, core {f(b.get("score_core"))} {MEAS}', '']
        # saturation
        flags = saturation_flags(R)
        L += ['**Saturation, inactive branches, near-zero gradients**', ''] + [f'- {x}' for x in flags] + ['']
        # milestones
        ms = R['rows']
        if len(ms) > MAX_MILESTONES:
            keep = {0, len(ms) - 1, ms.index(R['best_row'])} | {int(i * (len(ms) - 1) / (MAX_MILESTONES - 1)) for i in range(MAX_MILESTONES)}
            ms = [ms[i] for i in sorted(keep)]
        L += ['**Validation milestones** (internal validation, EMA weights) ' + MEAS, ''] + md_table(
            ['step', 'train h', 'reason', 'geomean', 'core'] + [f'{lab} AbsRel' for _, lab in SETS],
            [[r.get('step'), f(r.get('elapsed_h'), 2), r.get('reason') or '-', f(r.get('score')), f(r.get('score_core'))]
             + [f((r.get('splits', {}).get(k) or {}).get('abs_rel')) for k, _ in SETS] for r in ms], 'no validation yet')
    if not any_run:
        L += ['No run has started: ' + NA, '']
    return L


def saturation_flags(R: dict) -> list[str]:
    out = []
    rows, M = R['rows'], R['metrics']
    if rows:
        sp = rows[-1].get('splits', {})
        for key, label in SETS:
            m = sp.get(key) or {}
            if m.get('gate_mean') is not None and (m['gate_mean'] < 0.03 or m['gate_mean'] > 0.97):
                out.append(f'{label}: gate saturated (mean {m["gate_mean"]:.3f}) -- surface/freeform branch effectively unused or exclusive')
            if m.get('active_tokens') is not None and m['active_tokens'] <= 2:
                out.append(f'{label}: only {m["active_tokens"]:.1f} active surface tokens -- token collapse')
            if m.get('local_abs') is not None and m['local_abs'] < 1e-3:
                out.append(f'{label}: local scale |s| mean {m["local_abs"]:.5f} -- local branch inactive')
            if m.get('focal_sensitivity') is not None and m['focal_sensitivity'] < 0.1:
                out.append(f'{label}: focal sensitivity {m["focal_sensitivity"]:.2f} -- camera input has almost no effect')
    if M:
        last = M[-8:]
        for k in ('local', 'balance', 'repel', 'surface', 'gate', 'rel', 'scale'):
            v = [m.get(k) for m in last if num(m.get(k))]
            if v and max(v) < 1e-4:
                out.append(f'loss term `{k}` is ~0 ({max(v):.2e}) over the last windows -- term inactive or trivially satisfied')
        gn = [m.get('grad_norm') for m in M[-8:] if num(m.get('grad_norm'))]
        if gn and max(gn) < 1e-4:
            out.append(f'global gradient norm < 1e-4 ({max(gn):.1e}) -- near-zero gradients')
        gate = [m.get('diag_refine_gate_mean') for m in M[-8:] if num(m.get('diag_refine_gate_mean'))]
        if gate and (mean(gate) < 0.05 or mean(gate) > 1.95):
            out.append(f'refiner edge gate saturated (mean {mean(gate):.2f} of its (0, 2) range)')
    return [x + f' {MEAS}' for x in out] or ['none detected by the heuristics above (per-branch gradient evidence exists only for runs that logged `gn`)']


# ----------------------------------------------------------------------------
# F. Actual accuracy
# ----------------------------------------------------------------------------

def sec_accuracy(D: dict) -> list[str]:
    L = ['## F. Actual accuracy', '',
         'Two different protocols; they are never mixed. **Internal validation** = scene-disjoint holdouts of the training caches, EMA weights, '
         'used for checkpoint selection. **Official held-out** = NYU test, DIODE val indoor/outdoor after training, never used for selection.', '']
    L += ['### F1. Internal validation (best-scoring validation of each run; selection data, NOT a benchmark result)', '']
    for key, label in SETS:
        rows = []
        for n, R in D['runs'].items():
            r = R['best_row']
            m = ((r or {}).get('splits') or {}).get(key)
            if not m:
                continue
            raw, al = m.get('abs_rel'), m.get('aligned_abs_rel')
            bins = m.get('abs_rel_by_m') or {}
            rows.append([R['title'], r.get('step'), m.get('images'), f(raw), f(m.get('rmse'), 3), f(m.get('d1'), 3), f(al), f(raw / al if num(raw) and num(al) and al else None, 2),
                         f(m.get('scale_bias'), 3), f(m.get('scale_spread'), 3), f(m.get('scale_err'), 3), f(m.get('normal_err_deg'), 1), f(m.get('edge_abs_rel')),
                         ', '.join(f'{k}: {v:.3f}' for k, v in bins.items()) or NA])
        L += [f'**{label}**', ''] + md_table(
            ['run', 'step', 'images', 'AbsRel (raw)', 'RMSE m', 'd1', 'AbsRel median-aligned', 'raw / aligned', 'scale bias', 'scale spread (std log)', 'scale err |log|',
             'normal err deg', 'edge AbsRel', 'AbsRel by GT distance band (m)'], rows, 'no validation yet')
    L += ['Columns: raw, RMSE, d1, scale bias, spread, scale err, normal error, edge AbsRel and distance bands are ' + MEAS + '; raw / aligned is ' + CALC +
          ' (1.0 = no scale error; aligned AbsRel is a diagnostic of shape error only, never a metric-depth result). Normal error compares normals of the predicted vs ground-truth point cloud '
          '(central differences, no edge handling), so it also contains label noise, especially for sparse outdoor LiDAR.', '']
    L += ['### F2. Official held-out evaluation (after training; internal reproduction of the standard protocol, NOT a leaderboard result)', '']
    for sp, label in OFFICIAL:
        rows = []
        for n, R in D['runs'].items():
            ev = R['official']
            v = ((ev or {}).get('splits') or {}).get(sp)
            if not isinstance(v, dict):
                if ev and sp in (ev.get('splits') or {}):
                    rows.append([R['title'], '-', '-', '-', '-', '-', '-', '-', '-', '-', '-', '-', f'{ev["splits"][sp]}'])
                continue
            nat, zoe, al, bd = v.get('metric_native') or {}, v.get('metric_zoedepth') or {}, v.get('scale_aligned_DIAGNOSTIC_ONLY') or {}, v.get('boundary') or {}
            bins = v.get('abs_rel_by_m') or {}
            rows.append([R['title'] + f' ({Path(ev.get("checkpoint", "")).name})', v.get('images'), f(nat.get('abs_rel')), f(nat.get('rmse'), 3), f(nat.get('d1'), 3),
                         f(zoe.get('abs_rel')) + ' / ' + f(zoe.get('d1'), 3), f(al.get('abs_rel')), f(nat.get('abs_rel') / al['abs_rel'] if num(nat.get('abs_rel')) and num(al.get('abs_rel')) and al.get('abs_rel') else None, 2),
                         f(v.get('scale_bias'), 3) + ' / ' + f(v.get('scale_spread'), 3), f(v.get('normal_err_deg'), 1) if v.get('normal_err_deg') is not None else NA,
                         f(bd.get('edge_abs_rel')) + ' / F1 ' + f(bd.get('edge_f1'), 3),
                         ', '.join(f'{k}: {x:.3f}' for k, x in bins.items()) or NA, f(v.get('latency_ms_median'), 1) + ' ms'])
        L += [f'**{label}**', ''] + md_table(
            ['run (checkpoint)', 'images', 'AbsRel (native range)', 'RMSE m', 'd1', 'capped protocol AbsRel / d1', 'AbsRel median-aligned (diag.)', 'raw / aligned', 'scale bias / spread',
             'normal err deg', 'edge AbsRel', 'AbsRel by distance band (m)', 'latency'], rows, 'not evaluated yet')
    L += ['Official native range: NYU 0.001-10 m with the Eigen crop, DIODE indoor 0.1-50 m, DIODE outdoor 0.1-300 m; "capped" = the ZoeDepth / Depth Anything caps (10 / 10 / 80 m). '
          'Official evaluations recorded BEFORE the report upgrade contain no normal-error or distance-band statistics (' + NA + '); `evaluate.py` records them from now on.', '']
    return L


# ----------------------------------------------------------------------------
# G. Architecture-specific diagnostics
# ----------------------------------------------------------------------------

def last_val(R: dict, key: str) -> dict:
    return (((R['best_row'] or {}).get('splits')) or {}).get(key) or {}


def sec_diag(D: dict) -> list[str]:
    L = ['## G. Architecture-specific diagnostics', '', 'Values are from the best-scoring internal validation of each run ' + MEAS + '; improvements ' + CALC + '.', '']
    dead = []
    for n, R in D['runs'].items():
        if not R['exists'] or not R['rows']:
            continue
        arch = R['arch']
        L += [f'### {R["title"]}', '']
        if arch in ('scale', 'geometry'):
            rows = []
            for key, label in SETS:
                m = last_val(R, key)
                rows.append([label, f(m.get('g_err'), 3), f(m.get('scale_err'), 3), f(m.get('scale_bias'), 3), f(m.get('focal_sensitivity'), 2), f(m.get('focal_sensitivity_g'), 2),
                             f(m.get('local_abs'), 4), f(m.get('rel_aligned_abs_rel')), f(m.get('aligned_abs_rel'))])
            L += ['**Scale branch** (predicted global log-scale g vs its robust target; per-image g and target values are ' + NA + ': only their error is recorded)', ''] + md_table(
                ['set', '|g - target| (log)', 'median-scale err |log|', 'scale bias', 'focal sensitivity (output)', 'focal sensitivity (g only)', 'mean |local s|', 'r alone, aligned AbsRel', 'final, aligned AbsRel'], rows)
            pooled = R['rows'][-1].get('pooled') or {}
            if pooled:
                L += [f'Correlations across {pooled.get("images")} validation images {MEAS}: corr(g, mean log z*) = {f(pooled.get("corr_g_gt"), 3)}; corr(g, log f) = {f(pooled.get("corr_g_logf"), 3)} -- {pooled.get("note")}', '']
            fs = [last_val(R, k).get('focal_sensitivity') for k, _ in SETS if last_val(R, k).get('focal_sensitivity') is not None]
            if fs and max(fs) < 0.3:
                dead.append(f'{R["title"]}: camera input barely changes the output (focal sensitivity {max(fs):.2f} of the ideal 1.0): the camera pathway is redundant {MEAS}')
            la = [last_val(R, k).get('local_abs') for k, _ in SETS if last_val(R, k).get('local_abs') is not None]
            if la and max(la) < 1e-3:
                dead.append(f'{R["title"]}: local scale s(x) ~ 0 everywhere: dead branch {MEAS}')
        if arch == 'geometry':
            rows = []
            for key, label in SETS:
                m = last_val(R, key)
                s_, d_ = m.get('surface_abs_rel'), m.get('freeform_abs_rel')
                sg, dg = m.get('surface_abs_rel_gated'), m.get('freeform_abs_rel_gated')
                rows.append([label, f(m.get('active_tokens'), 1), f(m.get('token_entropy'), 2), f(m.get('plane_valid_frac'), 2), f(m.get('gate_mean'), 2), f(m.get('gate_frac'), 2),
                             f(s_), f(d_), f((d_ - s_) / d_ * 100 if num(s_) and num(d_) and d_ else None, 1) + '%', f(sg), f(dg), f(m.get('normal_diversity_deg'), 1), f(m.get('normal_flip_deg'), 1)])
            L += ['**Surface tokens and gate**', ''] + md_table(
                ['set', 'active tokens', 'usage entropy (1 = uniform)', 'valid plane frac', 'gate mean', 'gate > 0.5 frac', 'plane AbsRel (stride 2)', 'freeform AbsRel', 'surface improvement', 'plane AbsRel (gated px)', 'freeform (gated px)',
                 'token normal diversity deg', 'normal flip inconsistency deg'], rows)
            gm = [last_val(R, k).get('gate_mean') for k, _ in SETS if last_val(R, k).get('gate_mean') is not None]
            at = [last_val(R, k).get('active_tokens') for k, _ in SETS if last_val(R, k).get('active_tokens') is not None]
            if gm and mean(gm) < 0.05:
                dead.append(f'{R["title"]}: gate ~ 0: the surface branch is unused (redundant) {MEAS}')
            if at and min(at) <= 2:
                dead.append(f'{R["title"]}: <= 2 active surface tokens of 24: token collapse {MEAS}')
            imp = [(last_val(R, k).get('freeform_abs_rel') - last_val(R, k).get('surface_abs_rel')) for k, _ in SETS
                   if num(last_val(R, k).get('surface_abs_rel')) and num(last_val(R, k).get('freeform_abs_rel'))]
            if imp and max(imp) <= 0:
                dead.append(f'{R["title"]}: planes are never more accurate than freeform depth: surface branch adds no accuracy {CALC}')
        if arch == 'direct' or R['metrics']:
            M = R['metrics']
            c, m_ = window(M, 'coarse', False), window(M, 'metric', False)
            rows = []
            if c is not None and m_ is not None:
                rows.append(['training |log z - log z*| ', f(c), f(m_), pct(m_, c)])
            rr = window(M, 'diag_refine_abs', False)
            rg = window(M, 'diag_refine_gate_mean', False)
            L += ['**Coarse (stride 2) vs refined (full resolution)** -- training-loss windows, augmented crops ' + MEAS + ': ', ''] + md_table(
                ['quantity', 'coarse', 'refined', 'change'], rows, 'coarse / refined losses ' + NA)
            L += [f'Mean |refinement residual|: {f(rr, 4) if rr is not None else NA}; edge-gate mean: {f(rg, 3) if rg is not None else "n/a (gate off or not logged)"}. '
                  'Boundary improvement of refinement on validation images: ' + NA + ' (validation records only the refined output); the training edge-band loss is '
                  f'{f(window(M, "edge", False))} vs the refined whole-image loss {f(window(M, "metric", False))} {MEAS}.', '']
        L.append('')
    L += ['**Dead, redundant or unused branches** ' + MEAS, ''] + ([f'- {d}' for d in dead] or ['- none detected from recorded diagnostics']) + ['']
    return L


# ----------------------------------------------------------------------------
# H. Comparisons and conclusions
# ----------------------------------------------------------------------------

def initial_runs(D: dict) -> dict:
    return {n: R for n, R in D['runs'].items() if R['kind'] == 'initial' and R['rows']}


def at_time(rows: list[dict], h: float):
    c = [r for r in rows if num(r.get('elapsed_h')) and r['elapsed_h'] <= h + 1e-6]
    return c[-1] if c else None


def bottlenecks(R: dict) -> list[tuple[float, str]]:
    """Measured bottlenecks of one run as AbsRel headroom (all differences of recorded AbsRel numbers, so
    comparable): scale, outdoor shape, overfitting, boundaries. [calculated]"""
    out = []
    sp = (R['best_row'] or {}).get('splits') or {}
    d = []
    for key, label in SETS:
        m = sp.get(key) or {}
        if num(m.get('abs_rel')) and num(m.get('aligned_abs_rel')):
            d.append((m['abs_rel'] - m['aligned_abs_rel'], label))
    if d:
        out.append((mean([x for x, _ in d]), f'metric SCALE: mean raw - median-aligned AbsRel = {mean([x for x, _ in d]):.3f} over {", ".join(l for _, l in d)} '
                                            f'(upper bound of the gain from perfect per-image scale; scale bias/spread in F1)'))
    o, i = sp.get('diode_outdoor') or {}, sp.get('diode_indoor') or {}
    if num(o.get('aligned_abs_rel')) and num(i.get('aligned_abs_rel')):
        out.append((o['aligned_abs_rel'] - i['aligned_abs_rel'], f'OUTDOOR / LONG-RANGE SHAPE: aligned AbsRel outdoor {o["aligned_abs_rel"]:.3f} vs indoor {i["aligned_abs_rel"]:.3f} '
                                                               f'(shape error that scale correction cannot remove; outdoor normal error {f(o.get("normal_err_deg"), 1)} deg)'))
    gaps = (R['rows'][-1].get('generalisation_gap') or {}) if R['rows'] else {}
    g = gaps.get('nyu') or {}
    if num(g.get('val_abs_rel')) and num(g.get('train_abs_rel')):
        out.append((g['val_abs_rel'] - g['train_abs_rel'], f'GENERALISATION (NYU): validation AbsRel {g["val_abs_rel"]:.3f} vs training-probe {g["train_abs_rel"]:.3f} (x{g.get("ratio", 0):.1f})'))
    for key, label in SETS:
        m = sp.get(key) or {}
        if num(m.get('edge_abs_rel')) and num(m.get('abs_rel')) and key == 'nyu':
            out.append((m['edge_abs_rel'] - m['abs_rel'], f'BOUNDARIES (NYU): AbsRel in the 2-px band around depth edges {m["edge_abs_rel"]:.3f} vs whole image {m["abs_rel"]:.3f}'))
    return sorted(out, key=lambda x: -x[0])


def verdict(ratio: float | None, tol: float = 0.03) -> str:
    if ratio is None:
        return 'UNTESTED'
    if ratio < -tol:
        return 'SUPPORTED'
    if ratio > tol:
        return 'REFUTED'
    return 'INCONCLUSIVE (within +/-3%; single seed, run-to-run noise unmeasured)'


def sec_compare(D: dict) -> list[str]:
    L = ['## H. Comparisons and conclusions', '']
    runs = initial_runs(D)
    if not runs:
        return L + ['No validated runs yet: ' + NA, '']
    base_n = 'v3_direct_depth' if 'v3_direct_depth' in runs else next(iter(runs))
    hdr = ['run', 'step', 'train h', 'geomean', 'core'] + [f'{lab} AbsRel' for _, lab in SETS] + ['d1 (NYU)']

    def line(title, m):
        return [title, m.get('step'), f(m.get('elapsed_h'), 2), f(m.get('score')), f(m.get('score_core'))] + [f(m.get(f'{k}_abs_rel')) for k, _ in SETS] + [f(m.get('nyu_d1'), 3)]
    common = None
    for R in runs.values():
        s = {r['step'] for r in R['rows']}
        common = s if common is None else common & s
    common = sorted(common or [])
    L += ['### Matched optimizer steps (identical images, identical LR curve) ' + MEAS, '']
    if common:
        marks = sorted({common[len(common) // 4], common[len(common) // 2], common[(3 * len(common)) // 4], common[-1]})
        rows = []
        for s in marks:
            for n, R in runs.items():
                m = next((row_metrics(x) for x in R['rows'] if x['step'] == s), None)
                if m:
                    rows.append(line(R['title'], m))
        L += md_table(hdr, rows)
    else:
        L += ['No common validation step: ' + NA, '']
    L += ['### Matched wall-clock training time (step counts differ; NOT step-matched) ' + MEAS, '']
    ends = [R['rows'][-1].get('elapsed_h') for R in runs.values() if num(R['rows'][-1].get('elapsed_h'))]
    tm = [t for t in TIME_MARKS_H if ends and t <= min(ends)] + ([round(min(ends), 2)] if ends else [])
    rows = []
    for t in tm:
        for n, R in runs.items():
            m = at_time(R['rows'], t)
            if m:
                rows.append(line(f'{R["title"]} @ {t:g} h', row_metrics(m)))
    L += md_table(hdr, rows, 'no common wall-clock mark')
    # percentage table vs baseline
    bR = runs[base_n]
    bm = row_metrics(bR['best_row'])
    prow = []
    for n, R in runs.items():
        if n == base_n:
            continue
        m = row_metrics(R['best_row'])
        prow.append([R['title'], pct(m.get('score'), bm.get('score'))] + [pct(m.get(f'{k}_abs_rel'), bm.get(f'{k}_abs_rel')) for k, _ in SETS])
    L += [f'### Best internal-validation checkpoints vs the baseline {bR["title"]} {CALC}', '', *md_table(['run', 'geomean AbsRel'] + [f'{lab} AbsRel' for _, lab in SETS], prow, 'no other run'),
          'Percentage = (run - baseline) / baseline; AbsRel lower is better. Different best-checkpoint steps; each run is its own best.', '']
    # official + speed
    orow = []
    base_ev = {sp: as_dict(as_dict(as_dict(bR['official']).get('splits')).get(sp)) for sp, _ in OFFICIAL}
    for n, R in D['runs'].items():
        ev = as_dict(as_dict(R['official']).get('splits'))
        if not ev:
            continue
        cells = [R['title']]
        for sp, _ in OFFICIAL:
            v = ev.get(sp)
            a = ((v or {}).get('metric_native') or {}).get('abs_rel') if isinstance(v, dict) else None
            b = ((base_ev.get(sp) or {}).get('metric_native') or {}).get('abs_rel')
            cells.append(f(a) + (f' ({pct(a, b)})' if n != base_n and num(a) and num(b) else ''))
        lat = [v.get('latency_ms_median') for v in ev.values() if isinstance(v, dict) and num(v.get('latency_ms_median'))]
        cells.append(f(med(lat), 1) + ' ms')
        orow.append(cells)
    L += ['### Official held-out accuracy and inference speed ' + MEAS + ' (percentages vs the baseline ' + CALC + ')', ''] + md_table(
        ['run'] + [f'{lab} AbsRel' for _, lab in OFFICIAL] + ['median latency'], orow, 'no official evaluation yet')
    # V2
    L += ['### Historical V2 results (read-only; NOT the same protocol)', '']
    if D['v2']:
        L += ['The V2 numbers are the best (by geometric mean over the same internal-validation images) validation of V2 runs, recomputed here from their logs. They differ from V3 in model '
              '(ratio-curve query model), training settings, data weighting/augmentation, step counts and checkpoint selection, and V3 uses EMA weights and zoom augmentation. They are context, not a controlled comparison.', '']
        rows = [[n, b.get('step'), f(b.get('score'))] + [f(b.get(f'{k}_abs_rel')) for k, _ in SETS] for n, b in D['v2'].items()]
        L += md_table(['V2 run', 'step', 'geomean (recomputed)'] + [f'{lab} AbsRel' for _, lab in SETS], rows)
        bv = min(D['v2'].values(), key=lambda b: b['score'])
        L += [f'Best V3 run vs best V2 run on geomean AbsRel: {pct(min(row_metrics(R["best_row"])["score"] for R in runs.values()), bv["score"])} {CALC} (not protocol-matched).', '']
    else:
        L += ['No V2 baseline logs found under the runs directory: ' + NA, '']
    # bottlenecks
    ref = min(runs.values(), key=lambda R: (R['best_row'] or {}).get('score', float('inf')))
    bn = bottlenecks(ref)
    L += [f'### Top three measured bottlenecks (reference run: {ref["title"]}; ranked by AbsRel headroom {CALC})', '']
    L += [f'{i + 1}. {t} -- headroom {h:+.3f} AbsRel' for i, (h, t) in enumerate(bn[:3])] or ['No bottleneck can be computed from the recorded data ' + NA]
    L.append('')
    # hypotheses
    L += ['### Hypotheses', '']
    hrows = []
    d, s_, g = (runs.get('v3_direct_depth'), runs.get('v3_scale_depth'), runs.get('v3_geometry_former'))

    def core(R):
        return row_metrics(R['best_row']).get('score_core') if R else None

    def rel(a, b):
        return (a - b) / b if num(a) and num(b) and b else None
    v2min = min([b['score'] for b in D['v2'].values()] or [None]) if D['v2'] else None
    d_all = row_metrics(d['best_row']).get('score') if d else None
    hrows.append(['H1 direct log-depth prediction improves on V2\'s ratio-curve models', verdict(rel(d_all, v2min)),
                  f'V3 DirectDepth geomean over all validation sets {f(d_all)} vs best V2 geomean {f(v2min)}; not protocol-matched'])
    hrows.append(['H2 separating scale and shape (ScaleDepth) improves cross-dataset metric depth', verdict(rel(core(s_), core(d))), f'core geomean {f(core(s_))} vs DirectDepth {f(core(d))} ({pct(core(s_), core(d))})'])
    hrows.append(['H3 surface tokens (GeometryFormer) improve dense depth', verdict(rel(core(g), core(s_) if s_ else core(d))), f'core geomean {f(core(g))} vs {"ScaleDepth" if s_ else "DirectDepth"} {f(core(s_) if s_ else core(d))}'])
    fsn = [last_val(R, 'nyu').get('focal_sensitivity') for R in (s_, g) if R and last_val(R, 'nyu').get('focal_sensitivity') is not None]
    hrows.append(['H4 camera-aware models actually use the focal length', ('SUPPORTED' if fsn and min(fsn) > 0.5 else 'REFUTED' if fsn and max(fsn) < 0.3 else 'INCONCLUSIVE') if fsn else 'UNTESTED',
                  f'NYU focal sensitivity {", ".join(f(x, 2) for x in fsn) or NA} (1 = depth scales with f)'])
    gaps = {n: ((R['rows'][-1].get('generalisation_gap') or {}).get('nyu') or {}).get('ratio') for n, R in runs.items()}
    gv = [x for x in gaps.values() if num(x)]
    hrows.append(['H5 zoom + colour augmentation, EMA and unfreezing limit NYU overfitting', ('REFUTED' if gv and min(gv) > 2.0 else 'SUPPORTED' if gv and max(gv) < 1.5 else 'INCONCLUSIVE') if gv else 'UNTESTED',
                  'NYU val/train AbsRel ratios: ' + (', '.join(f'{n}: {f(x, 2)}' for n, x in gaps.items() if num(x)) or NA)])
    exts = [(n, R) for n, R in D['runs'].items() if R['kind'] == 'extension' and R['rows']]
    if exts:
        for n, R in exts:
            parent = D['runs'].get(n[:-len(EXTENSION_SUFFIX)])
            pc, ec = core(parent), core(R)
            hrows.append([f'H6 more training of {R["arch"]} helps ({n})', verdict(rel(ec, pc)), f'core geomean {f(ec)} vs parent {f(pc)} ({pct(ec, pc)}); the extension adds steps, so it is not an architectural comparison'])
    else:
        hrows.append(['H6 the 20 h plan is optimisation-limited', 'UNTESTED', 'no extension run recorded'])
    for n, R in D['runs'].items():
        if R['kind'] == 'ablation' and R['rows']:
            tag = R['cfg'].get('tag')
            hrows.append([f'H7 {tag}: new component beats its baseline', 'SEE SECTION F/G', f'core geomean {f(core(R))} vs {base_n} {f(core(d))}; read the matched-protocol notes in the experiment record'])
    L += md_table(['hypothesis', 'verdict', 'evidence'], hrows)
    L += ['Verdict rule: relative change of the core geometric-mean AbsRel beyond +/-3% (a single-seed noise placeholder; no seed repeats exist). '
          'These are judgements about this training budget, not about asymptotic capability.', '']
    # next actions
    L += ['### Specific next experiments', '']
    L += ['1. **Matched DirectDepth ablation `v3_direct_edgegate`** (same plan, data mixture, crop, optimizer, augmentation; only `refine_edge_gate`): from scratch for the clean comparison, '
          'and/or warm-started from the DirectDepth checkpoint and compared ONLY with a control extension of the same checkpoint and plan (`--control`; never with the baseline, which got fewer steps). Launch commands: `depthModelMax/v3/README.md` section 17.4. '
          'Validates: boundary and thin-structure error (edge AbsRel, edge F1) improve without a change in scale bias.',
          '2. **Normal-consistency loss ablation** (`--loss \'{"normal": 0.1}\'`, otherwise identical): validates outdoor and indoor normal error and median-aligned AbsRel; check that raw AbsRel does not regress.',
          '3. Official-split evaluation of both with the extended `evaluate.py` (records normal error and distance-band errors) so the F2 tables are complete.']
    L += [f'{i + 4}. Measured bottleneck to attack next: {t.split(":")[0]} (numbers in the bottleneck list above)' for i, (_, t) in enumerate(bn[:3])] + ['']
    return L


# ----------------------------------------------------------------------------
# I. Failure investigation
# ----------------------------------------------------------------------------

CAUSES = ((re.compile(r'out of memory|OutOfMemory|CUDA error: out of memory', re.I), 'GPU memory exhausted: micro-batch too large, another process on the GPU, or a memory leak'),
          (re.compile(r'GPU isolation failed', re.I), 'CUDA_VISIBLE_DEVICES / UUID mismatch: the trainer saw a different physical GPU than assigned'),
          (re.compile(r'non-finite|nan|inf', re.I), 'numerical instability (learning rate, bf16 overflow, or a degenerate batch)'),
          (re.compile(r'pilot gate', re.I), 'loss did not decrease in the first steps: learning rate or data/label problem'),
          (re.compile(r'No such file|FileNotFound|not ready|cache', re.I), 'a dataset cache or weight file is missing or incomplete'),
          (re.compile(r'CUDA is not available|no GPUs|torch.cuda', re.I), 'driver / venv problem: CUDA is not usable from the selected Python'),
          (re.compile(r'HF_HUB_OFFLINE|offline|LocalEntryNotFound', re.I), 'cached DINOv2 weights are not in HF_HOME (offline mode forbids downloading)'),
          (re.compile(r'GPUs are not free|not free', re.I), 'another job (V2 run or a foreign process) occupies a GPU'),
          (re.compile(r'AssertionError|assert', re.I), 'a code invariant or a test expectation failed: read the assertion above'),
          (re.compile(r'timed out|timeout', re.I), 'a stage exceeded its time limit (slow disk, compile hang, or contention)'))


def likely_cause(*texts: str) -> str:
    blob = ' '.join(t for t in texts if t)
    for rx, why in CAUSES:
        if rx.search(blob):
            return why
    return 'unknown -- no known failure pattern matched; read the traceback and the log excerpt'


def sec_failures(D: dict) -> list[str]:
    L = ['## I. Failure investigation', '']
    found = False
    fl = D.get('failure')
    gpu_state = []
    for g in Pr.nvidia_inventory():
        gpu_state.append(f'GPU {g.get("index")}: {f(g.get("util"), 0)}% util, {f(g.get("mem_used_mib"), 0)} MiB used')
    apps = Pr.compute_apps()
    live = [n for n, R in D['runs'].items() if R['job'].get('pid') and Pr.process_matches(R['job'].get('pid'), Pr.TRAINER_MODULE, str(R['dir']))]
    sup = D['supervisor']
    sup_alive = bool(sup.get('pid')) and Pr.process_matches(sup['pid'], 'depthModelMax.v3.scheduler')
    live_line = (f'Running V3 trainers: {", ".join(live) or "none"}; scheduler {"alive (pid %s)" % sup.get("pid") if sup_alive else "not running"}; '
                 + ('; '.join(gpu_state) if gpu_state else 'GPU state unavailable on this machine') + (f'; {len(apps)} compute process(es) on GPUs' if gpu_state else '') + f' {MEAS} (at report time)')
    if fl:
        found = True
        pre_fail = fl.get('where', '').startswith('preflight')
        L += [f'### Failure: {fl.get("where")} ({fl.get("time")})', '',
              f'- **Failed operation**: {fl.get("where")}', f'- **Message**: {fl.get("message")}',
              f'- **Exact command**: `{fl.get("command")}`' if fl.get('command') else '- **Exact command**: ' + NA + ' (the stage runs in-process)',
              f'- **Log**: `{fl.get("log")}`' if fl.get('log') else '- **Log**: ' + NA, '']
        tb = fl.get('traceback')
        logtxt = read_text_tail(Path(fl['log'])) if fl.get('log') else ''
        tbs = [tb] if tb else extract_tracebacks(logtxt, 1)
        if tbs:
            L += ['**Complete traceback** ' + MEAS, ''] + code_block(tbs[-1].splitlines())
        else:
            L += ['Traceback: ' + NA + ' (the failing stage did not print one)', '']
        if logtxt:
            L += ['**Recent log excerpt** (repeats collapsed, last ' + str(MAX_LOG_LINES) + ' lines) ' + MEAS, ''] + code_block(squash(logtxt.splitlines()))
        L += [f'- **Possible root cause** {HYP}: {likely_cause(fl.get("message"), tb, logtxt[-4000:])}',
              f'- **Jobs / GPUs still running?** {live_line}',
              '- **Is resume safe?** ' + ('yes: a preflight failure happens before anything is created or started (no state.json, no checkpoints); nothing needs cleaning up' if pre_fail else 'see the per-run entries below'),
              '- **Suggested recovery** (fix the cause above, then): `./scripts/train_v3.sh`', '']
    for n, R in D['runs'].items():
        js = job_state(R)
        errs = [e for e in R['events'] if e.get('kind') == 'error']
        if js != 'FAILED' and not errs and not R.get('failure'):
            continue
        found = True
        s = R['status']
        L += [f'### Run `{n}` -- {js}', '', f'- **Failed operation**: training run (`{R["job"].get("launches", [{}])[-1].get("time", "-")}` last launch), step {s.get("step")}',
              f'- **Reason recorded**: {s.get("reason") or R["job"].get("reason") or "-"}']
        cmd = (R['job'].get('launches') or [{}])[-1].get('command')
        L += [f'- **Exact command**: `{" ".join(map(str, cmd))}`' if cmd else '- **Exact command**: ' + NA]
        logp = R['logs'][-1] if R['logs'] else None
        txt = read_text_tail(logp, 400 * 1024) if logp else ''
        tbs = [R['failure']['traceback']] if (R.get('failure') or {}).get('traceback') else extract_tracebacks(txt, 1)
        L += [f'- **Log**: `{logp}`' if logp else '- **Log**: ' + NA, '']
        if tbs:
            L += ['**Complete traceback** ' + MEAS, ''] + code_block(tbs[-1].splitlines())
        if errs:
            L += ['Error events ' + MEAS, ''] + code_block([f'{e.get("time")} {e.get("text")}' for e in errs[-5:]])
        warn = [e for e in R['events'] if e.get('kind') == 'warning'][-4:]
        if txt:
            L += ['**Recent log excerpt** (repeats collapsed) ' + MEAS, ''] + code_block(squash(txt.splitlines()))
        ck = R['dir'] / 'checkpoints'
        has = [p.name for p in (ck / 'latest.pt', ck / 'latest.prev.pt') if p.is_file()]
        running = R['name'] in live
        L += [f'- **Possible root cause** {HYP}: {likely_cause(s.get("reason"), R["job"].get("reason"), tbs[-1] if tbs else "", txt[-4000:])}',
              f'- **Jobs / GPUs still running?** {live_line}',
              '- **Is resume safe?** ' + ('NO WHILE RUNNING: this trainer is still alive' if running else
                                           (f'yes (checkpoint present: {", ".join(has)}; the trainer refuses to overwrite and resumes at the stored step; the deadline is NOT reset)' if has else
                                            'no checkpoint exists yet: the run restarts from step 0 (a pilot/OOM failure before the first checkpoint)')),
              '- **Suggested recovery**: `./scripts/train_v3.sh` (restarts the scheduler if needed; it resumes failed runs up to 2 more times from their checkpoints under the original deadline). '
              + ('An OOM is retried with half the micro-batch automatically.' if 'memory' in str(s.get('reason')).lower() else ''), '']
        for w in warn:
            L.append(f'  - warning {w.get("time")}: {w.get("text")}')
        L.append('')
    if not found:
        L += ['No failure is recorded: no failure.json, no failed run, no error event ' + MEAS + '.', '', live_line, '']
    sl = [ln for ln in D['supervisor_log'] if ln.strip()]
    if sl and any('Traceback' in ln or 'rror' in ln for ln in sl):
        L += ['**Scheduler stdout/stderr excerpt** (repeats collapsed) ' + MEAS, ''] + code_block(squash(sl))
        t = extract_tracebacks('\n'.join(D['supervisor_log']), 1)
        if t:
            L += ['Complete scheduler traceback:', ''] + code_block(t[-1].splitlines())
    return L


# ----------------------------------------------------------------------------
# Assembly
# ----------------------------------------------------------------------------

SECTIONS = (('A', sec_status), ('B', sec_preflight), ('C', sec_data), ('D', sec_arch), ('E', sec_training), ('F', sec_accuracy),
            ('G', sec_diag), ('H', sec_compare), ('I', sec_failures))
LEGEND = ('Labels: **[measured]** recorded by the pipeline; **[calculated]** derived arithmetically from recorded numbers; **[unavailable]** not recorded (never guessed); '
          '**[hypothesis]** a suspected cause, not established. Internal validation (selection data) and official held-out evaluation are always separate tables.')


def render(D: dict) -> str:
    head = ['# DepthModelMax V3 -- diagnostic report', '',
            'The single human-readable diagnostic of the V3 depth experiments (single-image metric depth). Raw logs and JSON files remain on disk for compatibility; '
            'this file is generated from them and is rewritten atomically at meaningful events.', '', LEGEND, '']
    body = []
    for key, fn in SECTIONS:
        try:
            body += fn(D)
        except Exception as error:  # noqa: BLE001  one broken section must not hide the others
            body += [f'## {key}. (section failed to render)', '', f'{type(error).__name__}: {error}', '',
                     '```text', *traceback.format_exc().splitlines()[-40:], '```', '']
    return '\n'.join(head + [''] + body).rstrip() + '\n'


# ---- legacy machine-readable report.json (kept for compatibility; same keys as before) ----

def diagnose(name: str, rows: list[dict], status: dict, job: dict | None) -> list[str]:
    out = []
    if not rows:
        return ['no validation yet']
    scores = [r['score'] for r in rows if isinstance(r.get('score'), (int, float))]
    last = rows[-1]
    sp = last.get('splits', {})
    if job and job.get('status') in ('running', 'queued'):
        out.append('in progress: interim diagnosis from the latest validation')
    elif job and job.get('status') not in ('finished', None):
        out.append(f'run status {job["status"]}: {job.get("reason") or ""} -- results are from an incomplete run')
    if improving(scores):
        out.append('OPTIMISATION TIME: validation still improving at the end (best of the last 4 validations beats '
                   'everything before by > 1%); more steps are likely to help -- not an architectural verdict')
    gaps = last.get('generalisation_gap') or {}
    nyu_gap = (gaps.get('nyu') or {}).get('ratio')
    trend_up = len(scores) >= 6 and min(scores[-3:]) > min(scores) * 1.03
    if nyu_gap and nyu_gap > 2.0:
        out.append(f'OVERFITTING / DATA DIVERSITY: NYU validation AbsRel is {nyu_gap:.1f}x the training-probe AbsRel '
                   '(795 labelled frames, repeated ~100x)' + (' and validation worsened after its best' if trend_up else ''))
    elif trend_up:
        out.append('OVERFITTING: validation got worse after its best checkpoint (best_infer.pt keeps the best)')
    for key, label in SETS:
        m = sp.get(key) or {}
        if m.get('abs_rel') and m.get('aligned_abs_rel'):
            ratio = m['abs_rel'] / max(1e-6, m['aligned_abs_rel'])
            if ratio > 1.6 or abs(m.get('scale_bias') or 0) > 0.15:
                out.append(f'SCALE ESTIMATION ({label}): raw AbsRel {m["abs_rel"]:.3f} vs median-aligned '
                           f'{m["aligned_abs_rel"]:.3f} (x{ratio:.1f}), scale bias {f(m.get("scale_bias"), 3)}, '
                           f'spread {f(m.get("scale_spread"), 3)}')
            if m['aligned_abs_rel'] > (0.12 if key != 'diode_outdoor' else 0.25):
                out.append(f'GEOMETRY / SHAPE ({label}): even after median scaling AbsRel is {m["aligned_abs_rel"]:.3f}')
        if key == 'nyu' and m.get('focal_sensitivity') is not None and m['focal_sensitivity'] < 0.3:
            out.append(f'CAMERA USE: focal sensitivity {m["focal_sensitivity"]:.2f} (1 = depth scales with focal length; '
                       '0 = the camera input is ignored)')
        if m.get('gate_mean') is not None:
            if m['gate_mean'] < 0.03 or m['gate_mean'] > 0.97:
                out.append(f'GATE COLLAPSE ({label}): mean gate {m["gate_mean"]:.2f}')
            if (m.get('active_tokens') or 99) <= 2 or (m.get('token_entropy') or 1) < 0.25:
                out.append(f'TOKEN COLLAPSE ({label}): {f(m.get("active_tokens"), 1)} active tokens, usage entropy '
                           f'{f(m.get("token_entropy"), 2)}')
    nf = status.get('nonfinite') or 0
    if nf or (job and int(job.get('attempts', 1)) > 1):
        out.append(f'NUMERICS / IMPLEMENTATION: {nf} skipped non-finite steps, {int((job or {}).get("attempts", 1))} launch '
                   'attempt(s); see logs/events.jsonl')
    return out or ['no dominant limitation detected by the heuristics']


def machine_readable(D: dict) -> dict:
    st = D['st']
    rep: dict = {'time': Pr.now(), 'trigger': D['trigger'], 'status': overall_status(D)[0], 'budget_hours': st.get('budget_hours'),
                 'deadline': st.get('deadline_epoch'),
                 'plan': {k: (st.get('plan') or {}).get(k) for k in ('steps', 'val_every', 'layout', 'sharing', 'usable_hours')},
                 'checks': [{'area': a, 'verdict': v, 'detail': d} for a, v, d in run_checks(D)],
                 'runs': {}, 'extension': st.get('extension'), 'v2': D['v2']}
    for n, R in D['runs'].items():
        rows = R['rows']
        rep['runs'][n] = {'title': R['title'], 'arch': R['arch'], 'kind': R['kind'], 'ablation': R['cfg'].get('ablation'), 'tag': R['cfg'].get('tag'),
                          'status': R['status'].get('state'), 'step': R['status'].get('step'),
                          'best': row_metrics(R['best_row']) if R['best_row'] else None, 'last': row_metrics(rows[-1]) if rows else None,
                          'rows': [row_metrics(r) for r in rows], 'official': R['official'],
                          'diagnosis': diagnose(n, rows, R['status'], R['job'])}
    steps = [{r['step'] for r in v['rows']} for k, v in rep['runs'].items() if v['kind'] == 'initial' and v['rows']]
    rep['common_steps'] = sorted(set.intersection(*steps)) if steps else []
    return rep


def _mark_request(P: Pr.Paths) -> None:
    """Record "a report is wanted now" BEFORE trying the lock: one O_APPEND line (atomic for a short write) holding a
    nanosecond timestamp taken after the event that caused the request was already on disk."""
    try:
        with open(P.state / 'report.requests', 'a') as fh:
            fh.write(f'{time.time_ns()}\n')
    except OSError:
        pass


def _latest_request_ns(P: Pr.Paths) -> int:
    try:
        with open(P.state / 'report.requests', 'rb') as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 4096))
            vals = [int(x) for x in fh.read().decode('ascii', 'ignore').split() if x.isdigit()]
        return max(vals) if vals else 0
    except OSError:
        return 0


def write(P: Pr.Paths, st: dict | None = None, trigger: str = 'periodic', min_interval: float = 0.0, force: bool = False) -> Path | None:
    """Regenerate ``report.md`` (+ ``report.json``). Returns the path, or None if skipped / failed. Never raises:
    reporting must not be able to stop training.

    Serialisation (several processes write the same report: launcher, scheduler, one trainer per GPU):
    * Every request is first appended to ``report.requests``, then the writer tries ``report.lock`` WITHOUT blocking.
    * The lock holder generates the whole report from the files as they are now and replaces report.md atomically.
      Two reports are therefore never built concurrently, and a replacement is always built from files read AFTER the
      previous replacement started: an older view can never overwrite a newer one.
    * A writer that finds the lock busy returns immediately (it never waits), but its request is not lost: after
      releasing the lock the holder looks for requests stamped later than its own start and regenerates (up to 4 rounds).
      A request is stamped after its event was written to disk, and made before the busy-lock attempt, so it is always
      seen by the holder's post-release check.
    ``min_interval`` skips a non-forced write if the report is newer than that."""
    out = P.state / 'report.md'
    try:
        P.state.mkdir(parents=True, exist_ok=True)
        if min_interval and not force:
            try:
                if time.time() - out.stat().st_mtime < min_interval:
                    return None
            except OSError:
                pass
        _mark_request(P)
        wrote = False
        for attempt in range(4):
            lock = Pr.FileLock(P.state / 'report.lock')
            if not lock.acquire():
                return out if wrote else None       # the current holder will see our request
            try:
                started = time.time_ns()
                D = collect(P, st if attempt == 0 else None, trigger)   # later rounds re-read state.json
                text = render(D)
                Pr.write_text(out, text)
                wrote = True
                try:
                    Pr.write_json(P.state / 'report.json', machine_readable(D))
                except Exception:  # noqa: BLE001
                    pass
            finally:
                lock.release()
            if _latest_request_ns(P) <= started:
                break
        return out if wrote else None
    except Exception as error:  # noqa: BLE001
        try:
            Pr.append_line(P.state / 'queue.log', f'[{Pr.now()}] report failed: {type(error).__name__}: {error}')
        except Exception:  # noqa: BLE001
            pass
        return None


_WORKER: dict = {'thread': None, 'next': None}
_WORKER_LOCK = threading.Lock()


def _worker_loop(job: tuple) -> None:
    while True:
        try:
            write(Pr.Paths(runs=job[0]), None, job[1], job[2], job[3])
        except BaseException:  # noqa: BLE001  a diagnostics failure never propagates
            pass
        with _WORKER_LOCK:
            job = _WORKER['next']
            _WORKER['next'] = None
            if job is None:
                _WORKER['thread'] = None
                return


def refresh(runs_dir: Path | str, trigger: str, min_interval: float = 0.0, force: bool = False, wait: bool = False,
            timeout: float = 30.0) -> None:
    """Entry for trainers. Never raises and, unless ``wait``, never blocks the caller: the report is generated by one
    daemon thread per process (requests that arrive meanwhile are coalesced, a forced one is never replaced by a throttled
    one). ``wait=True`` (run start, run end, crash) joins it for at most ``timeout`` seconds. Start-up uses ``wait=True``
    so no thread is running when the DataLoader workers are forked."""
    try:
        job = (Path(runs_dir), trigger, min_interval, force)
        with _WORKER_LOCK:
            th = _WORKER['thread']
            if th is not None:
                cur = _WORKER['next']
                if cur is None or force or not cur[3]:
                    _WORKER['next'] = job
            else:
                th = threading.Thread(target=_worker_loop, args=(job,), daemon=True, name='v3-report')
                _WORKER['thread'] = th
                th.start()
        if wait:
            th.join(timeout)
    except BaseException:  # noqa: BLE001
        pass


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(description='Regenerate _v3/report.md from the saved data (no training, no GPU).')
    p.add_argument('--runs', help='runs directory (default $MAX_RUNS or $MAX_HOME/runs)')
    p.add_argument('--trigger', default='manual regeneration')
    a = p.parse_args(argv)
    P = Pr.Paths(runs=a.runs)
    path = write(P, None, a.trigger, force=True)
    print(path or 'report not written (see _v3/queue.log)')
    return 0 if path else 1


if __name__ == '__main__':
    raise SystemExit(main())
