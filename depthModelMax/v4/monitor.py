"""Read-only V4 dashboard, using V3's terminal styling and V4's own campaign files."""

from __future__ import annotations

import argparse
import locale
import shutil
import sys
import textwrap
import time

from ..v3.monitor import Glyphs, System, bar, fit, fmt, hours, plain, spark, styles, trend
from .common import Paths, read_json, tail_jsonl, tail_text
from .launch import bootstrap_lock, lock_is_held


def collect(P: Paths, system: System) -> dict:
    state = read_json(P.campaign, {}) or {}
    boot = read_json(P.state / 'bootstrap.json', {}) or {}
    jobs = []
    for jid, job in (state.get('jobs') or {}).items():
        path = P.job(jid.replace(':', '_'))
        metrics = tail_jsonl(path / 'metrics.jsonl', 120)
        jobs.append({'id': jid, 'job': job, 'status': read_json(path / 'status.json', {}) or {},
                     'train': [m for m in metrics if m.get('kind') == 'train'],
                     'val': [m for m in metrics if m.get('kind') == 'val']})
    jobs.sort(key=lambda r: ({'running': 0, 'queued': 1, 'failed': 2}.get(r['job'].get('state'), 3),
                             r['job'].get('prio', 50), r['id']))
    preflight = read_json(P.state / 'preflight.json', {}) or {}
    return {'time': time.time(), 'state': state, 'campaign_unreadable': P.campaign.exists() and not state,
            'boot': boot, 'starting': lock_is_held(bootstrap_lock(P)), 'supervisor': lock_is_held(P.lock),
            'jobs': jobs, 'system': system.read(), 'report': str(P.report),
            'startup_log': tail_text(P.state / 'bootstrap.log', lines=8),
            'events': tail_jsonl(P.events, 4), 'preflight': preflight}


def panel(item: dict, width: int, g: Glyphs, theme: str) -> list:
    job, status = item['job'], item['status']
    state = str(job.get('state', 'unknown')).upper()
    style = 'ok' if state in ('RUNNING', 'DONE') else ('err' if state == 'FAILED' else 'warn')
    gpu = job.get('gpu')
    lines = [[(f'{g.dot} {item["id"]} ', theme + '_bold'), (f'[{state}]', style + '_bold'),
              (f'  GPU {gpu if gpu is not None else "-"}', 'label')]]
    train = item['train']
    latest = train[-1] if train else {}
    step = latest.get('step', status.get('step'))
    total = status.get('total_steps')
    if isinstance(step, (int, float)) and isinstance(total, (int, float)) and total > 0:
        lines.append([('step ', 'label'), (f'{int(step):,}/{int(total):,} ', 'bold'),
                      (bar(step / total, max(8, width - 34), g), theme), (f' {100 * step / total:.1f}%', '')])
    elif job.get('kind') == 'train':
        lines.append([('Waiting for training progress', 'dim')])
    if latest:
        # V4 logs individual loss terms, not a weighted total; do not invent one.
        values = [row.get('gt') for row in train]
        arrow, arrow_style = trend(values, g)
        lines.append([('GT loss ', 'label'), (fmt(latest.get('gt')), 'bold'), (f' {arrow} ', arrow_style),
                      (spark(values, max(4, width - 22), g), theme)])
        lines.append([('loss ', 'label'), ('  '.join(f'{key} {fmt(latest[key], 3)}' for key in
                       ('teacher', 'structure', 'edge', 'normal', 'calib', 'risk', 'reg') if key in latest), '')])
        lines.append([('step ', 'label'), (f'{fmt(latest.get("step_s"), 2)} s', 'bold'),
                      ('  batch ', 'label'), (f'{status.get("micro_batch", "?")}x{status.get("accum", "?")}', ''),
                      ('  peak ', 'label'), (f'{fmt(latest.get("vram_gib"), 1)} GiB', '')])
    vals = item['val']
    if vals:
        val = vals[-1]
        lines.append([(f'validation @ {val.get("step", "-")}  score ', 'label'), (fmt(val.get('score')), 'bold'),
                      ('  best ', 'label'), (fmt(status.get('best')), 'ok')])
        for name, values in (val.get('sets') or {}).items():
            lines.append([(f'  {name} ', 'label'), (f'AbsRel {fmt(values.get("abs_rel"))}  '
                          f'd1 {fmt(values.get("d1"), 3)}  RMSE {fmt(values.get("rmse"), 3)}', '')])
    elif job.get('kind') == 'train':
        lines.append([('No validation yet', 'dim')])
    reason = job.get('note') or status.get('message')
    if reason:
        lines.append([(str(reason), 'warn' if state != 'FAILED' else 'err')])
    return lines


def render(model: dict, width: int, height: int, unicode: bool = True) -> list:
    g = Glyphs(unicode)
    width = max(40, width)
    state, boot = model['state'], model['boot']
    lines = [[('DepthModelMax V4', 'head'), ('  MoGe + GPSD  ', 'dim'),
              (time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(model['time'])), 'label'),
              ('   q quits (training keeps running)', 'dim')], [(g.h * width, 'dim')]]
    if model['campaign_unreadable']:
        lines.append([('CAMPAIGN STATE UNREADABLE', 'err')])
    if model['starting']:
        lines.append([(f'STARTUP {str(boot.get("phase", "starting")).upper()}: {boot.get("message", "initializing")}', 'head')])
    elif boot.get('phase') == 'failed':
        checks = model.get('preflight', {}).get('checks', []) if 'preflight' in str(boot.get('message', '')).lower() else []
        summary = 'preflight did not pass' if checks else boot.get('message', 'see startup log')
        for line in textwrap.wrap(f'STARTUP FAILED: {summary}', width=width):
            lines.append([(line, 'err')])
        if checks:
            for check in checks:
                if check.get('critical') and check.get('status') == 'fail':
                    message = f'FAILED {check.get("name")}: {check.get("detail", "")}'
                    lines.extend([[(line, 'err')] for line in textwrap.wrap(message, width=width)])
            skipped = [c for c in checks if c.get('critical') and c.get('status') == 'skip']
            if skipped:
                lines.append([(f'{len(skipped)} checks were not run because an earlier check failed.', 'warn')])
    elif boot.get('phase') in ('starting', 'checking', 'preparing', 'preflight', 'launching'):
        lines.append([(f'STARTUP STOPPED during {boot["phase"]}; inspect startup log', 'err')])
    elif not state:
        lines.append([('No campaign running. Start it with ./scripts/train_v4.sh', 'warn')])
    if model['starting'] or boot.get('phase') in ('failed', 'starting', 'checking', 'preparing', 'preflight', 'launching'):
        if model['startup_log']:
            lines.append([('Recent startup output:', 'head')])
            for line in model['startup_log']:
                style = 'err' if '[preflight] FAIL' in line or line.startswith('ERROR:') else (
                    'ok' if '[preflight] PASS' in line else ('head' if '[preflight] RUNNING' in line else 'dim'))
                lines.extend([[(part, style)] for part in textwrap.wrap(line, width=width)[:2]])
            lines.append([(g.h * width, 'dim')])
    if state:
        phase = str(state.get('phase', 'unknown'))
        sup = 'running' if model['supervisor'] else 'not running'
        left = (max(0, state['deadline_ts'] - model['time']) / 3600) if state.get('deadline_ts') else None
        lines.append([('Campaign ', 'label'), (phase.upper(), 'bold'), ('  supervisor ', 'label'),
                      (sup, 'ok' if model['supervisor'] else 'warn'), ('  budget left ', 'label'), (hours(left), 'bold')])
        if state.get('abort_reason'):
            lines.append([(f'Reason: {state["abort_reason"]}', 'err')])
        if state.get('selection'):
            sel = state['selection']
            lines.append([(f'Winners: accuracy={sel.get("accuracy")}  efficiency={sel.get("efficiency")}', 'ok')])
    for gpu in model['system'].get('gpus') or []:
        used, total = (gpu.get('mem_used_mib') or 0) / 1024, (gpu.get('mem_total_mib') or 0) / 1024
        util, temp = gpu.get('util'), gpu.get('temp')
        assign = (state.get('gpus') or {}).get(str(gpu['index']), {})
        obs = assign.get('observation') or {}
        lines.append([(f'GPU {gpu["index"]} ', 'head'), (f'{gpu.get("name", "")[:22]} ', 'dim'),
                      ('util ', 'label'), (f'{fmt(util, 0)}% {bar((util or 0) / 100, 10, g)} ', ''),
                      ('mem ', 'label'), (f'{used:.1f}/{total:.1f} GiB ', ''),
                      ('temp ', 'label'), (f'{fmt(temp, 0)} C ', 'warn' if (temp or 0) >= 78 else 'ok'),
                      (f'{fmt(gpu.get("power"), 0)}/{fmt(gpu.get("power_limit"), 0)} W', '')])
        lines.append([('  job ', 'label'), (str(assign.get('job') or 'idle'), 'bold'),
                      (f'  {obs.get("status", "")} {obs.get("reason", "")}', 'dim')])
    if not model['system'].get('gpus'):
        lines.append([('nvidia-smi unavailable or no GPU telemetry', 'dim')])
    system = model['system']
    mem = system.get('mem')
    lines.append([('CPU ', 'label'), (f'{fmt(system.get("cpu"), 0)}% of {system.get("cpus")}', ''),
                  ('  load ', 'label'), (' '.join(f'{x:.1f}' for x in system['load']) if system.get('load') else '-', ''),
                  ('  RAM ', 'label'), (f'{mem[0]:.0f}/{mem[1]:.0f} GiB' if mem else '-', '')])
    lines.append([(g.h * width, 'dim')])
    jobs = model['jobs']
    if jobs:
        counts = ', '.join(f'{s}={sum(j["job"].get("state") == s for j in jobs)}' for s in
                           ('running', 'queued', 'done', 'failed', 'skipped', 'cancelled'))
        lines.append([('Jobs: ', 'label'), (counts, '')])
        # Show running jobs first and a compact queue; completed jobs stay in the report.
        shown = [j for j in jobs if j['job'].get('state') in ('running', 'failed')]
        queue = [j['id'] for j in jobs if j['job'].get('state') == 'queued']
        if queue:
            lines.append([('Queue: ', 'label'), (' > '.join(queue), 'dim')])
        cols = 2 if width >= 92 else 1
        pw = width // cols - 2
        panels = [panel(j, pw, g, f'theme{i % 3}') for i, j in enumerate(shown)]
        for i in range(0, len(panels), cols):
            group = panels[i:i + cols]
            for k in range(max(len(p) for p in group)):
                row = []
                for p in group:
                    segs = fit(p[k] if k < len(p) else [], pw)
                    row += segs + [(' ' * (pw - sum(len(t) for t, _ in segs) + 2), '')]
                lines.append(row)
            lines.append([(g.h * width, 'dim')])
    for event in model['events']:
        lines.append([(f'{event.get("time", "")} {event.get("text", "")}', 'dim')])
    if state:
        lines.append([(f'Report: {model["report"]}', 'dim')])
    return [fit(line, width) for line in lines]


def run_curses(P: Paths, interval: float, unicode: bool) -> int:
    import curses
    system = System()

    def loop(scr) -> None:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        st = styles(curses)
        scr.timeout(200)
        model, last = None, 0.0
        while True:
            if model is None or time.time() - last >= interval:
                model, last = collect(P, system), time.time()
            h, w = scr.getmaxyx()
            scr.erase()
            for y, line in enumerate(render(model, w, h, unicode)[:h]):
                x = 0
                for text, style in line:
                    text = text[:max(0, w - x - (1 if y == h - 1 else 0))]
                    if text:
                        try:
                            scr.addstr(y, x, text, st.get(style, 0))
                        except curses.error:
                            pass
                    x += len(text)
            scr.refresh()
            ch = scr.getch()
            if ch in (ord('q'), ord('Q'), 27, 3):
                return
            if ch in (ord('r'), ord('R'), curses.KEY_RESIZE):
                last = 0.0

    try:
        curses.wrapper(loop)
    except KeyboardInterrupt:
        pass
    return 0


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(prog='monitor_v4.sh')
    parser.add_argument('--once', action='store_true', help='print one plain frame and exit')
    parser.add_argument('--ascii', action='store_true', help='use ASCII-only display characters')
    parser.add_argument('--interval', type=float, default=2.0, help='refresh interval in seconds')
    args = parser.parse_args(argv[1:argc])
    if args.interval <= 0:
        parser.error('--interval must be positive')
    P = Paths()
    enc = (locale.getpreferredencoding(False) or '') + (sys.stdout.encoding or '')
    unicode = not args.ascii and 'utf' in enc.lower()
    if args.once or not sys.stdout.isatty():
        print(plain(render(collect(P, System()), shutil.get_terminal_size((150, 60)).columns, 10000, unicode)))
        return 0
    try:
        return run_curses(P, args.interval, unicode)
    except Exception as error:
        if type(error).__name__ != 'error':
            raise
        print(f'curses unavailable ({error}); plain frames every {args.interval:g} s (Ctrl+C quits)')
        system = System()
        try:
            while True:
                print('\n' + plain(render(collect(P, system), shutil.get_terminal_size((150, 60)).columns, 10000, unicode)), flush=True)
                time.sleep(args.interval)
        except KeyboardInterrupt:
            return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
