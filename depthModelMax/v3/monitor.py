"""``./scripts/monitor_v3.sh``: live, READ-ONLY terminal dashboard of the V3 experiments. Standard library only.

    ./scripts/monitor_v3.sh            refresh every 2 s; q / Esc / Ctrl+C close it (training keeps running)
    ./scripts/monitor_v3.sh --once     one plain-text frame (no colours, no terminal control; logs / scripts)
    ./scripts/monitor_v3.sh --ascii    no Unicode box / block characters

It reads only small files that the scheduler and the trainers already write (_v3/state.json, RUN/status.json,
RUN/logs/{metrics,validation,events}.jsonl tails, RUN/checkpoints/best_infer.json) plus nvidia-smi and /proc. It
never writes a file, never takes a lock, never loads a checkpoint and never signals a process, so opening,
closing or losing it (an SSH disconnect) cannot affect training.

Panels: DirectDepth blue, ScaleDepth purple, GeometryFormer green/cyan (extension runs share their parent's
colour); status green when healthy, yellow for warnings, red for failures. Rendering is a pure function of the
collected data (tested without a terminal).
"""

from __future__ import annotations

import argparse
import locale
import os
import shutil
import signal
import sys
import time

from . import procs as Pr
from .config import EXPERIMENTS, extension_name

THEME = {'blue': 'theme0', 'purple': 'theme1', 'green': 'theme2'}
SETS = (('nyu', 'NYU'), ('diode_indoor', 'DIODE in'), ('diode_outdoor', 'DIODE out'))
STATE = {'training': 'RUNNING', 'validating': 'VALIDATING', 'saving': 'SAVING', 'starting': 'STARTING',
         'smoke_test': 'STARTING', 'finished': 'FINISHED', 'stopped': 'STOPPED', 'failed': 'FAILED'}
GOOD = {'RUNNING', 'VALIDATING', 'SAVING', 'STARTING', 'FINISHED', 'EVALUATING'}
WARN = {'QUEUED', 'STOPPED', 'STOPPED (budget)', 'STALLED?', 'SKIPPED', 'WAITING'}


# ----------------------------------------------------------------------------
# Collection (read only)
# ----------------------------------------------------------------------------

class System:
    def __init__(self) -> None:
        self.prev = None

    def cpu(self):
        try:
            with open('/proc/stat') as f:
                v = [int(x) for x in f.readline().split()[1:]]
        except (OSError, ValueError):
            return None
        idle, total = v[3] + (v[4] if len(v) > 4 else 0), sum(v)
        prev, self.prev = self.prev, (idle, total)
        if not prev or total == prev[1]:
            return None
        return 100.0 * (1 - (idle - prev[0]) / (total - prev[1]))

    @staticmethod
    def mem():
        try:
            info = {}
            with open('/proc/meminfo') as f:
                for line in f:
                    k, v = line.split(':', 1)
                    info[k] = int(v.split()[0]) / 2**20
            return info['MemTotal'] - info.get('MemAvailable', 0), info['MemTotal']
        except (OSError, ValueError, KeyError):
            return None

    def read(self) -> dict:
        try:
            load = os.getloadavg()
        except OSError:
            load = None
        return {'gpus': Pr.nvidia_inventory(), 'cpu': self.cpu(), 'mem': self.mem(), 'load': load, 'cpus': os.cpu_count()}


def read_run(P: Pr.Paths, name: str, job: dict | None) -> dict:
    run = P.run(name)
    r: dict = {'name': name, 'exists': run.is_dir(), 'job': job or {}}
    if not r['exists']:
        return r
    r['status'] = Pr.read_json(run / 'status.json', {}) or {}
    r['metrics'] = Pr.tail_jsonl(run / 'logs' / 'metrics.jsonl', 120)
    r['val'] = [x for x in Pr.tail_jsonl(run / 'logs' / 'validation.jsonl', 60, 4 * 2**20) if 'splits' in x]
    r['events'] = Pr.tail_jsonl(run / 'logs' / 'events.jsonl', 30)
    r['best'] = Pr.read_json(run / 'checkpoints' / 'best_infer.json', None)
    r['official'] = (run / 'eval' / 'official_eval.json').is_file()
    try:
        r['heartbeat_age'] = time.time() - (run / 'heartbeat').stat().st_mtime
    except OSError:
        r['heartbeat_age'] = None
    return r


def supervisor(P: Pr.Paths) -> dict:
    rec = Pr.read_json(P.state / 'supervisor.json', {}) or {}
    alive = bool(rec.get('pid')) and Pr.process_matches(rec['pid'], 'depthModelMax.v3.scheduler')
    return {**rec, 'alive': alive}


def collect(P: Pr.Paths, system: System) -> dict:
    st = Pr.read_json(P.state / 'state.json', {}) or {}
    jobs = st.get('jobs') or {}
    runs = []
    for e in EXPERIMENTS:
        r = read_run(P, e.name, jobs.get(e.name))
        r['exp'] = {'title': e.title, 'arch': e.arch, 'theme': THEME[e.colour], 'branches': e.branches}
        runs.append(r)
        ext = extension_name(e.name)
        if ext in jobs:
            rx = read_run(P, ext, jobs.get(ext))
            rx['exp'] = {'title': e.title + ' +ext', 'arch': e.arch, 'theme': THEME[e.colour], 'branches': ('continuation',)}
            runs.append(rx)
    return {'time': time.time(), 'state': st, 'runs': runs, 'system': system.read(), 'supervisor': supervisor(P),
            'events': (st.get('events') or [])[-5:]}


# ----------------------------------------------------------------------------
# Rendering (pure)
# ----------------------------------------------------------------------------

class Glyphs:
    def __init__(self, unicode: bool) -> None:
        u = unicode
        self.full, self.empty = ('█', '░') if u else ('#', '.')
        self.spark = '▁▂▃▄▅▆▇█' if u else '_.-~=*#@'
        self.down, self.up, self.flat = ('▼', '▲', '•') if u else ('v', '^', '-')
        self.h = '─' if u else '-'
        self.dot = '●' if u else '*'


def fmt(v, d: int = 4, dash: str = '-') -> str:
    if v is None:
        return dash
    try:
        return f'{float(v):.{d}f}'
    except (TypeError, ValueError):
        return str(v)


def hours(h) -> str:
    if h is None:
        return '-'
    h = float(h)
    return f'{int(h)}h{int(round((h - int(h)) * 60)):02d}' if h >= 0 else '-'


def bar(frac: float, width: int, g: Glyphs) -> str:
    frac = max(0.0, min(1.0, frac))
    n = int(round(frac * width))
    return g.full * n + g.empty * (width - n)


def spark(values: list[float], width: int, g: Glyphs) -> str:
    v = [x for x in values if isinstance(x, (int, float))][-width:]
    if len(v) < 2:
        return ''
    lo, hi = min(v), max(v)
    span = hi - lo or 1.0
    return ''.join(g.spark[min(len(g.spark) - 1, int((x - lo) / span * (len(g.spark) - 1)))] for x in v)


def trend(values: list[float], g: Glyphs) -> tuple[str, str]:
    v = [x for x in values if isinstance(x, (int, float))]
    if len(v) < 8:
        return g.flat, 'dim'
    k = len(v) // 2
    a, b = sum(v[:k]) / k, sum(v[k:]) / (len(v) - k)
    if b < a * 0.98:
        return g.down, 'ok'
    if b > a * 1.02:
        return g.up, 'warn'
    return g.flat, 'dim'


def run_state(r: dict, now: float) -> str:
    job = r.get('job') or {}
    js = job.get('status')
    ts = (r.get('status') or {}).get('state')
    if js == 'queued' or (not r.get('exists') and js is None):
        return 'QUEUED' if js == 'queued' else 'NOT PLANNED'
    if js == 'running':
        s = STATE.get(ts, 'STARTING')
        age = r.get('heartbeat_age')
        if s == 'RUNNING' and age is not None and age > 600:
            return 'STALLED?'
        return s
    return {'finished': 'FINISHED', 'stopped_budget': 'STOPPED (budget)', 'stopped_user': 'STOPPED', 'gave_up': 'FAILED',
            'skipped': 'SKIPPED'}.get(js, STATE.get(ts, (ts or 'UNKNOWN').upper()))


def state_style(s: str) -> str:
    return 'ok' if s in GOOD else ('warn' if s in WARN else 'err')


def panel(r: dict, width: int, g: Glyphs, now: float, state: dict) -> list[list[tuple[str, str]]]:
    L: list[list[tuple[str, str]]] = []
    ex = r['exp']
    th = ex['theme']
    s = run_state(r, now)
    job = r.get('job') or {}
    ts = r.get('status') or {}
    gpu = job.get('gpu')
    L.append([(f'{g.dot} {ex["title"]} ', th + '_bold'), (f'[{s}]', state_style(s) + '_bold'),
              (f'  GPU {gpu}' if gpu is not None else '  GPU -', 'label')])
    L.append([(f'{r["name"]}: ' + ' + '.join(ex['branches']), 'dim')])
    if (r.get('status') or {}).get('ablation'):
        L.append([(f'ABLATION {r["status"]["ablation"]} (not part of the primary comparison)', 'warn')])
    if not r.get('exists'):
        plan = (state.get('plan') or {}).get('estimated_spans_h', {}).get(ex['arch'])
        L.append([('waiting in the queue' + (f'; est. start +{plan[0]:.1f} h' if plan else ''), 'dim')])
        if job.get('reason'):
            L.append([(job['reason'][:width], 'warn')])
        return L
    step, total = ts.get('step') or 0, ts.get('total_steps') or (job.get('plan') or {}).get('total_steps') or 1
    stage = ts.get('stage')
    blocks = ts.get('blocks')
    st_txt = ('frozen backbone' if stage == 2 else f'fine-tune ({"all" if blocks == -1 else blocks} blocks)') if stage else '-'
    if (ts.get('extension') or job.get('kind') == 'extension'):
        st_txt = 'extension (continued training)'
    w = max(8, width - 30)
    L.append([('stage ', 'label'), (st_txt, ''), ('  step ', 'label'), (f'{step:,}/{total:,}', 'bold')])
    L.append([(bar(step / max(1, total), w, g), th), (f' {100 * step / max(1, total):5.1f}%', '')])
    m = r.get('metrics') or []
    losses = [x.get('total') for x in m]
    last = m[-1] if m else {}
    arrow, ast = trend(losses, g)
    L.append([('loss ', 'label'), (fmt(last.get('total')), 'bold'), (f' {arrow} ', ast), (spark(losses, max(4, width - 22), g), th)])
    L.append([('img/s ', 'label'), (fmt(last.get('img_s'), 1), 'bold'), ('  batch ', 'label'),
              (f'{job.get("micro", "?")}x{job.get("accum", "?")}', ''), ('  peak ', 'label'),
              (f'{fmt(last.get("reserved_gib"), 1)} GiB', '')])
    el, bl = ts.get('elapsed_h'), ts.get('budget_left_h')
    nv = ts.get('next_val_s')
    L.append([('elapsed ', 'label'), (hours(el), ''), ('  budget left ', 'label'), (hours(bl), ''),
              ('  next val ', 'label'), (f'{int(nv // 60)} min' if isinstance(nv, (int, float)) else '-', '')])
    best = ts.get('best') or r.get('best') or {}
    L.append([('best ', 'label'), (f'step {best.get("step", "-")}', ''), ('  geomean ', 'label'),
              (fmt(best.get('score')), 'ok' if best else 'dim'), ('  core ', 'label'), (fmt(best.get('score_core')), '')])
    lv = r.get('val')[-1] if r.get('val') else None
    if lv:
        sp = lv.get('splits', {})
        L.append([(f'latest val @ step {lv.get("step")}', 'label')])
        for key, lab in SETS:
            x = sp.get(key) or {}
            L.append([(f'  {lab:9s}', 'label'), (f'AbsRel {fmt(x.get("abs_rel"))}', 'bold'),
                      (f'  d1 {fmt(x.get("d1"), 3)}  RMSE {fmt(x.get("rmse"), 3)}', '')])
        n = sp.get('nyu') or {}
        if ex['arch'] in ('scale', 'geometry'):
            L.append([('  scale ', 'label'), (f'g_err {fmt(n.get("g_err"), 3)}  |s| {fmt(n.get("local_abs"), 3)}  '
                                              f'f-sens {fmt(n.get("focal_sensitivity"), 2)}  bias {fmt(n.get("scale_bias"), 3)}', '')])
        if ex['arch'] == 'geometry':
            L.append([('  geom  ', 'label'), (f'gate {fmt(n.get("gate_mean"), 2)}  tokens {fmt(n.get("active_tokens"), 0)}  '
                                              f'H {fmt(n.get("token_entropy"), 2)}  valid {fmt(n.get("plane_valid_frac"), 2)}', '')])
            L.append([('        ', 'label'), (f'surface {fmt(n.get("surface_abs_rel"), 3)} vs free {fmt(n.get("freeform_abs_rel"), 3)}', '')])
        gap = (lv.get('generalisation_gap') or {}).get('nyu')
        if gap:
            L.append([('  NYU val/train ', 'label'), (f'{gap["ratio"]:.2f}x', 'warn' if gap['ratio'] > 2 else '')])
    else:
        L.append([('no validation yet', 'dim')])
    warns = [e for e in (r.get('events') or []) if e.get('kind') in ('warning', 'error')][-2:]
    for e in warns:
        L.append([(f'! {e["time"][11:16]} {e["text"]}'[:width], 'warn' if e['kind'] == 'warning' else 'err')])
    if job.get('reason') and s in ('FAILED', 'STOPPED', 'SKIPPED', 'STOPPED (budget)'):
        L.append([(job['reason'][:width], state_style(s))])
    return L


def comparison(runs: list[dict]) -> list[list[tuple[str, str]]]:
    initial = [r for r in runs if not r['name'].endswith('_ext') and r.get('val')]
    L = []
    if len(initial) < 2:
        return L
    common = set.intersection(*[set(v['step'] for v in r['val']) for r in initial])
    if common:
        s = max(common)
        L.append([(f'Matched step {s:,} ', 'head'), ('(same images, same LR curve)', 'dim')])
        for r in initial:
            v = next(x for x in r['val'] if x['step'] == s)
            sp = v.get('splits', {})
            L.append([(f'  {r["exp"]["title"]:15s}', r['exp']['theme']), (f'geomean {fmt(v.get("score"))}  ', 'bold'),
                      ('  '.join(f'{lab} {fmt((sp.get(k) or {}).get("abs_rel"))}' for k, lab in SETS), '')])
    else:
        L.append([('No common validation step yet; latest values below are NOT step-matched', 'warn')])
        for r in initial:
            v = r['val'][-1]
            L.append([(f'  {r["exp"]["title"]:15s}', r['exp']['theme']), (f'step {v["step"]:,}  geomean {fmt(v.get("score"))}', '')])
    return L


def system_lines(model: dict, width: int, g: Glyphs) -> list[list[tuple[str, str]]]:
    sysi, st = model['system'], model['state']
    L = []
    for gp in sysi.get('gpus') or []:
        mem = (gp.get('mem_used_mib') or 0) / 1024
        tot = (gp.get('mem_total_mib') or 0) / 1024
        temp = gp.get('temp') or 0
        L.append([(f'GPU {gp["index"]} ', 'head'), (f'{gp["name"][:22]:22s} ', 'dim'), ('util ', 'label'),
                  (f'{fmt(gp.get("util"), 0):>3s}% {bar((gp.get("util") or 0) / 100, 10, g)} ', ''),
                  ('mem ', 'label'), (f'{mem:4.1f}/{tot:4.1f} GiB ({tot - mem:4.1f} free) ', ''), ('temp ', 'label'),
                  (f'{temp:.0f} C', 'err' if temp >= 83 else ('warn' if temp >= 78 else 'ok')),
                  (f'  {fmt(gp.get("power"), 0)}/{fmt(gp.get("power_limit"), 0)} W  {fmt(gp.get("sm_mhz"), 0)} MHz', '')])
    if not sysi.get('gpus'):
        L.append([('nvidia-smi not available on this machine', 'dim')])
    mem = sysi.get('mem')
    L.append([('CPU ', 'label'), (f'{fmt(sysi.get("cpu"), 0)}% of {sysi.get("cpus")}', ''), ('  load ', 'label'),
              (' '.join(f'{x:.1f}' for x in sysi['load']) if sysi.get('load') else '-', ''), ('  RAM ', 'label'),
              (f'{mem[0]:.0f}/{mem[1]:.0f} GiB' if mem else '-', '')])
    if st:
        dl = float(st.get('deadline_epoch') or 0)
        left = max(0.0, dl - model['time']) / 3600
        sup = model['supervisor']
        total_img = sum(((r.get('metrics') or [{}])[-1] or {}).get('img_s') or 0 for r in model['runs']
                        if (r.get('job') or {}).get('status') == 'running')
        L.append([('budget left ', 'label'), (hours(left), 'bold'), (f' of {st.get("budget_hours", 0):g} h', 'dim'),
                  ('  deadline ', 'label'), (time.strftime('%a %H:%M', time.localtime(dl)) if dl else '-', ''),
                  ('  combined ', 'label'), (f'{total_img:.1f} img/s', 'bold'), ('  scheduler ', 'label'),
                  ('alive' if sup.get('alive') else ('finished' if st.get('finished') else 'NOT RUNNING'),
                   'ok' if sup.get('alive') or st.get('finished') else 'err')])
        q = []
        for gi, queue in enumerate(st.get('queues') or []):
            gidx = (st.get('gpus') or [{}] * 2)[gi].get('index', gi)
            items = ' > '.join(f'{(st["jobs"][n].get("title") or n)[:14]}:{st["jobs"][n]["status"][:4]}' for n in queue)
            q.append(f'GPU {gidx}: {items}')
        evs = [j for j in (st.get('jobs') or {}).values() if j.get('kind') == 'eval']
        if evs:
            q.append('eval: ' + ', '.join(f'{j["of"][3:]}:{j["status"][:4]}' for j in evs))
        for line in q:
            L.append([('queue ', 'label'), (line[:width - 6], '')])
        hot = [gp for gp in sysi.get('gpus') or [] if (gp.get('temp') or 0) >= 83]
        if hot:
            L.append([('! thermal warning: ' + ', '.join(f'GPU {gp["index"]} {gp["temp"]:.0f} C' for gp in hot)
                       + ' (older runs reached 83-84 C; check airflow; power limits are never changed)', 'err')])
        for e in model.get('events') or []:
            L.append([(f'{e["time"][5:16]} {e["text"]}'[:width], 'dim')])
    else:
        L.append([('No V3 experiment yet: run ./scripts/train_v3.sh', 'warn')])
    return L


def render(model: dict, width: int, height: int, unicode: bool = True) -> list[list[tuple[str, str]]]:
    g = Glyphs(unicode)
    width = max(60, width)
    out: list[list[tuple[str, str]]] = [[('DepthModelMax V3', 'head'), ('  Scale-Geometry Token Transformer  ', 'dim'),
                                         (time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(model['time'])), 'label'),
                                         ('   q quits (training keeps running)', 'dim')]]
    out.append([(g.h * width, 'dim')])
    runs = model['runs']
    cols = 3 if width >= 3 * 46 else (2 if width >= 2 * 46 else 1)
    pw = width // cols - 2
    panels = [panel(r, pw, g, model['time'], model['state']) for r in runs]
    for i in range(0, len(panels), cols):
        group = panels[i:i + cols]
        rows = max(len(p) for p in group)
        for k in range(rows):
            line: list[tuple[str, str]] = []
            for p in group:
                segs = fit(p[k] if k < len(p) else [], pw)
                used = sum(len(t) for t, _ in segs)
                line += segs + [(' ' * (pw - used + 2), '')]
            out.append(line)
        out.append([(g.h * width, 'dim')])
    comp = comparison(runs)
    if comp:
        out += comp
        out.append([(g.h * width, 'dim')])
    out += system_lines(model, width, g)
    return [fit(line, width) for line in out]


def fit(segs: list[tuple[str, str]], width: int) -> list[tuple[str, str]]:
    out, used = [], 0
    for t, s in segs:
        if used >= width:
            break
        t = t[:width - used]
        out.append((t, s))
        used += len(t)
    return out


def plain(frame) -> str:
    return '\n'.join(''.join(t for t, _ in line).rstrip() for line in frame)


# ----------------------------------------------------------------------------
# Terminal
# ----------------------------------------------------------------------------

def styles(curses) -> dict:
    A = curses
    attrs = {'': 0, 'bold': A.A_BOLD, 'dim': A.A_DIM, 'label': A.A_DIM, 'head': A.A_BOLD, 'ok': 0, 'warn': A.A_BOLD,
             'err': A.A_REVERSE, 'theme0': A.A_BOLD, 'theme1': A.A_BOLD, 'theme2': A.A_BOLD}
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
                     'theme2': 43 if rich else curses.COLOR_GREEN, 'ok': 41 if rich else curses.COLOR_GREEN,
                     'warn': 220 if rich else curses.COLOR_YELLOW, 'err': 203 if rich else curses.COLOR_RED,
                     'head': 45 if rich else curses.COLOR_CYAN}
            for n, (name, colour) in enumerate(pairs.items(), start=1):
                curses.init_pair(n, colour, bg)
                attrs[name] = curses.color_pair(n) | (A.A_BOLD if name in ('head', 'err') else 0)
        except curses.error:
            pass
    for name in list(attrs):
        attrs[name + '_bold'] = attrs[name] | A.A_BOLD
    return attrs


def run_curses(P: Pr.Paths, interval: float, unicode: bool) -> int:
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
            frame = render(model, w, h, unicode)
            scr.erase()
            for y, line in enumerate(frame[:h]):
                x = 0
                for text, style in line:
                    room = w - x - (1 if y == h - 1 else 0)
                    if room <= 0:
                        break
                    text = text[:room]
                    try:
                        scr.addstr(y, x, text, st.get(style, 0))
                    except curses.error:
                        pass
                    x += len(text)
            scr.refresh()
            ch = scr.getch()
            if ch in (ord('q'), ord('Q'), 27, 3):
                return
            if ch == curses.KEY_RESIZE:
                try:
                    curses.update_lines_cols()
                except AttributeError:
                    pass
            elif ch in (ord('r'), ord('R')):
                last = 0.0

    def leave(*_):
        raise SystemExit(0)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(sig, leave)
        except (ValueError, OSError):
            pass
    try:
        curses.wrapper(loop)
    except KeyboardInterrupt:
        pass
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog='monitor_v3.sh')
    p.add_argument('--once', action='store_true', help='print one plain frame and exit')
    p.add_argument('--ascii', action='store_true')
    p.add_argument('--interval', type=float, default=2.0)
    a = p.parse_args(argv)
    P = Pr.Paths()
    enc = (locale.getpreferredencoding(False) or '') + (sys.stdout.encoding or '')
    unicode = not a.ascii and 'utf' in enc.lower()
    if a.once or not sys.stdout.isatty():
        system = System()
        system.cpu()
        time.sleep(0.2)
        size = shutil.get_terminal_size((150, 60))
        print(plain(render(collect(P, system), size.columns, 10_000, unicode)))
        return 0
    locale.setlocale(locale.LC_ALL, '')
    try:
        return run_curses(P, a.interval, unicode)
    except Exception as error:  # noqa: BLE001  e.g. TERM without terminfo: plain frames instead
        if type(error).__name__ != 'error':
            raise
        print(f'curses unavailable ({error}); plain frames every {a.interval:g} s (Ctrl+C quits)')
        system = System()
        try:
            while True:
                size = shutil.get_terminal_size((150, 60))
                print('\n' + plain(render(collect(P, system), size.columns, 10_000, unicode)), flush=True)
                time.sleep(a.interval)
        except KeyboardInterrupt:
            return 0


if __name__ == '__main__':
    sys.exit(main())
