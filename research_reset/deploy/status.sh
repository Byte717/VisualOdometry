#!/usr/bin/env bash
# Read-only monitor: phase, progress, cost, latest results, resources, failures.   usage: status.sh [--follow]
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh" 2>/dev/null
need_venv
RR_RUN="$RR_RUN" py - <<'PY'
import json, os, pathlib
r = pathlib.Path(os.environ['RR_RUN'])


def J(p):
    try:
        return json.loads((r / p).read_text())
    except Exception:
        return None


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


pf = J('preflight_report.json')
print('== preflight:', 'none' if not pf else ('PASSED' if pf['passed'] else 'FAILED at: %s' % (pf.get('blocker') or {}).get('check')), '(CPU quick run)' if pf and pf.get('quick') else '')
s, p = J('status.json'), J('plan.json')
if p:
    print('== plan: tier %s, %d runs, projected %.1f h / $%s, cap %.1f h' % (p['tier'], len(p['runs']), p['projected_hours'], p.get('projected_usd'), p['cap_hours']))
if s:
    print('== status:', json.dumps({k: s.get(k) for k in ('state', 'arm', 'seed', 'step', 'steps', 'loss', 'step_s', 'elapsed_h', 'cost_usd', 'updated')}))
for d in sorted((r / 'arms').glob('*')) if (r / 'arms').exists() else []:
    dn = d / 'done.json'
    print('    %-12s %s' % (d.name, json.loads(dn.read_text())['state'] if dn.exists() else 'in progress / pending'))
res = (r / 'resources.jsonl')
if res.exists() and res.read_text().strip():
    print('== resources:', res.read_text().splitlines()[-1])
pid = r / 'runner.pid'
print('== runner:', 'running (PID %s)' % pid.read_text().strip() if pid.exists() and alive(pid.read_text().strip()) else 'not running',
      ('| ' + (r / 'runner.exit').read_text().strip()) if (r / 'runner.exit').exists() else '')
if (r / 'FATAL.txt').exists():
    print('== FATAL:\n', (r / 'FATAL.txt').read_text()[-1200:])
ev = r / 'events.log'
print('== last events:')
print('\n'.join(ev.read_text().splitlines()[-8:]) if ev.exists() else '(none)')
if (r / 'gate_report.md').exists():
    print('== gate report:\n', (r / 'gate_report.md').read_text())
PY
[ "${1:-}" = "--follow" ] && tail -f "$RR_RUN/events.log"
exit 0
