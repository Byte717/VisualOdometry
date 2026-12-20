"""Overnight experiment supervisor (detached, sequential, one heavy job at a time).

Reads session4/queue/queue.jsonl (appendable while running), runs each job as `python -m depthModelMax.v6.rep.train <args> deadline=<epoch>`, enforces the wall-clock
window (no launch that cannot finish; SIGTERM -> graceful checkpoint at the deadline; SIGKILL after a grace period), monitors memory/swap/thermal indicators and stops
unsafe configurations instead of restarting them. When the queue is empty it calls planner.next_jobs(state) (pre-registered decision rules; reloaded each call).
State: queue/state.json. Log: logs/supervisor.log, logs/health.jsonl.
"""
import importlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
S4 = HERE.parent
REPO = S4.parents[3]
Q = S4 / 'queue'
STATE = Q / 'state.json'
LOG = S4 / 'logs' / 'supervisor.log'
HEALTH = S4 / 'logs' / 'health.jsonl'
HARD_STOP = time.mktime(time.strptime('2026-12-18 08:30:00', '%Y-%m-%d %H:%M:%S'))      # local (EST) time; owner window ends 08:40
NO_LAUNCH_AFTER = HARD_STOP - 10 * 60
sys.path.insert(0, str(HERE))


def log(msg):
    line = f'[{time.strftime("%F %T")}] {msg}'
    print(line, flush=True)
    with open(LOG, 'a') as f:
        f.write(line + '\n')


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {'done': {}, 'failed': {}, 'skipped': {}, 'unsafe': False}


def save_state(s):
    tmp = str(STATE) + '.tmp'
    Path(tmp).write_text(json.dumps(s, indent=1))
    os.replace(tmp, STATE)


def read_queue():
    p = Q / 'queue.jsonl'
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def health():
    h = {'t': time.time()}
    try:
        out = subprocess.run(['memory_pressure'], capture_output=True, text=True, timeout=20).stdout
        h['mem_free_pct'] = float(out.split('System-wide memory free percentage:')[1].split('%')[0])
    except Exception:
        h['mem_free_pct'] = None
    try:
        sw = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True).stdout
        h['swap_used_mb'] = float(sw.split('used = ')[1].split('M')[0])
    except Exception:
        h['swap_used_mb'] = None
    try:
        th = subprocess.run(['pmset', '-g', 'therm'], capture_output=True, text=True, timeout=20).stdout
        h['cpu_speed_limit'] = next((int(l.split('=')[1]) for l in th.splitlines() if 'CPU_Speed_Limit' in l), 100)
        h['therm_note'] = ' | '.join(l.strip() for l in th.splitlines() if l.strip().startswith('Note'))[:200]
    except Exception:
        h['cpu_speed_limit'] = None
    return h


def append_health(h, tag=''):
    with open(HEALTH, 'a') as f:
        f.write(json.dumps({**h, 'tag': tag}) + '\n')


def cooldown_if_hot(max_wait=900):
    waited = 0
    while waited < max_wait:
        h = health()
        if h.get('cpu_speed_limit') is None or h['cpu_speed_limit'] >= 80:
            return
        log(f'thermal: CPU_Speed_Limit {h["cpu_speed_limit"]} - cooling down 60 s'); append_health(h, 'cooldown')
        time.sleep(60); waited += 60


def run_job(job, state):
    args = job['args'] + f' deadline={HARD_STOP}'
    cmd = ['caffeinate', '-i', sys.executable, '-m', 'depthModelMax.v6.rep.train'] + args.split()
    jl = S4 / 'logs' / f'{job["id"]}.log'
    log(f'LAUNCH {job["id"]}: {args} (est {job.get("est_min", "?")} min)')
    env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONWARNINGS': 'ignore'}
    with open(jl, 'a') as fh:
        p = subprocess.Popen(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, env=env)
    t0, bad, last = time.time(), 0, 0
    term_at = None
    while p.poll() is None:
        time.sleep(15)
        now = time.time()
        if now - last > 120:
            h = health(); append_health(h, job['id']); last = now
            unsafe = (h['swap_used_mb'] or 0) > 10000 or (h['mem_free_pct'] is not None and h['mem_free_pct'] < 5)
            bad = bad + 1 if unsafe else 0
            if bad >= 3 and term_at is None:
                log(f'UNSAFE resource state {h}: terminating {job["id"]} gracefully and stopping the queue'); state['unsafe'] = True; save_state(state)
                p.send_signal(signal.SIGTERM); term_at = now
        if now > HARD_STOP and term_at is None:
            log('deadline reached: SIGTERM (graceful checkpoint)'); p.send_signal(signal.SIGTERM); term_at = now
        if term_at is not None and now - term_at > 240 and p.poll() is None:
            log('grace period exceeded: SIGKILL'); p.kill()
    rc = p.returncode
    log(f'EXIT {job["id"]} rc={rc} after {(time.time() - t0) / 60:.1f} min')
    return rc


def main():
    LOG.parent.mkdir(exist_ok=True)
    state = load_state()
    log(f'supervisor start; hard stop {time.strftime("%F %T", time.localtime(HARD_STOP))}; state done={len(state["done"])} failed={len(state["failed"])}')
    idle_rounds = 0
    while time.time() < HARD_STOP and not state.get('unsafe'):
        pend = [j for j in read_queue() if j['id'] not in state['done'] and j['id'] not in state['failed'] and j['id'] not in state['skipped']]
        if not pend:
            try:
                import planner
                importlib.reload(planner)
                added = planner.next_jobs(state, log)
            except Exception as e:
                log(f'planner error: {e!r}'); added = None
            if added == 'COMPLETE':
                log('planner reports the plan complete'); break
            idle_rounds += 1
            if idle_rounds > 20:
                log('queue empty and planner adds nothing: stopping'); break
            time.sleep(30)
            continue
        idle_rounds = 0
        job = pend[0]
        run_dir = S4 / 'experiments' / job['run_id']
        if (run_dir / 'DONE').exists():
            state['done'][job['id']] = 'pre-existing DONE'; save_state(state); continue
        remaining_min = (NO_LAUNCH_AFTER - time.time()) / 60
        if remaining_min < job.get('est_min', 10) * 1.1:
            log(f'SKIP {job["id"]}: est {job.get("est_min")} min does not fit before the no-launch time'); state['skipped'][job['id']] = 'deadline'; save_state(state); continue
        cooldown_if_hot()
        rc = run_job(job, state)
        if rc == 0 and (run_dir / 'DONE').exists():
            state['done'][job['id']] = time.strftime('%F %T')
        elif rc == 75:
            log(f'{job["id"]} stopped for resume (deadline/stop request)')
            break
        else:
            state['failed'][job['id']] = f'rc={rc}'
        save_state(state)
    log('supervisor exit')
    (S4 / 'queue' / 'SUPERVISOR_EXITED').write_text(time.strftime('%F %T'))


if __name__ == '__main__':
    main()
