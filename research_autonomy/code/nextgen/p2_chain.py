"""X38 P2 chain waiter (Y2; runs on the Mac; P2_RULES.md v3.1, frozen at 2de64ed1). The ten P2 Slurm jobs are submitted once (ids in
results/x38_p2/chain/state.json, 'jobs'), every job after the first held, each chained with -d afterok as a safety net. This waiter releases
the held jobs one by one when the frozen rules allow it, runs the CPU steps (k on ilab3, PC5) and the Mac readouts, and keeps
experiments/X38_nextgen/P2_RESULT.md current. It never cancels a job; it only releases P2 jobs it holds.
Release of a P2 job needs: its prerequisites COMPLETED with exit 0:0; its gate (J1: labels complete, k, the step-1 readouts written, PC4,
preflight memory <= 20 GiB; J2: identity PASS and the pool digest; EV*: all training done); GPUs: the peak our other jobs (X38a, labelling) may hold
at once from now on (their dependency chains read as parallel lanes; arrays expanded) + P2's running and released + its own <= our limit
(4; 6 while an X38a job runs or may start, lead ruling 2026-12-30), and P2's <= 2; a released P2 job that has not started is held again
if that sum would exceed the limit (X38a keeps priority through --nice=10 on every P2 job); and section 11's stop rule: (i) spent + the
projections of every unfinished item <= 18 GPU-h, (ii) its ceiling (-t x GPUs) <= 18 - spent - the ceilings of the other running or
released P2 jobs, the -t shortened when needed (never below its projection).
Exit 0: final readout written. Exit 1: a failure or a stop (reason in P2_RESULT.md and on stdout). Exit 3: lost the cluster.
Exit 4: the iLab login expired (3 consecutive NOT LOGGED IN polls); restart after ilab login, the state is re-read.
Every text copied from the cluster has the login name replaced by $USER.
usage: python p2_chain.py [--once] [--dry] [--poll=150]"""
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RA = HERE.parents[1]
REPO = RA.parent
RES = RA / 'results' / 'x38_p2'
CH = RES / 'chain'
STATE = CH / 'state.json'
MD = RA / 'experiments' / 'X38_nextgen' / 'P2_RESULT.md'
ILAB = os.path.expanduser('~/.local/bin/ilab')
PY = str(REPO / '.venv' / 'bin' / 'python')
SCRUB = re.compile(r'(?<![A-Za-z0-9])va\d{3}(?!\d)')
CAP, MAXP2, MAXOURS, MAXOURS_X38A = 18.0, 2, 4, 6           # lead ruling 2026-12-30: up to 6 of ours while X38a runs (group limit 8)
SETS = 'ZEDD,RELLIS-3D,FIORD,InSpaceType,CARLA,Infinigen,ORAD-3D'
V = 'export VO=/common/users/$USER/vo NG=/freespace/local/$USER/ng; C=$VO/code/ra_y2'
COMMIT = '2de64ed1e75f903e41176b4c20db654bea01bf80'
JOBS = [('E1', 'vitb_init evaluation (U + K)', 1, .85), ('E2', 'moge2 evaluation (U)', 1, .8), ('E3', 'parity evaluation (5%, U + K)', 1, .05),
        ('PRE', 'preflight (online, batch 2)', 1, .2), ('J1', 'p2a_s0 training, 500 steps + identity', 2, 2.0), ('J2', 'p2b_s0 training', 2, 5.8),
        ('J3', 'p2b_s1 training', 2, 5.8), ('EVA', 'p2a_s0 evaluation (5%, U + K)', 1, .05), ('EVB0', 'p2b_s0 evaluation (U + K)', 1, .85),
        ('EVB1', 'p2b_s1 evaluation (U + K)', 1, .85)]
GPUS = {n: g for n, _, g, _ in JOBS}
PREREQ = {'E1': [], 'E2': [], 'E3': [], 'PRE': [], 'J1': ['E1', 'E2', 'E3', 'PRE'], 'J2': ['J1'], 'J3': ['J2'],
          'EVA': ['J1', 'J3'], 'EVB0': ['J2', 'J3'], 'EVB1': ['J3']}
RUN_OF = {'J1': 'p2a_s0', 'J2': 'p2b_s0', 'J3': 'p2b_s1'}
BAD = ('FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE')


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def scrub(s: str) -> str:
    return SCRUB.sub('$USER', s)


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def rr(host: str, cmd: str, timeout: int = 600):
    """Run a command on an iLab host; (exit, scrubbed stdout, scrubbed stderr); exit 255 on a lost connection or timeout."""
    try:
        p = subprocess.run([ILAB, 'run', host, cmd], capture_output=True, text=True, timeout=timeout)
        return p.returncode, scrub(p.stdout), scrub(p.stderr)
    except subprocess.TimeoutExpired:
        return 255, '', 'timeout'


class Lost(Exception):
    pass


class NotLoggedIn(Exception):
    pass


NOT_IN = 'NOT LOGGED IN'
HELD_REASONS = ('JobHeldUser', 'JobHeldAdmin', 'DependencyNeverSatisfied')


def our_cap(sq: list) -> int:
    """Our GPU limit: 6 while an X38a job is running or may start (lead ruling 2026-12-30), else 4. sq: squeue rows [id, name, state, reason, limit]."""
    live = any(r[1].startswith('x38a') and (r[2] == 'RUNNING' or r[3].split(',')[0].strip() not in HELD_REASONS) for r in sq)
    return MAXOURS_X38A if live else MAXOURS


def demand(running: dict, pending: list, p2ids: set):
    """Peak number of GPUs our non-P2 jobs (X38a, labelling) may hold at once from now on. running: {job id: GPUs}; pending: [(job id,
    GPUs, dependency text, reason)], array tasks expanded. Every running or startable job is on level 0, a job waiting on a dependency one
    level after the deepest of its unfinished prerequisites (parallel chains share levels); the peak is the largest level sum.
    Held jobs are left out. Returns (peak, {level: GPUs})."""
    jobs = {j: (g, set()) for j, g in running.items()}
    for j, g, dep, reason in pending:
        r0 = reason.split(',')[0].strip()
        if r0 in HELD_REASONS:
            continue
        jobs[j] = (g, set(re.findall(r'after\w*:(\d+)', dep)) if r0 == 'Dependency' else set())
    jobs = {j: v for j, v in jobs.items() if j.split('_')[0] not in p2ids}
    by_base = {}
    for j in jobs:
        by_base.setdefault(j.split('_')[0], []).append(j)
    memo = {}

    def depth(j, seen):
        if j in memo:
            return memo[j]
        pre = [d for b in jobs[j][1] for d in by_base.get(b, []) if d != j and d not in seen]
        memo[j] = 0 if not pre else 1 + max(depth(d, seen | {j}) for d in pre)
        return memo[j]
    levels = {}
    for j, (g, _) in jobs.items():
        levels[depth(j, frozenset())] = levels.get(depth(j, frozenset()), 0) + g
    return (max(levels.values()) if levels else 0), dict(sorted(levels.items()))


class Chain:
    def __init__(self, dry: bool):
        self.dry = dry
        self.s = json.loads(STATE.read_text())
        self.s.setdefault('events', [])
        self.s.setdefault('proj', {n: p for n, _, _, p in JOBS})
        self.s.setdefault('released', ['E1'])
        self.s.setdefault('gates', {})
        self.fails = 0
        self.maxours, self.demand = MAXOURS, 0

    # ---------------------------------------------------------------- bookkeeping
    def event(self, msg: str):
        print(f'{now()} {msg}', flush=True)
        self.s['events'].append(f'{now()} {msg}')

    def save(self):
        atomic_write(STATE, json.dumps(self.s, indent=1))
        atomic_write(MD, render(self.s))

    def remote(self, host, cmd, timeout=600):
        for _ in range(3):
            c, out, err = rr(host, cmd, timeout)
            if NOT_IN in err or NOT_IN in out:
                raise NotLoggedIn(err.strip()[-200:])
            if c != 255:
                self.fails = 0
                return c, out, err
            time.sleep(20)
        self.fails += 1
        if self.fails >= 8:
            raise Lost(err[-300:])
        return None

    # ---------------------------------------------------------------- cluster state
    def poll(self) -> bool:
        ids = ','.join(str(self.s['jobs'][n]) for n, *_ in JOBS)
        r = self.remote('ilab1', f'squeue -u $USER -h -o "%i|%j|%T|%r|%l"; echo "=== ALLOC"; squeue -u $USER -h -r -t R -O "JobArrayID:24,tres-alloc:160"; '
                                  f'echo "=== PEND"; squeue -u $USER -h -r -t PD -O "JobArrayID:24,tres-per-job:40,tres-per-node:40,Dependency:3000,Reason:100"; '
                                  f'echo "=== SACCT"; sacct -X -n -P -j {ids} -o JobID,State,ExitCode,ElapsedRaw,AllocTRES,TimelimitRaw,Start,End')
        if r is None or '=== SACCT' not in r[1] or '=== PEND' not in r[1]:
            return False
        out = r[1]
        sq, rest = out.split('=== ALLOC')
        al, rest = rest.split('=== PEND')
        pe, sa = rest.split('=== SACCT')
        self.sq = [ln.split('|') for ln in sq.strip().splitlines() if ln.count('|') == 4]
        self.maxours = our_cap(self.sq)
        running = {}
        for ln in al.strip().splitlines():
            f = ln.split()
            m = re.search(r'gres/gpu=(\d+)', ln)
            if f:
                running[f[0]] = int(m.group(1)) if m else 0
        ours = sum(running.values())
        self.ours_gpus = ours
        pending = []
        for ln in pe.strip().splitlines():
            f = ln.split(None, 4)
            if len(f) < 5:
                continue
            m = re.search(r'gpu(?::[A-Za-z0-9_]+)?[:=](\d+)', f[1]) or re.search(r'gpu(?::[A-Za-z0-9_]+)?[:=](\d+)', f[2])
            pending.append((f[0], int(m.group(1)) if m else 0, f[3], f[4]))
        self.demand, levels = demand(running, pending, {str(v) for v in self.s['jobs'].values()})
        elig = self.demand
        acct = {}
        for ln in sa.strip().splitlines():
            f = ln.split('|')
            if len(f) < 8:
                continue
            g = re.search(r'gres/gpu=(\d+)', f[4])
            acct[f[0]] = dict(state=f[1].split()[0], exit=f[2], elapsed=int(f[3] or 0), gpus=int(g.group(1)) if g else 0,
                              limit_min=int(f[5]) if f[5].isdigit() else None, start=f[6], end=f[7])
        self.st = {}
        for n, *_ in JOBS:
            a = acct.get(str(self.s['jobs'][n]), {})
            q = next((x for x in self.sq if x[0] == str(self.s['jobs'][n])), None)
            self.st[n] = dict(a, reason=q[3] if q else None, sq_state=q[2] if q else None, held=bool(q and q[3] == 'JobHeldUser'))
        self.s['status'] = {n: {k: v for k, v in self.st[n].items() if k in ('state', 'exit', 'elapsed', 'gpus', 'limit_min', 'start', 'end', 'reason')}
                            for n in self.st}
        self.s['ours_gpus'], self.s['other_demand'], self.s['other_levels'], self.s['our_cap'], self.s['polled'] = ours, elig, levels, self.maxours, now()
        self.s.pop('ours_pending_gpus', None)
        return True

    def gpu_h(self, n):
        a = self.st[n]
        return (a.get('elapsed') or 0) * (a.get('gpus') or GPUS[n]) / 3600 if a.get('state') not in (None, 'PENDING') else 0.0

    def ceiling(self, n):
        return (self.st[n].get('limit_min') or 0) * GPUS[n] / 60

    def done_ok(self, n):
        a = self.st[n]
        return a.get('state') == 'COMPLETED' and a.get('exit') == '0:0'

    def failed(self, n):
        a = self.st[n]
        return a.get('state') in BAD or (a.get('state') == 'COMPLETED' and a.get('exit') != '0:0')

    def ledger(self):
        spent = sum(self.gpu_h(n) for n, *_ in JOBS)
        finished = sum(self.gpu_h(n) for n, *_ in JOBS if self.st[n].get('state') not in (None, 'PENDING', 'RUNNING'))
        self.s['ledger'] = dict(spent=round(spent, 3), finished=round(finished, 3), cap=CAP,
                                projected_total=round(self.projected_total(), 3))

    def projected_total(self):
        tot = 0.0
        for n, *_ in JOBS:
            a = self.st[n]
            if a.get('state') in ('COMPLETED',) or a.get('state') in BAD:
                tot += self.gpu_h(n)
            elif a.get('state') == 'RUNNING':
                tot += max(self.gpu_h(n), self.s['proj'][n])
            else:
                tot += self.s['proj'][n]
        return tot

    # ---------------------------------------------------------------- releases
    def p2_counts(self, exclude=None):
        run = sum(GPUS[m] for m, *_ in JOBS if m != exclude and self.st[m].get('sq_state') == 'RUNNING')
        pend = sum(GPUS[m] for m, *_ in JOBS if m != exclude and self.st[m].get('sq_state') == 'PENDING' and not self.st[m].get('held')
                   and (self.st[m].get('reason') or '').split(',')[0] not in HELD_REASONS)
        return run, pend

    def can_release(self, n):
        if n in self.s['released']:
            return (False, 'held outside the waiter: left held') if self.st[n].get('held') else (False, 'not held')
        if not self.st[n].get('held'):
            return False, 'not held'
        for p in PREREQ[n]:
            if not self.done_ok(p):
                return False, f'waiting for {p}'
        gate = {'J1': 'step1', 'J2': 'identity', 'J3': 'run_J2', 'EVA': 'run_J3', 'EVB0': 'run_J3', 'EVB1': 'run_J3'}.get(n)
        if gate and not self.s['gates'].get(gate):
            return False, f'gate {gate}'
        g = GPUS[n]
        p2_running, p2_pending = self.p2_counts(exclude=n)
        if p2_running + p2_pending + g > MAXP2:
            return False, 'P2 GPUs'
        if self.demand + p2_running + p2_pending + g > self.maxours:
            return False, (f'our GPUs: X38a/labelling may hold {self.demand} at once (by dependency level {self.s.get("other_levels")}), '
                           f'P2 {p2_running} running + {p2_pending} released; our limit {self.maxours}')
        if self.projected_total() > CAP:                                                     # stop rule (i)
            return False, 'STOP (i)'
        busy = sum(self.ceiling(m) if self.st[m].get('state') in ('RUNNING', 'PENDING') and m in self.s['released'] else self.gpu_h(m)
                   for m, *_ in JOBS if m != n)
        room = CAP - busy                                                                    # stop rule (ii)
        if self.ceiling(n) > room:
            minutes = int(room * 60 / g)
            if minutes < self.s['proj'][n] * 60 / g * 1.05:
                return False, f'STOP (ii): room {room:.2f} GPU-h < projection'
            return True, f'shorten:{minutes}'
        return True, 'ok'

    def rehold(self):
        """A released P2 job that has not started is put on hold again when X38a/labelling + P2 could exceed our limit (never a running one)."""
        p2_running, _ = self.p2_counts()
        pend = [m for m, *_ in JOBS if m in self.s['released'] and self.st[m].get('sq_state') == 'PENDING' and not self.st[m].get('held')]
        while pend and self.demand + p2_running + sum(GPUS[m] for m in pend) > self.maxours:
            n = pend.pop()
            jid = self.s['jobs'][n]
            if self.dry:
                print(f'[dry] would hold {n} again')
                continue
            r = self.remote('ilab1', f'scontrol hold {jid} && echo HELD')
            if r and 'HELD' in r[1]:
                self.s['released'].remove(n)
                self.st[n]['held'], self.st[n]['reason'] = True, 'JobHeldUser'
                self.event(f'held {n} ({jid}) again before it started: X38a/labelling may hold {self.demand} GPUs at once '
                           f'(levels {self.s.get("other_levels")}), P2 {p2_running} running; our total would exceed {self.maxours}')
            else:
                self.event(f'could not hold {n} ({jid}) again (it may have started): {(r or ("", "", ""))[2][-200:]}')

    def release(self):
        self.rehold()
        self.s['waiting'] = {}
        for n, *_ in JOBS:
            ok, why = self.can_release(n)
            if why.startswith('STOP'):
                self.stop(f'stop rule before {n}: {why}; ledger {self.s.get("ledger")}')
            if not ok:
                if why != 'not held':
                    self.s['waiting'][n] = why
                continue
            jid = self.s['jobs'][n]
            if self.dry:
                print(f'[dry] would release {n} ({why})')
                continue
            if why.startswith('shorten:'):
                m = int(why.split(':')[1])
                u = self.remote('ilab1', f'scontrol update JobId={jid} TimeLimit={m} && echo UPDATED')
                if not u or 'UPDATED' not in u[1]:
                    continue
                self.event(f'{n} ({jid}): time limit shortened to {m} min (stop rule ii)')
                self.st[n]['limit_min'] = m
            r = self.remote('ilab1', f'scontrol release {jid} && echo RELEASED')
            if r and 'RELEASED' in r[1]:
                self.s['released'].append(n)
                self.st[n].update(state='PENDING', sq_state='PENDING', held=False, reason='released')
                self.event(f'released {n} ({jid}): {dict(JOBS_D[n])["role"]}; our GPUs {self.ours_gpus} running, X38a/labelling peak '
                           f'{self.demand}; projected total {self.projected_total():.2f} GPU-h')

    def stop(self, why):
        self.s['stopped'] = why
        self.event(f'STOP: {why}')
        self.save()
        print(f'P2 STOPPED: {why}')
        sys.exit(1)

    # ---------------------------------------------------------------- files
    def fetch(self, remote_dir: str, globs: str, local: Path):
        """tar on ilab1 -> ilab get -> extract -> scrub text -> local (overwrites)."""
        r = self.remote('ilab1', f'{V}; cd {remote_dir} && f=$(ls -d {globs} 2>/dev/null); if [ -z "$f" ]; then echo NO_FILES; else '
                                 f'tar czf ~/x38_p2_fetch.tgz $f && echo TAR_OK; fi')
        if r and 'NO_FILES' in r[1]:
            return []
        if not r or 'TAR_OK' not in r[1]:
            return None
        tmp = Path(tempfile.mkdtemp(prefix='x38p2_', dir=os.environ.get('TMPDIR')))
        try:
            p = subprocess.run([ILAB, 'get', 'x38_p2_fetch.tgz', str(tmp / 'f.tgz')], capture_output=True, text=True, timeout=900)
            if NOT_IN in p.stderr:
                raise NotLoggedIn(p.stderr.strip()[-200:])
            if p.returncode != 0:
                return None
            with tarfile.open(tmp / 'f.tgz') as t:
                members = [m for m in t.getmembers() if m.isfile() and not m.name.startswith('/') and '..' not in m.name]
                t.extractall(tmp / 'x', members=members)
            local.mkdir(parents=True, exist_ok=True)
            got = []
            for m in members:
                src, dst = tmp / 'x' / m.name, local / Path(m.name).name
                if m.name.endswith('.gz'):
                    with gzip.open(src, 'rt') as fh:
                        txt = scrub(fh.read())
                    with gzip.open(dst, 'wt') as fh:
                        fh.write(txt)
                else:
                    dst.write_text(scrub(src.read_text(errors='replace')))
                got.append(dst.name)
            return got
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            self.remote('ilab1', 'rm -f ~/x38_p2_fetch.tgz')

    def local(self, args, out_name):
        """A readout on the Mac (repo code at the frozen commit), cwd research_autonomy; stdout saved next to the JSON."""
        env = dict(os.environ, OMP_NUM_THREADS='1')
        p = subprocess.run(['nice', '-n', '15', PY] + args, cwd=RA, capture_output=True, text=True, env=env, timeout=7200)
        (CH / f'{out_name}.txt').write_text(scrub(p.stdout + p.stderr))
        if p.returncode != 0:
            self.stop(f'readout {out_name} exited {p.returncode}: {p.stderr[-400:]}')
        return p.stdout

    # ---------------------------------------------------------------- phases
    def labels_complete(self):
        if self.s['gates'].get('labels'):
            return True
        r = self.remote('ilab3', 'cd /freespace/local/$USER/ng && for t in moge2_U moge2_vitb_U; do '
                                 'n=$(ls labels/$t | grep -cE "^shard-0000(59|6[0-9]|7[0-9]|8[0-9]|9[0-8])\\.tar$"); p=$(ls labels/$t | grep -c "\\.part"); '
                                 'echo "$t $n $p"; done; echo "JOBS $(squeue -u $USER -h -o %100j | grep -c "^ng_label_moge2")"')
        if not r:
            return False
        out = r[1]
        ok = all(re.search(rf'^{t} 40 0$', out, re.M) for t in ('moge2_U', 'moge2_vitb_U')) and re.search(r'^JOBS 0$', out, re.M)
        self.s['labels_check'] = out.strip()
        if not ok and re.search(r'^JOBS 0$', out, re.M):
            self.orphan = getattr(self, 'orphan', 0) + 1
            if self.orphan >= 2:
                self.stop(f'launch condition cannot be met: labels incomplete and no ng_label_moge2* job left ({out.strip()!r}); the lead rules')
        else:
            self.orphan = 0
        if ok:
            self.s['gates']['labels'] = now()
            self.event('launch condition met: moge2_U and moge2_vitb_U have 40/40 Commons shards, no .part file, no ng_label_moge2* job')
        return bool(ok)

    def k_step(self):
        g = self.s['gates']
        if g.get('k'):
            return True
        if not g.get('k_started'):
            if self.dry:
                print('[dry] would start k')
                return False
            script = ('#!/bin/bash\nexport VO=/common/users/$USER/vo NG=/freespace/local/$USER/ng NG_DEV_MANIFEST=/common/users/$USER/vo/ng_dev/manifest.json\n'
                      'export NG_THIRD_PARTY=$VO/code/third_party OMP_NUM_THREADS=2\ncd $VO/code/ra_y2/nextgen && . $VO/env/bin/activate && '
                      'nice -n 15 python p2_offset.py --config=configs/p2b_vitl_to_vitb.json --out=$VO/results/x38_p2/k_offset.json\n'
                      'echo $? > $VO/results/x38_p2/k_offset.exit\n')
            f = CH / 'p2_k.sh'
            f.write_text(script)
            subprocess.run([ILAB, 'put', str(f), 'x38_p2_k.sh'], capture_output=True, text=True, timeout=300)
            r = self.remote('ilab3', 'rm -f /common/users/$USER/vo/results/x38_p2/k_offset.exit; setsid nohup bash ~/x38_p2_k.sh '
                                     '> /common/users/$USER/vo/results/x38_p2/k_offset.log 2>&1 < /dev/null & echo K_STARTED')
            if r and 'K_STARTED' in r[1]:
                g['k_started'] = now()
                self.event('k (p2_offset.py) started on ilab3 (CPU, nice 15)')
            return False
        r = self.remote('ilab1', 'cat /common/users/$USER/vo/results/x38_p2/k_offset.exit 2>/dev/null || echo NONE; tail -2 /common/users/$USER/vo/results/x38_p2/k_offset.log')
        if not r or r[1].startswith('NONE'):
            return False
        code = r[1].split()[0]
        self.fetch('$VO/results/x38_p2', 'k_offset.json k_offset.photos.json.gz k_offset.log', RES)
        if code != '0':
            self.stop(f'k (p2_offset.py) exited {code}: {r[1][-300:]}')
        k = json.loads((RES / 'k_offset.json').read_text())
        self.s['k'] = {x: k.get(x) for x in ('k', 'photos', 'pool', 'pool_digest', 'skipped', 'mean', 'sd', 'quantiles_5_25_50_75_95', 'config_sha256', 'seconds')}
        if k.get('pool') != 25000:
            self.stop(f'the pool has {k.get("pool")} photos, not 25,000')
        g['k'] = now()
        self.event(f'k = {k["k"]:+.5f} from {k["photos"]} pool photos (pool digest {k["pool_digest"][:16]})')
        return True

    def step1(self):
        g = self.s['gates']
        if g.get('step1'):
            return
        labels = self.labels_complete()
        k = labels and self.k_step()
        if self.done_ok('PRE') and not g.get('preflight'):
            got = self.fetch('$VO/ng_runs/x38_p2_preflight', 'summary.json bench.log', CH / 'preflight')
            if 'summary.json' not in got:
                self.stop('preflight: no summary.json')
            rows = json.loads((CH / 'preflight' / 'summary.json').read_text())
            row = next((r for r in rows if r.get('B') == 2), None)
            if not row:
                self.stop('preflight: batch 2 did not fit (no row)')
            self.s['preflight'] = row
            if (row.get('worst_mem_gb') or 99) > 20:
                self.stop(f'preflight: worst-view peak {row.get("worst_mem_gb")} GiB > 20 (rules: P2(a) would need grad_checkpointing=encoder: lead)')
            v = float(row['views_per_s'])
            self.s['proj']['J1'] = round(16000 / (v * 0.93) / 3600 + 0.1, 3)
            g['preflight'] = now()
            self.event(f'preflight: {v:.2f} views/s, worst-view peak {row.get("worst_mem_gb"):.2f} GiB; P2(a) projection {self.s["proj"]["J1"]} GPU-h')
        if self.done_ok('E1'):
            e1 = self.gpu_h('E1')
            self.s['proj'].update(E1=round(e1, 3), EVB0=round(e1, 3), EVB1=round(e1, 3), EVA=round(max(.05, .08 * e1), 3))
        if not (k and g.get('preflight') and all(self.done_ok(n) for n in ('E1', 'E2', 'E3'))):
            return
        self.fetch('$VO/results/x38_p2', '*.jsonl *.meta.json', RES)
        self.s['dev_reads'] = self.s.get('dev_reads', []) + [f'{now()} step 1: vitb_init, moge2, moge2_vitb_parity records (PC2-PC4)']
        self.local(['code/nextgen/p2_closure.py', str(RES), '--B=vitb_init', '--L=moge2', f'--k={RES}/k_offset.json', '--plant',
                    f'--sets={SETS}', '--cam=U', f'--out={RES}/step1_plant.json'], 'step1_plant')
        self.local(['code/nextgen/judge.py', str(RES), '--cand=moge2', '--ref=vitb_init', f'--sets={SETS}', '--cams=U',
                    '--metrics=e,rel,d1,bf1,al', f'--out={RES}/step1_judge.json'], 'step1_judge')
        self.local(['code/nextgen/p2_closure.py', str(RES), '--drift=moge2_vitb_parity:vitb_init', f'--sets={SETS}', '--cams=U,K',
                    f'--out={RES}/step1_parity.json'], 'step1_parity')
        pl = json.loads((RES / 'step1_plant.json').read_text())['plant']
        pa = json.loads((RES / 'step1_parity.json').read_text())['drift']
        jd = json.loads((RES / 'step1_judge.json').read_text())
        lu = next((v for k, v in jd.items() if k.endswith('/U/e/moge2/vitb_init')), {})
        pc4 = all(pa.get(f'{c}/e', {}).get('photos', 0) > 0 and pa[f'{c}/e']['max'] <= .001 and pa[f'{c}/e']['median'] <= .0001 for c in ('U', 'K'))
        self.s['step1'] = dict(readable=pl['readable'], denominator=pl['denominator'], design_ok=pl['design_ok'],
                               plant={f: v.get('PASS') for f, v in pl.get('noisy', {}).items()}, plant_sets=pl['sets'], plant_photos=pl['photos'],
                               raw_L_over_B=lu.get('gain'), raw_word=lu.get('word'), raw_sets=lu.get('sets'),
                               pc4=pc4, parity={c: {x: pa.get(f'{c}/e', {}).get(x) for x in ('photos', 'max', 'median')} for c in ('U', 'K')},
                               lead_note_needed=bool(pl['readable'] and not pl['design_ok']))
        self.event(f'step 1 written: (b1) {"readable" if pl["readable"] else "UNREADABLE"} (E_B+k - E_L {pl["denominator"]}), design_ok {pl["design_ok"]}, '
                   f'PC4 {"pass" if pc4 else "FAIL"}')
        if not pc4:
            self.stop('PC4 (student-loader parity) failed: (a) and (b) INVALID until explained')
        g['step1'] = now()

    def run_check(self, n):
        """After a training job: fetch its logs; pool digest = k's; done; skipped <= 1%; identity for J1."""
        run = RUN_OF[n]
        key = f'run_{n}' if n != 'J1' else 'identity'
        if self.s['gates'].get(key) or not self.done_ok(n):
            return
        got = self.fetch(f'$VO/ng_runs/{run}', 'run_info.json metrics.jsonl events.jsonl identity.json', RES / 'runs' / run)
        if got is None:
            return
        d = RES / 'runs' / run
        if 'run_info.json' not in got:
            self.stop(f'{run}: no run_info.json')
        info = json.loads((d / 'run_info.json').read_text())
        ev = [json.loads(x) for x in (d / 'events.jsonl').read_text().splitlines() if x.strip()]
        mx = [json.loads(x) for x in (d / 'metrics.jsonl').read_text().splitlines() if x.strip()]
        steps = [m for m in mx if 'skipped' in m]
        c = dict(pool_digest=info.get('pool_digest'), code=info.get('code'), done=any(e.get('event') == 'done' for e in ev),
                 skipped=sum(m['skipped'] for m in steps) / max(1, len(steps)), steps=len(steps),
                 zero_weight_frac=max((m.get('online/zero_weight_frac', 0) for m in steps), default=None) if n == 'J1' else None,
                 stored_frac=max((m.get('online/stored_frac', 0) for m in steps), default=None) if n == 'J1' else None,
                 world=info.get('world'))
        if n == 'J1':
            idj = json.loads((d / 'identity.json').read_text()) if 'identity.json' in got else None
            c['identity'] = idj and {s: {x: v.get(x) for x in ('max_abs', 'max_rel', 'max_rel_in_tol', 'worst', 'over', 'exact_tensors', 'tensors', 'pass')}
                                     for s, v in idj['states'].items()} | {'pass': idj['pass'], 'step': idj.get('step')}
        self.s.setdefault('runs', {})[run] = c
        probs = []
        if c['pool_digest'] != (self.s.get('k') or {}).get('pool_digest'):
            probs.append('pool digest differs from k\'s')
        if not c['done']:
            probs.append('no done event')
        if c['skipped'] > .01:
            probs.append(f'skipped steps {c["skipped"]:.3f} > 1%')
        if n == 'J1' and not (c.get('identity') or {}).get('pass'):
            probs.append('identity not PASS')
        if probs:
            self.stop(f'{run} run check: {"; ".join(probs)}')
        self.s['gates'][key] = now()
        if n == 'J2':
            self.s['proj']['J3'] = round(self.gpu_h('J2'), 3)
        self.event(f'{run} run check passed' + (f'; identity PASS (max relative {c["identity"]["model"]["max_rel"]:.2e} raw, '
                                                 f'{c["identity"]["ema"]["max_rel"]:.2e} EMA)' if n == 'J1' else ''))

    def final(self):
        if not all(self.done_ok(n) for n in ('EVA', 'EVB0', 'EVB1')):
            return False
        if self.s['step1'].get('lead_note_needed') and not self.s['gates'].get('lead_note'):
            self.stop('(b1) is readable but the design check failed: the lead decides in writing whether (b1) gates before any student record '
                      'is copied (P2_RULES PC3). Students are evaluated; nothing read.')
        if not self.s['gates'].get('pc5'):
            r = self.remote('ilab3', f'{V}; cd $C/nextgen && . $VO/env/bin/activate && OMP_NUM_THREADS=2 nice -n 15 python p2_identity.py '
                                     '$NG/runs/p2b_s0/checkpoints/00002000.pt $(ls -1 $VO/weights/hf/hub/models--microsoft--moge-2-vitb-normal/snapshots/*/model.pt '
                                     '| head -1) --out=$VO/ng_runs/p2b_s0/identity_pc5.json > $VO/ng_runs/p2b_s0/identity_pc5.log 2>&1; echo "PC5_EXIT $?"',
                            timeout=1800)
            m = re.search(r'PC5_EXIT (\d+)', r[1] if r else '')
            if not m:
                return False
            self.s['pc5'] = dict(exit=int(m.group(1)), ok=m.group(1) == '1')
            self.s['gates']['pc5'] = now()
            self.event(f'PC5: p2_identity on p2b_s0 exit {m.group(1)} ({"sees training" if m.group(1) == "1" else "FAILED CONTROL"})')
        if not self.s['gates'].get('pc5_files'):
            if self.fetch('$VO/ng_runs/p2b_s0', 'identity_pc5.json identity_pc5.log', RES / 'runs' / 'p2b_s0') is None:
                return False
            self.s['gates']['pc5_files'] = now()
        if self.fetch('$VO/results/x38_p2', '*.jsonl *.meta.json', RES) is None:
            return False
        self.s['dev_reads'] = self.s.get('dev_reads', []) + [f'{now()} final: p2a_s0, p2b_s0, p2b_s1 records ((a) drift, (b1), (b2))']
        o = {}
        self.local(['code/nextgen/p2_closure.py', str(RES), '--drift=p2a_s0:vitb_init', f'--sets={SETS}', '--cams=U,K',
                    f'--out={RES}/drift_p2a.json'], 'drift_p2a')
        self.local(['code/nextgen/p2_closure.py', str(RES), '--B=vitb_init', '--L=moge2', '--S=p2b_s0+p2b_s1', f'--k={RES}/k_offset.json',
                    f'--sets={SETS}', '--cam=U', f'--out={RES}/closure_p2b.json'], 'closure_p2b')
        self.local(['code/nextgen/p2_closure.py', str(RES), '--guard=p2b_s0+p2b_s1:vitb_init', f'--sets={SETS}',
                    f'--out={RES}/guard_p2b.json'], 'guard_p2b')
        self.local(['code/nextgen/judge.py', str(RES), '--cand=p2b_s0+p2b_s1', '--ref=vitb_init', f'--sets={SETS}', '--cams=U,K',
                    '--metrics=e,rel,d1,bf1,al', f'--out={RES}/judge_p2b.json'], 'judge_p2b')
        dr = json.loads((RES / 'drift_p2a.json').read_text())['drift']
        cl = json.loads((RES / 'closure_p2b.json').read_text())['closure']
        gu = json.loads((RES / 'guard_p2b.json').read_text())['guard']
        ident = self.s['runs']['p2a_s0']['identity']
        a_ok = bool(ident and ident['pass'] and dr['gate'])
        a = 'INVALID' if not self.s['pc5']['ok'] else 'PASS' if a_ok else 'FAIL'
        b1 = cl['verdict'] if len(cl.get('left_out', [])) < 2 else 'INVALID'
        b2 = gu['verdict']
        b = 'PASS' if b2 == 'PASS' and b1 in ('PASS', 'UNREADABLE') else 'INVALID' if 'INVALID' in (b1, b2) else 'FAIL'
        o.update(a=a, b1=b1, b2=b2, b=b, drift={c: {x: dr[f'{c}/e'].get(x) for x in ('photos', 'median', 'max', 'zero_share', 'gate')} for c in ('U', 'K')},
                 closure={x: {y: cl[x].get(y) for y in ('f', 'denominator', 'verdict', 'gain_L_over_ref', 'gain_S_over_ref')} | {
                     'by_seed': {s: v['f'] for s, v in cl[x].get('by_seed', {}).items()}} for x in ('raw', 'residual') if x in cl},
                 closure_sets=cl.get('sets'), closure_left_out=cl.get('left_out'), k=cl.get('k'),
                 guards={k: {x: v.get(x) for x in ('worse_pct', 'reading', 'noninferior', 'verdict', 'sets', 'dropped', 'by_seed')}
                         for k, v in gu.items() if isinstance(v, dict)})
        self.s['marks'] = o
        self.s['done'] = now()
        self.event(f'FINAL: (a) {a}; (b1) {b1}; (b2) {b2}; (b) {b}')
        return True

    # ---------------------------------------------------------------- loop
    def step(self):
        if not self.poll():
            return
        self.ledger()
        for n, *_ in JOBS:
            if n in self.s['released'] and self.failed(n):
                a = self.st[n]
                if n == 'J1':
                    self.fetch('$VO/ng_runs/p2a_s0', 'identity.json run_info.json events.jsonl metrics.jsonl', RES / 'runs' / 'p2a_s0')
                self.stop(f'{n} ({self.s["jobs"][n]}) ended {a.get("state")} exit {a.get("exit")}; dependents stay held or DependencyNeverSatisfied')
        self.step1()
        for n in ('J1', 'J2', 'J3'):
            self.run_check(n)
        if self.final():
            self.save()
            print(f'P2 FINAL: (a) {self.s["marks"]["a"]}; (b1) {self.s["marks"]["b1"]}; (b2) {self.s["marks"]["b2"]}; (b) {self.s["marks"]["b"]}')
            sys.exit(0)
        self.release()
        self.save()


JOBS_D = {n: {'role': r, 'gpus': g, 'proj': p} for n, r, g, p in JOBS}


def fmtq(q, nd=3):
    return '—' if not q else f'{q[0]:+.{nd}f} [{q[1]:+.{nd}f}, {q[2]:+.{nd}f}]'


def render(s: dict) -> str:
    L = ['# X38 P2 result: the two trainer safety checks (running record)', '']
    st = 'FINAL' if s.get('done') else 'STOPPED' if s.get('stopped') else f'PAUSED ({s["paused"]})' if s.get('paused') else 'running'
    L += [f'**Status:** {st}. Last update {s.get("polled", "—")}. Written by `code/nextgen/p2_chain.py` (Y2); the rules are '
          f'`P2_RULES.md` v3.1 (sha256 fa74a15d…, frozen at commit `{COMMIT[:8]}`). Nothing here is committed by the waiter.', '']
    if s.get('stopped'):
        L += [f'**Stopped:** {s["stopped"]}', '']
    if s.get('marks'):
        m = s['marks']
        L += ['## Marks', f'- **(a) identity:** {m["a"]}', f'- **(b1) residual closure:** {m["b1"]}', f'- **(b2) harm guards:** {m["b2"]}',
              f'- **(b) as a whole:** {m["b"]}', '']
        L += ['### (a)', f'- Weights (p2_identity, `p2a_s0` step {s["runs"]["p2a_s0"]["identity"].get("step")}):']
        for k in ('model', 'ema'):
            v = s['runs']['p2a_s0']['identity'].get(k) or {}
            L += [f'  - {k}: {v.get("tensors")} tensors, max |Δ| {v.get("max_abs")}, max relative {v.get("max_rel")} '
                  f'({v.get("max_rel_in_tol")} × tolerance) at {v.get("worst")}; {v.get("over")} over tolerance: {"PASS" if v.get("pass") else "FAIL"}']
        for c in ('U', 'K'):
            d = m['drift'][c]
            L += [f'- Dev drift, camera {c} ({d["photos"]} photos, 5% subset): median |Δe| {d["median"]}, max {d["max"]}, share exactly 0 '
                  f'{d["zero_share"]}: {"PASS" if d["gate"] else "FAIL"} (≤ .001)']
        L += [f'- PC5 (identity check sees training, p2b_s0): exit {s.get("pc5", {}).get("exit")} ({"ok" if s.get("pc5", {}).get("ok") else "FAILED"})', '']
        L += ['### (b1)', f'- k = {m.get("k")}; sets {m.get("closure_sets")}; left out {m.get("closure_left_out")}']
        for x, v in m['closure'].items():
            L += [f'- {x}: f = {fmtq(v["f"])}; E_ref − E_L = {fmtq(v["denominator"], 4)}: **{v["verdict"]}**; gain of L over ref '
                  f'{fmtq(v["gain_L_over_ref"], 2)} %, of S {fmtq(v["gain_S_over_ref"], 2)} %; per seed {({k: fmtq(q) for k, q in v["by_seed"].items()})}']
        L += ['', '### (b2)', '| guard | worse by % | reading | non-inferiority (≤ 2%) | verdict | per seed |', '|---|---|---|---|---|---|']
        for k, v in m['guards'].items():
            L += [f'| {k} | {fmtq(v.get("worse_pct"), 2)} | {v.get("reading")} | {"shown" if v.get("noninferior") else "not shown"} | '
                  f'{v.get("verdict")} | {({x: fmtq(q, 2) for x, q in (v.get("by_seed") or {}).items()})} |']
        L += ['']
    if s.get('rulings'):
        L += ['## Lead rulings during the run'] + [f'- {x}' for x in s['rulings']] + ['']
    L += ['## Jobs and GPU-hours', f'Ledger: {s.get("ledger")}. Our GPUs at the last poll: {s.get("ours_gpus")} running, '
          f'X38a/labelling may hold up to {s.get("other_demand")} at once (GPUs by dependency level {s.get("other_levels")}); our limit '
          f'{s.get("our_cap")} (6 while X38a runs, else 4; P2 <= 2). '
          f'Held jobs wait for: {s.get("waiting")}.', '',
          '| job | Slurm id | role | GPUs | state | exit | GPU-h | projection |', '|---|---|---|---:|---|---|---:|---:|']
    for n, r, g, _ in JOBS:
        a = (s.get('status') or {}).get(n, {})
        gh = (a.get('elapsed') or 0) * g / 3600 if a.get('state') not in (None, 'PENDING') else 0
        L += [f'| {n} | {s["jobs"][n]} | {r} | {g} | {a.get("state")}{" (held)" if a.get("reason") == "JobHeldUser" else ""} | {a.get("exit") if a.get("state") not in (None, "PENDING", "RUNNING") else ""} | '
              f'{gh:.2f} | {s["proj"][n]} |']
    L += ['', '## Step 1']
    if s.get('labels_check'):
        L += [f'- Labels check: `{s["labels_check"].replace(chr(10), "; ")}`' + (f' (launch condition met {s["gates"]["labels"]})' if s['gates'].get('labels') else '')]
    if s.get('k'):
        k = s['k']
        L += [f'- k = {k["k"]} (median of {k["photos"]} per-photo offsets of moge2_U over moge2_vitb_U on the training pool of {k["pool"]}; '
              f'skipped {k["skipped"]}; mean {k["mean"]}, SD {k["sd"]}; quantiles 5/25/50/75/95 {k["quantiles_5_25_50_75_95"]}; pool digest '
              f'`{k["pool_digest"]}`; {k["seconds"]} s)']
    if s.get('preflight'):
        p = s['preflight']
        L += [f'- Preflight (1 GPU, online teacher, batch 2, no checkpointing): {p.get("views_per_s")} views/s; worst-view peak {p.get("worst_mem_gb")} GiB; '
              f'random-view peak {p.get("run_mem_gb")} GiB']
    if s.get('step1'):
        t = s['step1']
        L += [f'- PC2: E_B+k − E_L = {fmtq(t["denominator"], 4)}: (b1) **{"readable" if t["readable"] else "UNREADABLE"}**. Raw L over B (camera U, '
              f'size error): {fmtq(t["raw_L_over_B"], 2)} % ({t["raw_word"]})',
              f'- PC3 (design check of (b1), {t["plant_photos"]} photos): P(PASS) by planted f {t["plant"]}; design_ok {t["design_ok"]}'
              + (' — **the lead decides whether (b1) gates before any student record is copied**' if t['lead_note_needed'] else ''),
              f'- PC4 (student-loader parity): {t["parity"]}: {"pass" if t["pc4"] else "FAIL"}']
    if s.get('runs'):
        L += ['', '## Run checks']
        for run, c in s['runs'].items():
            L += [f'- {run}: pool digest `{(c.get("pool_digest") or "")[:16]}`; steps {c.get("steps")}; done {c.get("done")}; skipped {c.get("skipped")}; '
                  f'world {c.get("world")}; code {c.get("code")}' + (f'; online zero-weight max {c.get("zero_weight_frac")}, stored max {c.get("stored_frac")}'
                                                                      if run == 'p2a_s0' else '')]
    L += ['', '## Dev reads'] + ([f'- {x}' for x in s.get('dev_reads', [])] or ['- none yet'])
    L += ['', '## Deployment and deviations', f'- Code: commit `{COMMIT}` deployed to `$VO/code/ra_y2` ({s.get("deploy", "")}).',
          '- Deviations from P2_RULES §10, by the lead\'s launch instruction (2026-12-29): code copy `$VO/code/ra_y2` instead of `ra_p2`; every P2 job '
          'submitted at once with `--nice=10` (X38a keeps priority), all but the first held and released by this waiter when the rules allow; '
          'preflight output in `$VO/ng_runs/x38_p2_preflight`.', '', '## Timeline'] + [f'- {e}' for e in s['events']]
    return '\n'.join(L) + '\n'


def main(argc: int, *argv: str) -> int:
    dry, once = '--dry' in argv, '--once' in argv
    poll = int(next((a.split('=', 1)[1] for a in argv if a.startswith('--poll=')), '150'))
    ch = Chain(dry)
    ch.s.pop('paused', None)
    t0, nli = time.time(), 0
    try:
        while True:
            try:
                ch.step()
                nli = 0
            except NotLoggedIn as e:
                nli += 1
                ch.event(f'iLab NOT LOGGED IN ({nli}/3): {e}')
                if nli >= 3:
                    ch.s['paused'] = f'iLab login expired at {now()}; waiter exited; restart it after ilab login'
                    ch.event('waiter exits: 3 consecutive NOT LOGGED IN polls. Released jobs stay released, held jobs stay held. '
                             'Restart after the owner runs ilab login (the state is re-read; nothing is resubmitted)')
                    ch.save()
                    print('P2 WAITER EXITED: iLab NOT LOGGED IN on 3 consecutive polls; state saved; restart after ilab login', flush=True)
                    return 4
                ch.save()
            if once:
                return 0
            if time.time() - t0 > 96 * 3600:
                ch.stop('the waiter ran 96 h without finishing')
            time.sleep(poll)
    except Lost as e:
        ch.event(f'LOST the cluster connection: {e}')
        ch.save()
        print('P2 WAITER LOST THE CLUSTER CONNECTION; the held jobs stay held')
        return 3


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
