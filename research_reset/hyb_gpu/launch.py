"""VOD-E038 launcher: one detached chain from environment to verdicts (Amendment 38). Use it through run.sh.

    run.sh start --accept-licences [--hours 24] [--steps N] [--gpus 0,1] [--home DIR]     returns at once; also resumes
    run.sh status | logs [NAME] [-f] | stop [--force]                                     all take --home DIR

`start` spawns a supervisor in its own session, so it survives the SSH logout. The supervisor holds a file lock that its
children inherit: as long as any of them lives, a second start is refused. Only the standard library is used here,
because this file runs before the environment exists; the work is done by data.py and train.py in subprocesses.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from research_reset.hyb_gpu import config as C

PACKAGE = 'research_reset.hyb_gpu'
ARMS = ('SD', 'S')                          # with one GPU, SD (the primary hypothesis) goes first
MAX_RESUMES = 3
SHARDS = 6
STALL_S = 3600                              # an arm that writes nothing for this long is stopped and resumed
GPU_WAIT_S = 600                            # nvidia-smi may fail for this long while no arm runs, then the run is FAILED
SMI_S, KILL_S = 60, 60                      # limits for one nvidia-smi call and for a killed process: a lost GPU can block both in the driver
NEED_GB = dict(start=60, arms=32)           # free disk; estimates (corpus about 15 GB + raw archives, 3 x 4 GB of checkpoints per arm)
PHASES = (('verify', 'bundle checksums'), ('environment', 'Python environment'), ('weights', 'MoGe-2 weights'),
          ('g38a', 'gate G38a: reads match the Mac'), ('g38c', 'gate G38c: loss and gradients'),
          ('g38d', 'gate G38d: memory and step time'), ('steps', 'step count'), ('data-plan', 'data plan'),
          ('data-fetch', 'data download'), ('data-index', 'training index'), ('g38b', 'gate G38b: data split'),
          ('arms', 'training'), ('final', 'final reads'), ('summary', 'summary.md'))
BUNDLE = C.REPO / 'research_reset/hyb_gpu/BUNDLE.sha256'
# module -> requirement; versions come from deploy/requirements-lock.txt
MODULES = dict(numpy='numpy', scipy='scipy', cv2='opencv-python-headless', PIL='pillow', typing_extensions='typing_extensions',
               requests='requests', urllib3='urllib3', pandas='pandas', pyarrow='pyarrow', tqdm='tqdm', huggingface_hub='huggingface_hub')
PIPELINE_COMMIT = '1c511390d90226c00c101f34b84df26a0f8789b4'        # as in deploy/setup_environment.sh
PIPELINE = ('pipeline @ git+https://github.com/EasternJournalist/pipeline.git@' + PIPELINE_COMMIT,
            'pipeline @ https://github.com/EasternJournalist/pipeline/archive/' + PIPELINE_COMMIT + '.zip')     # without git
WEIGHTS_URL = 'https://huggingface.co/microsoft/moge-2-{}-normal/resolve/main/model.pt'


class Failed(Exception):
    """Stops the chain; the text is shown by status."""


class NoGpuList(Failed):
    """nvidia-smi gives no usable answer, or a GPU named by --gpus is not in it."""


class Stopped(Exception):
    pass


# ---------------------------------------------------------------- files and processes
def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f'{path.name}.{os.getpid()}.part')
    part.write_text(json.dumps(obj, indent=1) + '\n')
    os.replace(part, path)


def tail(path, n: int = 8, block: int = 65536) -> List[str]:
    try:
        with open(path, 'rb') as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - block))
            text = f.read().decode(errors='replace')
    except OSError:
        return []
    lines = [x.split('\r')[-1].rstrip() for x in text.splitlines()]        # progress bars
    return [x for x in lines if x][-n:]


def last_words(home: Path, log: str) -> str:
    return ' | '.join(x.strip() for x in tail(home / 'logs' / f'{log}.log', 3))


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def take_lock(home: Path) -> Optional[int]:
    """The run's lock as a file descriptor, or None while the supervisor or any process it started lives."""
    fd = os.open(home / 'run.lock', os.O_RDWR | os.O_CREAT, 0o644)
    for _ in range(5):                      # `status` holds it for an instant
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except OSError:
            time.sleep(0.1)
    os.close(fd)
    return None


def locked(home: Path) -> bool:
    if not (home / 'run.lock').exists():
        return False
    fd = take_lock(home)
    if fd is not None:
        os.close(fd)
    return fd is None


def group_processes(pgid: Optional[int]) -> List[str]:
    if not pgid:
        return []
    out = subprocess.run(['ps', '-A', '-o', 'pid=', '-o', 'pgid=', '-o', 'stat=', '-o', 'args='], capture_output=True, text=True).stdout
    rows = [line.split(None, 3) for line in out.splitlines()]
    return [f'{r[0]} {r[3]}' for r in rows if len(r) == 4 and r[1] == str(pgid) and not r[2].startswith('Z')]


def supervisor_alive(run: dict) -> bool:
    return any(p.split()[0] == str(run.get('pid')) and '_supervise' in p for p in group_processes(run.get('pid')))


# ---------------------------------------------------------------- GPUs
def _smi(query: str, fields: str) -> List[List[str]]:
    try:
        p = subprocess.Popen(['nvidia-smi', f'--query-{query}={fields}', '--format=csv,noheader,nounits'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            out, err = p.communicate(timeout=SMI_S)
        except subprocess.TimeoutExpired:
            p.kill()                        # and no wait, unlike subprocess.run: it may never end
            raise
        if p.returncode:
            raise subprocess.CalledProcessError(p.returncode, 'nvidia-smi', out, err)
    except (OSError, subprocess.SubprocessError) as e:
        said = ' '.join(' '.join(x for x in (getattr(e, 'stderr', None), getattr(e, 'stdout', None)) if isinstance(x, str)).split())
        raise NoGpuList(f'nvidia-smi fails: {f"exit {e.returncode}: {said[:300]}" if said and hasattr(e, "returncode") else str(e)[:300]}') from e
    rows = [[x.strip() for x in line.split(',')] for line in out.splitlines() if line.strip()]
    for row in rows:
        if len(row) < len(fields.split(',')):
            raise NoGpuList(f'nvidia-smi fails: {", ".join(row)[:300]}')
    return rows


def gpus(opts: dict) -> List[dict]:
    """Every GPU allowed by --gpus, with the compute processes on it. A rehearsal has two pretend GPUs."""
    if opts.get('rehearsal'):
        found = [dict(index=str(i), uuid=f'pretend-{i}', name='rehearsal', used='0', total='0', util='0', busy=[]) for i in range(2)]
    else:
        found = [dict(zip(('index', 'uuid', 'name', 'used', 'total', 'util'), r), busy=[]) for r in
                 _smi('gpu', 'index,uuid,name,memory.used,memory.total,utilization.gpu')]
        for uuid, pid, *_ in _smi('compute-apps', 'gpu_uuid,pid'):
            for g in found:
                if g['uuid'] == uuid:
                    g['busy'].append(pid)
    if opts.get('gpus'):
        want = opts['gpus'].split(',')
        missing = set(want) - {g['index'] for g in found}
        if missing:
            raise NoGpuList(f'--gpus names GPUs that do not exist: {sorted(missing)}')
        found = [g for g in found if g['index'] in want]
    return found


# ---------------------------------------------------------------- the chain
class Chain:
    def __init__(self, home: Path, lock_fd: int):
        self.home, self.lock_fd = home, lock_fd
        self.opts = read_json(home / 'run.json')['options']
        self.rehearsal = bool(self.opts.get('rehearsal'))
        self.device = self.opts['rehearsal'] if self.rehearsal else 'cuda'
        self.data, self.gates, self.plan = home / 'data', home / 'gates', home / 'plan.json'
        self.python = Path(sys.executable) if self.rehearsal else home / 'venv/bin/python'         # a rehearsal creates no environment
        self.key, self.smi_down = code_key(), None      # the code this supervisor works with; since when nvidia-smi fails
        self.stop, self.state, self.weights = False, dict(state='running', phase=None, notes=[]), {}
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def _on_signal(self, *_) -> None:
        self.stop = True

    # ------------------------------------------------------------ records
    def say(self, text: str) -> None:
        print(f'{time.strftime("%m-%d %H:%M:%S")} {text}', flush=True)

    def set(self, **kw) -> None:
        self.state.update(kw, time=time.time())
        write_json(self.home / 'state.json', self.state)

    def event(self, event: str, **kw) -> None:
        with open(self.home / 'events.jsonl', 'a') as f:
            f.write(json.dumps(dict(time=time.time(), event=event, **kw)) + '\n')
        self.say(f'{event} {json.dumps(kw) if kw else ""}')

    def done(self, name: str, key: str = '') -> bool:
        d = read_json(self.home / 'done' / f'{name}.json')
        return d is not None and d['key'] == key

    @contextlib.contextmanager
    def phase(self, name: str, key: str = ''):
        self.check_stop()
        t = time.time()
        self.set(phase=name, since=t, waiting=None)
        self.event('phase', name=name)
        yield
        write_json(self.home / 'done' / f'{name}.json', dict(key=key, seconds=time.time() - t, time=time.time()))

    def check_stop(self) -> None:
        if self.stop:
            raise Stopped()

    # ------------------------------------------------------------ subprocesses
    def env(self, gpu: Optional[dict] = None) -> dict:
        e = {k: v for k, v in os.environ.items() if k not in ('PYTHONHOME', 'VIRTUAL_ENV', 'PYTHONSTARTUP')}
        e.update(PYTHONPATH=str(C.REPO), PYTHONUNBUFFERED='1', HYB_HOME=str(self.home), PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                 CUDA_DEVICE_ORDER='PCI_BUS_ID', **self.weights)
        if not self.rehearsal:
            e['CUDA_VISIBLE_DEVICES'] = gpu['uuid'] if gpu else ''
        return e

    def module(self, name: str, *args) -> List[str]:
        """Command line of one of our modules; a rehearsal passes the same line to tests/rehearsal.py."""
        way = [f'{PACKAGE}.tests.rehearsal', name] if self.rehearsal else [f'{PACKAGE}.{name}']
        return [str(self.python), '-W', 'ignore', '-m', *way, *map(str, args)]

    def spawn(self, log: str, cmd: Sequence[str], env: Optional[dict] = None) -> subprocess.Popen:
        self.check_stop()
        path = self.home / 'logs' / f'{log}.log'
        with open(path, 'a') as f:
            f.write(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")} {" ".join(map(str, cmd)).split(" -m ")[-1]}\n')
            f.flush()
            return subprocess.Popen(list(map(str, cmd)), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=C.REPO,
                                    env=env or self.env(), pass_fds=(self.lock_fd,))

    def wait(self, procs: Sequence[subprocess.Popen], timeout: float) -> List[int]:
        end = time.time() + timeout
        while any(p.poll() is None for p in procs):
            if self.stop or time.time() > end:
                self.finish(procs, 60)
                self.check_stop()
                raise Failed(f'no end after {timeout / 3600:.1f} hours')
            time.sleep(0.5)
        self.check_stop()
        return [p.returncode for p in procs]

    def finish(self, procs: Sequence[subprocess.Popen], grace: float) -> None:
        """SIGTERM, and SIGKILL after `grace` seconds. A process that even SIGKILL does not end is left behind."""
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(grace)
            except subprocess.TimeoutExpired:
                p.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    p.wait(KILL_S)

    def run(self, log: str, cmd: Sequence[str], gpu: Optional[dict] = None, timeout: float = 3600, tries: int = 1, pause: float = 60) -> int:
        """Exit code of the last try. Only a negative or unknown code is worth a retry, so callers choose `tries`."""
        for k in range(tries):
            rc = self.wait([self.spawn(log, cmd, self.env(gpu))], timeout)[0]
            if rc == 0:
                break
            self.event('command failed', log=log, exit=rc, attempt=k + 1)
            if k + 1 < tries:
                self.sleep(0.1 if self.rehearsal else pause)
        return rc

    def sleep(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            self.check_stop()
            time.sleep(min(0.5, max(0.0, end - time.time())))

    def must(self, log: str, cmd: Sequence[str], what: str, **kw) -> None:
        rc = self.run(log, cmd, **kw)
        if rc:
            raise Failed(f'{what} (exit {rc}): {last_words(self.home, log)}')

    def gate(self, name: str, cmd: Sequence[str], report: Path, gpu: Optional[dict] = None, timeout: float = 3600) -> None:
        report.unlink(missing_ok=True)
        rc = self.run(name, cmd, gpu, timeout)
        d = read_json(report)
        if rc or not d or not d.get('ok'):
            raise Failed(f'gate {name.capitalize()} failed: {gate_reason(d) if d else last_words(self.home, name)}')

    # ------------------------------------------------------------ phases
    def supervise(self) -> int:
        self.set()
        try:
            self.chain()
            self.set(state='done')
            self.event('done')
            return 0
        except Stopped:
            self.last_record('stopped')
            return 0
        except Failed as e:
            self.last_record('failed', reason=str(e))
        except BaseException as e:          # noqa: BLE001  (recorded, so that status can show it)
            with contextlib.suppress(OSError):
                traceback.print_exc()
            self.last_record('failed', reason=f'launcher error: {type(e).__name__}: {e}')
        return 1

    def last_record(self, state: str, **kw) -> None:
        """The log first, then state.json and events.jsonl; each may fail on a full disk without hiding the others."""
        for write in (lambda: self.say(f'{state} {kw.get("reason", "")}'), lambda: self.set(state=state, **kw),
                      lambda: self.event('FAILED' if state == 'failed' else state, **kw)):
            with contextlib.suppress(OSError):
                write()

    def chain(self) -> None:
        self.verify()
        self.environment()
        self.fetch_weights()
        if not all(self.arm_result(a) for a in self.arms_wanted()):
            if not self.done('data-plan'):
                self.need_disk('start', self.home)
            self.gpu_gates()
            self.prepare_data()
            self.train_arms()
        self.final()

    def verify(self) -> None:
        with self.phase('verify'):
            missing = [str(p) for p in (C.PKG, C.BUILD_JSON, C.NATIVE / 'frames.jsonl', *C.REF_CSV.values()) if not p.is_file()]
            if missing:
                raise Failed(f'files missing, run bundle.sh again on the Mac: {missing}')
            if not BUNDLE.is_file():
                self.event('no BUNDLE.sha256: this copy was not made by bundle.sh, file hashes are not checked')
                self.state['notes'].append('not a bundle.sh copy: file hashes were not checked')
                return
            bad = []
            for line in BUNDLE.read_text().splitlines():
                self.check_stop()
                want, name = line.split(None, 1)
                path = C.REPO / name.lstrip('*')
                if not path.is_file() or sha256(path) != want:
                    bad.append(name)
            if bad:
                raise Failed(f'{len(bad)} files differ from the bundle, run bundle.sh again on the Mac: {bad[:5]}')
            self.event('bundle verified', list_sha256=sha256(BUNDLE))

    def environment(self) -> None:
        with self.phase('environment'):
            if not self.rehearsal:          # a rehearsal uses the running interpreter as it is
                self.build_environment()
            gpu = None if self.rehearsal else self.free_gpus()[0]
            self.must('environment', self.module('launch', '_doctor', '--home', self.home), 'the environment is not usable', gpu=gpu, timeout=900)

    def build_environment(self) -> None:
        log, base, venv = 'environment', Path(sys.executable), self.home / 'venv'
        def overlaid():
            return any(venv.glob('lib/python*/site-packages/hyb_base.pth'))
        if not overlaid() or self.run(log, [self.python, '-c', 'import torch'], timeout=600):
            if self.run(log, [base, '-c', 'import torch, torchvision; print(torch.__version__)'], timeout=600) == 0:
                self.overlay(base, venv)
            elif os.environ.get('HYB_PY'):
                raise Failed(f'HYB_PY={base} cannot import torch and torchvision; unset HYB_PY to have an environment built')
            else:
                python = shutil.which('python3.10')
                if not python:
                    raise Failed('no environment with torch found, and building one needs python3.10; or set HYB_PY to a Python that has torch')
                # Repeats nothing when it finished before.
                e = dict(self.env(), RR_HOME=str(self.home / 'setup'), RR_VENV=str(venv), PYTHON_BIN=python)
                if self.wait([self.spawn(log, ['bash', C.REPO / 'research_reset/deploy/setup_environment.sh', '--no-weights'], e)], 7200)[0]:
                    raise Failed(f'setup_environment.sh failed: {last_words(self.home, "environment")}')
        if overlaid():
            self.install_missing()

    def overlay(self, base: Path, venv: Path) -> None:
        """A venv that sees the existing site-packages and receives what is missing; the existing one is never written to."""
        shutil.rmtree(venv, ignore_errors=True)
        self.must('environment', [base, '-m', 'venv', '--without-pip', venv], 'could not create the overlay environment')
        sites = subprocess.run([str(base), '-c', 'import site; print("\\n".join(site.getsitepackages()))'], capture_output=True, text=True,
                               check=True).stdout.split('\n')
        folder = next(venv.glob('lib/python*/site-packages'))
        lines = [f'import site; site.addsitedir({s!r})' for s in sites if s and Path(s).is_dir()]
        (folder / 'hyb_base.pth').write_text('\n'.join(lines) + '\n')

    def install_missing(self) -> None:
        log = 'environment'
        probe = 'import importlib.util as u, sys; print("\\n".join(m for m in sys.argv[1:] if u.find_spec(m) is None))'
        out = subprocess.run([str(self.python), '-c', probe, *MODULES, 'pipeline'], capture_output=True, text=True, env=self.env(), check=True)
        missing = out.stdout.split()
        if not missing:
            return
        self.event('packages to add to the overlay', missing=missing)
        if subprocess.run([str(self.python), '-m', 'pip', '--version'], capture_output=True, env=self.env()).returncode:
            self.must(log, [self.python, '-m', 'ensurepip'], 'neither the existing environment nor ensurepip provides pip')
        # Everything already present is pinned, so pip reports a conflict instead of shadowing torch or numpy.
        freeze = ('import importlib.metadata as m, re\nfor n, v in sorted({(d.metadata["Name"], d.version) for d in m.distributions()}, key=str):\n'
                  '    if n and v and re.fullmatch(r"[0-9][0-9A-Za-z.+!-]*", v): print(f"{n}=={v}")')
        pins = subprocess.run([str(self.python), '-c', freeze], capture_output=True, text=True, env=self.env(), check=True).stdout
        constraints = self.home / 'constraints.txt'
        constraints.write_text(pins)
        pip = [self.python, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '-c', constraints]
        lock = dict(re.findall(r'^([A-Za-z0-9_.-]+)==(\S+)$', (C.REPO / 'research_reset/deploy/requirements-lock.txt').read_text(), re.M))
        names = [MODULES[m] for m in missing if m != 'pipeline']
        if names and self.run(log, [*pip, *(f'{n}=={lock[n]}' for n in names)], timeout=3600, tries=2):
            self.must(log, [*pip, *names], f'could not install {names}', timeout=3600)     # locked versions do not fit this Python
        if 'pipeline' in missing:
            self.must(log, [*pip, PIPELINE[0] if shutil.which('git') else PIPELINE[1]], "could not install the 'pipeline' package",
                      timeout=1800, tries=3)

    def fetch_weights(self) -> None:
        with self.phase('weights'):
            for name, path in C.WEIGHTS.items():
                if path.is_file():
                    continue
                path = self.home / f'weights/moge-2-{name}-normal/model.pt'
                self.weights[f'HYB_{name.upper()}'] = str(path)
                if not path.is_file():
                    self.must('weights', [*self.module('launch', '_weights', '--home', self.home), '--name', name], f'could not fetch {name}',
                              tries=5, timeout=4 * 3600)

    def need_disk(self, what: str, where: Path) -> None:
        free = shutil.disk_usage(where).free / 1e9
        if free < NEED_GB[what] and not self.rehearsal:
            raise Failed(f'{free:.0f} GB of disk free at {where}, {NEED_GB[what]} GB needed')

    # ------------------------------------------------------------ GPU gates
    def free_gpus(self) -> List[dict]:
        found = gpus(self.opts)
        free = [g for g in found if not g['busy']]
        if not free:
            raise Failed('no free GPU: ' + '; '.join(f'GPU {g["index"]} is used by process {", ".join(g["busy"])}' for g in found))
        return free

    def gate_folder(self, gpu: dict) -> Path:
        return self.gates / f'gpu_{gpu["uuid"][-12:]}'

    def gated(self, gpu: dict) -> bool:
        """This GPU passed G38d, at a batch size that fits the plan if there is one."""
        plan = read_json(self.plan)
        return self.passed_g38d(gpu) and (not plan or read_json(self.gate_folder(gpu) / 'g38d.json')['batch'] >= plan['batch'])

    def passed_g38d(self, gpu: dict) -> bool:
        d = read_json(self.gate_folder(gpu) / 'g38d.json', {})
        return bool(d.get('ok') and d.get('key') == self.key)

    def gpu_gates(self) -> None:
        key = self.key
        free = self.free_gpus()[:len(ARMS)] if not all(self.done(g, key) for g in ('g38a', 'g38c', 'g38d')) or not self.arms_started() \
            else [g for g in gpus(self.opts) if not g['busy']][:len(ARMS)]
        self.gates.mkdir(exist_ok=True)
        for name, cmd in (('g38a', ('launch', '_gate-a', '--home', self.home)), ('g38c', ('train', '--device', self.device, 'gate-c', '--work', self.gates))):
            if not self.done(name, key):
                with self.phase(name, key):
                    self.gate(name, self.module(*cmd), self.gates / f'{name}.json', free[0], 7200)
        todo = [g for g in free if not self.gated(g)]
        if todo or not self.done('g38d', key):
            with self.phase('g38d', key):
                # Together, as the arms will run: they share the CPU and the disk.
                procs = []
                for g in todo:
                    (self.gate_folder(g) / 'g38d.json').unlink(missing_ok=True)
                    procs.append(self.spawn('g38d', self.module('train', '--device', self.device, 'gate-d', '--work', self.gate_folder(g)), self.env(g)))
                self.wait(procs, 7200)
                for g in todo:
                    path = self.gate_folder(g) / 'g38d.json'
                    d = read_json(path)
                    if not d or not d.get('ok'):
                        raise Failed(f'gate G38d failed on GPU {g["index"]} (--gpus leaves a GPU out): {gate_reason(d) if d else last_words(self.home, "g38d")}')
                    write_json(path, dict(d, key=key))
                    shutil.rmtree(self.gate_folder(g) / 'native_moge', ignore_errors=True)
        plan = read_json(self.plan)
        if plan and plan.get('ok'):
            for g in todo:
                if not self.gated(g):       # its batch size is below the one both arms use
                    self.event('GPU not used: smaller batch size than the plan', gpu=g['index'])
        else:
            with self.phase('steps'):
                read_s = read_json(self.gates / 'g38a.json')['read_s']
                cmd = ['train', 'steps', '--probe', *(self.gate_folder(g) / 'g38d.json' for g in free), '--hours', self.opts['hours'], '--read-s', read_s]
                rc = self.run('steps', self.module(*cmd, *(['--steps', self.opts['steps']] if self.opts.get('steps') else []), '--out', self.plan))
                plan = read_json(self.plan, {})
                if rc or not plan.get('ok'):
                    self.plan.unlink(missing_ok=True)
                    raise Failed(f'{plan["reason"]} per arm, more than --hours {self.opts["hours"]}: start again with --hours {math.ceil(plan["hours_needed"])}'
                                 if 'hours_needed' in plan else f'the step count failed: {last_words(self.home, "steps")}')

    # ------------------------------------------------------------ data
    def prepare_data(self) -> None:
        # Index and check are repeated for changed code until an arm has started: its config hash holds the index.
        if self.done('g38b', self.key) or self.arms_started():
            return
        def cmd(*a):
            return self.module('data', *a, '--root', self.data)
        licence = ['--accept-licences'] if self.opts.get('accept_licences') else []
        if not self.done('data-plan'):
            with self.phase('data-plan'):
                self.must('data-plan', cmd('plan') + licence, 'the data plan failed', tries=5, timeout=7200)
        if not self.done('data-fetch'):
            with self.phase('data-fetch'):
                for k in range(3):
                    codes = self.wait([self.spawn(f'data-fetch_{i}', cmd('fetch', '--shard', f'{i}/{SHARDS}') + licence) for i in range(SHARDS)], 48 * 3600)
                    self.event('fetch round', exits=codes)
                    # 0 done, 1 some groups failed (one more round, then G38b decides), 3 stopped by the cap or a full disk
                    if set(codes) <= {0, 3} or (k and set(codes) <= {0, 1, 3}):
                        break
                    self.sleep(0.1 if self.rehearsal else 60)
                else:
                    raise Failed(f'data download failed three times, exit codes {codes}; see logs/data-fetch_*.log')
                free = shutil.disk_usage(self.data).free / 1e9
                if 3 in codes and free < 16 and not self.rehearsal:
                    raise Failed(f'the download stopped: only {free:.0f} GB of disk free')
        with self.phase('data-index'):
            self.must('data-index', cmd('index'), 'the training index failed')
        with self.phase('g38b', self.key):
            # `check` prints its report; the exit code is the verdict
            path = self.home / 'logs/g38b.log'
            path.unlink(missing_ok=True)
            rc = self.run('g38b', cmd('check'))
            text = path.read_text()
            d = None
            with contextlib.suppress(ValueError):
                d = json.loads(text[text.index('\n{') + 1:])
                write_json(self.gates / 'g38b.json', d)
            if rc or not d or not d['ok']:
                (self.home / 'done/data-fetch.json').unlink(missing_ok=True)       # the next start tries the missing groups again
                raise Failed(f'gate G38b failed: {gate_reason(d) if d else last_words(self.home, "g38b")}')

    # ------------------------------------------------------------ arms
    def arm_result(self, arm: str) -> Optional[dict]:
        return read_json(self.home / 'arms' / arm / 'result.json')

    def arms_wanted(self) -> List[str]:
        return [a for a in ARMS if a not in self.opts.get('skip_arm', [])]

    def arms_started(self) -> bool:
        return arms_started(self.home)

    def train_arms(self) -> None:
        with self.phase('arms'):
            plan, waiting = read_json(self.plan), {a: 0.0 for a in self.arms_wanted() if not self.arm_result(a)}
            if not self.arms_started():
                self.need_disk('arms', self.home)
            running: Dict[str, tuple] = {}
            broken: Dict[str, str] = {}
            next_look = 0.0
            pause = 0.2 if self.rehearsal else 60
            while waiting or running:
                if self.stop:
                    # The arms save a checkpoint first; a dev read or a slow loader can hold them for up to 15 minutes.
                    self.set(waiting='the arms are saving their checkpoints')
                    self.finish([p for p, *_ in running.values()], 1200)
                    raise Stopped()
                for arm, (p, gpu, t0) in list(running.items()):
                    if p.poll() is None:
                        if time.time() - self.last_sign(arm, t0) < STALL_S:
                            continue
                        self.event('arm hangs', arm=arm)
                        self.finish([p], 120)
                    del running[arm]
                    if self.stop or (p.returncode in (0, 10, 11) and self.arm_result(arm)):
                        self.event('arm ended', arm=arm, exit=p.returncode)
                        continue
                    book = read_json(self.home / 'arms' / arm / 'resumes.json', dict(resumes=0, crashes=[]))
                    error = (read_json(self.home / 'arms' / arm / 'status.json', {}).get('error') if p.returncode == 1 else None) or \
                        ('SIGKILL does not end it' if p.returncode is None else f'exit {p.returncode}')
                    book['crashes'].append(dict(time=time.time(), exit=p.returncode, gpu=gpu['index'], error=error))
                    if book['resumes'] < MAX_RESUMES:
                        book['resumes'] += 1
                        waiting[arm] = time.time() + pause
                    else:
                        broken[arm] = error
                    write_json(self.home / 'arms' / arm / 'resumes.json', book)
                    self.event('arm crashed', arm=arm, exit=p.returncode, error=error, resumes=book['resumes'], given_up=arm in broken)
                    self.state['notes'].append(f'{time.strftime("%m-%d %H:%M")} arm {arm} crashed ({error}); ' +
                                               ('given up' if arm in broken else f'automatic resume {book["resumes"]} of {MAX_RESUMES}'))
                    self.set()
                ready = [a for a in ARMS if waiting.get(a, math.inf) <= time.time()]
                if ready and time.time() >= next_look and not self.stop:
                    next_look = time.time() + pause
                    taken = {g['uuid'] for _, g, _ in running.values()}
                    found, free, why = None, [], 'waits for a free GPU'
                    if code_key() != self.key:
                        why = 'cannot start: the code on disk changed since this start; run stop, then start'
                        if not running:
                            raise Failed(f'arm {", ".join(ready)} {why}')
                        self.note_once(why)
                    else:
                        try:
                            found = gpus(self.opts)
                            free = [g for g in found if not g['busy'] and g['uuid'] not in taken]
                            self.smi_down = None
                        except NoGpuList as e:
                            self.gpu_trouble(e, give_up=not running)
                            why = f'waits: {e}'
                    unfit = [g for g in free if not self.gated(g)]
                    if unfit:
                        why += ''.join(f'; GPU {g["index"]} is free but ' + ('fits only a smaller batch than the plan' if self.passed_g38d(g) else
                                       'was not gated: run stop, then start to add it') for g in unfit)
                    if found is not None and not running and not any(self.gated(g) for g in found):      # no GPU to wait for
                        raise Failed(f'arm {", ".join(ready)} {why}; no listed GPU can train at the planned batch size')
                    for arm, gpu in zip(ready, [g for g in free if g not in unfit]):
                        del waiting[arm]
                        self.note_code(arm)
                        p = self.spawn(f'arm_{arm}', self.module('train', '--device', self.device, 'arm', '--arm', arm, '--data-config', self.data / 'data_config.json',
                                                                 '--steps', plan['steps'], '--batch', plan['batch'], '--work', self.home / 'arms' / arm), self.env(gpu))
                        running[arm] = (p, gpu, time.time())
                        self.event('arm started', arm=arm, gpu=gpu['index'], pid=p.pid)
                    self.set(waiting=f'arm {", ".join(a for a in ARMS if a in waiting)} {why}' if waiting else None,
                             gpus={a: g['index'] for a, (_, g, _) in running.items()})
                time.sleep(0.2 if self.rehearsal else 2)
            if broken:
                raise Failed('; '.join(f'arm {a} crashed after {MAX_RESUMES} automatic resumes ({e})' for a, e in broken.items()) +
                             f'. Start again to try once more, or add --skip-arm {next(iter(broken))} to finish without it')

    def note_code(self, arm: str) -> None:
        """Which code each arm has been run with; more than one is reported in summary.md."""
        path = self.home / 'arms' / arm / 'codes.json'
        codes = read_json(path, [])
        if self.key not in codes:
            write_json(path, [*codes, self.key])

    def note_once(self, text: str) -> None:
        if not any(n.endswith(text) for n in self.state['notes']):
            self.event('note', text=text)
            self.state['notes'].append(f'{time.strftime("%m-%d %H:%M")} {text}')

    def gpu_trouble(self, e: NoGpuList, give_up: bool) -> None:
        """Record the start of an outage; raise once it has lasted GPU_WAIT_S and nothing else runs."""
        if self.smi_down is None:
            self.smi_down = time.time()
            self.note_once(str(e))
        if give_up and time.time() - self.smi_down >= GPU_WAIT_S:
            raise Failed(f'{e} (for {_age(time.time() - self.smi_down)}; a lost GPU often needs a reboot)')

    def last_sign(self, arm: str, started: float) -> float:
        d = self.home / 'arms' / arm
        files = [d / 'metrics.jsonl', d / 'status.json', *d.glob('reads/*'), *d.glob('checkpoints/*'), *d.glob('final/*')]
        times = [started]
        for f in files:
            with contextlib.suppress(OSError):
                times.append(f.stat().st_mtime)
        return max(times)

    # ------------------------------------------------------------ end
    def final(self) -> None:
        if not (self.home / 'final/final.json').is_file():
            with self.phase('final'):
                while True:
                    self.check_stop()
                    try:
                        gpu = self.free_gpus()[0]
                        break
                    except NoGpuList as e:
                        self.gpu_trouble(e, give_up=True)
                        self.set(waiting=str(e))
                    except Failed as e:     # every GPU is in use: wait as long as it takes
                        self.smi_down = None
                        self.set(waiting=str(e))
                    self.sleep(0.2 if self.rehearsal else 60)
                self.set(waiting=None)
                arms = [x for a in ARMS for x in ('--arm', f'{a}={self.home / "arms" / a}')]
                self.must('final', self.module('train', '--device', self.device, 'final', '--data-root', self.data, *arms, '--out', self.home / 'final'),
                          'the final read failed', gpu=gpu, timeout=6 * 3600, tries=2)
        with self.phase('summary'):
            (self.home / 'summary.md').write_text(summary(self.home))


def code_key() -> str:
    """Gates are repeated when the code they test changes."""
    h = hashlib.sha256()
    for name in ('config', 'model', 'evaluate', 'data', 'train'):
        h.update((C.REPO / 'research_reset/hyb_gpu' / f'{name}.py').read_bytes())
    return h.hexdigest()[:16]


def arms_started(home: Path) -> bool:
    return any((home / 'arms' / a / f).exists() for a in ARMS for f in ('checkpoints', 'result.json'))


def gate_reason(d: dict) -> str:
    if d.get('reason'):
        return d['reason']
    if d.get('problems'):
        return f'{d["n_problems"]} problems, first: ' + '; '.join(d['problems'][:3])
    if d.get('checks'):
        return 'failed checks: ' + ', '.join(k for k, v in d['checks'].items() if not v)
    parts = []
    for name in ('hyb221', 'vitl'):
        m = d.get(name, {})
        if m and not m.get('ok'):
            parts.append(f'{name} {m["ok_frames"]}/{m["expected_frames"]} frames ok' + ''.join(
                f', {k} off by {100 * v["relative_difference"]:.2f} % (median frame {v["median_frame_difference"]:.1e})' for k, v in m['metrics'].items() if not v['ok']))
    return '; '.join(parts) or 'see gates/ and the log'


# ---------------------------------------------------------------- work done inside the environment
def doctor(home: Path, rehearsal: bool = False) -> int:
    """Import everything the run needs and record the versions."""
    import torch
    import torchvision
    from research_reset.hyb_gpu import data, train  # noqa: F401  (their imports are the test)
    from research_reset.training import compat
    data.check_deps()
    compat.install()
    from moge.model.v2 import MoGeModel  # noqa: F401
    from moge.train.dataloader import TrainDataLoaderPipeline  # noqa: F401
    r = dict(python=sys.version.split()[0], executable=sys.executable, torch=torch.__version__, torchvision=torchvision.__version__, cuda=torch.version.cuda,
             cuda_available=torch.cuda.is_available(), pipeline=compat.REAL_PIPELINE[0], code=code_key(), rehearsal=rehearsal)
    if r['cuda_available']:
        r.update(gpu=torch.cuda.get_device_name(0), bf16=torch.cuda.is_bf16_supported())
    problems = [] if rehearsal else [k for k in ('cuda_available', 'pipeline', 'bf16') if not r.get(k)]
    write_json(home / 'environment.json', dict(r, problems=problems))
    print(json.dumps(dict(r, problems=problems)), flush=True)
    return 1 if problems else 0


def fetch_weights(name: str, home: Path, url: Optional[str] = None) -> int:
    """Resumable download of one MoGe-2 checkpoint, accepted only with the recorded sha256."""
    import requests
    path = home / f'weights/moge-2-{name}-normal/model.pt'
    part = path.with_suffix('.part')
    path.parent.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.exists() else 0
    with requests.get(url or WEIGHTS_URL.format(name), headers={'Range': f'bytes={have}-'} if have else {}, stream=True, timeout=(15, 90)) as r:
        if r.status_code != 416:            # 416: the partial file is already complete
            r.raise_for_status()
            with open(part, 'ab' if r.status_code == 206 else 'wb') as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
    if sha256(part) != C.WEIGHTS_SHA256[name]:
        part.unlink()
        print(f'{name}: wrong sha256, the file was removed', flush=True)
        return 1
    os.replace(part, path)
    print(f'{name}: sha256 ok', flush=True)
    return 0


def gate_a(home: Path, device: str) -> int:
    from research_reset.hyb_gpu import evaluate as E
    from research_reset.hyb_gpu import model as M
    frames, rows, seconds = E.dev_frames(), {}, {}
    for name, load in (('hyb221', lambda: M.build_student()[0]), ('vitl', lambda: M.load_teacher('vitl'))):
        model, t = load(), time.time()
        rows[name] = E.read(model, frames, device)
        seconds[name] = time.time() - t
        E.write_rows(home / f'gates/g38a_{name}.csv', rows[name])
        del model
    ok, details = E.gate_g38a(rows['hyb221'], rows['vitl'])
    report = dict(gate='g38a', ok=ok, device=device, read_s=seconds['hyb221'], summary={k: E.summarise(v) for k, v in rows.items()}, **details)
    write_json(home / 'gates/g38a.json', report)
    print(json.dumps(report, indent=1), flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------- summary.md
def _lp(c: Optional[dict], metric: str) -> str:
    return '-' if not c else f'{c[metric]["point"]:+.2f} [{c[metric]["lb95"]:+.2f}, {c[metric]["ub95"]:+.2f}]'


HYPOTHESES = {'H38a': ('SD - untrained', 0.65, '-3'), 'H38b': ('S - untrained', 0.45, '-1.5'), 'H38c': ('SD - S', 0.6, 'below 0')}
CLEAN = 'no failed frame, no excluded pixel'
GROUPS = dict(ARKitScenes='visits', Argoverse2='logs', Taskonomy='buildings')


def verdict_text(r: dict, h: str) -> str:
    """The verdict, marked if one of its arms stopped early (Amendment 39 item 2)."""
    early = {a: x for a, x in r.get('stopped_early', {}).items() if a in HYPOTHESES[h][0].split(' - ')}
    return r['hypotheses'][h] + (' (' + ', '.join(f'{a} stopped at step {x["step"]:,} of {x["steps"]:,}: {x["outcome"]}' for a, x in early.items()) +
                                 '; not an equal-step comparison)' if early else '')


def coverage_lines(s: dict) -> List[str]:
    """Frames of one set of final.json, why it gives no verdict, and what each model lost. Files from before Amendment 39 lack most of it."""
    out = [f'{s["common_frames"]} of {s["frames"]} frames are scored for every model' +
           (f', {s["scoreable"]} by at least one, {s["lost_frames"]} lost' if 'scoreable' in s else '')]
    if not s.get('complete', True):
        out.append(f'NOT COMPLETE, no verdict from this set: {s.get("why_incomplete")}')
    if 'by_model' not in s:
        return out + [f'Failed frames: { {n: len(f) for n, f in s["failed"].items() if f} or "none"}']
    for n, fams in s['by_model'].items():
        lost = [f'{fam} {x["failed"]} of {x["frames"]} frames failed, {x["excluded_px"]:,} px excluded ({100 * x["excluded_px"] / max(x["n_gt"], 1):.3f} %)'
                for fam, x in fams.items() if x['failed'] or x['excluded_px']]
        out.append(f'{n}: {"; ".join(lost) or CLEAN}')
    return out


def shortfalls(home: Path) -> List[str]:
    """Datasets for which the data plan found fewer groups than registered."""
    plan = read_json(home / 'data/plan.json', {})
    out = []
    for role, name in (('train', 'training'), ('holdout', 'holdout')):
        for ds, want in plan.get('policy', {}).get(f'{role}_groups', {}).items():
            have = plan.get('counts_groups', {}).get(role, {}).get(ds, 0)
            if want is not None and have < want:
                out.append(f'{ds} {name}: {have} of {want} planned {GROUPS.get(ds, "groups")}')
    return out


def summary(home: Path) -> str:
    r, plan, run = read_json(home / 'final/final.json'), read_json(home / 'plan.json', {}), read_json(home / 'run.json', {})
    env, held = read_json(home / 'environment.json', {}), r['sets']['holdout']
    complete = held.get('complete', True)
    out = ['# VOD-E038: HYB221 trained on measured depth', '']
    if run.get('options', {}).get('rehearsal'):
        out += ['**REHEARSAL: stand-in models or reduced frames. No number below is a result.**', '']
    out += [f'Finished {time.strftime("%Y-%m-%d %H:%M")}. Candidate by the rule of Amendment 38 item 9: **' +
            (r['candidate'] or ('none, untrained HYB221 stays the lead' if complete else 'not measured, the holdout read is not complete')) + '**.',
            '', 'Development lead only, no parity claim: the holdout comes from datasets that MoGe-2 was trained on.', '',
            '## Hypotheses (holdout, U raw)', '', 'lp = 100 x log ratio, mean of the three families; negative means the first model is better. Brackets: one-sided 95 % bounds.', '',
            '| | Comparison | Verdict | Point [lower, upper] | Predicted (probability, point) |', '|---|---|---|---|---|']
    out += [f'| {h} | {pair} | {verdict_text(r, h)} | {_lp(held["comparisons"].get(pair), "U")} | {p}, {guess} |' for h, (pair, p, guess) in HYPOTHESES.items()]
    for name, s in r['sets'].items():
        out += ['', f'## {name}', '', f'{r["tokens"]} tokens, fp32, common mask.', '', *(f'- {x}' for x in coverage_lines(s)), '',
                '| Model | U raw | K raw | U oracle |', '|---|---|---|---|']
        out += [f'| {n} | {m["U"]:.5f} | {m["K"]:.5f} | {m["oracle"]:.5f} |' for n, m in s['summary'].items()]
        out += ['', '| Comparison (lp) | U raw | K raw | U oracle |', '|---|---|---|---|']
        out += [f'| {pair} | {_lp(c, "U")} | {_lp(c, "K")} | {_lp(c, "oracle")} |' for pair, c in s['comparisons'].items()]
        own = {pair: c['own_mask_frames'] for pair, c in s['comparisons'].items() if c.get('own_mask_frames')}
        if own:
            out += ['', f'Frames that could not be cut to the common mask: {own}']
        fams = sorted({f for c in s['comparisons'].values() for f in c['U']['families']})
        out += ['', f'| U raw per family (lp) | {" | ".join(fams)} |', '|---|' + '---|' * len(fams)]
        out += ['| {} | {} |'.format(pair, ' | '.join(_lp(c['U']['families'], f) if f in c['U']['families'] else '-' for f in fams)) for pair, c in s['comparisons'].items()]
    out += ['', '## Candidate rule', '', 'Passes with U raw upper bound < 0, U oracle upper bound <= +2, K raw upper bound <= +3, and the last step reached.' +
            ('' if complete else ' Not applied: the holdout read is not complete.'), '',
            *(f'- {a}: {"passes" if all(x.values()) else "fails: " + ", ".join(k for k, v in x.items() if not v)}' for a, x in r['candidate_rule'].items() if complete),
            '', '## Arms', '', f'Planned: {plan.get("steps")} steps, batch {plan.get("batch")}, {plan.get("step_s", 0):.2f} s per step measured before the run ({plan.get("source")}).', '']
    for a in ARMS:
        x, book = read_json(home / 'arms' / a / 'result.json'), read_json(home / 'arms' / a / 'resumes.json', dict(resumes=0, crashes=[]))
        out.append(f'- {a}: ' + (f'{x["outcome"]} at step {x["step"]} of {x["steps"]}, {x["skipped"]} non-finite steps skipped, {book["resumes"]} automatic resumes, package {x["package"]}'
                                 if x else f'no result ({len(book["crashes"])} crashes)'))
    codes = {a: c for a in ARMS if (c := read_json(home / 'arms' / a / 'codes.json', []))}
    if len({k for c in codes.values() for k in c}) > 1:
        out.append(f'- **The code changed between arm starts**, so the arms were not all trained by the same code: {codes}')
    out += ['', '## Gates and data', '', *(f'- {n}: {"pass" if (read_json(home / "gates" / f"{n}.json") or {}).get("ok") else "see gates/"}' for n in ('g38a', 'g38c', 'g38b')),
            *(f'- g38d on {p.parent.name}: batch {d.get("batch")}, {d.get("step_s", 0):.2f} s per step' for p in sorted(home.glob('gates/gpu_*/g38d.json')) for d in [read_json(p, {})])]
    for ds, c in (read_json(home / 'gates/g38b.json', {}).get('counts') or {}).items():
        out.append(f'- {ds}: training {c["train"]["frames"]} frames in {c["train"]["groups"]} groups, holdout {c["holdout"]["frames"]} frames in {c["holdout"]["groups"]} groups')
    out += [f'- {x}' for x in shortfalls(home)]
    out += ['', f'Environment: Python {env.get("python")}, torch {env.get("torch")}, {env.get("gpu", "no GPU")}, code {env.get("code")}.', '', 'Full record: final/final.json, arms/*/metrics.jsonl, events.jsonl.', '']
    return '\n'.join(out)


# ---------------------------------------------------------------- status
def _age(seconds: float) -> str:
    return f'{seconds:.0f} s' if seconds < 120 else f'{seconds / 60:.0f} min' if seconds < 7200 else f'{seconds / 3600:.1f} h'


def _family_lp(a: Optional[dict], b: Optional[dict], metric: str = 'U') -> str:
    """Mean over families of 100 x log ratio of two evaluate.summarise results (point only)."""
    fams = set((a or {}).get('families', {})) & set((b or {}).get('families', {}))
    try:
        return f'{sum(100 * math.log(a["families"][f][metric] / b["families"][f][metric]) for f in fams) / len(fams):+.1f}'
    except (ValueError, ZeroDivisionError, KeyError):
        return '?'


def arm_lines(home: Path, arm: str, vitl: Optional[dict], alive: bool) -> List[str]:
    d = home / 'arms' / arm
    s, result = read_json(d / 'status.json'), read_json(d / 'result.json')
    plan = read_json(home / 'plan.json', {})
    if not s:
        return [f'  {arm:<2}  not started ({plan.get("steps", "?")} steps)']
    logs = []
    for line in tail(d / 'metrics.jsonl', 50, 400_000):
        with contextlib.suppress(ValueError):
            logs.append(json.loads(line))
    step, steps = max([s['step'], *(x['step'] for x in logs[-1:])]), s['steps']
    resumes = read_json(d / 'resumes.json', {}).get('resumes', 0)
    state = f'finished: {result["outcome"]}' if result else s['state'] if alive else f'not running (last: {s["state"]})'
    text = f'  {arm:<2}  {state}  step {step:,}/{steps:,} ({100 * step / steps:.1f} %)'
    if logs:
        pace = sum(x['step_s'] for x in logs) / len(logs)
        text += f'  {pace:.2f} s/step'
        if not result:
            text += f'  ETA {_age(pace * (steps - step))}'
        text += f'  loss {sum(x["loss"] for x in logs) / len(logs):.4f} (mean of {len(logs)})'
        if 'peak_gb' in logs[-1]:
            text += f'  peak {logs[-1]["peak_gb"]:.1f} GB'
        if not result and alive and time.time() - logs[-1]['time'] > 900 and s['state'] == 'training':
            text += f'  NO STEP FOR {_age(time.time() - logs[-1]["time"])}'
    out = [text + (f'  automatic resumes {resumes}/{MAX_RESUMES}' if resumes else '')]
    if logs:
        parts = {}
        for x in logs:
            for ds, v in x.get('datasets', {}).items():
                for k in ('gt_total', 'shape/total'):
                    if k in v:
                        parts.setdefault(ds, {}).setdefault(k, []).append(v[k])
        out.append('      ' + '   '.join(f'{ds}: ' + ' '.join(f'{k.replace("_total", "").replace("/total", "")} {sum(v) / len(v):.4f}' for k, v in p.items()) for ds, p in sorted(parts.items())))
    reads = sorted(d.glob('reads/step_*.json'))
    r = read_json(reads[-1]) if reads else None
    if r:
        c = r['ema']['versus_untrained']
        out.append(f'      dev_select at step {r["step"]:,}, EMA, U raw: {_lp(c, "U")} lp vs untrained, {_family_lp(r["ema"]["summary"], vitl)} lp vs ViT-L;'
                   f' K raw {_lp(c, "K")}; negative is better' + ('  FUTILITY STOP' if r['futile'] else ''))
    return out


def data_line(home: Path) -> Optional[str]:
    plan = read_json(home / 'data/plan.json')
    if not plan:
        return None
    states = [read_json(p, {}).get('status') for p in home.glob('data/state/*/*.json')]
    got = read_json(home / 'data/download_state.json', {}).get('bytes', 0)
    return (f'  data: {states.count("done")}/{len(plan["groups"])} groups ready, {states.count("failed")} failed so far, '
            f'{got / 1e9:.1f} GB downloaded of about {plan.get("estimated_download_bytes", 0) / 1e9:.0f} (cap 80)')


def status(home: Path) -> str:
    run, state = read_json(home / 'run.json'), read_json(home / 'state.json')
    if not run:
        return f'No run at {home}. Start one with: run.sh start --accept-licences   (another place: --home DIR)'
    state = state or dict(state='starting', phase=None, notes=[])
    held, alive = locked(home), supervisor_alive(run)
    label = state['state'].upper()
    banner = []
    if state['state'] in ('running', 'starting') and not alive:
        label = 'NOT RUNNING'
        banner = ['The launcher ended without a word (reboot, SIGKILL or out of memory).',
                  'Some of its processes still run: use stop, then start.' if held else 'Use start to go on from the last checkpoint.']
    if state['state'] == 'failed':
        banner = [f'FAILED in phase {state["phase"]}: {state.get("reason")}', f'Full log: {newest_log(home, state)}',
                  'Some of its processes still run: use stop, then start.' if held else 'After the cause is fixed, start goes on from here.']
    out = [f'VOD-E038  {label}   {time.strftime("%Y-%m-%d %H:%M:%S")}   {home}' + ('   REHEARSAL' if run['options'].get('rehearsal') else '')]
    if banner:
        out += ['!' * 100, *(f'!!  {x}' for x in banner), '!' * 100]
    seen = [p.stem for p in home.glob('done/*.json')]
    now = state.get('phase')
    out.append('  phases: ' + ' '.join(f'[{"x" if n in seen and n != now or state["state"] == "done" else "!" if n == now and state["state"] == "failed" else ">" if n == now else " "}]{n}' for n, _ in PHASES))
    if now and state['state'] == 'running':
        out.append(f'  now: {dict(PHASES)[now]}, for {_age(time.time() - state["since"])}' + (f' ({state["waiting"]})' if state.get('waiting') else ''))
    plan = read_json(home / 'plan.json')
    if plan and plan.get('ok'):
        out.append(f'  plan: {plan["steps"]:,} steps per arm, batch {plan["batch"]}, about {plan["hours_needed"]:.1f} h per arm at {plan["step_s"]:.2f} s/step (the arms run together if two GPUs are free)')
    if now in ('data-plan', 'data-fetch', 'data-index', 'g38b') or (seen and 'g38b' not in seen):
        out += filter(None, [data_line(home), *(f'  data: {x}' for x in shortfalls(home))])
    if (home / 'arms').is_dir():
        vitl = (read_json(home / 'gates/g38a.json') or {}).get('summary', {}).get('vitl')
        for a in ARMS:
            out += arm_lines(home, a, vitl, held)
    try:
        out += [f'  GPU {g["index"]} {g["name"]}: {float(g["used"]) / 1024:.1f}/{float(g["total"]) / 1024:.1f} GB, {g["util"]} %' + (f', processes {" ".join(g["busy"])}' if g['busy'] else ', free')
                for g in gpus(dict(run['options'], gpus=None))]
    except (Failed, ValueError) as e:
        out.append(f'  GPU: {e}')
    out.append(f'  disk: {shutil.disk_usage(home).free / 1e9:.0f} GB free')
    out += [f'  note: {n}' for n in state.get('notes', [])[-3:]]
    log = newest_log(home, state)
    if log:
        out += [f'  last lines of {log.relative_to(home)}:', *(f'    {x[:160]}' for x in tail(log, 5))]
    final = read_json(home / 'final/final.json')
    if final:
        out += [f'  {h} {pair}: {verdict_text(final, h)}' for h, (pair, *_) in HYPOTHESES.items()]
        out += [f'  {name}: {x}' for name, s in final['sets'].items() for x in coverage_lines(s) if not x.endswith(CLEAN)]
    if (home / 'summary.md').is_file() and state['state'] == 'done':
        out.append(f'  RESULT: {home / "summary.md"}')
    return '\n'.join(out)


def newest_log(home: Path, state: dict, name: Optional[str] = None) -> Optional[Path]:
    """The log called NAME, or the newest one of the current phase."""
    logs = [p for p in (home / 'logs').glob('*.log') if p.stat().st_size]
    if name:
        chosen = [p for p in logs if p.stem == name] or [p for p in logs if p.stem.startswith(name)]
    else:
        phase = state.get('phase') or '-'
        chosen = [p for p in logs if p.stem.startswith('arm_' if phase == 'arms' else phase)] or [p for p in logs if p.stem == 'launch']
    return max(chosen, key=lambda p: p.stat().st_mtime, default=None)


# ---------------------------------------------------------------- start and stop
def logout_kills() -> bool:
    """True if this session's processes are killed at logout (systemd KillUserProcesses=yes and a session scope)."""
    try:
        if 'session-' not in Path('/proc/self/cgroup').read_text():
            return False
        out = subprocess.run(['busctl', 'get-property', 'org.freedesktop.login1', '/org/freedesktop/login1', 'org.freedesktop.login1.Manager',
                              'KillUserProcesses'], capture_output=True, text=True, timeout=10).stdout
        return out.strip() == 'b true'
    except (OSError, subprocess.SubprocessError):
        return False


def gpu_plan(found: List[dict], opts: dict, arms: int) -> str:
    """What `start` says about the GPUs while the owner is still at the terminal; `arms`: how many are still to be trained."""
    use = [g for g in found if not g['busy']][:len(ARMS)]
    text = 'GPUs for this run: ' + ', '.join(f'{g["index"]} ({g["name"]})' for g in use)
    if len(use) < min(2, arms):
        h = opts['hours']
        text += ('\nWARNING: only one free GPU. The two arms will train one after the other: ' +
                 ('twice as long as with two GPUs.' if opts.get('steps') else f'about {2 * h:g} hours of training instead of {h:g}.'))
        text += ''.join(f'\n  GPU {g["index"]} is used by process {", ".join(g["busy"])}.' for g in found if g['busy'])
        text += ('\n  To train on both: free that GPU, then run stop and start again. A GPU that becomes free later is not added by itself.' if len(found) > 1 else
                 '\n  --gpus allows only this one.' if opts.get('gpus') else '\n  nvidia-smi lists no other GPU.')
    return text


def start(a) -> int:
    home = a.home
    old = read_json(home / 'run.json', {}).get('options')
    if old and bool(old.get('rehearsal')) != bool(a.rehearsal):
        print(f'{home} holds a {"rehearsal" if old.get("rehearsal") else "real run"}; use another --home')
        return 2
    if a.rehearsal and home == Path('~/hyb221_runs').expanduser():
        print('a rehearsal needs its own --home')
        return 2
    opts = dict(old or dict(hours=24.0, steps=None, gpus=None, accept_licences=None, skip_arm=[]))
    opts.update({k: v for k, v in dict(hours=a.hours, steps=a.steps, gpus=a.gpus, rehearsal=a.rehearsal).items() if v is not None})
    if a.hours is not None and a.steps is None:
        opts['steps'] = None                # the newest of the two decides
    if a.skip_arm:
        opts['skip_arm'] = sorted(set(opts['skip_arm']) | set(a.skip_arm))
        if set(ARMS) <= set(opts['skip_arm']):
            print('both arms cannot be skipped')
            return 2
    if a.accept_licences:
        opts['accept_licences'] = opts.get('accept_licences') or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    if not opts.get('accept_licences'):
        print((C.REPO / 'research_reset/deploy/licences.txt').read_text())
        print('Nothing was started. If you accept the ARKitScenes, Argoverse 2 and Taskonomy terms above, start again with --accept-licences.')
        return 2
    if logout_kills():
        print('This machine kills your processes at logout (systemd KillUserProcesses=yes). Start it outside the login session:\n'
              f'  loginctl enable-linger && systemd-run --user --scope bash {C.REPO}/research_reset/hyb_gpu/run.sh start --home {home} --accept-licences')
        return 2
    home.mkdir(parents=True, exist_ok=True)
    lock = take_lock(home)
    if lock is None:
        run = read_json(home / 'run.json', {})
        print(f'Already running (process group {run.get("pid")}); nothing was started. See: run.sh status' if supervisor_alive(run) else
              'Processes of an earlier start still run. Use run.sh stop, then start again.')
        return 1
    if old and (opts['hours'], opts['steps']) != (old['hours'], old['steps']):
        if arms_started(home):
            print(f'The arms already train with a fixed step count ({read_json(home / "plan.json", {}).get("steps")}); --hours and --steps cannot change. '
                  'Leave them out to resume, or use another --home for a new run.')
            return 2
        for f in ('plan.json', 'done/steps.json'):
            (home / f).unlink(missing_ok=True)
    try:
        found = gpus(opts)
        if all(g['busy'] for g in found):
            print('No free GPU, nothing was started: ' + '; '.join(f'GPU {g["index"]} is used by process {", ".join(g["busy"])}' for g in found))
            return 1
    except Failed as e:
        print(f'Nothing was started. GPU check: {e}')
        return 1
    (home / 'logs').mkdir(exist_ok=True)
    (home / 'state.json').unlink(missing_ok=True)
    env = dict(os.environ, PYTHONPATH=str(C.REPO), HYB_HOME=str(home), PYTHONUNBUFFERED='1')
    write_json(home / 'run.json', dict(options=opts, pid=None, host=socket.gethostname(), started=time.time()))
    with open(home / 'logs/launch.log', 'a') as log:
        p = subprocess.Popen([sys.executable, '-m', f'{PACKAGE}.launch', '_supervise', '--home', str(home), '--lock-fd', str(lock)], stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, cwd=C.REPO, env=env, pass_fds=(lock,), start_new_session=True)
    write_json(home / 'run.json', dict(options=opts, pid=p.pid, host=socket.gethostname(), started=time.time()))
    for _ in range(100):
        if (home / 'state.json').exists() or p.poll() is not None:
            break
        time.sleep(0.1)
    if not (home / 'state.json').exists():
        print('The launcher did not come up:\n' + '\n'.join(tail(home / 'logs/launch.log')))
        return 1
    where = '' if home == Path('~/hyb221_runs').expanduser() else f' --home {home}'
    me = f'bash {C.REPO}/research_reset/hyb_gpu/run.sh'
    print(gpu_plan(found, opts, sum(a not in opts['skip_arm'] and not (home / 'arms' / a / 'result.json').is_file() for a in ARMS)))
    print(f'Started in the background (process group {p.pid}). You can log out now.\n  progress: {me} status{where}\n  log:      {me} logs{where}\n  stop:     {me} stop{where}')
    return 0


def stop(home: Path, force: bool) -> int:
    run = read_json(home / 'run.json', {})
    if not locked(home):
        print('Nothing is running.')
        return 0
    pgid = run.get('pid')
    if not group_processes(pgid):
        print('The lock is held, but no process of this run is visible from this machine. Nothing was signalled.')
        return 1
    print(f'Stopping process group {pgid}. Arms save a checkpoint first: usually a few minutes, at most 20. '
          'Ctrl-C here is safe, the stop goes on.', flush=True)
    os.killpg(pgid, signal.SIGKILL if force else signal.SIGTERM)
    begin = last = time.time()
    while time.time() - begin < 1260:
        left = group_processes(pgid)
        if not left and not locked(home):
            print(f'Stopped after {_age(time.time() - begin)}; no process is left. Continue with run.sh start.')
            return 0
        if time.time() - last > 30:
            last = time.time()
            print(f'  {len(left)} processes left after {_age(last - begin)}', flush=True)
        time.sleep(0.5)
    print('Still running:\n  ' + '\n  '.join(p[:150] for p in group_processes(pgid)) + '\nrun.sh stop --force kills them; the last saved checkpoint stays.')
    return 1


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(prog='run.sh', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True, metavar='start|status|logs|stop')
    def add(name, **kw):
        p = sub.add_parser(name, **kw)
        p.add_argument('--home', type=lambda s: Path(s).expanduser().resolve(), default=C.HOME.resolve(), help='run folder (default ~/hyb221_runs or $HYB_HOME)')
        return p
    p = add('start', help='start or resume, detached')
    p.add_argument('--accept-licences', action='store_true', help='you accept the dataset terms in research_reset/deploy/licences.txt')
    p.add_argument('--hours', type=float, help='training time per arm (default 24)')
    p.add_argument('--steps', type=int, help='fixed step count instead of --hours')
    p.add_argument('--gpus', help='only these GPUs, e.g. 0,1 (default: the first two free ones)')
    p.add_argument('--skip-arm', choices=ARMS, action='append', help='finish without an arm that keeps crashing')
    p.add_argument('--rehearsal', choices=('cpu', 'mps'), help=argparse.SUPPRESS)
    add('status', help='one screen')
    p = add('logs', help='last log lines')
    p.add_argument('name', nargs='?', help='launch, environment, g38a, data-fetch_0, arm_SD, ...')
    p.add_argument('-f', '--follow', action='store_true')
    add('stop', help='save checkpoints and stop').add_argument('--force', action='store_true', help='SIGKILL')
    add('_supervise').add_argument('--lock-fd', type=int, required=True)
    add('_doctor')
    add('_gate-a')
    add('_weights').add_argument('--name', choices=tuple(C.WEIGHTS), required=True)
    a = ap.parse_args(argv[1:])
    if a.cmd == 'start':
        return start(a)
    if a.cmd == 'status':
        print(status(a.home))
        return 0
    if a.cmd == 'logs':
        log = newest_log(a.home, read_json(a.home / 'state.json', {}), a.name)
        if not log:
            print(f'no log at {a.home / "logs"}; there are: {sorted(p.stem for p in (a.home / "logs").glob("*.log"))}')
            return 1
        print(log, flush=True)
        os.execvp('tail', ['tail', '-n', '40', *(['-f'] if a.follow else []), str(log)])
    if a.cmd == 'stop':
        return stop(a.home, a.force)
    if a.cmd == '_supervise':
        return Chain(a.home, a.lock_fd).supervise()
    if a.cmd == '_doctor':
        return doctor(a.home)
    if a.cmd == '_weights':
        return fetch_weights(a.name, a.home)
    return gate_a(a.home, 'cuda')


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
