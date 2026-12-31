"""The launcher on the Mac: a whole chain with stand-in stages (tests/rehearsal.py), and its parts without a network."""
import functools
import hashlib
import http.server
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

import pytest

from research_reset.hyb_gpu import config as C
from research_reset.hyb_gpu import launch as L

HERE = C.REPO / 'research_reset/hyb_gpu'
native = pytest.mark.skipif(not (C.NATIVE / 'frames.jsonl').is_file() or not C.PKG.is_file(), reason='cohort frames or package not present')


def run_sh(*args, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith('HYB_')}
    p = subprocess.run(['bash', str(HERE / 'run.sh'), *map(str, args)], capture_output=True, text=True, env={**e, 'HYB_PY': sys.executable, **env})
    return p.returncode, p.stdout + p.stderr


def until(test, seconds=240):
    end = time.time() + seconds
    while not test():
        assert time.time() < end, 'timeout'
        time.sleep(0.2)


def tool(folder, name, text):
    folder.mkdir(exist_ok=True)
    (folder / name).write_text('#!/bin/sh\n' + text)
    (folder / name).chmod(0o755)


SMI = """case "$1" in
*query-gpu*) echo "0, GPU-aaaa-1, NVIDIA GeForce RTX 3090, 10, 24576, 0"; echo "1, GPU-bbbb-2, NVIDIA GeForce RTX 3090, 9000, 24576, 99";;
*) [ -f "$0.busy" ] && cat "$0.busy"; true;;
esac
"""


# ---------------------------------------------------------------- the whole chain
@native
def test_chain(tmp_path):
    """Forced gate failure, too few hours, a killed supervisor, an arm that never recovers, and the end without it."""
    home = tmp_path / 'run'
    rc, out = run_sh('start', '--rehearsal', 'cpu', '--home', home)
    assert rc == 2 and '--accept-licences' in out and not home.exists()

    def start(*args, **env):
        rc, out = run_sh('start', '--rehearsal', 'cpu', '--home', home, *args, **env)
        assert rc == 0, out

    def state():
        return L.read_json(home / 'state.json', {})

    def ended():
        return state().get('state') != 'running' and not L.locked(home)

    def events():
        return [json.loads(x) for x in (home / 'events.jsonl').read_text().splitlines()]

    try:
        start('--accept-licences', '--hours', '0.01', HYB_REHEARSAL_FAIL='g38c')
        assert run_sh('start', '--rehearsal', 'cpu', '--home', home)[0] == 1           # refused while it runs
        until(ended)
        _, out = run_sh('status', '--home', home)
        assert 'FAILED in phase g38c' in out and 'forced failure of g38c' in out and not (home / 'data').exists()

        start()                                                                        # the licence is remembered
        until(ended)
        assert state()['phase'] == 'steps' and 'start again with --hours' in state()['reason'] and not (home / 'data').exists()

        start('--steps', '4', HYB_REHEARSAL_SLEEP='4')
        until(lambda: [e for e in events() if e['event'] == 'arm started'])
        time.sleep(1)
        os.kill(L.read_json(home / 'run.json')['pid'], signal.SIGKILL)
        until(lambda: not L.supervisor_alive(L.read_json(home / 'run.json')))
        _, out = run_sh('status', '--home', home)
        assert 'NOT RUNNING' in out and 'use stop, then start' in out
        rc, out = run_sh('start', '--rehearsal', 'cpu', '--home', home)
        assert rc == 1 and 'earlier start still run' in out
        rc, out = run_sh('stop', '--home', home)
        assert rc == 0 and 'no process is left' in out and not L.group_processes(L.read_json(home / 'run.json')['pid'])

        start('--gpus', '0', HYB_REHEARSAL_CRASH='S:2:9')
        until(ended, 400)
        assert state()['state'] == 'failed' and '--skip-arm S' in state()['reason']
        book = L.read_json(home / 'arms/S/resumes.json')
        assert book['resumes'] == L.MAX_RESUMES and [c['exit'] for c in book['crashes']] == [-signal.SIGKILL] * 4
        assert L.read_json(home / 'arms/SD/result.json')['outcome'] == 'done' and not (home / 'final').exists()
        last = [e for e in events() if e['event'] in ('arm started', 'arm ended')][-6:]
        assert [e['arm'] for e in last] == ['SD', 'SD', 'S', 'S', 'S', 'S']             # one GPU: one after the other
        rc, out = run_sh('start', '--rehearsal', 'cpu', '--home', home, '--steps', '6')
        assert rc == 2 and 'cannot change' in out

        start('--skip-arm', 'S')
        until(ended)
        assert state()['state'] == 'done'
        r = L.read_json(home / 'final/final.json')
        assert r['missing_arms'] == ['S'] and r['hypotheses']['H38b'] == 'not measured'
        text = (home / 'summary.md').read_text()
        assert 'REHEARSAL' in text and 'S: no result (4 crashes)' in text
        phases = [e['name'] for e in events() if e['event'] == 'phase']
        assert {n: phases.count(n) for n in ('g38a', 'g38c', 'g38d', 'data-plan', 'data-fetch', 'g38b', 'final')} == dict(
            g38a=1, g38c=2, g38d=1, **{'data-plan': 1, 'data-fetch': 1}, g38b=1, final=1)
        assert not list(home.rglob('pyvenv.cfg')) and not (home / 'venv').exists()       # a rehearsal creates no environment
        assert 'RESULT:' in run_sh('status', '--home', home)[1]
        assert 'arm_SD.log' in run_sh('logs', 'arm_SD', '--home', home)[1]
    finally:
        run_sh('stop', '--force', '--home', home)


# ---------------------------------------------------------------- parts
@pytest.fixture
def chain(tmp_path, monkeypatch):
    monkeypatch.setattr(L, 'code_key', lambda: 'key')                # the sources may be edited while the tests run
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    (tmp_path / 'logs').mkdir()
    L.write_json(tmp_path / 'run.json', dict(options=dict(rehearsal='cpu', gpus=None, skip_arm=[], hours=1, steps=None)))
    lock = L.take_lock(tmp_path)
    yield L.Chain(tmp_path, lock)
    os.close(lock)
    for s, h in old.items():
        signal.signal(s, h)


def test_arms_wait_for_a_free_gpu_and_a_hang_counts_as_a_crash(chain, monkeypatch):
    monkeypatch.setattr(L, 'STALL_S', 1)
    monkeypatch.setattr(L.Chain, 'gated', lambda self, g: g['index'] != '2')
    looks, starts = [], []

    def gpus(opts):                                                 # GPU 1 is taken by somebody else at first; GPU 2 never passed G38d
        looks.append(0)
        return [dict(index=str(i), uuid=str(i), busy=['77'] if len(looks) <= 3 or i == 0 else []) for i in range(3)]

    def module(self, name, *args):
        arm = args[args.index('--arm') + 1]
        starts.append((arm, len(looks)))
        first = [a for a, _ in starts].count(arm) == 1
        folder = self.home / 'arms' / arm
        return ['sh', '-c', 'exec sleep 60' if arm == 'S' and first else f'mkdir -p {folder}; echo "{{}}" > {folder}/result.json.x; echo \'{{"outcome": "done"}}\' > {folder}/result.json']
    monkeypatch.setattr(L, 'gpus', gpus)
    monkeypatch.setattr(L.Chain, 'module', module)
    L.write_json(chain.plan, dict(ok=True, steps=5, batch=4))
    chain.train_arms()
    assert [a for a, _ in starts] == ['SD', 'S', 'S'] and starts[0][1] == 4
    assert L.read_json(chain.home / 'arms/S/resumes.json')['resumes'] == 1


def test_gpus(tmp_path, monkeypatch):
    tool(tmp_path / 'bin', 'nvidia-smi', SMI)
    monkeypatch.setenv('PATH', f'{tmp_path / "bin"}:{os.environ["PATH"]}')
    assert [(g['index'], g['busy']) for g in L.gpus({})] == [('0', []), ('1', [])]
    (tmp_path / 'bin/nvidia-smi.busy').write_text('GPU-bbbb-2, 4711\n')
    assert [(g['uuid'], g['busy']) for g in L.gpus({})] == [('GPU-aaaa-1', []), ('GPU-bbbb-2', ['4711'])]
    with pytest.raises(L.Failed, match='do not exist'):
        L.gpus(dict(gpus='0,7'))
    rc, out = run_sh('start', '--accept-licences', '--gpus', '1', '--home', tmp_path / 'home', PATH=os.environ['PATH'])
    assert rc == 1 and 'used by process 4711' in out and not (tmp_path / 'home/state.json').exists()


def test_verify_finds_a_changed_file(chain, monkeypatch, tmp_path):
    monkeypatch.setattr(C, 'REPO', tmp_path)
    monkeypatch.setattr(L, 'BUNDLE', tmp_path / 'BUNDLE.sha256')
    for name in ('PKG', 'BUILD_JSON'):
        monkeypatch.setattr(C, name, tmp_path / 'a')
    monkeypatch.setattr(C, 'NATIVE', tmp_path)
    monkeypatch.setattr(C, 'REF_CSV', {})
    (tmp_path / 'a').write_text('x')
    (tmp_path / 'frames.jsonl').write_text('')
    (tmp_path / 'BUNDLE.sha256').write_text(f'{hashlib.sha256(b"x").hexdigest()}  a\n')
    chain.verify()
    (tmp_path / 'a').write_text('y')
    with pytest.raises(L.Failed, match='1 files differ'):
        chain.verify()


@pytest.fixture
def real(chain):
    """The chain as on the GPU machine, for building command lines only: no environment is created and nothing is installed."""
    chain.rehearsal, chain.device, chain.python = False, 'cuda', chain.home / 'venv/bin/python'
    return chain


def test_overlay_commands(real, monkeypatch):
    calls, folder = [], real.home / 'venv/lib/python3.10/site-packages'

    def must(log, cmd, what, **kw):
        calls.append(list(map(str, cmd)))
        folder.mkdir(parents=True)                                   # what `python -m venv` would have made
    monkeypatch.setattr(real, 'must', must)
    real.overlay(L.Path(sys.executable), real.home / 'venv')
    assert calls == [[sys.executable, '-m', 'venv', '--without-pip', str(real.home / 'venv')]]
    lines = (folder / 'hyb_base.pth').read_text().splitlines()
    assert lines and all(x.startswith('import site; site.addsitedir(') for x in lines)


@pytest.mark.parametrize('locked_fits', [True, False])
def test_missing_packages_go_to_the_overlay_only(real, monkeypatch, locked_fits):
    calls, missing = [], ['tqdm', 'pipeline']

    def run(cmd, **kw):                                              # the probe, `pip --version` and the list of pins
        assert cmd[0] == str(real.python)
        return subprocess.CompletedProcess(cmd, 0, '\n'.join(missing) if 'find_spec' in cmd[2] else 'numpy==1.0\n' if 'metadata' in cmd[2] else '')

    def chain_run(log, cmd, **kw):
        calls.append(list(map(str, cmd)))
        return 0 if locked_fits else 1

    def must(log, cmd, what, **kw):
        calls.append(list(map(str, cmd)))
    monkeypatch.setattr(L.subprocess, 'run', run)
    monkeypatch.setattr(real, 'run', chain_run)
    monkeypatch.setattr(real, 'must', must)
    monkeypatch.setattr(L.shutil, 'which', lambda name: None)
    real.install_missing()
    pip = [str(real.python), '-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '-c', str(real.home / 'constraints.txt')]
    assert all(c[:-1] == pip for c in calls)
    assert calls[0][-1].startswith('tqdm==') and [c[-1] for c in calls[1:]] == ([] if locked_fits else ['tqdm']) + [L.PIPELINE[1]]
    assert (real.home / 'constraints.txt').read_text() == 'numpy==1.0\n'
    calls.clear(), missing.clear()
    real.install_missing()                                           # nothing is missing any more
    assert not calls


def test_a_rehearsal_builds_no_environment(chain, monkeypatch):
    calls = []
    monkeypatch.setattr(L.Chain, 'build_environment', lambda self: pytest.fail('a rehearsal built an environment'))
    monkeypatch.setattr(chain, 'must', lambda log, cmd, what, **kw: calls.append(list(map(str, cmd))))
    chain.environment()
    assert [c[0] for c in calls] == [sys.executable] and '_doctor' in calls[0] and not (chain.home / 'venv').exists()


# ---------------------------------------------------------------- GPUs and code that change during a run
def two_gpus(busy=()):
    return [dict(index=str(i), uuid=f'u{i}', name='RTX 3090', used='0', total='0', util='0', busy=['77'] if i in busy else []) for i in range(2)]


@pytest.fixture
def arms(chain, monkeypatch):
    """Stand-in arms: SD ends well after `sd` seconds; S crashes at once the first `crashes` times. Every wait is short."""
    how, starts = dict(sd=2.0, crashes=1), []

    def module(self, name, *args):
        arm = args[args.index('--arm') + 1]
        starts.append(arm)
        folder = self.home / 'arms' / arm
        folder.mkdir(parents=True, exist_ok=True)
        if arm == 'S' and starts.count('S') <= how['crashes']:
            return ['sh', '-c', 'exit 3']
        return ['sh', '-c', f'sleep {how["sd"] if arm == "SD" else 0}; echo \'{{"outcome": "done"}}\' > {folder}/result.json']
    monkeypatch.setattr(L.Chain, 'module', module)
    L.write_json(chain.plan, dict(ok=True, steps=5, batch=4))
    for g in two_gpus():
        L.write_json(chain.gate_folder(g) / 'g38d.json', dict(ok=True, key=chain.key, batch=4))
    waits, put = [], chain.set
    monkeypatch.setattr(chain, 'set', lambda **kw: (waits.append(kw.get('waiting')), put(**kw)))
    timer = threading.Timer(60, lambda: setattr(chain, 'stop', True))         # a loop without an end fails the test
    timer.start()
    chain.how, chain.starts, chain.waits = how, starts, waits
    yield chain
    timer.cancel()


def waited(chain, text):
    return [w for w in chain.waits if w and text in w]


def test_smi_errors_are_told(tmp_path, monkeypatch):
    monkeypatch.setenv('PATH', f'{tmp_path / "bin"}:{os.environ["PATH"]}')
    tool(tmp_path / 'bin', 'nvidia-smi', 'echo "Unable to determine the device handle: GPU is lost" >&2; exit 15\n')
    with pytest.raises(L.NoGpuList, match='nvidia-smi fails: exit 15: Unable to determine.*GPU is lost'):
        L.gpus({})
    L.write_json(tmp_path / 'run.json', dict(options={}, pid=None))
    assert 'GPU is lost' in L.status(tmp_path)
    tool(tmp_path / 'bin', 'nvidia-smi', 'echo "GPU 1 is lost"\n')
    with pytest.raises(L.NoGpuList, match='GPU 1 is lost'):
        L.gpus({})
    tool(tmp_path / 'bin', 'nvidia-smi', 'exit 9\n')
    with pytest.raises(L.NoGpuList, match='exit status 9'):
        L.gpus({})


@pytest.mark.parametrize('error', ['nvidia-smi fails: exit 15: GPU is lost', '--gpus names GPUs that do not exist'])
def test_a_lost_gpu_ends_in_failed_after_the_other_arm(arms, monkeypatch, error):
    """ops-1, ops-2: SD is not disturbed, S is not restarted, and the run then fails with the text of nvidia-smi."""
    monkeypatch.setattr(L, 'GPU_WAIT_S', 0.5)
    looks = []

    def gpus(opts):
        looks.append(0)
        if len(looks) > 1:
            raise L.NoGpuList(error)
        return two_gpus()
    monkeypatch.setattr(L, 'gpus', gpus)
    monkeypatch.setattr(arms, 'chain', arms.train_arms)
    assert arms.supervise() == 1
    state = L.read_json(arms.home / 'state.json')
    assert state['state'] == 'failed' and error in state['reason'] and 'launcher error' not in state['reason']
    assert L.read_json(arms.home / 'arms/SD/result.json') and arms.starts == ['SD', 'S']
    assert waited(arms, error) and len([n for n in state['notes'] if error in n]) == 1


def test_a_short_smi_outage_is_survived(arms, monkeypatch):
    looks = []

    def gpus(opts):
        looks.append(0)
        if 1 < len(looks) < 5:
            raise L.NoGpuList('nvidia-smi fails: x')
        return two_gpus()
    monkeypatch.setattr(L, 'gpus', gpus)
    arms.train_arms()
    assert arms.starts == ['SD', 'S', 'S'] and arms.smi_down is None


def test_final_waits_for_smi_only_so_long(chain, monkeypatch):
    monkeypatch.setattr(L, 'GPU_WAIT_S', 0.5)
    looks = []

    def gpus(opts):
        looks.append(0)
        if len(looks) > 3:
            raise L.NoGpuList('nvidia-smi fails: exit 15')
        return two_gpus(busy=(0, 1))                                 # GPUs in use are waited for
    monkeypatch.setattr(L, 'gpus', gpus)
    begin = time.time()
    with pytest.raises(L.Failed, match='nvidia-smi fails: exit 15 .for'):
        chain.final()
    assert len(looks) > 4 and time.time() - begin < 30


def test_a_free_gpu_that_was_never_gated_is_named(arms, monkeypatch):
    arms.how.update(crashes=0)
    (arms.gate_folder(two_gpus()[1]) / 'g38d.json').unlink()
    monkeypatch.setattr(L, 'gpus', lambda opts: two_gpus())
    arms.train_arms()
    assert arms.starts == ['SD', 'S'] and waited(arms, 'GPU 1 is free but was not gated: run stop, then start to add it')
    arms.waits.clear(), arms.starts.clear()
    for a in L.ARMS:
        (arms.home / 'arms' / a / 'result.json').unlink()
    L.write_json(arms.gate_folder(two_gpus()[1]) / 'g38d.json', dict(ok=True, key=arms.key, batch=2))
    arms.train_arms()
    assert waited(arms, 'GPU 1 is free but fits only a smaller batch') and not waited(arms, 'not gated')


def test_no_usable_gpu_at_all_is_a_failure(arms, monkeypatch):
    """Not one GPU in the list that passed G38d at the planned batch size: waiting would never end."""
    for g in two_gpus():
        L.write_json(arms.gate_folder(g) / 'g38d.json', dict(ok=True, key=arms.key, batch=2))
    monkeypatch.setattr(L, 'gpus', lambda opts: two_gpus(busy=(1,)))
    with pytest.raises(L.Failed, match='GPU 0 is free but fits only a smaller batch.*no listed GPU can train'):
        arms.train_arms()
    assert arms.starts == []


class Unkillable(subprocess.Popen):
    """A process stuck in the GPU driver: no signal ends it (it ends by itself, so that the test leaves nothing behind)."""
    def send_signal(self, sig):
        pass


def test_a_process_stuck_in_the_driver_does_not_stop_the_launcher(chain, tmp_path, monkeypatch):
    monkeypatch.setattr(L, 'SMI_S', 0.3)
    monkeypatch.setattr(L, 'KILL_S', 0.3)
    tool(tmp_path / 'bin', 'nvidia-smi', 'exec sleep 6\n')
    monkeypatch.setenv('PATH', f'{tmp_path / "bin"}:{os.environ["PATH"]}')
    monkeypatch.setattr(L.subprocess, 'Popen', Unkillable)
    begin = time.time()
    with pytest.raises(L.NoGpuList, match='timed out'):
        L.gpus({})
    p = Unkillable(['sleep', '6'])
    chain.finish([p], 0.1)
    assert p.returncode is None and time.time() - begin < 4
    p.wait()


def test_no_arm_starts_on_changed_code(arms, monkeypatch):
    """ops-4: the running arm ends undisturbed, the crashed one is not resumed, and the reason is told."""
    monkeypatch.setattr(L, 'gpus', lambda opts: two_gpus())
    monkeypatch.setattr(L, 'code_key', lambda: 'other' if 'S' in arms.starts else arms.key)
    with pytest.raises(L.Failed, match='code on disk changed since this start; run stop, then start'):
        arms.train_arms()
    assert arms.starts == ['SD', 'S'] and L.read_json(arms.home / 'arms/SD/result.json') and waited(arms, 'code on disk changed')
    assert arms.gated(two_gpus()[0])                                 # the key of this supervisor stays


def test_failure_records_survive_a_full_disk(chain, monkeypatch, capsys):
    def full(*a, **kw):
        raise OSError(28, 'No space left on device')

    def fail():
        monkeypatch.setattr(L, 'write_json', full)
        raise L.Failed('the reason')
    monkeypatch.setattr(chain, 'chain', fail)
    assert chain.supervise() == 1 and 'failed the reason' in capsys.readouterr().out
    assert json.loads((chain.home / 'events.jsonl').read_text().splitlines()[-1])['reason'] == 'the reason'


def test_status_of_a_failed_run_with_live_processes(chain):
    L.write_json(chain.home / 'state.json', dict(state='failed', phase='arms', reason='x', notes=[]))
    assert 'use stop, then start' in L.status(chain.home)            # the fixture holds the lock, as a running arm would
    chain_fd = os.dup(chain.lock_fd)
    L.fcntl.flock(chain_fd, L.fcntl.LOCK_UN)
    os.close(chain_fd)
    text = L.status(chain.home)
    assert 'use stop, then start' not in text and 'start goes on from here' in text


def test_start_tells_which_gpus():
    text = L.gpu_plan(two_gpus(), dict(hours=24.0), 2)
    assert '0 (RTX 3090), 1 (RTX 3090)' in text and 'WARNING' not in text
    text = L.gpu_plan(two_gpus(busy=(1,)), dict(hours=24.0), 2)
    assert 'WARNING' in text and 'about 48 hours of training instead of 24' in text and 'GPU 1 is used by process 77' in text
    assert 'twice as long' in L.gpu_plan(two_gpus(busy=(1,)), dict(hours=24.0, steps=9), 2)
    assert '--gpus allows only this one' in L.gpu_plan(two_gpus()[:1], dict(hours=24.0, gpus='0'), 2)
    assert 'WARNING' not in L.gpu_plan(two_gpus(busy=(1,)), dict(hours=24.0), 1)


def test_g38b_is_repeated_for_changed_code_until_an_arm_starts(chain, monkeypatch):
    ran = []

    def run(log, cmd, *a, **kw):
        ran.append(log)
        if log == 'g38b':
            (chain.home / 'logs/g38b.log').write_text('\n{"ok": true}\n')
        return 0
    monkeypatch.setattr(chain, 'run', run)
    for name in ('data-plan', 'data-fetch'):
        L.write_json(chain.home / f'done/{name}.json', dict(key=''))
    chain.prepare_data()
    assert ran == ['data-index', 'g38b']
    chain.prepare_data()
    assert ran == ['data-index', 'g38b']                             # same code: once
    chain.key = 'other'
    chain.prepare_data()
    assert ran == ['data-index', 'g38b'] * 2
    chain.key = 'third'
    (chain.home / 'arms/SD/checkpoints').mkdir(parents=True)
    chain.prepare_data()
    assert ran == ['data-index', 'g38b'] * 2


# ---------------------------------------------------------------- what the owner reads
def final_json(**holdout):
    bounds = dict(point=-3.0, lb95=-5.0, ub95=-1.0)
    c = {m: dict(bounds, families=dict(Taskonomy=bounds)) for m in ('U', 'K', 'oracle')}
    one = dict(frames=768, common_frames=760, failed=dict(untrained={}, SD={'x': 'why'}), summary=dict(SD=dict(U=0.1, K=0.1, oracle=0.1)),
               comparisons={'SD - untrained': c, 'SD - S': c})
    return dict(tokens=1200, candidate='SD', candidate_rule=dict(SD=dict(U=True)), hypotheses=dict(H38a='supported', H38b='not measured', H38c='supported'),
                sets=dict(holdout=dict(one, **holdout)))


def test_summary_and_status_tell_what_was_lost(tmp_path):
    L.write_json(tmp_path / 'run.json', dict(options=dict(rehearsal='cpu'), pid=None))
    L.write_json(tmp_path / 'state.json', dict(state='done', phase='summary', notes=[]))
    L.write_json(tmp_path / 'final/final.json', final_json())        # a file without the keys of Amendment 39
    for text in (L.summary(tmp_path), L.status(tmp_path)):
        assert '760 of 768' in text and "{'SD': 1}" in text and 'equal-step' not in text and 'NOT COMPLETE' not in text
    assert '**SD**' in L.summary(tmp_path) and '- SD: passes' in L.summary(tmp_path)

    lost = dict(ARKitScenes=dict(frames=320, failed=8, excluded_px=1200, n_gt=100_000), Taskonomy=dict(frames=128, failed=0, excluded_px=0, n_gt=5))
    r = final_json(scoreable=767, lost_frames=8, complete=False, why_incomplete='no common frame of Argoverse2', by_model=dict(untrained=dict(Taskonomy=lost['Taskonomy']), SD=lost))
    r.update(candidate=None, stopped_early=dict(SD=dict(outcome='futility', step=5000, steps=12000)))
    L.write_json(tmp_path / 'final/final.json', r)
    for text in (L.summary(tmp_path), L.status(tmp_path)):
        assert '760 of 768' in text and '767 by at least one, 8 lost' in text and 'no common frame of Argoverse2' in text
        assert 'SD: ARKitScenes 8 of 320 frames failed, 1,200 px excluded (1.200 %)' in text and 'Taskonomy 0 of' not in text
        assert text.count('SD stopped at step 5,000 of 12,000: futility; not an equal-step comparison') == 2       # H38a and H38c, not H38b
    text = L.summary(tmp_path)
    assert 'untrained: no failed frame' in text and 'not measured, the holdout read is not complete' in text and '- SD: passes' not in text


def test_arms_trained_by_different_code_are_told(chain, tmp_path):
    L.write_json(tmp_path / 'final/final.json', final_json())
    for arm, key in (('S', 'aaaa'), ('SD', 'aaaa'), ('SD', 'aaaa')):
        chain.key = key
        chain.note_code(arm)
    assert 'code changed between arm starts' not in L.summary(tmp_path)
    chain.key = 'bbbb'
    chain.note_code('SD')
    text = L.summary(tmp_path)
    assert 'code changed between arm starts' in text and "'S': ['aaaa']" in text and "'SD': ['aaaa', 'bbbb']" in text


def test_a_short_dataset_is_told(tmp_path):
    L.write_json(tmp_path / 'run.json', dict(options=dict(rehearsal='cpu'), pid=None))
    L.write_json(tmp_path / 'state.json', dict(state='running', phase='data-fetch', since=0, notes=[]))
    L.write_json(tmp_path / 'final/final.json', final_json())
    plan = dict(groups=[], counts_groups=dict(train=dict(ARKitScenes=9, Taskonomy=78), holdout=dict(Taskonomy=32)))
    L.write_json(tmp_path / 'data/plan.json', plan)
    assert L.shortfalls(tmp_path) == []                              # a plan without its policy
    L.write_json(tmp_path / 'data/plan.json', dict(plan, policy=dict(train_groups=dict(ARKitScenes=None, Taskonomy=90), holdout_groups=dict(Taskonomy=32))))
    assert L.shortfalls(tmp_path) == ['Taskonomy training: 78 of 90 planned buildings']
    for text in (L.summary(tmp_path), L.status(tmp_path)):
        assert 'Taskonomy training: 78 of 90 planned buildings' in text


def test_weights_resume_and_check(tmp_path, monkeypatch):
    body, ranges = os.urandom(3_000_000), []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            r = self.headers.get('Range')
            ranges.append(r)
            a = int(r[6:-1]) if r else 0
            self.send_response(206 if r else 200)
            self.send_header('Content-Length', str(len(body) - a))
            self.end_headers()
            self.wfile.write(body[a:])

        def log_message(self, *a):
            pass
    server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url, path = f'http://127.0.0.1:{server.server_port}/x', tmp_path / 'weights/moge-2-vitl-normal/model.pt'
    monkeypatch.setattr(C, 'WEIGHTS_SHA256', dict(vitl=hashlib.sha256(body).hexdigest()))
    path.parent.mkdir(parents=True)
    path.with_suffix('.part').write_bytes(body[:1_000_000])
    assert L.fetch_weights('vitl', tmp_path, url) == 0 and path.read_bytes() == body and ranges == ['bytes=1000000-']
    path.unlink()
    path.with_suffix('.part').write_bytes(b'z' * 1000)               # damaged: refused and removed, the next try starts from zero
    assert L.fetch_weights('vitl', tmp_path, url) == 1 and not path.exists()
    assert L.fetch_weights('vitl', tmp_path, url) == 0 and path.read_bytes() == body
    server.shutdown()


def test_lock_is_inherited(tmp_path):
    fd = L.take_lock(tmp_path)
    p = subprocess.Popen(['sleep', '30'], pass_fds=(fd,))
    os.close(fd)
    assert L.locked(tmp_path) and L.take_lock(tmp_path) is None
    p.kill(), p.wait()
    assert not L.locked(tmp_path)


def test_bundle(tmp_path):
    """The real script on a small copy of the tree, to a folder and through a stand-in for ssh."""
    names = subprocess.run(['bash', str(HERE / 'bundle.sh'), '--list'], capture_output=True, text=True, check=True).stdout.split('\n')[:-1]
    assert len(names) > 300 and not any('__pycache__' in n or n.startswith(('/', '..')) for n in names)
    repo = tmp_path / 'repo'
    for n in names:
        (repo / n).parent.mkdir(parents=True, exist_ok=True)
        if n.endswith(('.pt', '.npz')):
            (repo / n).write_text(n)
        else:
            shutil.copy(C.REPO / n, repo / n)
    (repo / 'research_reset/hyb_gpu/apikeys.txt').write_text('no')
    call = functools.partial(subprocess.run, capture_output=True, text=True)
    script = str(repo / 'research_reset/hyb_gpu/bundle.sh')
    p = call(['bash', script, str(tmp_path / 'out')])
    assert p.returncode == 3 and 'credential' in p.stderr and not (tmp_path / 'out').exists()
    (repo / 'research_reset/hyb_gpu/apikeys.txt').unlink()
    (repo / 'not_needed.txt').write_text('stays here')
    received = repo / 'research_reset/hyb_gpu/BUNDLE.sha256'          # as on the GPU machine
    received.write_text('a list this copy was sent with\n')
    assert call(['bash', script, '--list']).returncode == 0
    tool(tmp_path / 'bin', 'ssh', 'while [ "$1" != rsync ]; do shift; done\ncd "$FAKE_HOME" && exec "$@"\n')
    (tmp_path / 'remote').mkdir()
    env = dict(os.environ, PATH=f'{tmp_path / "bin"}:{os.environ["PATH"]}', FAKE_HOME=str(tmp_path / 'remote'))
    for dest, out in ((str(tmp_path / 'local'), tmp_path / 'local'), ('owner@box:hyb221', tmp_path / 'remote/hyb221')):
        p = call(['bash', script, dest], env=env)
        assert p.returncode == 0 and 'run.sh start --accept-licences' in p.stdout, p.stderr
        got = {str(f.relative_to(out)) for f in out.rglob('*') if f.is_file()}
        assert got == {*names, 'research_reset/hyb_gpu/BUNDLE.sha256'}
        for line in (out / 'research_reset/hyb_gpu/BUNDLE.sha256').read_text().splitlines():
            sha, name = line.split(None, 1)
            assert L.sha256(out / name) == sha
        assert os.access(out / 'research_reset/hyb_gpu/run.sh', os.X_OK)
    assert received.read_text() == 'a list this copy was sent with\n'      # running the script never removes or rewrites it
