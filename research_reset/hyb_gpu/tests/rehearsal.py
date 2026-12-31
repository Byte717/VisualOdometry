"""Stand-in stages for `run.sh start --rehearsal cpu|mps`: the launcher passes the command lines of the real run to this file
and uses the interpreter it runs on: no environment is created and nothing is installed.

data plan/fetch use the shipped train-role frames instead of the network (index and check are the real ones); the arms
train the tiny model of test_train.py with the real loader, losses, checkpoints and resume; reads during training are the
recorded Mac reads with noise. Gate G38a and the final read use recorded rows too, or with HYB_REHEARSAL_REAL=1 the real
models on the device (all 104 frames for G38a, 2 per family and set at the end).

HYB_REHEARSAL_FAIL=g38c      that gate fails
HYB_REHEARSAL_CRASH=S:5:2    arm S is killed at step 5, the first two times
HYB_REHEARSAL_SLEEP=0.5      seconds added to every step
"""
from __future__ import annotations

import collections
import functools
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

from research_reset.hyb_gpu import config as C
from research_reset.hyb_gpu import data as D
from research_reset.hyb_gpu import evaluate as E
from research_reset.hyb_gpu import launch as L
from research_reset.hyb_gpu import train as T
from research_reset.hyb_gpu.tests import test_train as X

REAL = os.environ.get('HYB_REHEARSAL_REAL') == '1'
SMALL = [15_000, 20_000]


def recorded(name: str = 'hyb221', noise: float = 0.0, seed: int = 0) -> list:
    rows = [r for r in E.read_rows(C.REF_CSV[name]) if r['split'] == 'dev_select']
    rng = np.random.default_rng(seed)
    for r in rows:
        f = float(np.exp(noise * rng.standard_normal()))
        r.update({m: r[m] * f for m in E.METRICS}, n_excluded=0)
    return rows


def forced(name: str, result):
    ok, details = result
    if name in os.environ.get('HYB_REHEARSAL_FAIL', '').split(','):
        return False, dict(details, reason=f'forced failure of {name} (HYB_REHEARSAL_FAIL)')
    return ok, details


# ---------------------------------------------------------------- data
def plan(out_json, root=None, native_dir=None, accept_licences=False, **_):
    if Path(out_json).exists():
        return json.loads(Path(out_json).read_text())
    D.require_licences(root, accept_licences)
    groups = collections.defaultdict(list)
    for r in D._native_rows(native_dir, 'train'):
        groups[r['dataset'], r['group'], r['info'].get('video')].append(r['id'])
    entries, seen = [], collections.Counter()
    for (ds, g, video), ids in sorted(groups.items(), key=str):
        seen[ds] += 1
        entries.append(dict(role='holdout' if seen[ds] <= 2 else 'train', dataset=ds, scene=g, info=dict(video=video, ids=ids)))
    counts = {role: collections.Counter(e['dataset'] for e in entries if e['role'] == role) for role in ('train', 'holdout')}
    p = dict(spec='REHEARSAL', counts_groups=counts, allowed_groups=dict(seen), build_groups={ds: [] for ds in D.FAMILIES}, estimated_download_bytes=0, groups=entries)
    D._write_json(out_json, p)
    return p


def fetch(plan_json, root, shard=0, nshards=1, accept_licences=False, *_):
    D.require_licences(root, accept_licences)
    rows = {r['id']: r for r in D._native_rows(None, 'train')}
    mine = [e for i, e in enumerate(json.loads(Path(plan_json).read_text())['groups']) if i % nshards == shard]
    for e in mine:
        if D._is_done(root, e):
            continue
        done = []
        for i in e['info']['ids']:
            r = rows[i]
            with np.load(C.NATIVE / r['npz']) as z:
                valid = z['valid'].astype(bool)
                s = D_sample(r, z, valid, e['role'])
            it = D.C.Item(r['dataset'], r['group'], r['frame'])
            D.C.write_instance(D._tree(root, e['role']), it, s, extra=dict(role=e['role'], group=r['group'], video=r['info'].get('video')))
            done.append(f'{it.dataset}/{it.rel}')
        D._write_json(D._state_path(root, e), dict(status='done', instances=done, attempts=1))
        print(f'{e["dataset"]}/{e["scene"]}: {len(done)} frames', flush=True)
    return dict(shard=shard, planned=len(mine), done=len(mine), failed=[], stopped=None)


def D_sample(r, z, valid, role):
    from research_reset.data import interface as DI
    return DI.DepthSample(rgb=z['rgb'], depth=np.where(valid, z['depth'], 0).astype(np.float32), valid=valid, K=z['K'].astype(np.float64), dataset=r['dataset'],
                          scene=r['group'], camera=r['camera'], sample_id=r['sample_id'], gt_source=r['gt_source'], split=role, exposure='training')


# ---------------------------------------------------------------- training
def small_config(arm, data_config, steps, batch, seed=0, **over):
    data_config = {**data_config, 'area_range': SMALL}
    return X.coarse(make_config(arm, data_config, steps, batch, seed, **{**dict(precision='fp32', gradient_checkpointing=False, read_every=5, checkpoint_every=3, warmup=2), **over}))


def tiny_arm(cfg, work, device):
    T.Arm = real_arm                        # test_train.tiny_arm builds on the real class
    arm = X.tiny_arm(cfg, work)
    step, calls = arm.train_step, [0]
    name, at, times = (os.environ.get('HYB_REHEARSAL_CRASH') or '-:0:0').split(':')

    def read(weights, label):
        calls[0] += 1
        time.sleep(float(os.environ.get('HYB_REHEARSAL_SLEEP', 0)))
        rows = recorded(noise=0.0 if label == 'untrained' else 0.05, seed=arm.step + calls[0])
        E.write_rows(arm.ws / 'reads' / f'{label}.csv', rows)
        return rows

    def train_step():
        time.sleep(float(os.environ.get('HYB_REHEARSAL_SLEEP', 0)))
        crashes = arm.ws / 'rehearsal_crashes'
        n = len(crashes.read_text()) if crashes.exists() else 0
        if cfg['arm'] == name and arm.step == int(at) and n < int(times):
            crashes.write_text('x' * (n + 1))
            os.kill(os.getpid(), signal.SIGKILL)
        return step()
    arm._read, arm.train_step = read, train_step
    return arm


def without_cuda(name, gate):
    """The gate's own verdict, except for what only a CUDA device can show."""
    def run(work, device, **kw):
        ok, d = gate(work, 'cpu', make=tiny_arm, precision='fp32', gradient_checkpointing=False, read_every=0, **kw)
        if name == 'g38c':
            ok = all(v for k, v in d['checks'].items() if k != 'precision')
        else:
            ok = d['batch'] is not None and d.pop('reason').startswith('memory was not measured')
        return forced(name, (ok, dict(d, rehearsal=True)))
    return run


def final_frames(data_root):
    def few(frames):
        n = collections.Counter()
        return [f for f in frames if n.update([f['family']]) or n[f['family']] <= 2]
    rels = (Path(data_root) / 'holdout.txt').read_text().split()
    by_group = sorted(rels, key=lambda r: (r.split('/')[0], r.split('/')[2]))
    return dict(holdout=few(E.moge_frames(Path(data_root) / 'holdout', by_group)), dev_select=few(E.dev_frames()))


def final_read(data_root, arms, out, device, **_):
    from research_reset.hyb_gpu import model as M
    if REAL:                                # the arms hold no HYB221 weights: untrained HYB221 stands in for them
        return read_all(data_root, arms, out, device, final_frames(data_root),
                        lambda n: M.load_teacher(n) if n in ('vitl', 'vitb') else M.build_student()[0])
    E.read = lambda name, *a, **k: recorded(name if name in C.REF_CSV else 'hyb221', 0.02 if name in arms else 0.0, len(name))
    return read_all(data_root, arms, out, device, dict(holdout=recorded(), dev_select=recorded()), lambda n: n)


def gate_a(home, device):
    if not REAL:
        from research_reset.hyb_gpu import model as M
        M.build_student, M.load_teacher = lambda: ('hyb221', None), lambda name: name
        E.dev_frames = lambda: None
        E.read = lambda name, *a, **k: recorded(name)
    judge = E.gate_g38a
    E.gate_g38a = lambda *a: forced('g38a', judge(*a))
    return L.gate_a(home, device)


make_config, read_all, real_arm = T.make_config, T.final_read, T.Arm


def main(argc: int, *argv: str) -> int:
    module, args = argv[1], list(argv[2:])
    if module == 'launch':
        home = Path(args[args.index('--home') + 1])
        if args[0] == '_doctor':
            return L.doctor(home, rehearsal=True)
        return gate_a(home, json.loads((home / 'run.json').read_text())['options']['rehearsal'])
    if module == 'data':
        D.plan, D.fetch = plan, fetch
        check = D.gate_g38b
        D.gate_g38b = lambda *a: forced('g38b', check(*a))
        return D.main(len(args) + 1, 'data', *args)
    T.make_config, T.Arm, T.final_read, T.WORST_AREA = small_config, tiny_arm, final_read, SMALL[0]
    gate_c, gate_d = T.gate_g38c, functools.partial(T.gate_g38d, timed_steps=1)
    T.gate_g38c, T.gate_g38d = without_cuda('g38c', gate_c), without_cuda('g38d', gate_d)
    if 'arm' in args[:3]:
        args[args.index('--device') + 1] = 'cpu'
    return T.main(len(args) + 1, 'train', *args)


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
