"""Review round 2 of RESULT_T2.md: rerun a stratified sample of T2 rows from scratch and compare bit for bit.

My own training loop (no t2_* import), built on the frozen common.MLP, common.Batches, common.loss_fn and
tcommon.Looped. Same arithmetic as the SPEC: SGD momentum 0.9, batch 64, stream Batches(n_train, 64, seed),
init seed = seed; stop at the first non-finite loss (step applied); non-finite predictions score at chance.

Also runs labelled diagnostic jobs (prefix X_, not in the builder's records): grid-edge checks for the two
repaired FLOP controls, on the tuning seeds, val only (no test read).

Usage (from this folder):
  OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python rerun.py <set> <k>/<n>   (set: repro | extra)
  ~/.venvs/orin/bin/python rerun.py summary
Writes rerun_<set>_s<k>.jsonl here (append-only, one row per evaluated step count).
"""
import glob
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, 'results')
sys.path.insert(0, os.path.join(ROOT, 'code'))
import tcommon as TC  # noqa: E402  (frozen)
from tcommon import C  # noqa: E402  (frozen)

CODE = C.code_identity(os.path.abspath(__file__), TC.__file__, C.__file__)
P_PATH = {'rep': 0, 'add': 0, 'lin': 1, 'mlp': 2}


def parse(k):
    v, ij, t = k.split('_')
    return (v, int(ij[0]), int(ij[1]), int(t[1:]))


def data(task, seed):
    if task.startswith('randlabel'):
        return TC.task_randlabel(seed, N=int(task.split('_N')[1]))
    return C.TASKS[task](seed)


def build(D, w, arm, cfg, seed, depth):
    if arm == 'loop':
        v, i, j, T = parse(cfg)
        base = C.MLP(D['d_in'], [w] * 5, D['n_out'], seed=seed)
        kw = dict(path_init='zero', seed=seed)
        if v == 'add':
            kw['alpha0'] = 1.0
        return TC.Looped(base, i, j, T, v, **kw)
    return C.MLP(D['d_in'], [w] * depth, D['n_out'], seed=seed)


@torch.no_grad()
def accuracy(m, X, y, n_out):
    m.eval()
    o = m(X)
    m.train()
    if not bool(torch.isfinite(o).all()):
        return (0.5 if n_out == 1 else 1.0 / n_out), False
    pred = (o > 0).long() if n_out == 1 else o.argmax(-1)
    return float((pred == y).float().mean()), True


def train_eval(D, m, seed, steps, lr, evals, read_test):
    X, y, n_out = D['Xtr'], D['ytr'], D['n_out']
    bt = C.Batches(len(X), 64, seed)
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9)
    m.train()
    out, div = {}, None

    def ev():
        va, f1 = accuracy(m, D['Xva'], D['yva'], n_out)
        tr, f2 = accuracy(m, X, y, n_out)
        te = accuracy(m, D['Xte'], D['yte'], n_out)[0] if read_test else None
        return dict(val=va, train=tr, test=te, finite=f1 and f2)
    evals = sorted(set(evals) | {steps})
    for s in range(steps):
        b = next(bt)
        opt.zero_grad(set_to_none=True)
        loss = C.loss_fn(m(X[b]), y[b], n_out)
        loss.backward()
        opt.step()
        if not math.isfinite(loss.item()):
            div = s + 1
            break
        if s + 1 in evals:
            out[s + 1] = dict(ev(), diverged=False)
    if div is not None:
        r = ev()
        for e in evals:
            out.setdefault(e, dict(r, diverged=True))
    return out, div


# ----------------------------------------------------------------------------- job lists

def J(phase, arch, task, arm, cfg, seed, lr, steps, evals=(), depth=None, width=None, read_test=None, N=None,
      label=None):
    w = width or {'mlp64': 64, 'mlp32': 32}.get(arch)
    return dict(phase=phase, arch=arch, task=task, arm=arm, cfg=cfg, seed=seed, lr=lr, steps=steps,
                evals=list(evals), depth=depth, width=w,
                read_test=(phase in ('final', 'fresh', 'xfinal', 'frontier', 'cap-final')) if read_test is None
                else read_test, N=N, label=label or phase)


# arms of the final tables: (net cfg, depth, lr, steps) per (arch, task), from the builder's rows (checked
# independently against the picks in recompute.py)
FIN = {
    ('mlp64', 'planted'): ('mlp_12_T4', {'loop': (None, 0.03, 4000), 'plain-same': (5, 0.03, 4000),
                                         'plain-param': (6, 0.03, 4000), 'plain-flop': (13, 0.01, 4000),
                                         'plain-train': (6, 0.03, 9161)}),
    ('mlp64', 'global'): ('rep_35_T2', {'loop': (None, 0.1, 2000), 'plain-same': (5, 0.1, 2000),
                                        'plain-param': (5, 0.1, 2000), 'plain-flop': (8, 0.1, 2000),
                                        'plain-train': (5, 0.1, 3386)}),
    ('mlp64', 'digits2'): ('rep_25_T2', {'loop': (None, 0.03, 2000), 'plain-same': (5, 0.03, 2000),
                                         'plain-param': (5, 0.03, 2000), 'plain-flop': (9, 0.03, 2000),
                                         'plain-train': (5, 0.03, 3595)}),
    ('mlp64', 'digits10'): ('lin_13_T2', {'loop': (None, 0.03, 4000), 'plain-same': (5, 0.03, 4000),
                                          'plain-param': (6, 0.03, 2000), 'plain-flop': (9, 0.03, 2000),
                                          'plain-train': (6, 0.03, 5949)}),
    ('mlp32', 'planted'): ('mlp_35_T2', {'loop': (None, 0.01, 2000), 'plain-same': (5, 0.01, 2000),
                                         'plain-param': (7, 0.03, 4000), 'plain-flop': (10, 0.01, 4000),
                                         'plain-train': (7, 0.01, 2901)}),
    ('mlp32', 'global'): ('add_34_T4', {'loop': (None, 0.03, 2000), 'plain-flop': (11, 0.1, 4000)}),
    ('mlp32', 'digits10'): ('lin_13_T2', {'loop': (None, 0.03, 4000), 'plain-flop': (11, 0.01, 2000),
                                          'plain-train': (7, 0.03, 5925)}),
}


def fin_job(phase, arch, task, arm, seed):
    cfg, arms = FIN[(arch, task)]
    dep, lr, st = arms[arm]
    return J(phase, arch, task, arm, cfg, seed, lr, st, depth=dep)


def repro_jobs():
    jobs = []
    # (a) every primary arm (mlp64) on every task, 2 final seeds (seeds 2 and 7), plus 2 more for the
    # repaired 13 x 64 FLOP control
    for task in ('planted', 'global', 'digits2', 'digits10'):
        for arm in ('loop', 'plain-same', 'plain-param', 'plain-flop', 'plain-train'):
            for s in (2, 7):
                jobs.append(fin_job('final', 'mlp64', task, arm, s))
    jobs += [fin_job('final', 'mlp64', 'planted', 'plain-flop', s) for s in (0, 5)]
    # (b) fresh seeds, mlp64: the diverged planted loop seed, the repaired control, global
    jobs += [fin_job('fresh', 'mlp64', 'planted', 'loop', 16), fin_job('fresh', 'mlp64', 'planted', 'plain-flop', 11),
             fin_job('fresh', 'mlp64', 'planted', 'plain-flop', 16), fin_job('fresh', 'mlp64', 'global', 'loop', 13),
             fin_job('fresh', 'mlp64', 'global', 'plain-train', 13)]
    # (c) mlp32 repaired cells: 11 x 32 digits10 (final and fresh), B2 planted fresh (all five arms)
    jobs += [fin_job('final', 'mlp32', 'digits10', 'plain-flop', s) for s in (3, 8)]
    jobs += [fin_job('fresh', 'mlp32', 'digits10', 'plain-flop', s) for s in (12, 17)]
    jobs += [fin_job('fresh', 'mlp32', 'planted', a, 14) for a in ('loop', 'plain-same', 'plain-param', 'plain-flop',
                                                                   'plain-train')]
    jobs += [fin_job('fresh', 'mlp32', 'planted', a, 18) for a in ('loop', 'plain-same')]
    jobs += [fin_job('final', 'mlp32', 'global', 'plain-flop', 9), fin_job('fresh', 'mlp32', 'global', 'plain-flop', 15)]
    # (d) repaired stage-2 rows (4000-step runs with the 2000-step point inside)
    for lr, s in ((0.01, 100), (0.03, 101), (0.1, 102)):
        jobs.append(J('stage2', 'mlp64', 'planted', 'plain-flop', 'mlp_12_T4', s, lr, 4000, evals=(2000,), depth=13))
        jobs.append(J('stage2', 'mlp32', 'digits10', 'plain-flop', 'lin_13_T2', s, lr, 4000, evals=(2000,), depth=11))
    # (e) exploratory arm
    for lr, s in ((0.01, 102), (0.1, 100)):
        jobs.append(J('xstage2', 'mlp64', 'planted', 'plain-param+1', 'mlp_12_T4', s, lr, 4000, evals=(2000,), depth=7))
    jobs += [J('xfinal', 'mlp64', 'planted', 'plain-param+1', 'mlp_12_T4', s, 0.01, 4000, depth=7) for s in (4, 16)]
    # (f) other tuning rows: stage 1, stage 2 loop, base recipe, capacity, frontier
    jobs += [J('stage1', 'mlp64', 'planted', 'loop', 'mlp_12_T4', 101, 0.03, 4000),
             J('stage1', 'mlp64', 'global', 'loop', 'rep_35_T2', 100, 0.1, 2000),
             J('stage1', 'mlp64', 'global', 'loop', 'lin_12_T4', 102, 0.1, 2000),
             J('stage1', 'mlp64', 'planted', 'loop', 'lin_12_T4', 100, 0.03, 4000),
             J('stage1', 'mlp64', 'digits10', 'loop', 'lin_13_T2', 102, 0.03, 4000),
             J('stage1', 'mlp32', 'planted', 'loop', 'mlp_35_T2', 100, 0.01, 2000),
             J('stage2', 'mlp64', 'global', 'loop', 'rep_35_T2', 100, 0.1, 4000, evals=(2000,)),
             J('recipe', 'mlp64', 'digits2', 'plain-same', None, 101, 0.1, 4000, evals=(2000,), depth=5)]
    jobs += [J('cap-final', 'mlp32', 'randlabel_N4000', 'loop', 'add_34_T4', 3, 0.01, 10000, N=4000),
             J('cap-final', 'mlp32', 'randlabel_N4000', 'plain-param', 'add_34_T4', 3, 0.01, 10000, depth=5, N=4000),
             J('cap-stage1', 'mlp32', 'randlabel_N4000', 'loop', 'add_34_T4', 100, 0.01, 10000, N=4000)]
    jobs += [J('frontier', 'mlp16x3', 'planted', 'plain', None, 2, 0.03, 4000, depth=3, width=16),
             J('frontier', 'mlp16x5', 'planted', 'loop', 'mlp_12_T4', 1, 0.03, 4000, width=16)]
    return jobs


def extra_jobs():
    """Diagnostics (not in the builder's records), tuning seeds, val only: is either repaired FLOP control
    held back by the edge of the stage-2 grid (lowest lr, longest steps)?"""
    jobs = []
    for s in (100, 101, 102):
        jobs.append(J('X_gridedge', 'mlp64', 'planted', 'plain-flop', 'mlp_12_T4', s, 0.01, 8000, evals=(6000,),
                      depth=13, read_test=False, label='X1_13x64_lr0.01_long'))
        jobs.append(J('X_gridedge', 'mlp64', 'planted', 'plain-flop', 'mlp_12_T4', s, 0.003, 8000, evals=(4000,),
                      depth=13, read_test=False, label='X1_13x64_lr0.003'))
        jobs.append(J('X_gridedge', 'mlp32', 'digits10', 'plain-flop', 'lin_13_T2', s, 0.003, 8000,
                      evals=(2000, 4000), depth=11, read_test=False, label='X2_11x32_lr0.003'))
        jobs.append(J('X_gridedge', 'mlp32', 'digits10', 'plain-flop', 'lin_13_T2', s, 0.001, 8000,
                      evals=(2000, 4000), depth=11, read_test=False, label='X2_11x32_lr0.001'))
    # X3 (appended after X1/X2 ran; job indices of X1/X2 unchanged): tuning budget. The loop got a 96-way
    # configuration search on val; the plain controls got none. Plain nets of other widths/depths at the
    # planted base recipe (lr 0.03, 4000 steps), tuning seeds, val only, against the loop's tuning val 90.90.
    for wd, deps in ((16, (1, 2, 3, 5)), (32, (1, 2, 3, 5)), (64, (1, 2, 3))):
        for dp in deps:
            for s in (100, 101, 102):
                jobs.append(J('X_budget', f'mlp{wd}x{dp}', 'planted', 'plain', None, s, 0.03, 4000, depth=dp,
                              width=wd, read_test=False, label=f'X3_plain_{wd}x{dp}'))
    return jobs


# ----------------------------------------------------------------------------- reference rows

def ref_rows():
    out = {}
    for p in glob.glob(os.path.join(RES, 't2_*.jsonl')):
        with open(p) as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                if 'phase' not in r:
                    continue
                k = (r['phase'], r['arch'], r['task'], r['arm'], r.get('cfg') if r['arm'] != 'plain' else None,
                     r['seed'], r['lr'], r['steps'], r.get('run_steps'))
                out.setdefault(k, []).append(r)
    return out


def run_set(name, shard):
    k, n = (int(x) for x in shard.split('/'))
    jobs = repro_jobs() if name == 'repro' else extra_jobs()
    refs = ref_rows() if name == 'repro' else {}
    path = os.path.join(HERE, f'rerun_{name}_s{k}.jsonl')
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {json.loads(l)['job'] for l in f if l.strip()}
    f = open(path, 'a', buffering=1)
    for idx, jb in enumerate(jobs):
        if idx % n != k or idx in done:
            continue
        t0 = time.time()
        D = data(jb['task'], jb['seed'])
        m = build(D, jb['width'], jb['arm'], jb['cfg'], jb['seed'], jb['depth'])
        params = C.n_params(m)
        macs = m.macs() if isinstance(m, TC.Looped) else TC.plain_macs(m)
        res, div = train_eval(D, m, jb['seed'], jb['steps'], jb['lr'], jb['evals'], jb['read_test'])
        for st in sorted(res):
            r = res[st]
            row = dict(job=idx, label=jb['label'], phase=jb['phase'], arch=jb['arch'], task=jb['task'], arm=jb['arm'],
                       cfg=jb['cfg'], depth=jb['depth'], width=jb['width'], seed=jb['seed'], lr=jb['lr'], steps=st,
                       run_steps=jb['steps'], params=params, macs=macs, val=r['val'], train=r['train'],
                       test=r['test'], finite=r['finite'], diverged=r['diverged'],
                       diverged_step=div if r['diverged'] else None, seconds=round(time.time() - t0, 2), code=CODE)
            if name == 'repro':
                key = (jb['phase'], jb['arch'], jb['task'], jb['arm'], jb['cfg'] if jb['arm'] != 'plain' else None,
                       jb['seed'], jb['lr'], st, jb['steps'])
                rr = [x for x in refs.get(key, []) if jb['arm'] != 'plain' or x['depth'] == jb['depth']]
                rr = [x for x in rr if jb['arm'] == 'loop' or x.get('depth') == jb['depth']]
                if len(rr) != 1:
                    row.update(ref_found=len(rr), match=False)
                else:
                    x = rr[0]
                    fields = ('val', 'train', 'test', 'diverged', 'diverged_step', 'params', 'macs')
                    row.update(ref_found=1, ref={q: x.get(q) for q in fields},
                               mismatched=[q for q in fields if x.get(q) != row[q]],
                               match=all(x.get(q) == row[q] for q in fields))
            f.write(json.dumps(row) + '\n')
            f.flush()
        print(idx, jb['label'], jb['arch'], jb['task'], jb['arm'], jb['seed'], jb['lr'], jb['steps'],
              'div' if div else '', round(time.time() - t0, 1), flush=True)
    f.close()
    return 0


def summary():
    import numpy as np
    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, 'rerun_repro_s*.jsonl'))):
        with open(p) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    n_jobs = len({r['job'] for r in rows})
    print(f'repro: {n_jobs} runs, {len(rows)} rows; bit-exact rows: {sum(r["match"] for r in rows)}/{len(rows)}')
    for r in rows:
        if not r['match']:
            print('  NOT EXACT', r['label'], r['arch'], r['task'], r['arm'], r['seed'], r['lr'], r['steps'],
                  r.get('ref_found'), r.get('mismatched'), r.get('ref'))
    from collections import Counter
    print('  by phase:', dict(Counter(r['phase'] for r in rows)))
    print('  by code identity of the reference rows: see recompute.log; diverged rerun rows:',
          sum(r['diverged'] for r in rows), [(r['arch'], r['task'], r['arm'], r['seed'], r['diverged_step'])
                                             for r in rows if r['diverged']])
    ex = []
    for p in sorted(glob.glob(os.path.join(HERE, 'rerun_extra_s*.jsonl'))):
        with open(p) as f:
            ex += [json.loads(l) for l in f if l.strip()]
    if ex:
        print('\nextra (diagnostic, tuning seeds 100-102, val only):')
        g = {}
        for r in ex:
            g.setdefault((r['label'], r['lr'], r['steps']), []).append(r)
        for (lab, lr, st), q in sorted(g.items()):
            print(f"  {lab} lr {lr} steps {st}: mean val {100 * np.mean([r['val'] for r in q]):.2f} "
                  f"(n={len(q)}, diverged {sum(r['diverged'] for r in q)}, mean train "
                  f"{100 * np.mean([r['train'] for r in q]):.2f})")
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argv[1] == 'summary':
        return summary()
    return run_set(argv[1], argv[2])


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
