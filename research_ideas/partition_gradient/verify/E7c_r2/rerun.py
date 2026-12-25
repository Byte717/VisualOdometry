"""Review E7c round 2: rerun a stratified sample of the builder's rows from scratch with the builder's code
(e7c_run.build, e7c_fill.make, e7c_sdext.make, e7c_run.run_ref logic) and compare bit for bit with the records.

Seeds differ from the round-1 review (which used final seeds 0, 7 at beta 0.1 and 3, 9 at beta 0.05):
  primary finals: every primary arm x every task at beta 0.1, seeds 2 and 5; beta 0.05 seed 4
  exploratory finals: warm-proj-bal, lora-gboth-nat, beta 0.1, seed 2
  repair finals (e7c_fill): lora-ufill, lora-ginit-fill x 3 tasks x 2 betas, seeds 1 and 6
  repair fresh (seeds 10-19): 6 LoRA arms x 3 tasks, seed 13
  repair extended-grid finals: the 6 (task, arm) cells with new finals, seed 3
  e7c_fresh (global warm-proj and small-dense), seed 14; e7c_sdext finals 2 rows; reference 2 rows
  tuning: primary (3 runs), fill tune (3 runs), extended-grid tune (2 runs, 16,000 steps), with their checkpoints
Usage (from this folder): rerun.py <shard> <nshards> [kind arm]   -> rerun_s<shard>.jsonl here
(the optional kind/arm filter reruns one job; used once after a budget-check bug in this script for small-dense-tot)
"""
import json
import math
import os
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import torch  # noqa: E402

import common as C  # noqa: E402
import e7c_fill as F  # noqa: E402
import e7c_run as E  # noqa: E402
import e7c_sdext as S  # noqa: E402
from e6c_kfac import picked_recipes, sqrt_pair, train_record  # noqa: E402
from e6d_alloc import evaluate_ranks, greedy  # noqa: E402

PRIMARY = ['small-dense', 'lora-u', 'lora-u-beta', 'lora-galloc', 'lora-ginit', 'lora-gboth', 'warm-proj']
CMP = ['val', 'val_loss', 'test', 'test_loss', 'ranks', 'stored', 'n_bias', 'n_trainable', 'budget', 'width',
       'factor_norms', 'warm_val', 'proj_val', 'diverged', 'lr', 'steps', 'error', 'full_test', 'full_val']


def rd(prefix):
    out = []
    for f in sorted(os.listdir(C.RESULTS)):
        if f.startswith(prefix) and f.endswith('.jsonl'):
            out += C.read_jsonl(f[:-6])
    return out


def same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    return a == b


def jobs():
    J = []
    fin = rd('e7c_final_')
    pk = {(r['task'], r['beta'], r['arm']): (r['lr'], r['steps']) for r in fin}
    for t in E.TASKS:
        for a in PRIMARY:
            for s in (2, 5):
                J.append(('final', t, 0.1, a, s, pk[(t, 0.1, a)]))
            J.append(('final', t, 0.05, a, 4, pk[(t, 0.05, a)]))
        for a in ['warm-proj-bal', 'lora-gboth-nat']:
            J.append(('final', t, 0.1, a, 2, pk[(t, 0.1, a)]))
    ff = rd('e7c_fill_final_')
    fpk = {(r['task'], r['beta'], r['arm']): (r['lr'], r['steps']) for r in ff}
    for t in E.TASKS:
        for b in E.BETAS:
            for a in F.FILL_ARMS:
                for s in (1, 6):
                    J.append(('fill_final', t, b, a, s, fpk[(t, b, a)]))
    fz = rd('e7c_fill_fresh_')
    zpk = {(r['task'], r['arm']): (r['lr'], r['steps']) for r in fz}
    for t in E.TASKS:
        for a in F.FRESH_ARMS:
            J.append(('fill_fresh', t, 0.1, a, 13, zpk[(t, a)]))
    fx = [r for r in rd('e7c_fill_ext_') if r['kind'] == 'final']
    for (t, a) in sorted(set((r['task'], r['arm']) for r in fx)):
        r0 = [r for r in fx if r['task'] == t and r['arm'] == a][0]
        J.append(('ext_final', t, 0.1, a, 3, (r0['lr'], r0['steps'])))
    fr = C.read_jsonl('e7c_fresh')
    for a in ['warm-proj', 'small-dense']:
        r0 = [r for r in fr if r['arm'] == a][0]
        J.append(('fresh', 'global', 0.1, a, 14, (r0['lr'], r0['steps'])))
    sd = [r for r in rd('e7c_sdext') if r['kind'] == 'final']
    for t, b, a in [('planted', 0.1, 'small-dense-ext'), ('global', 0.1, 'small-dense-tot')]:
        r0 = [r for r in sd if r['task'] == t and r['beta'] == b and r['arm'] == a][0]
        J.append(('sdext_final', t, b, a, 2, (r0['lr'], r0['steps'])))
    J.append(('ref', 'digits10', None, 'ref-seed+kfac-dW', 2, None))
    J.append(('ref', 'global', None, 'ref-seed+kfac-dW', 5, None))
    # tuning runs: (kind, task, beta, arm, seed, (lr, checkpoints))
    J.append(('tune', 'global', 0.1, 'lora-gboth', 101, (0.01, [4000, 8000])))
    J.append(('tune', 'planted', 0.05, 'lora-galloc', 102, (0.1, [4000, 8000])))
    J.append(('tune_wp', 'global', 0.1, 'warm-proj', 100, (0.03, [8000])))
    J.append(('fill_tune', 'planted', 0.1, 'lora-ufill', 102, (0.01, [4000, 8000])))
    J.append(('fill_tune', 'global', 0.1, 'lora-ginit-fill', 100, (0.1, [4000, 8000])))
    J.append(('fill_tune', 'digits10', 0.05, 'lora-ginit-fill', 101, (0.003, [4000, 8000])))
    J.append(('ext_tune', 'global', 0.1, 'lora-gboth', 101, (0.03, [4000, 8000, 16000])))
    J.append(('ext_tune', 'planted', 0.1, 'lora-u', 100, (0.001, [4000, 8000, 16000])))
    return J


def originals(kind):
    if kind in ('final',):
        return {(r['task'], r['beta'], r['arm'], r['seed']): r for r in rd('e7c_final_')}
    if kind == 'fill_final':
        return {(r['task'], r['beta'], r['arm'], r['seed']): r for r in rd('e7c_fill_final_')}
    if kind == 'fill_fresh':
        return {(r['task'], r['beta'], r['arm'], r['seed']): r for r in rd('e7c_fill_fresh_')}
    if kind == 'ext_final':
        return {(r['task'], r['beta'], r['arm'], r['seed']): r for r in rd('e7c_fill_ext_') if r['kind'] == 'final'}
    if kind == 'fresh':
        return {(r['task'], r['beta'], r['arm'], r['seed']): r for r in C.read_jsonl('e7c_fresh')}
    if kind == 'sdext_final':
        return {(r['task'], r['beta'], r['arm'], r['seed']): r for r in rd('e7c_sdext') if r['kind'] == 'final'}
    if kind == 'ref':
        return {(r['task'], r['beta'], r['arm'], r['seed']): r for r in C.read_jsonl('e7c_ref') if r['kind'] == 'final'}
    if kind in ('tune', 'tune_wp'):
        return {(r['task'], r['beta'], r['arm'], r['seed'], r['lr'], r['steps']): r for r in rd('e7c_tune_primary')}
    if kind == 'fill_tune':
        return {(r['task'], r['beta'], r['arm'], r['seed'], r['lr'], r['steps']): r for r in rd('e7c_fill_tune_')}
    if kind == 'ext_tune':
        return {(r['task'], r['beta'], r['arm'], r['seed'], r['lr'], r['steps']): r for r in rd('e7c_fill_ext_')
                if r['kind'] == 'tune'}


def train_final(kind, t, b, a, s, lr, steps):
    D = C.TASKS[t](s)
    if kind in ('fill_final', 'fill_fresh', 'ext_final'):
        net, bat, info = F.make(a, D, s, b, lr, steps)
        n = steps
    elif kind == 'sdext_final':
        net, info = S.make(a, D, b, s)
        bat, n = C.Batches(len(D['Xtr']), 64, s), steps
    else:
        net, bat, n, info = E.build(a, D, s, b, lr=lr, steps=steps)
    if kind != 'sdext_final':  # small-dense-tot matches weights + biases by design; e7c_sdext.py has no budget check
        E.check_budget(info)
    C.sgd_steps(net, D['Xtr'], D['ytr'], D['n_out'], bat, n, lr)
    va, vl = C.evaluate(net, D['Xva'], D['yva'], D['n_out'])
    te, tl = C.evaluate(net, D['Xte'], D['yte'], D['n_out'])
    fin = math.isfinite(vl) and E.finite(net) if kind != 'sdext_final' else math.isfinite(vl)
    return [dict(val=va, val_loss=vl, test=te, test_loss=tl, diverged=not fin, **info)], net, D


def train_tune(kind, t, b, a, s, lr, cps):
    D = C.TASKS[t](s)
    total = max(cps)
    if kind in ('fill_tune', 'ext_tune'):
        net, bat, info = F.make(a, D, s, b, lr, total)
        n, off = total, 0
    else:
        net, bat, n, info = E.build(a, D, s, b, lr=lr, steps=total)
        off = total - n
    out = {}

    def hook(i, mm):
        if (i + 1 + off) in cps:
            out[i + 1 + off] = C.evaluate(mm, D['Xva'], D['yva'], D['n_out'])
    C.sgd_steps(net, D['Xtr'], D['ytr'], D['n_out'], bat, n, lr, hook=hook)
    return [dict(steps=c, val=out[c][0], val_loss=out[c][1], diverged=not math.isfinite(out[c][1]), **info) for c in cps]


def run_ref(t, s):
    recipes = picked_recipes()
    lr, steps, _ = recipes[t]
    D = C.TASKS[t](s)
    m, W0, Sh, Sg = train_record(D, [64] * 5, lr, steps, s)
    fva = C.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
    fte = C.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
    costs, caps = E.costs_caps(D)
    metric = [(sqrt_pair(sh), sqrt_pair(sg)) for sh, sg in zip(Sh, Sg)]
    dWs = [(L.weight.detach() - w0).double() for L, w0 in zip(m.layers, W0)]
    spec = [torch.linalg.svdvals(B @ d @ A) for d, ((A, _), (B, _)) in zip(dWs, metric)]
    out = []
    for beta in E.BETAS:
        budget = E.budget_values(D, beta)
        rk = greedy(spec, costs, caps, budget)
        va, te = evaluate_ranks(m, W0, rk, D, metric=metric)
        out.append(dict(beta=beta, ranks=rk, stored=sum(r * k for r, k in zip(rk, costs)), budget=budget, val=va, test=te,
                        full_val=fva, full_test=fte))
    return out


def struct_checks(net, D, a, s):
    """Structure of the built model: base = seeded W0 (buffer), U = 0 at start for arms 1-5 and fill arms,
    V row norms sqrt(2) for the gradient-direction arms."""
    if not isinstance(net, E.LoRANet):
        return {}
    m0 = C.MLP(D['d_in'], [64] * 5, D['n_out'], seed=s)
    base_ok = all(torch.equal(getattr(net, f'W0_{i}'), L.weight.detach()) for i, L in enumerate(m0.layers))
    trainable = sorted(n.split('.')[0] for n, p in net.named_parameters())
    return dict(base_is_seed_W0=base_ok, trainable_groups=sorted(set(trainable)))


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    warnings.filterwarnings('ignore', message='Full backward hook is firing')
    shard, nsh = int(argv[1]), int(argv[2])
    J = jobs()
    outp = os.path.join(HERE, f'rerun_s{shard}.jsonl')
    f = open(outp, 'a', buffering=1)
    origs = {}
    for j, (kind, t, b, a, s, spec) in enumerate(J):
        if j % nsh != shard or (argc > 3 and (kind != argv[3] or a != argv[4])):
            continue
        t0 = time.time()
        if kind not in origs:
            origs[kind] = originals(kind)
        O = origs[kind]
        try:
            if kind == 'ref':
                rows = run_ref(t, s)
                keys = [(t, r['beta'], a, s) for r in rows]
            elif kind in ('tune', 'tune_wp', 'fill_tune', 'ext_tune'):
                lr, cps = spec
                rows = train_tune(kind, t, b, a, s, lr, cps)
                keys = [(t, b, a, s, lr, c) for c in cps]
            else:
                lr, steps = spec
                rows, net, D = train_final(kind, t, b, a, s, lr, steps)
                keys = [(t, b, a, s)]
            for k, r in zip(keys, rows):
                o = O[k]
                need = ['val', 'val_loss'] + ([] if kind in ('ref', 'tune', 'tune_wp', 'fill_tune', 'ext_tune') else ['test', 'test_loss'])
                need = [x for x in need if not (kind == 'ref' and x.endswith('loss'))] + (['test'] if kind == 'ref' else [])
                missing = [x for x in need if x not in o or x not in r]
                diffs = [x for x in CMP if x in o and x in r and x != 'error' and not same(o.get(x), r.get(x))] + \
                    [f'missing:{x}' for x in missing] + (['orig_error'] if o.get('error') else [])
                ncmp = sum(1 for x in CMP if x in o and x in r)
                rec = dict(kind=kind, key=list(k), n_fields=ncmp, identical=not diffs, diffs=diffs,
                           val=r.get('val'), test=r.get('test'), orig_val=o.get('val'), orig_test=o.get('test'),
                           wall_s=round(time.time() - t0, 2))
                if kind not in ('ref', 'tune', 'tune_wp', 'fill_tune', 'ext_tune', 'sdext_final'):
                    rec.update(struct_checks(net, D, a, s))
                f.write(json.dumps(rec) + '\n')
                print(kind, k, 'identical' if not diffs else f'DIFF {diffs}', flush=True)
        except Exception as e:  # recorded, never dropped
            f.write(json.dumps(dict(kind=kind, key=[t, b, a, s], error=f'{type(e).__name__}: {e}')) + '\n')
            print(kind, t, b, a, s, 'ERROR', e, flush=True)
    f.close()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
