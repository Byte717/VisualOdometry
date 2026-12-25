"""Review T4ab round 1: rebuild the T4b nets from scratch with the T1 / T2 training libraries (not via t4ab_cut.py)
and probe them with my own forward code.

Rebuild (training is the T1 / T2 library code that produced the recorded rows):
  T1 ft-loop / lo-loop (mlp64): cached T1 base at the recorded base recipe; t1_lib.build(arm, base, cfg, seed);
      t1_lib.train(model, D, 1000 + seed, steps, lr, params=trainable).
  T2 sc-loop (mlp64): t2_lib.make_loop(D, 64, cfg, seed); t2_lib.train(..., seed, steps, lr).
Checks: val / test (T2: also train) equal the recorded T1 / T2 final rows; the trained state dict is bit-equal to
the builder's saved weights in results/t4ab_nets/.
Probes (my own forward, written from SPEC.md / tcommon's docstring, not calling Looped.forward):
  pass 1: z_1 = B(u); pass t >= 2: z_t = B(c(u, z_{t-1})), c = rep z | add u + alpha z | lin u + F z |
  mlp u + G2 relu(G1 z + c1) + c2; T = 1 is the plain forward. Accuracy at T = 1..8 on test (and val at the
  builder's probed T), fp ratio |z_2 - z_1| / |z_1|, fb ratio |c(u, z_{t-1}) - u| / |u| for t = 2..T_train,
  path norms, |z_t|, |z_{t+1} - z_t| / |z_t|.
Extra (HT12 confound): for T1 nets, the relative change of the base weights during training, the training loss
and accuracy of the base before training, and the gradient of the loss with respect to the path parameters and
the base weights at step 0 (full training set).

Usage (from this folder): rerun_cut.py <out_name> <which> [<worker> <n_workers>]
  which = final (120 nets, seeds 0-9) | fresh (T2 picks, seeds 10-19) | tune (a few tuning-stage rows)
Writes <out_name>.jsonl here.
"""
import glob
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CODE = os.path.join(ROOT, 'code')
RES = os.path.join(ROOT, 'results')
sys.path.insert(0, CODE)
import tcommon as TC     # noqa: E402
from tcommon import C    # noqa: E402
import t1_lib as L1      # noqa: E402  (T1 training library, read only)
import t2_lib as L2      # noqa: E402  (T2 training library, read only)

TASKS = ['planted', 'global', 'digits2', 'digits10']


def rows_of(pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(RES, pattern))):
        with open(p) as f:
            out += [json.loads(l) for l in f if l.strip()]
    return out


def acc(out, y, n_out):
    if not bool(torch.isfinite(out).all()):
        return (0.5 if n_out == 1 else 1.0 / n_out), False
    pred = (out > 0).long() if n_out == 1 else out.argmax(-1)
    return float((pred == y).float().mean()), True


def lay(net, k, h):
    lin = net.layers[k - 1]
    return F.relu(F.linear(h, lin.weight, lin.bias))      # mlp64 only (plain MLP)


def fb_fn(m, u):
    v = m.variant
    if v == 'rep':
        return lambda z: z
    if v == 'add':
        a = m.alpha.detach()
        return lambda z: u + a * z
    if v == 'lin':
        W = m.Fp.weight.detach()
        return lambda z: u + F.linear(z, W)
    G1w, G1b, G2w, G2b = (m.G1.weight.detach(), m.G1.bias.detach(), m.G2.weight.detach(), m.G2.bias.detach())
    return lambda z: u + F.linear(F.relu(F.linear(z, G1w, G1b)), G2w, G2b)


@torch.no_grad()
def my_forward(m, X, T):
    base, i, j = m.base, m.i, m.j
    h = X
    for k in range(1, i):
        h = lay(base, k, h)
    u = h
    c = fb_fn(m, u)
    zs = []
    z = u
    for t in range(T):
        if t > 0:
            z = c(z)
        for k in range(i, j + 1):
            z = lay(base, k, z)
        zs.append(z)
    h = z
    for k in range(j + 1, 6):
        h = lay(base, k, h)
    lin = base.layers[-1]
    out = F.linear(h, lin.weight, lin.bias)
    out = out.squeeze(-1) if out.shape[-1] == 1 else out
    return out, zs, u


def path_norms(m):
    v = m.variant
    if v == 'add':
        return dict(alpha=float(m.alpha.detach()))
    if v == 'lin':
        return dict(F_fro=float(m.Fp.weight.detach().norm()))
    if v == 'mlp':
        return dict(G1_fro=float(m.G1.weight.detach().norm()), c1_norm=float(m.G1.bias.detach().norm()),
                    G2_fro=float(m.G2.weight.detach().norm()), c2_norm=float(m.G2.bias.detach().norm()))
    return {}


@torch.no_grad()
def probe(m, D, Ttr):
    out = {}
    n_out = D['n_out']
    out['test_by_T'] = {str(T): acc(my_forward(m, D['Xte'], T)[0], D['yte'], n_out)[0] for T in range(1, 9)}
    out['val_by_T'] = {str(T): acc(my_forward(m, D['Xva'], T)[0], D['yva'], n_out)[0] for T in range(1, 9)}
    base_out = m.base(D['Xte'])
    out['T1_eq_plain_base'] = bool(torch.equal(my_forward(m, D['Xte'], 1)[0], base_out))
    _, zs, u = my_forward(m, D['Xte'], Ttr + 3)
    n1 = zs[0].norm(dim=1)
    ok = n1 > 0
    out['fp_ratio'] = float(((zs[1] - zs[0]).norm(dim=1)[ok] / n1[ok]).mean())
    out['fp_n_zero'] = int((~ok).sum())
    c = fb_fn(m, u)
    nu = u.norm(dim=1)
    oku = nu > 0
    out['fb_ratio'] = [float(((c(zs[t - 2]) - u).norm(dim=1)[oku] / nu[oku]).mean()) for t in range(2, Ttr + 1)]
    out['znorm'] = [float(z.norm(dim=1).mean()) for z in zs]
    rel = []
    for t in range(len(zs) - 1):
        nn_ = zs[t].norm(dim=1)
        k = nn_ > 0
        rel.append(float(((zs[t + 1] - zs[t]).norm(dim=1)[k] / nn_[k]).mean()))
    out['zstep_rel'] = rel
    out['path'] = path_norms(m)
    return out


def grads_at_start(m, D, trainable_base):
    """Gradient norms of the full-training-set loss at step 0: path parameters and base weights."""
    m.zero_grad(set_to_none=True)
    loss = C.loss_fn(m(D['Xtr']), D['ytr'], D['n_out'])
    loss.backward()
    gp = math.sqrt(sum(float(p.grad.norm()) ** 2 for p in m.path_parameters() if p.grad is not None)) if m.path_parameters() else None
    gb = math.sqrt(sum(float(p.grad.norm()) ** 2 for p in trainable_base if p.grad is not None))
    m.zero_grad(set_to_none=True)
    return float(loss), gp, gb


def t1_items():
    rows = [r for r in rows_of('t1_final.jsonl') if r['arch'] == 'mlp64' and r['arm'] in ('ft-loop', 'lo-loop')]
    return [('T1', r['arm'], r['task'], r['seed'], r) for r in sorted(rows, key=lambda r: (r['arm'], r['task'], r['seed']))]


def t2_items(pattern):
    rows = [r for r in rows_of(pattern) if r['arch'] == 'mlp64' and r['arm'] == 'loop']
    return [('T2', 'sc-loop', r['task'], r['seed'], r) for r in sorted(rows, key=lambda r: (r['task'], r['seed']))]


def rebuild(src, arm, task, s, row):
    D = L1.data(task, s)
    cfg = dict(variant=row['variant'], i=row['i'], j=row['j'], T=row['T'])
    info = {}
    if src == 'T1':
        base = L1.load_base('mlp64', task, s, row['base_lr'], row['base_steps'])
        before = {k: v.clone() for k, v in base.state_dict().items()}
        with torch.no_grad():
            pr = base(D['Xtr'])
            info['base_train_acc'] = acc(pr, D['ytr'], D['n_out'])[0]
        m, trainable, _, _ = L1.build(arm, base, cfg, s)
        base_tr = [p for p in base.parameters() if p.requires_grad]
        if arm == 'ft-loop':
            info['loss0'], info['grad_path0'], info['grad_base0'] = grads_at_start(m, D, base_tr)
        res = L1.train(m, D, 1000 + s, row['steps'], row['lr'], params=trainable)
        va = acc(m(D['Xva']), D['yva'], D['n_out'])[0]
        te = acc(m(D['Xte']), D['yte'], D['n_out'])[0]
        after = m.base.state_dict()
        num = math.sqrt(sum(float((after[k] - before[k]).norm()) ** 2 for k in before))
        den = math.sqrt(sum(float(before[k].norm()) ** 2 for k in before))
        info.update(val=va, test=te, diverged=res['diverged'], final_loss=res['final_loss'], base_rel_change=num / den)
        info['match_rec'] = bool(va == row['val'] and te == row['test'] and res['diverged'] == row['diverged'])
    else:
        m = L2.make_loop(D, 64, (cfg['variant'], cfg['i'], cfg['j'], cfg['T']), s)
        r, div = L2.train(m, D['Xtr'], D['ytr'], D['n_out'], s, row['steps'], row['lr'], evals=(),
                          eval_fn=L2.eval_fn_for(D, True))
        e, div_by = r[row['steps']]
        info.update(val=e['val'], test=e['test'], train=e['train'], diverged=bool(div_by), diverged_step=div)
        info['match_rec'] = bool(e['val'] == row['val'] and e['test'] == row['test'] and e['train'] == row['train']
                                 and bool(div_by) == bool(row['diverged']))
    return m, D, cfg, info


def weights_equal(m, path):
    if not os.path.exists(path):
        return None
    sd = torch.load(path, weights_only=True)
    mine = m.state_dict()
    return bool(set(sd) == set(mine) and all(torch.equal(sd[k], mine[k]) for k in sd))


def tune_items():
    """A few tuning-stage rows: T1 stage-2 ft-loop / lo-loop rows at the picked recipe (tuning seeds), T2 stage-2
    loop rows at the picked recipe (tuning seeds)."""
    out = []
    s2 = rows_of('t1_s2.jsonl')
    fin = rows_of('t1_final.jsonl')
    for arm, task in (('ft-loop', 'digits2'), ('ft-loop', 'digits10'), ('lo-loop', 'planted')):
        f0 = next(r for r in fin if r['arch'] == 'mlp64' and r['arm'] == arm and r['task'] == task)
        for r in s2:
            if (r['arch'] == 'mlp64' and r['arm'] == arm and r['task'] == task and r['lr'] == f0['lr']
                    and r['steps'] == f0['steps'] and r['cfg'] == f0['cfg']):
                out.append(('T1tune', arm, task, r['seed'], r))
    st2 = rows_of('t2_stage2_mlp64_s*.jsonl')
    f2 = rows_of('t2_final_mlp64_s*.jsonl')
    for task in ('digits10', 'global'):
        f0 = next(r for r in f2 if r['arm'] == 'loop' and r['task'] == task)
        for r in st2:
            if r['arm'] == 'loop' and r['task'] == task and r['lr'] == f0['lr'] and r['steps'] == f0['steps']:
                out.append(('T2tune', 'sc-loop', task, r['seed'], r))
    return out


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    name, which = argv[1], argv[2]
    w, n = (int(argv[3]), int(argv[4])) if argc > 4 else (0, 1)
    if which == 'final':
        items = t1_items() + t2_items('t2_final_mlp64_s*.jsonl')
    elif which == 'fresh':
        fr = {(r['task'], r['seed']): r for r in rows_of('t4ab_fresh.jsonl')}
        t2fr = {(r['task'], r['seed']): r for r in rows_of('t2_fresh_mlp64_s*.jsonl') if r['arm'] == 'loop'}
        items = []
        for (task, s), r in sorted(fr.items()):
            row = dict(variant=r['variant'], i=r['i'], j=r['j'], T=r['T_train'], lr=r['lr'], steps=r['steps'],
                       val=r['val'], test=r['test'], train=r['train'], diverged=r['diverged'],
                       t2_recorded=(task, s) in t2fr)
            items.append(('T2', 'sc-loop', task, s, row))
    else:
        items = tune_items()
    outp = os.path.join(HERE, f'{name}.jsonl')
    fo = open(outp, 'a', buffering=1)
    t0 = time.time()
    for k, (src, arm, task, s, row) in enumerate(items):
        if k % n != w:
            continue
        try:
            if src in ('T1tune', 'T2tune'):
                src0 = src[:2]
                m, D, cfg, info = rebuild(src0, arm, task, s, row)
                rec = dict(src=src, arm=arm, task=task, seed=s, lr=row['lr'], steps=row['steps'], rec_val=row['val'],
                           val=info['val'], match_val=bool(info['val'] == row['val']))
                if src0 == 'T2':
                    rec.update(rec_train=row['train'], train=info['train'], match_train=bool(info['train'] == row['train']))
                fo.write(json.dumps(rec) + '\n')
                print(src, arm, task, s, rec['match_val'], flush=True)
                continue
            m, D, cfg, info = rebuild(src, arm, task, s, row)
            if which == 'fresh':
                wfile = os.path.join(RES, 't4ab_nets', f'T2fresh_sc-loop_{task}_s{s}.pt')
            else:
                wfile = os.path.join(RES, 't4ab_nets', f'{src}_{arm}_{task}_s{s}.pt')
            info['weights_eq_builder'] = weights_equal(m, wfile)
            pr = probe(m, D, cfg['T']) if not info.get('diverged') or src == 'T1' else None
            if pr is None:     # diverged T2 net: score every T with the accuracy rule (chance if non-finite)
                pr = dict(test_by_T={str(T): acc(my_forward(m, D['Xte'], T)[0], D['yte'], D['n_out'])[0] for T in range(1, 9)})
            rec = dict(src=src, arm=arm, task=task, seed=s, cfg=cfg, lr=row['lr'], steps=row['steps'],
                       rec_val=row['val'], rec_test=row['test'], **info, **pr)
            fo.write(json.dumps(rec) + '\n')
            print(src, arm, task, s, info['match_rec'], info['weights_eq_builder'], round(time.time() - t0, 1), flush=True)
        except Exception as e:
            fo.write(json.dumps(dict(src=src, arm=arm, task=task, seed=s, error=f'{type(e).__name__}: {e}')) + '\n')
            print('ERROR', src, arm, task, s, repr(e), flush=True)
    fo.close()
    print(f'EXIT rerun_cut {which} {w} 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
