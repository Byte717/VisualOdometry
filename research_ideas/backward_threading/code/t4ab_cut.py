"""T4b (SPEC_T4.md): did the trained loop switch itself off? Rebuild and probe the T1 and T2 looped finals.

Usage (from code/): t4ab_cut.py <worker> <n_workers>

Nets (mlp64, tasks planted, global, digits2, digits10, final seeds 0-9):
- T1 `ft-loop` and `lo-loop` finals: rebuilt with t1_lib exactly as t1_run.py / t1_lib.run_arm made them
  (load the cached base of the recorded base recipe, t1_lib.build(arm, base, cfg, seed), t1_lib.train with the
  stream C.Batches(n, 64, 1000 + seed) at the recorded lr / steps).
- T2 `sc-loop` finals (the picks after T2's repairs): rebuilt with t2_lib exactly as t2_run.run_one made them
  (t2_lib.make_loop(D, 64, cfg, seed), t2_lib.train with stream seed = seed at the recorded lr / steps).
The configuration and recipe are read from the recorded final rows and re-derived from the T1 / T2 selection
rows with the T1 / T2 pick functions; both must agree. Built-in check: the rebuilt net's val and test accuracy
(and T2's train accuracy, divergence flag) must equal the recorded row exactly. A net that does not match is
recorded with match = false and is not probed or used.

Probes of each matched net (test set; val is recorded too):
- accuracy at T in {1, T_train - 1, T_train, T_train + 1, T_train + 3} (T >= 1). T = 1 ("loop cut"): in
  tcommon.Looped.forward the feedback c(u, z) is applied only for passes t >= 2, so with T = 1 every variant runs
  layers 1..5 once on x and never touches its path parameters: it is the wrapped base's plain forward. Checked
  here: Looped(x, T = 1) is bit-equal to looped.base(x) on val and test for every net. For nets whose path starts
  at zero (T1 add with alpha0 = 0, lin, mlp; T2 lin, mlp) we also check that before training the looped net at
  T_train is bit-equal to its base.
- fixed-point ratio |z_2 - z_1| / |z_1| on test (t1_lib.fixed_point_ratio).
- path size: alpha (add); |F|_F (lin); |G1|_F, |c1|, |G2|_F, |c2| (mlp; G1 / G2 weights, c1 / c2 biases), after
  training and at initialisation.
- feedback ratio: mean over test examples of |c(u, z_{t-1}) - u| / |u| for passes t = 2..T_train (u = input of
  layer i, z_{t-1} = layer-j output of pass t - 1; examples with |u| = 0 excluded and counted).
- descriptive: mean |z_t| and mean |z_{t+1} - z_t| / |z_t| for t = 1..T_train + 3.
Weights are saved in results/t4ab_nets/ (git-ignored). Rows: results/t4ab_cut.jsonl, one per net.
"""
import glob
import json
import os
import time

import torch

import tcommon as T
from tcommon import C
import t1_lib as L
import t2_lib as L2
import t2_run

SCRIPT = 't4ab_cut.py'
NAME = 't4ab_cut'
NETS = os.path.join(T.RESULTS, 't4ab_nets')
HERE = os.path.dirname(os.path.abspath(__file__))


def code_paths():
    return L.code_paths(SCRIPT) + [os.path.join(HERE, 't2_lib.py'), os.path.join(HERE, 't2_run.py')]


def parse_t1_cfg(row):
    return dict(variant=row['variant'], i=row['i'], j=row['j'], T=row['T'])


def items():
    """[(source, arm, task, seed, cfg dict, lr, steps, recorded row)] with picks re-derived and checked."""
    out = []
    s1, s2 = L.read_rows('t1_s1'), L.read_rows('t1_s2')
    t1 = [r for r in L.read_rows('t1_final') if r['arch'] == 'mlp64' and r['arm'] in ('ft-loop', 'lo-loop')]
    for task in L.TASKS:
        for arm, configs in (('ft-loop', L.ft_configs()), ('lo-loop', L.lo_configs())):
            cfg, _ = L.pick_config(s1, 'mlp64', task, arm, configs)
            (lr, st), _, ckey = L.pick_recipe(s2, 'mlp64', task, arm)
            rows = sorted([r for r in t1 if r['task'] == task and r['arm'] == arm], key=lambda r: r['seed'])
            assert [r['seed'] for r in rows] == L.FINAL, (task, arm)
            for r in rows:
                assert r['cfg'] == L.cfg_key(cfg) == ckey and (r['lr'], r['steps']) == (lr, st), (task, arm, r['seed'])
                out.append(('T1', arm, task, r['seed'], parse_t1_cfg(r), lr, st, r))
    t2 = []
    for p in sorted(glob.glob(os.path.join(T.RESULTS, 't2_final_mlp64_s*.jsonl'))):
        with open(p) as f:
            t2 += [json.loads(l) for l in f if l.strip()]
    for task in L2.TASKS:
        cfg = t2_run.stage1_pick('mlp64', task)
        lr, st = t2_run.stage2_pick('mlp64', task, 'loop')
        rows = sorted([r for r in t2 if r['task'] == task and r['arm'] == 'loop'], key=lambda r: r['seed'])
        assert [r['seed'] for r in rows] == L2.FINAL_SEEDS, task
        for r in rows:
            assert r['cfg'] == L2.cfg_key(cfg) and (r['lr'], r['steps']) == (lr, st), (task, r['seed'])
            out.append(('T2', 'sc-loop', task, r['seed'], dict(variant=cfg[0], i=cfg[1], j=cfg[2], T=cfg[3]), lr, st, r))
    return out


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


def zero_path(src, m):
    if m.variant in ('lin', 'mlp'):
        return True
    return src == 'T1' and m.variant == 'add'      # T1 add starts at alpha0 = 0; T2 add at alpha0 = 1


@torch.no_grad()
def probes(m, D, T_train):
    out = {}
    n_out = D['n_out']
    Ts = sorted({t for t in (1, T_train - 1, T_train, T_train + 1, T_train + 3) if t >= 1})
    out['T_list'] = Ts
    out['test_by_T'] = {str(t): L.evaluate(lambda X, t=t: m(X, T=t), D['Xte'], D['yte'], n_out)[0] for t in Ts}
    out['val_by_T'] = {str(t): L.evaluate(lambda X, t=t: m(X, T=t), D['Xva'], D['yva'], n_out)[0] for t in Ts}
    out['cut_eq_base_test'] = bool(torch.equal(m(D['Xte'], T=1), m.base(D['Xte'])))
    out['cut_eq_base_val'] = bool(torch.equal(m(D['Xva'], T=1), m.base(D['Xva'])))
    ratio, nzero, fin = L.fixed_point_ratio(m, D['Xte'])
    out.update(fp_ratio=ratio, fp_n_zero=nzero, fp_finite=fin)
    # feedback ratio |c(u, z_{t-1}) - u| / |u|, t = 2..T_train
    X = D['Xte']
    u = X
    for k in range(1, m.i):
        u = T.phi(m.base, k, u)
    _, zs = m(X, T=T_train + 3, trace=True)
    nu = u.norm(dim=1)
    ok = nu > 0
    fb = []
    for t in range(2, T_train + 1):
        c = m.feedback(u, zs[t - 2])
        r = (c - u).norm(dim=1)[ok] / nu[ok]
        fb.append(float(r.mean()))
    out.update(fb_ratio=fb, fb_ratio_pass2=fb[0] if fb else None, fb_n_u_zero=int((~ok).sum()))
    out['znorm'] = [float(z.norm(dim=1).mean()) for z in zs]
    rel = []
    for t in range(len(zs) - 1):
        n1 = zs[t].norm(dim=1)
        okz = n1 > 0
        rel.append(float(((zs[t + 1] - zs[t]).norm(dim=1)[okz] / n1[okz]).mean()))
    out['zstep_rel'] = rel
    return out


def rebuild(src, arm, task, s, cfg, lr, st, row):
    """Returns (model, D, info dict) with the built-in check fields."""
    D = L.data(task, s)
    info = {}
    if src == 'T1':
        base = L.load_base('mlp64', task, s, row['base_lr'], row['base_steps'])
        info['base_val'] = L.evaluate(base, D['Xva'], D['yva'], D['n_out'])[0]
        m, trainable, macs, path = L.build(arm, base, cfg, s)
    else:
        m = L2.make_loop(D, 64, (cfg['variant'], cfg['i'], cfg['j'], cfg['T']), s)
        trainable = list(m.parameters())
    info['init_path'] = path_norms(m)
    with torch.no_grad():
        info['val0'] = L.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
        if zero_path(src, m):
            info['init_eq_base'] = bool(torch.equal(m(D['Xte']), m.base(D['Xte'])))
    if src == 'T1':
        res = L.train(m, D, 1000 + s, st, lr, params=trainable)
        va = L.evaluate(m, D['Xva'], D['yva'], D['n_out'])[0]
        te = L.evaluate(m, D['Xte'], D['yte'], D['n_out'])[0]
        info.update(val=va, test=te, diverged=res['diverged'], final_loss=res['final_loss'])
        ok = (va == row['val'] and te == row['test'] and res['diverged'] == row['diverged']
              and info['base_val'] == row['base_val'] and info['val0'] == row['val0'])
        info['trainable'] = int(sum(p.numel() for p in trainable))
    else:
        res, div = L2.train(m, D['Xtr'], D['ytr'], D['n_out'], s, st, lr, evals=(), eval_fn=L2.eval_fn_for(D, True))
        r, div_by = res[st]
        info.update(val=r['val'], test=r['test'], train=r['train'], diverged=bool(div_by))
        ok = (r['val'] == row['val'] and r['test'] == row['test'] and r['train'] == row['train']
              and bool(div_by) == bool(row['diverged']))
        info['trainable'] = int(sum(p.numel() for p in m.parameters()))
    info['match'] = bool(ok)
    return m, D, info


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    w, n = int(argv[1]), int(argv[2])
    rec = T.Recorder(NAME, code_paths())
    have = {(r['source'], r['arm'], r['task'], r['seed']) for r in L.read_rows(NAME) if 'error' not in r}
    os.makedirs(NETS, exist_ok=True)
    its = items()
    print(f'{len(its)} nets; worker {w}/{n}', flush=True)
    n_done = n_match = 0
    for k, (src, arm, task, s, cfg, lr, st, row) in enumerate(its):
        if k % n != w or (src, arm, task, s) in have:
            continue
        t0 = time.time()
        common = dict(source=src, arm=arm, arch='mlp64', task=task, seed=s, variant=cfg['variant'], i=cfg['i'],
                      j=cfg['j'], T_train=cfg['T'], lr=lr, steps=st, rec_val=row['val'], rec_test=row['test'],
                      rec_code=row.get('code'))
        try:
            m, D, info = rebuild(src, arm, task, s, cfg, lr, st, row)
            out = dict(common, **info, params=L.n_params(m), path_params=int(sum(p.numel() for p in m.path_parameters())),
                       macs=m.macs(), macs_T1=m.macs(1), train_macs=3 * m.macs() * 64 * st)
            if info['match']:
                out['path'] = path_norms(m)
                out.update(probes(m, D, cfg['T']))
                out['test_T_train_eq_rec'] = out['test_by_T'][str(cfg['T'])] == row['test']
                torch.save(m.state_dict(), os.path.join(NETS, f'{src}_{arm}_{task}_s{s}.pt'))
                n_match += 1
            out['seconds'] = round(time.time() - t0, 2)
            rec.write(**out)
            n_done += 1
            print(src, arm, task, s, 'match' if info['match'] else 'MISMATCH', out['seconds'], 's', flush=True)
        except Exception as e:  # recorded, never silently dropped
            rec.write(**common, error=f'{type(e).__name__}: {e}')
            print('ERROR', src, arm, task, s, repr(e), flush=True)
    print(f'EXIT t4b worker {w} 0 ({n_match}/{n_done} matched)', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
