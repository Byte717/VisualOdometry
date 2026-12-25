"""E1: split the train set with a probe of a weak base model, train K nodes in parallel, merge.

Usage (from code/):
  python e1_run.py capwidth                      # pick the cap-regime width on tuning seeds 100-102
  python e1_run.py tune <task> <regime> [seeds]  # full LR grid on tuning seeds (val only)
  python e1_run.py select                        # choose LR per arm and the H1.x arms (val, tuning seeds)
  python e1_run.py final <task> <regime> [seeds] # chosen LRs on final seeds 0-9 (val + test once per arm)
Results: results/e1_capwidth.jsonl, e1_parts.jsonl, e1_tune.jsonl, e1_select.jsonl, e1_final.jsonl.
"""
import hashlib
import json
import time

import numpy as np
import torch

import common as C
import e1_lib as L

TASKS = ('planted', 'global', 'digits2')
REGIMES = ('under', 'cap')
TUNE_SEEDS = (100, 101, 102)
FINAL_SEEDS = (2, 7)
CAP_WIDTHS = (2, 3, 4, 6, 8)
ONE_MODEL_MERGES = ('avg', 'sum', 'lam', 'fisher')


def code_paths():
    return [__file__, L.__file__, C.__file__]


def gen_for(*key):
    h = int(hashlib.md5(json.dumps(key).encode()).hexdigest()[:12], 16)
    return torch.Generator().manual_seed(h)


def last_rows(name, **filt):
    try:
        rows = C.read_jsonl(name)
    except FileNotFoundError:
        return []
    return [r for r in rows if all(r.get(a) == b for a, b in filt.items())]


def cap_width(task):
    rows = last_rows('e1_capwidth', task=task, kind='choice')
    if not rows:
        raise RuntimeError(f'no cap width chosen for {task}; run capwidth first')
    return rows[-1]['width']


# ----------------------------------------------------------------------------- arms

def all_arms(maskable_ok):
    arms = []
    for p in L.PARTS + L.EXTRA_PARTS:
        for m in ONE_MODEL_MERGES:
            for R in (1, 5):
                arms.append((p, m, R))
    if maskable_ok:
        for p in L.MASKABLE:
            for R in (1, 5):
                arms.append((p, 'disjoint', R))
    for p in L.PARTS + L.EXTRA_PARTS:
        arms.append((p, 'route', 1))
        arms.append((p, 'softmix', 1))
    return arms


def arm_name(a):
    return f'{a[0]}|{a[1]}|R{a[2]}'


def groups_for(arm, lr):
    """Engine group keys needed by one arm at one LR."""
    p, m, R = arm
    if R == 1:
        return [('R1', p, lr, m == 'disjoint')]
    if m == 'avg':
        return [('R5', p, 'lam', 0.25, lr, False)]
    if m == 'sum':
        return [('R5', p, 'lam', 1.0, lr, False)]
    if m == 'lam':
        return [('R5', p, 'lam', lv, lr, False) for lv in L.LAMS]
    if m == 'fisher':
        return [('R5', p, 'fisher', None, lr, False)]
    if m == 'disjoint':
        return [('R5', p, 'lam', 1.0, lr, True)]
    raise ValueError(arm)


def key_to_group(key):
    if key[0] == 'R1':
        return {'p': key[1], 'merge': 'none', 'lam': None, 'lr': key[2], 'masked': key[3]}
    return {'p': key[1], 'merge': key[2], 'lam': key[3], 'lr': key[4], 'masked': key[5]}


# ----------------------------------------------------------------------------- one seed

def run_seed(task, regime, seed, phase, arm_lrs, rec, rec_parts):
    """arm_lrs: dict arm -> list of LRs to run (tune: all; final: the chosen one).
    Baselines 'dp' and 'serial' use keys ('dp',) and ('serial',)."""
    t_start = time.time()
    torch.manual_seed(seed)
    cw = cap_width(task) if regime == 'cap' else None
    D, model, binfo = L.make_base(task, regime, seed, cw)
    theta0 = L.model_params(model)
    Xtr, ytr, Xva, yva = D['Xtr'], D['ytr'], D['Xva'], D['yva']
    base_va = C.evaluate(model, Xva, yva, 1)
    base_te = C.evaluate(model, D['Xte'], D['yte'], 1) if phase == 'final' else (None, None)
    common = dict(phase=phase, task=task, regime=regime, seed=seed, widths=binfo['widths'],
                  base_steps=binfo['base_steps'], base_val_acc=base_va[0])
    if phase == 'final':
        common['base_test_acc'] = base_te[0]

    parts, Gx, pinfo = L.build_partitions(D, model, seed)
    shards = {p: [torch.as_tensor(np.where(parts[p]['labels'] == j)[0], dtype=torch.long) for j in range(L.K)]
              for p in parts}
    neurons = {p: parts[p]['neurons'] for p in parts if parts[p]['neurons'] is not None}
    routers, proba_va, proba_te = {}, {}, {}
    for p in parts:
        rt = L.fit_router(Xtr, parts[p]['labels'], Xva, seed)
        routers[p] = rt
        proba_va[p] = L.router_proba(rt, Xva)
        if phase == 'final':
            proba_te[p] = L.router_proba(rt, D['Xte'])
        sizes = [int(len(s)) for s in shards[p]]
        c, cn = L.alignment_c(Gx, parts[p]['labels'])
        row = dict(common, partition=p, shard_sizes=sizes, small_shards=[s < 0.05 * len(Xtr) for s in sizes],
                   pos_frac=[float(ytr[s].float().mean()) if len(s) else None for s in shards[p]],
                   c=c, c_norm=cn, info=parts[p]['info'],
                   router_train_agree=float((rt.predict(Xtr.numpy()) == parts[p]['labels']).mean()))
        if parts[p]['val'] is not None:
            row['router_val_agree'] = float((rt.predict(Xva.numpy()) == parts[p]['val']).mean())
        if 'gtr' in D:  # diagnostics only (true sub-population / digit identity); never used for training
            from sklearn.metrics import normalized_mutual_info_score as nmi
            row['nmi_with_g'] = float(nmi(D['gtr'].numpy(), parts[p]['labels']))
        row.update(pinfo)
        rec_parts.write(**row)

    # ---------------- engine: all K-node groups at once
    arms = [a for a in arm_lrs if a[0] not in ('dp', 'serial')]
    arms = [a for a in arms if a[0] in parts and (a[1] != 'disjoint' or a[0] in neurons)]
    keys = []
    for a in arms:
        for lr in arm_lrs[a]:
            for kk in groups_for(a, lr):
                if kk not in keys:
                    keys.append(kk)
    groups = [key_to_group(kk) for kk in keys]
    t0 = time.time()
    nodes, merged, samp = L.run_engine(theta0, Xtr, ytr, shards, groups, L.K, L.BS, L.T, L.T // 5,
                                       gen_for(task, regime, seed, phase, 'engine'), neurons)
    t_engine = time.time() - t0
    kidx = {kk: i for i, kk in enumerate(keys)}

    # ---------------- candidate models (val), per group
    r1 = [i for i, kk in enumerate(keys) if kk[0] == 'R1' and not kk[3]]
    r1m = [i for i, kk in enumerate(keys) if kk[0] == 'R1' and kk[3]]
    models = {}  # (key, variant) -> list of tensors (*s)

    def add(key, variant, plist):
        models[(key, variant)] = plist

    if r1:
        sel = torch.tensor(r1)
        nd = [p[sel] for p in nodes]
        for lv in L.LAMS:
            mg = L.lam_merge(nd, theta0, lv)
            for a, i in enumerate(r1):
                add(keys[i], ('lam', lv), [p[a] for p in mg])
        inst = (sel[:, None] * L.K + torch.arange(L.K)).flatten()
        Fd = L.fisher_diag([p.reshape(-1, *p.shape[2:]) for p in nd], Xtr, ytr, samp, inst)
        Fd = [f.view(p.shape) for f, p in zip(Fd, nd)]
        mg = L.fisher_merge(nd, Fd)
        for a, i in enumerate(r1):
            add(keys[i], 'fisher', [p[a] for p in mg])
    if r1m:
        nd = [p[torch.tensor(r1m)] for p in nodes]
        mg = L.lam_merge(nd, theta0, 1.0)
        for a, i in enumerate(r1m):
            add(keys[i], 'disjoint', [p[a] for p in mg])
    for i, kk in enumerate(keys):
        if kk[0] == 'R5':
            add(kk, 'merged', [p[i] for p in merged])

    mkeys = list(models)
    stack = [torch.stack([models[mk][j] for mk in mkeys]) for j in range(len(theta0))]
    va_acc, va_loss = L.metrics(L.bank_logits(stack, Xva), yva)
    vres = {mk: (va_acc[i], va_loss[i]) for i, mk in enumerate(mkeys)}
    # routed models (val)
    rv = {}
    if r1:
        sel = torch.tensor(r1)
        nd = [p[sel] for p in nodes]
        prv = torch.stack([proba_va[keys[i][1]] for i in r1])
        for hard, nm in ((True, 'route'), (False, 'softmix')):
            acc, loss = L.metrics(L.route_logits(nd, prv, Xva, hard=hard), yva)
            for a, i in enumerate(r1):
                rv[(keys[i], nm)] = (acc[a], loss[a])

    # ---------------- per arm: pick variants, then (final only) one test read per arm
    out_rows = []
    test_models, test_routed = [], []
    for a in arms:
        p, m, R = a
        for lr in arm_lrs[a]:
            gk = groups_for(a, lr)
            row = dict(common, arm=arm_name(a), partition=p, merge=m, R=R, lr=lr,
                       comm_rounds=R, param_factor=L.K if m in ('route', 'softmix') else 1)
            if R == 1:
                k0 = gk[0]
                if m in ('avg', 'sum'):
                    var = (k0, ('lam', 0.25 if m == 'avg' else 1.0))
                elif m == 'lam':
                    cands = [(k0, ('lam', lv)) for lv in L.LAMS]
                    accs = {cv: vres[cv] for cv in cands}
                    var = max(cands, key=lambda cv: (accs[cv][0], -accs[cv][1]))
                    row['lam'] = var[1][1]
                    row['lam_val_acc'] = {str(cv[1][1]): accs[cv][0] for cv in cands}
                elif m == 'fisher':
                    var = (k0, 'fisher')
                elif m == 'disjoint':
                    var = (k0, 'disjoint')
                else:
                    var = (k0, m)
                va = rv[var] if m in ('route', 'softmix') else vres[var]
            else:
                cands = [(kk, 'merged') for kk in gk]
                if m == 'lam':
                    var = max(cands, key=lambda cv: (vres[cv][0], -vres[cv][1]))
                    row['lam'] = var[0][3]
                    row['lam_val_acc'] = {str(cv[0][3]): vres[cv][0] for cv in cands}
                else:
                    var = cands[0]
                va = vres[var]
            row['val_acc'], row['val_loss'] = float(va[0]), float(va[1])
            out_rows.append(row)
            if phase == 'final':
                if m in ('route', 'softmix'):
                    test_routed.append((len(out_rows) - 1, var))
                else:
                    test_models.append((len(out_rows) - 1, var))

    if phase == 'final':
        if test_models:
            st = [torch.stack([models[v][j] for _, v in test_models]) for j in range(len(theta0))]
            ta, tl = L.metrics(L.bank_logits(st, D['Xte'], chunk=16), D['yte'])
            for q, (ri, _) in enumerate(test_models):
                out_rows[ri]['test_acc'], out_rows[ri]['test_loss'] = float(ta[q]), float(tl[q])
        for hard, nm in ((True, 'route'), (False, 'softmix')):
            items = [(ri, v) for ri, v in test_routed if v[1] == nm]
            if not items:
                continue
            gi = torch.tensor([kidx[v[0]] for _, v in items])
            nd = [p[gi] for p in nodes]
            prt = torch.stack([proba_te[v[0][1]] for _, v in items])
            ta, tl = L.metrics(L.route_logits(nd, prt, D['Xte'], hard=hard, chunk=4), D['yte'])
            for q, (ri, _) in enumerate(items):
                out_rows[ri]['test_acc'], out_rows[ri]['test_loss'] = float(ta[q]), float(tl[q])

    # ---------------- baselines: dp (T steps, batch K*64) and serial (K*T steps, batch 64)
    full = {'full': [torch.arange(len(Xtr))]}
    for bname, B, steps in (('dp', L.K * L.BS, L.T), ('serial', L.BS, L.K * L.T)):
        lrs = arm_lrs.get((bname,), [])
        if not lrs:
            continue
        g = [{'p': 'full', 'merge': 'none', 'lam': None, 'lr': lr, 'masked': False} for lr in lrs]
        nd, _, _ = L.run_engine(theta0, Xtr, ytr, full, g, 1, B, steps, None, gen_for(task, regime, seed, phase, bname))
        mods = [p[:, 0] for p in nd]
        acc, loss = L.metrics(L.bank_logits(mods, Xva), yva)
        if phase == 'final':
            ta, tl = L.metrics(L.bank_logits(mods, D['Xte'], chunk=16), D['yte'])
        for q, lr in enumerate(lrs):
            row = dict(common, arm=bname, partition=None, merge=bname, R=None, lr=lr,
                       comm_rounds=L.T if bname == 'dp' else 0, param_factor=1,
                       val_acc=float(acc[q]), val_loss=float(loss[q]))
            if phase == 'final':
                row['test_acc'], row['test_loss'] = float(ta[q]), float(tl[q])
            out_rows.append(row)

    rt = time.time() - t_start
    for row in out_rows:
        row['t_engine_s'] = round(t_engine, 1)
        row['t_seed_s'] = round(rt, 1)
        row['n_instances'] = len(keys) * L.K
        rec.write(**row)
    return rt, len(keys) * L.K


# ----------------------------------------------------------------------------- modes

def mode_capwidth():
    rec = C.Recorder('verify_E1_r1_capwidth', code_paths())
    for task in TASKS:
        means = {}
        for w in CAP_WIDTHS:
            accs = []
            for s in TUNE_SEEDS:
                D, m, info = L.make_base(task, 'cap', s, w)
                acc = C.evaluate(m, D['Xva'], D['yva'], 1)[0]
                accs.append(acc)
                rec.write(task=task, kind='trial', width=w, seed=s, widths=info['widths'], val_acc=acc)
            means[w] = float(np.mean(accs))
            print(task, w, round(means[w], 4), flush=True)
        best = min(CAP_WIDTHS, key=lambda w: (abs(means[w] - 0.82), w))
        rec.write(task=task, kind='choice', width=best, mean_val_acc=means, rule='closest to 0.82, ties -> smaller')
        print('CHOICE', task, best, flush=True)
    return 0


def mode_tune(task, regime, seeds):
    rec = C.Recorder('verify_E1_r1_tune', code_paths())
    rp = C.Recorder('verify_E1_r1_parts', code_paths())
    arms = {a: list(L.LRS) for a in all_arms(True)}
    arms[('dp',)] = list(L.LRS)
    arms[('serial',)] = list(L.LRS)
    for s in seeds:
        rt, ni = run_seed(task, regime, s, 'tune', arms, rec, rp)
        print(f'tune {task} {regime} seed {s}: {rt:.1f}s, {ni} instances', flush=True)
    return 0


def mode_select():
    rows = last_rows('e1_tune')
    rec = C.Recorder('verify_E1_r1_select', code_paths())
    out = {}
    for task in TASKS:
        for regime in REGIMES:
            rr = [r for r in rows if r['task'] == task and r['regime'] == regime]
            if not rr:
                continue
            # keep the latest row per (arm, lr, seed)
            last = {}
            for r in rr:
                last[(r['arm'], r['lr'], r['seed'])] = r
            arms = sorted({k[0] for k in last})
            choice = {}
            for an in arms:
                best = None
                for lr in L.LRS:
                    vals = [last[(an, lr, s)] for s in TUNE_SEEDS if (an, lr, s) in last]
                    if len(vals) < len(TUNE_SEEDS):
                        continue
                    va = float(np.mean([v['val_acc'] for v in vals]))
                    vl = float(np.mean([v['val_loss'] for v in vals]))
                    if best is None or (va, -vl) > (best[1], -best[2]):
                        best = (lr, va, vl)
                if best is None:
                    continue
                choice[an] = best
                rec.write(kind='lr', task=task, regime=regime, arm=an, lr=best[0], tune_val_acc=best[1],
                          tune_val_loss=best[2])

            def merge_of(an):
                return an.split('|')[1] if '|' in an else an

            prereg = {an for an in choice if '|' not in an or an.split('|')[0] in L.PARTS}
            choice_all, choice = choice, {an: v for an, v in choice.items() if an in prereg}

            one = [an for an in choice if merge_of(an) in ONE_MODEL_MERGES + ('disjoint',)]
            h11 = max(one, key=lambda an: (choice[an][1], -choice[an][2]))
            probe = [an for an in one if not an.startswith('random|') and merge_of(an) in ONE_MODEL_MERGES]
            h12 = max(probe, key=lambda an: (choice[an][1], -choice[an][2]))
            h12_ref = 'random|' + '|'.join(h12.split('|')[1:])
            picks = {'H1.1': h11, 'H1.2': h12, 'H1.2_ref': h12_ref}
            for m in ('route', 'softmix'):
                cand = [an for an in choice if merge_of(an) == m]
                picks['H1.3_' + m] = max(cand, key=lambda an: (choice[an][1], -choice[an][2]))
            rec.write(kind='picks', task=task, regime=regime, picks=picks,
                      tune_val={k: choice[v][1] for k, v in picks.items()},
                      dp_tune_val=choice['dp'][1], serial_tune_val=choice['serial'][1])
            out[(task, regime)] = picks
            print(task, regime, picks, flush=True)
    return 0


def parse_arm(an):
    if '|' not in an:
        return (an,)
    p, m, r = an.split('|')
    return (p, m, int(r[1:]))


def mode_final(task, regime, seeds):
    sel = [r for r in last_rows('e1_select', task=task, regime=regime) if r['kind'] == 'lr']
    if not sel:
        raise RuntimeError('run select first')
    lrs = {}
    for r in sel:
        lrs[parse_arm(r['arm'])] = [r['lr']]
    rec = C.Recorder('verify_E1_r1', code_paths())
    rp = C.Recorder('verify_E1_r1_parts', code_paths())
    for s in seeds:
        rt, ni = run_seed(task, regime, s, 'final', lrs, rec, rp)
        print(f'final {task} {regime} seed {s}: {rt:.1f}s, {ni} instances', flush=True)
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argc < 2:
        print(__doc__)
        return 2
    mode = argv[1]
    if mode == 'capwidth':
        return mode_capwidth()
    if mode == 'select':
        return mode_select()
    if mode in ('tune', 'final'):
        task, regime = argv[2], argv[3]
        default = TUNE_SEEDS if mode == 'tune' else FINAL_SEEDS
        seeds = tuple(int(x) for x in argv[4].split(',')) if argc > 4 else default
        return mode_tune(task, regime, seeds) if mode == 'tune' else mode_final(task, regime, seeds)
    print('unknown mode', mode)
    return 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
