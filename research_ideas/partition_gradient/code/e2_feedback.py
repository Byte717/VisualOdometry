"""E2 (SPEC section E2): feeding a model's own intermediate results back in as inputs.

Every model is a ReLU net with ONE hidden layer of width w unless stated; d = input dimension; all three
tasks are binary (one logit, BCE). Every arm is trained for STEPS = 4000 SGD(momentum 0.9) steps of
batch 64; the LR is picked per arm from LRS on val with the tuning seeds.

Arms (names as recorded)
  plain@v       plain MLP(d, [v]). plain@w is also the BASE model used by E2a and E2b.
  region        E2a: MLP(d+4, [w]) on [x, onehot(r(x))], r = KMeans(K=4) on the base model's hidden
                activations (fit on train).
  region_shuf   E2a control: same, region ids permuted within each split (same marginal, no link).
  hfeat         EXTRA (not in SPEC): MLP(d+w, [w]) on [x, standardised base hidden activations].
  stack         E2b: MLP(d+1, [w]) on [x, z(x)], z = base logit; train uses 5-fold out-of-fold logits,
                val/test use the base trained on all train; z standardised with the train-OOF mean/std.
  ens2          EXTRA: mean logit of the base and a second plain@w (init/batch seed + 1000).
  rec3_last     E2c: h_t = relu(W1 x + U s_{t-1} + b1), s_t = W2 h_t + b2, s_0 = 0, 3 passes, tied
                weights, loss on the last pass. Prediction = s_3.
  rec3_avg      E2c: same, loss averaged over the 3 passes.
  rec1          E2c control: the same net with 1 pass (U exists but is unused).
  untied3_last  E2c control: the same 3-pass recurrence with separate weights per pass (3x params,
  untied3_avg   same per-pass compute).
  mlp3          E2c control: plain 3-hidden-layer MLP(d, [v3]*3) with params >= the rec3 params.

Equal-param plain baselines (smallest width v with params(MLP(d,[v])) >= target):
  plain_eqA (target params(region)), plain_eq1 (target params(stack) = params(rec3)),
  plain_eqH (target params(hfeat)); EXTRA pipeline controls counting the base model that must run at
  inference: plain_pipeA (base + 4 centroids + region), plain_pipeB (base + stack).

Usage
  e2_feedback.py cap                 converged val acc of plain [w], w in {2,3,4,6,8} (tuning seeds)
  e2_feedback.py run TASK REGIME     tune every arm on val (seeds 100-102), then final seeds 0-9
  e2_feedback.py run TASK REGIME smoke   tiny run to results/e2_feedback_smoke.jsonl
"""
import math
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C

NAME = 'e2_feedback'
STEPS, BS, MOM = 4000, 64, 0.9
LRS = (0.01, 0.03, 0.1)
TUNE_SEEDS = (100, 101, 102)
FINAL_SEEDS = tuple(range(10))
CAP_WIDTHS = (2, 3, 4, 6, 8)
CAP_LR, CAP_TARGET = 0.05, 0.82
MID_W = 8
TASKS = ('planted', 'global', 'digits2')
K_REG = 4
N_FOLDS = 5


# ----------------------------------------------------------------------------- models

def mlp_params(d, widths, n_out=1):
    dims = [d] + list(widths) + [n_out]
    return sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))


def rec_params(d, w, passes, tied, n_out=1):
    nb = 1 if tied else passes
    nU = 1 if tied else passes - 1
    return nb * ((d * w + w) + (w * n_out + n_out)) + nU * w * n_out


def plain_width_for(d, target):
    v = 1
    while mlp_params(d, [v]) < target:
        v += 1
    return v


def mlp3_width_for(d, target):
    v = 1
    while mlp_params(d, [v] * 3) < target:
        v += 1
    return v


class RecNet(nn.Module):
    """Self-feedback net. Pass t: h_t = relu(W1 x + U s_{t-1} + b1), s_t = W2 h_t + b2, s_0 = 0.

    tied: one (W1, b1, U, W2, b2) reused every pass (U unused when passes == 1).
    untied: separate (W1, b1, W2, b2) per pass and a separate U for passes 2..P.
    Init: He-uniform; W1 and U share the bound sqrt(6 / (d + n_out)) (they act on [x, s]); zero biases.
    """

    def __init__(self, d_in, w, n_out, passes, tied, loss_mode, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        nb = 1 if tied else passes
        nU = 1 if tied else passes - 1
        self.passes, self.tied, self.loss_mode, self.n_out = passes, tied, loss_mode, n_out
        self.W1 = nn.ModuleList(nn.Linear(d_in, w) for _ in range(nb))
        self.W2 = nn.ModuleList(nn.Linear(w, n_out) for _ in range(nb))
        self.U = nn.ParameterList(nn.Parameter(torch.empty(w, n_out)) for _ in range(nU))
        with torch.no_grad():
            b1, b2 = math.sqrt(6.0 / (d_in + n_out)), math.sqrt(6.0 / w)
            for L in self.W1:
                L.weight.uniform_(-b1, b1, generator=g)
                L.bias.zero_()
            for U in self.U:
                U.uniform_(-b1, b1, generator=g)
            for L in self.W2:
                L.weight.uniform_(-b2, b2, generator=g)
                L.bias.zero_()

    def outputs(self, x):
        s, outs = None, []
        for t in range(self.passes):
            k = 0 if self.tied else t
            pre = self.W1[k](x)
            if t > 0:
                U = self.U[0] if self.tied else self.U[t - 1]
                pre = pre + s @ U.T
            s = self.W2[k](F.relu(pre))
            outs.append(s.squeeze(-1) if s.shape[-1] == 1 else s)
            s = s if s.dim() == 2 else s.unsqueeze(-1)
        return outs

    def forward(self, x):
        return self.outputs(x)[-1]

    def train_loss(self, x, y):
        outs = self.outputs(x)
        if self.loss_mode == 'last':
            return C.loss_fn(outs[-1], y, self.n_out)
        return sum(C.loss_fn(o, y, self.n_out) for o in outs) / len(outs)


def train(model, X, y, lr, seed, steps, idx=None):
    batches = C.Batches(len(X), BS, seed, idx=idx)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOM)
    tl = getattr(model, 'train_loss', None)
    model.train()
    for _ in range(steps):
        b = next(batches)
        opt.zero_grad(set_to_none=True)
        loss = tl(X[b], y[b]) if tl is not None else C.loss_fn(model(X[b]), y[b], 1)
        loss.backward()
        opt.step()
    model.eval()
    return model


def finite(model):
    return bool(all(torch.isfinite(p).all() for p in model.parameters()))


# ----------------------------------------------------------------------------- plan

def plan(d, w):
    """Arm specifications for input dim d and base width w."""
    P = {'base': mlp_params(d, [w]), 'region': mlp_params(d + K_REG, [w]), 'stack': mlp_params(d + 1, [w]),
         'hfeat': mlp_params(d + w, [w]), 'rec3': rec_params(d, w, 3, True), 'rec1': rec_params(d, w, 1, True),
         'untied3': rec_params(d, w, 3, False)}
    assert P['stack'] == P['rec3'] == P['rec1']
    roles = {'plain_w': w,
             'plain_eqA': plain_width_for(d, P['region']),
             'plain_eq1': plain_width_for(d, P['rec3']),
             'plain_eqH': plain_width_for(d, P['hfeat']),
             'plain_pipeA': plain_width_for(d, P['base'] + K_REG * w + P['region']),
             'plain_pipeB': plain_width_for(d, P['base'] + P['stack'])}
    v3 = mlp3_width_for(d, P['rec3'])
    arms = {}
    for v in sorted(set(roles.values())):
        arms[f'plain@{v}'] = dict(kind='mlp', feat='x', widths=[v])
    arms['region'] = dict(kind='mlp', feat='region', widths=[w])
    arms['region_shuf'] = dict(kind='mlp', feat='region_shuf', widths=[w])
    arms['hfeat'] = dict(kind='mlp', feat='hfeat', widths=[w])
    arms['stack'] = dict(kind='mlp', feat='stack', widths=[w])
    arms['rec3_last'] = dict(kind='rec', passes=3, tied=True, loss_mode='last', width=w)
    arms['rec3_avg'] = dict(kind='rec', passes=3, tied=True, loss_mode='avg', width=w)
    arms['rec1'] = dict(kind='rec', passes=1, tied=True, loss_mode='last', width=w)
    arms['untied3_last'] = dict(kind='rec', passes=3, tied=False, loss_mode='last', width=w)
    arms['untied3_avg'] = dict(kind='rec', passes=3, tied=False, loss_mode='avg', width=w)
    arms['mlp3'] = dict(kind='mlp', feat='x', widths=[v3] * 3)
    return arms, roles, P


# ----------------------------------------------------------------------------- base-derived inputs

def build_base_info(D, base, w, lr_base, seed, steps, with_test, need_oof=True):
    """Everything E2a/E2b need from the base model (train data only for fitting)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import normalized_mutual_info_score
    splits = ('tr', 'va', 'te') if with_test else ('tr', 'va')
    with torch.no_grad():
        h = {s: base.hidden(D['X' + s])[-1] for s in splits}
        logit = {s: base(D['X' + s]) for s in splits}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        km = KMeans(n_clusters=K_REG, n_init=10, random_state=seed).fit(h['tr'].numpy().astype(np.float64))
    r = {s: km.predict(h[s].numpy().astype(np.float64)) for s in splits}
    rng = np.random.default_rng(seed + 777)
    r_shuf = {s: rng.permutation(r[s]) for s in splits}

    def onehot(a):
        return F.one_hot(torch.as_tensor(a, dtype=torch.long), K_REG).float()

    hmu, hsd = h['tr'].mean(0), h['tr'].std(0) + 1e-3
    info = {'region': {s: torch.cat([D['X' + s], onehot(r[s])], 1) for s in splits},
            'region_shuf': {s: torch.cat([D['X' + s], onehot(r_shuf[s])], 1) for s in splits},
            'hfeat': {s: torch.cat([D['X' + s], (h[s] - hmu) / hsd], 1) for s in splits},
            'x': {s: D['X' + s] for s in splits}}
    diag = {'region_sizes_tr': np.bincount(r['tr'], minlength=K_REG).tolist(),
            'base_dead_units_tr': int((h['tr'].max(0).values <= 0).sum())}
    if 'gva' in D:  # planted only: diagnostics, never used for training or routing
        diag['nmi_region_vs_g_va'] = float(normalized_mutual_info_score(D['gva'].numpy(), r['va']))
    if need_oof:
        n = len(D['Xtr'])
        perm = np.random.default_rng(seed + 555).permutation(n)
        folds = np.array_split(perm, N_FOLDS)
        oof = torch.empty(n)
        for k in range(N_FOLDS):
            tr_idx = np.concatenate([folds[j] for j in range(N_FOLDS) if j != k])
            m = C.MLP(D['d_in'], [w], 1, seed=seed)
            train(m, D['Xtr'], D['ytr'], lr_base, seed, steps, idx=tr_idx)
            with torch.no_grad():
                oof[torch.as_tensor(folds[k])] = m(D['Xtr'][torch.as_tensor(folds[k])])
        mu, sd = float(oof.mean()), float(oof.std()) + 1e-6
        z = {'tr': (oof - mu) / sd}
        for s in splits[1:]:
            z[s] = (logit[s] - mu) / sd
        info['stack'] = {s: torch.cat([D['X' + s], z[s].unsqueeze(1)], 1) for s in splits}
        diag['oof_acc_tr'] = float(((oof > 0).long() == D['ytr']).float().mean())
        diag['oof_logit_mu_sd'] = [mu, sd]
        diag['base_logit_sd_va'] = float(logit['va'].std())
    return info, diag


def run_arm(arm, spec, D, info, lr, seed, steps, with_test, init_seed=None):
    """Train one arm; return (model, metrics). Test is evaluated only if with_test."""
    t0 = time.time()
    init_seed = seed if init_seed is None else init_seed
    if spec['kind'] == 'mlp':
        X = info[spec['feat']]
        m = C.MLP(X['tr'].shape[1], spec['widths'], 1, seed=init_seed)
        train(m, X['tr'], D['ytr'], lr, init_seed, steps)
    else:
        X = info['x']
        m = RecNet(D['d_in'], spec['width'], 1, spec['passes'], spec['tied'], spec['loss_mode'], init_seed)
        train(m, X['tr'], D['ytr'], lr, init_seed, steps)
    va_acc, va_loss = C.evaluate(m, X['va'], D['yva'], 1)
    out = {'params': C.n_params(m), 'val_acc': va_acc, 'val_loss': va_loss, 'finite': finite(m)}
    if with_test:
        te_acc, te_loss = C.evaluate(m, X['te'], D['yte'], 1)
        out.update(test_acc=te_acc, test_loss=te_loss)
    if spec['kind'] == 'rec' and spec['passes'] > 1:
        with torch.no_grad():
            outs = m.outputs(X['va'])
        out['val_acc_per_pass'] = [float(((o > 0).long() == D['yva']).float().mean()) for o in outs]
        out['U_norm'] = [float(U.detach().norm()) for U in m.U]
    out['sec'] = round(time.time() - t0, 3)
    return m, out


# ----------------------------------------------------------------------------- commands

def cmd_cap(rec, steps):
    res = {}
    for task in TASKS:
        for v in CAP_WIDTHS:
            accs = []
            for seed in TUNE_SEEDS:
                D = C.TASKS[task](seed)
                m = C.MLP(D['d_in'], [v], 1, seed=seed)
                t0 = time.time()
                train(m, D['Xtr'], D['ytr'], CAP_LR, seed, steps)
                acc, loss = C.evaluate(m, D['Xva'], D['yva'], 1)
                accs.append(acc)
                rec.write(phase='cap', task=task, width=v, seed=seed, lr=CAP_LR, steps=steps, val_acc=acc,
                          val_loss=loss, params=C.n_params(m), sec=round(time.time() - t0, 3))
            res[(task, v)] = float(np.mean(accs))
            print(task, v, round(res[(task, v)], 4), flush=True)
        best = min(CAP_WIDTHS, key=lambda v: (abs(res[(task, v)] - CAP_TARGET), v))
        rec.write(phase='cap_select', task=task, cap_width=best,
                  mean_val_acc={str(v): res[(task, v)] for v in CAP_WIDTHS}, target=CAP_TARGET)
        print('cap', task, best, flush=True)
    return 0


def cap_width(task):
    rows = [r for r in C.read_jsonl(NAME) if r.get('phase') == 'cap_select' and r['task'] == task]
    if not rows:
        raise SystemExit(f'no cap_select row for {task}: run `cap` first')
    return rows[-1]['cap_width']


def pick_lr(rows):
    """rows: list of (lr, [val_acc per seed], [val_loss per seed]) -> best lr by mean acc, tie: mean loss."""
    return min(rows, key=lambda t: (-np.mean(t[1]), np.mean(t[2]), t[0]))


def cmd_run(rec, task, regime, smoke):
    steps = 200 if smoke else STEPS
    tune_seeds = TUNE_SEEDS[:1] if smoke else TUNE_SEEDS
    final_seeds = FINAL_SEEDS[:2] if smoke else FINAL_SEEDS
    w = MID_W if regime == 'mid' else cap_width(task)
    run_id = f'{task}-{regime}-{time.strftime("%Y%m%dT%H%M%S")}-{os.getpid()}'
    D0 = C.TASKS[task](tune_seeds[0])
    d = D0['d_in']
    arms, roles, P = plan(d, w)
    base_arm = f'plain@{w}'
    common = dict(run_id=run_id, task=task, regime=regime, width=w, steps=steps)
    rec.write(phase='plan', **common, roles=roles, params_targets=P,
              arms={a: dict(s, params=None) for a, s in arms.items()})
    T0 = time.time()

    # ---- tuning on val, seeds 100-102 (test never touched)
    data = {s: C.TASKS[task](s) for s in tune_seeds}
    tune = {}  # arm -> list of (lr, accs, losses)
    base_models = {lr: {} for lr in LRS}
    for lr in LRS:
        accs, losses = [], []
        for s in tune_seeds:
            m, o = run_arm(base_arm, arms[base_arm], data[s], {'x': {'tr': data[s]['Xtr'], 'va': data[s]['Xva']}},
                           lr, s, steps, with_test=False)
            base_models[lr][s] = m
            accs.append(o['val_acc'])
            losses.append(o['val_loss'])
            rec.write(phase='tune', **common, arm=base_arm, lr=lr, seed=s, **o)
        tune[base_arm] = tune.get(base_arm, []) + [(lr, accs, losses)]
    lr_base = pick_lr(tune[base_arm])[0]
    infos = {}
    for s in tune_seeds:
        infos[s], diag = build_base_info(data[s], base_models[lr_base][s], w, lr_base, s, steps, with_test=False)
        rec.write(phase='tune_base', **common, seed=s, lr_base=lr_base, **diag)
    for arm, spec in arms.items():
        if arm == base_arm:
            continue
        for lr in LRS:
            accs, losses = [], []
            for s in tune_seeds:
                _, o = run_arm(arm, spec, data[s], infos[s], lr, s, steps, with_test=False)
                accs.append(o['val_acc'])
                losses.append(o['val_loss'])
                rec.write(phase='tune', **common, arm=arm, lr=lr, seed=s, **o)
            tune.setdefault(arm, []).append((lr, accs, losses))
        print(task, regime, 'tuned', arm, round(time.time() - T0, 1), flush=True)
    sel = {}
    for arm, rows in tune.items():
        lr, accs, losses = pick_lr(rows)
        sel[arm] = lr
        rec.write(phase='select', **common, arm=arm, lr=lr, mean_val_acc=float(np.mean(accs)),
                  grid={str(r[0]): float(np.mean(r[1])) for r in rows})
    variant = {}
    for fam in ('rec3', 'untied3'):
        cand = [(fam + '_last', pick_lr(tune[fam + '_last'])), (fam + '_avg', pick_lr(tune[fam + '_avg']))]
        best = min(cand, key=lambda c: (-np.mean(c[1][1]), np.mean(c[1][2])))
        variant[fam] = best[0]
        rec.write(phase='select_variant', **common, family=fam, picked=best[0],
                  mean_val_acc={c[0]: float(np.mean(c[1][1])) for c in cand})
    del data, infos, base_models
    print(task, regime, 'tuning done', round(time.time() - T0, 1), sel, variant, flush=True)

    # ---- final seeds 0-9: test read once per (arm, seed)
    for s in final_seeds:
        D = C.TASKS[task](s)
        xinfo = {'x': {k: D['X' + k] for k in ('tr', 'va', 'te')}}
        base, o = run_arm(base_arm, arms[base_arm], D, xinfo, sel[base_arm], s, steps, with_test=True)
        rec.write(phase='final', **common, arm=base_arm, lr=sel[base_arm], seed=s, **o)
        info, diag = build_base_info(D, base, w, sel[base_arm], s, steps, with_test=True)
        rec.write(phase='final_base', **common, seed=s, lr_base=sel[base_arm], **diag)
        for arm, spec in arms.items():
            if arm == base_arm:
                continue
            _, o = run_arm(arm, spec, D, info, sel[arm], s, steps, with_test=True)
            rec.write(phase='final', **common, arm=arm, lr=sel[arm], seed=s, **o)
        # ens2: base + a second plain@w with a different init / batch order (EXTRA)
        m2, _ = run_arm(base_arm, arms[base_arm], D, xinfo, sel[base_arm], s, steps, with_test=False,
                        init_seed=s + 1000)
        with torch.no_grad():
            ev = {}
            for k in ('va', 'te'):
                z = 0.5 * (base(D['X' + k]) + m2(D['X' + k]))
                ev[k] = (float(((z > 0).long() == D['y' + k]).float().mean()),
                         float(C.loss_fn(z, D['y' + k], 1)))
        rec.write(phase='final', **common, arm='ens2', lr=sel[base_arm], seed=s,
                  params=2 * C.n_params(base), val_acc=ev['va'][0], val_loss=ev['va'][1],
                  test_acc=ev['te'][0], test_loss=ev['te'][1], finite=finite(m2))
        print(task, regime, 'final seed', s, round(time.time() - T0, 1), flush=True)
    rec.write(phase='done', **common, sel=sel, variant=variant, sec=round(time.time() - T0, 1))
    return 0


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argc < 2:
        print(__doc__)
        return 2
    cmd = argv[1]
    if cmd == 'cap':
        rec = C.Recorder(NAME, [__file__, C.__file__])
        return cmd_cap(rec, STEPS)
    if cmd == 'run':
        task, regime = argv[2], argv[3]
        smoke = argc > 4 and argv[4] == 'smoke'
        assert task in TASKS and regime in ('cap', 'mid')
        rec = C.Recorder(NAME + ('_smoke' if smoke else ''), [__file__, C.__file__])
        return cmd_run(rec, task, regime, smoke)
    print('unknown command', cmd)
    return 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
