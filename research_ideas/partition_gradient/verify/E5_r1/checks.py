"""Reviewer round 1, E5: independent checks (does not edit any builder file; imports them read-only).

  unit       mechanics: usefulness sign and accuracy vs the true guide-loss change; gated-off and frozen
             layers do not move; momentum slicing on neuron moves; add_neurons preserves the function
  stats      recompute every paired CI of RESULT_E5 sections 5 and 6 from the builder's JSONL
  ctrl       non-degenerate fixed schedules at freeze's tuning-seed saving (exploratory reviewer arms):
               bu_lin  bottom-up, t_l = c (l + 1)      (the SPEC's control, without layers frozen at init)
               td_lin  top-down,  t_l = c (L - l)
             LR picked on val (seeds 100-102) from {0.01, 0.03, 0.1}; final seeds 0-9, test read once
  explore    re-run e5_explore stop_equal / freeze0 (planted) and gate seed 10 with the current files

Usage: checks.py unit | stats | ctrl <task> | ctrl_report | explore
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'code')
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import common as C  # noqa: E402
import e5_training as E  # noqa: E402

BUILDER = 'a21eaa02d927729d'
EXPLORE = '64b5595d8287ad4f'
REC_NAME = 'verify_E5_r1_extra'


def code_paths():
    return [os.path.abspath(__file__), os.path.abspath(E.__file__), C.__file__]


# ----------------------------------------------------------------------------- unit checks

def guide_loss(model, D):
    Xg, yg = D['Xtr'][D['guide']], D['ytr'][D['guide']]
    with torch.no_grad():
        return float(C.loss_fn(model(Xg), yg, D['n_out']))


def unit():
    C.setup(1)
    ok = True
    # (1) usefulness: freeze arm == plain_tmg trajectory until the first freeze (>= step 200);
    # the sum over layers of window usefulness must approximate L_guide(start) - L_guide(end).
    for task in ('digits10', 'planted'):
        rows = {(r['arm'], r['seed']): r for r in C.read_jsonl('e5_training')
                if r.get('kind') == 'final' and r.get('code') == BUILDER and r['task'] == task}
        for seed in (0, 3):
            D = E.make_data(task, seed)
            torch.manual_seed(seed)
            m = C.MLP(D['d_in'], E.WIDTHS, D['n_out'], seed=seed)
            opt = E.make_opt(m, 0.03)
            b = C.Batches(len(D['Xtr']), E.BS, seed, idx=D['tmg'])
            L0 = guide_loss(m, D)
            C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], b, 100, 0.03, opt=opt)
            L1 = guide_loss(m, D)
            C.sgd_steps(m, D['Xtr'], D['ytr'], D['n_out'], b, 100, 0.03, opt=opt)
            L2 = guide_loss(m, D)
            uh = rows[('freeze', seed)]['usefulness_hist']
            s1, s2 = sum(uh[0]), sum(uh[1])
            print(f'[usefulness] {task} seed {seed}: window1 sum U {s1:+.4f} vs true dL {L0 - L1:+.4f}; '
                  f'window2 sum U {s2:+.4f} vs true dL {L1 - L2:+.4f}', flush=True)
            if abs(s1 - (L0 - L1)) > 0.1 * abs(L0 - L1) + 1e-3:
                ok = False
                print('   -> MISMATCH in window 1')
    # (2) a gated-off layer (grad None) does not move, even with a non-zero momentum buffer
    D = E.make_data('digits10', 0)
    m = C.MLP(D['d_in'], E.WIDTHS, 10, seed=0)
    opt = E.make_opt(m, 0.03)
    b = C.Batches(300, 32, 0, idx=D['tmg'])
    C.sgd_steps(m, D['Xtr'], D['ytr'], 10, b, 20, 0.03, opt=opt)
    w = m.layers[2].weight.detach().clone()
    opt.param_groups[2]['lr'] = 0.0
    for _ in range(5):
        bb = next(b)
        opt.zero_grad(set_to_none=True)
        C.loss_fn(m(D['Xtr'][bb]), D['ytr'][bb], 10).backward()
        m.layers[2].weight.grad = None
        m.layers[2].bias.grad = None
        opt.step()
    moved = float((m.layers[2].weight.detach() - w).abs().max())
    print(f'[gate] gated-off layer max |change| over 5 steps = {moved}', flush=True)
    ok &= moved == 0.0
    # (3) frozen layer (requires_grad False) does not move; lower layers still get gradients
    for p in (m.layers[4].weight, m.layers[4].bias):
        p.requires_grad_(False)
        p.grad = None
    opt.param_groups[2]['lr'] = 0.03
    w4, w0 = m.layers[4].weight.detach().clone(), m.layers[0].weight.detach().clone()
    for _ in range(5):
        bb = next(b)
        opt.zero_grad(set_to_none=True)
        C.loss_fn(m(D['Xtr'][bb]), D['ytr'][bb], 10).backward()
        opt.step()
    d4 = float((m.layers[4].weight - w4).abs().max())
    d0 = float((m.layers[0].weight - w0).abs().max())
    print(f'[freeze] frozen output layer max |change| {d4}; layer 0 still moves: {d0:.2e}', flush=True)
    ok &= d4 == 0.0 and d0 > 0
    # (4) momentum slicing on a move, for adjacent (src, dst) pairs in both orders
    for src, dst in ((1, 0), (0, 1), (2, 3), (3, 2), (0, 3)):
        m = C.MLP(D['d_in'], E.WIDTHS, 10, seed=1)
        opt = E.make_opt(m, 0.03)
        b = C.Batches(300, 32, 1, idx=D['tmg'])
        C.sgd_steps(m, D['Xtr'], D['ytr'], 10, b, 30, 0.03, opt=opt)
        old = {(l, nm): getattr(m.layers[l], nm).detach().clone() for l in range(5) for nm in ('weight', 'bias')}
        oldb = E.get_bufs(m, opt)
        with torch.no_grad():
            o0 = m(D['Xva']).clone()
        h = m.hidden(D['Xtr'][torch.as_tensor(D['tmg'])])[src]
        imp = m.layers[src + 1].weight.norm(dim=0) * h.mean(0)
        keep = torch.sort(torch.argsort(imp)[4:]).values
        info = E._do_move(m, opt, src, dst, 300, D['Xtr'][torch.as_tensor(D['tmg'])], torch.Generator().manual_seed(0),
                          [0.03] * 5)
        opt2 = info.pop('_opt')
        nb = E.get_bufs(m, opt2)

        def eq(a, b):
            return a.shape == b.shape and torch.equal(a, b)

        def z(a):
            return a.numel() == 0 or float(a.abs().sum()) == 0.0
        ow, onw = oldb[(src, 'weight')], oldb[(src + 1, 'weight')]
        dw, dnw = oldb[(dst, 'weight')], oldb[(dst + 1, 'weight')]
        # layer src: rows sliced (then, if src == dst + 1, zero columns appended)
        if src == dst + 1:
            c1 = eq(nb[(src, 'weight')][:, :ow.shape[1]], ow[keep]) and z(nb[(src, 'weight')][:, ow.shape[1]:])
        else:
            c1 = eq(nb[(src, 'weight')], ow[keep])
        c1 = c1 and eq(nb[(src, 'bias')], oldb[(src, 'bias')][keep])
        # layer src + 1: columns sliced (then, if dst == src + 1, zero rows appended)
        if dst == src + 1:
            c2 = eq(nb[(dst, 'weight')][:onw.shape[0]], onw[:, keep]) and z(nb[(dst, 'weight')][onw.shape[0]:])
        else:
            c2 = eq(nb[(src + 1, 'weight')], onw[:, keep])
        # layer dst rows and dst + 1 columns appended with zeros (non-adjacent parts)
        c3 = True
        if dst != src + 1:
            c3 = eq(nb[(dst, 'weight')][:dw.shape[0]], dw) and z(nb[(dst, 'weight')][dw.shape[0]:])
        if dst + 1 != src:
            c3 = c3 and eq(nb[(dst + 1, 'weight')][:, :dnw.shape[1]], dnw) and z(nb[(dst + 1, 'weight')][:, dnw.shape[1]:])
        c3 = c3 and eq(nb[(dst, 'bias')][:oldb[(dst, 'bias')].shape[0]], oldb[(dst, 'bias')])
        c2 = c2 and c3
        widths = [Lr.out_features for Lr in m.layers[:-1]]
        shapes_ok = all(nb[(l, nm)].shape == getattr(m.layers[l], nm).shape for l in range(5) for nm in ('weight', 'bias'))
        with torch.no_grad():
            o1 = m(D['Xva'])
        print(f'[move] src {src} dst {dst}: widths {widths}; kept-buffer match src {c1}, next {c2}; '
              f'buffer shapes ok {shapes_ok}; mean |output change| {float((o1 - o0).abs().mean()):.4f} '
              f'(mean |output| {float(o0.abs().mean()):.3f})', flush=True)
        ok &= bool(c1 and c2 and shapes_ok)
    # (5) compute identity: for freeze arms train_cost_rel + saving = 1 (no other work in train steps)
    for r in C.read_jsonl('e5_training'):
        if r.get('kind') == 'final' and r.get('code') == BUILDER and r['arm'].startswith('freeze'):
            if abs(r['train_cost_rel'] + r['saving'] - 1) > 1e-6:
                ok = False
                print('[compute] identity broken', r['task'], r['arm'], r['seed'], r['train_cost_rel'], r['saving'])
    print('[compute] train_cost_rel + saving == 1 checked on all freeze rows', flush=True)
    print('UNIT', 'PASS' if ok else 'FAIL', flush=True)
    return 0 if ok else 3


# ----------------------------------------------------------------------------- statistics

def stats():
    main = [r for r in C.read_jsonl('e5_training') if r.get('kind') == 'final' and r.get('code') == BUILDER]
    expl = [r for r in C.read_jsonl('e5_explore') if r.get('kind') == 'final' and r.get('code') == EXPLORE]

    def table(rows):
        T = {}
        for r in rows:
            T.setdefault(r['task'], {}).setdefault(r['arm'], {})[r['seed']] = r['test_acc']
        return T

    M, X = table(main), table(expl)

    def ci(a, b, seeds):
        d = [100 * (a[s] - b[s]) for s in seeds]
        c = C.paired_ci(d)
        # independent bootstrap with another RNG seed (stability of the CI ends)
        rng = np.random.default_rng(12345)
        bt = np.asarray(d)[rng.integers(0, len(d), size=(20000, len(d)))].mean(1)
        lo, hi = np.quantile(bt, [0.025, 0.975])
        return c, lo, hi

    for task in ('digits10', 'planted'):
        print(f'\n## {task} (main study, seeds 0-9)')
        for arm in E.ARMS:
            if arm == 'plain_tmg':
                continue
            for ref in ('plain_tmg', 'plain_full', E.CONTROL.get(arm)):
                if ref is None or ref == arm:
                    continue
                c, lo, hi = ci(M[task][arm], M[task][ref], range(10))
                print(f'{arm:13s} - {ref:13s}: {c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] '
                      f'{c["wins"]}/{c["losses"]} {E.verdict_gain(c)}  (alt-RNG CI [{lo:+.2f}, {hi:+.2f}])')
        c, lo, hi = ci(M[task]['realloc'], M[task]['realloc_inv'], range(10))
        print(f'realloc - realloc_inv: {c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] {E.verdict_gain(c)}')
        # raw means
        print('raw test means:', {a: round(100 * np.mean(list(M[task][a].values())), 2) for a in E.ARMS})
        print(f'\n## {task} (explore)')
        A = range(10, 30)
        for arm in ('plain_full', 'gate', 'scale', 'randgate'):
            c, lo, hi = ci(X[task][arm], X[task]['plain_tmg'], A)
            pooled_a = {**M[task][arm], **{s: X[task][arm][s] for s in A}}
            pooled_b = {**M[task]['plain_tmg'], **{s: X[task]['plain_tmg'][s] for s in A}}
            c2, _, _ = ci(pooled_a, pooled_b, range(30))
            print(f'{arm:10s} seeds 10-29 vs plain_tmg {c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] '
                  f'{E.verdict_gain(c)}; pooled 0-29 {c2["mean"]:+.2f} [{c2["lo"]:+.2f}, {c2["hi"]:+.2f}] '
                  f'{E.verdict_gain(c2)}')
        c, _, _ = ci(X[task]['stop_equal'], M[task]['freeze'], range(10))
        print(f'stop_equal - freeze: {c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] {c["wins"]}/{c["losses"]}')
        c, _, _ = ci(X[task]['small_fixed'], M[task]['plain_tmg'], range(10))
        print(f'small_fixed - plain_tmg: {c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] {c["wins"]}/{c["losses"]}')
        # compute: gross and net saving of freeze vs stop_equal
        fz = [r for r in main if r['task'] == task and r['arm'] == 'freeze']
        sv = np.mean([r['saving'] for r in fz])
        net = np.mean([r['saving'] - r['guide_cost_rel'] for r in fz])
        last = [max(r['frozen_at']) for r in fz]
        print(f'freeze: gross saving {sv:.3f}, net {net:.3f}, SGD steps actually run (max frozen_at) '
              f'mean {np.mean(last):.0f} min {min(last)} max {max(last)}')
    return 0


# ----------------------------------------------------------------------------- fixed-schedule controls

def lin_sched(target, sizes, steps, order):
    """t_l = c * rank_l (rank 1..L by `order`), rounded to EVERY; c by bisection for the target saving."""
    L, P = len(sizes), float(sum(sizes))
    rank = {l: i + 1 for i, l in enumerate(order)}

    def sched(c):
        return [int(min(max(round(c * rank[l] / E.EVERY) * E.EVERY, 0), steps)) for l in range(L)]

    def saving(c):
        return sum(p * (steps - t) for p, t in zip(sizes, sched(c))) / (P * steps)

    lo, hi = 0.0, float(steps)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if saving(mid) > target:
            lo = mid
        else:
            hi = mid
    best = min((sched(lo), sched(hi)), key=lambda s: abs(sum(p * (steps - t) for p, t in zip(sizes, s)) / (P * steps) - target))
    return best, sum(p * (steps - t) for p, t in zip(sizes, best)) / (P * steps)


def ctrl(task):
    C.setup(1)
    rec = C.Recorder(REC_NAME, code_paths())
    rows = [r for r in C.read_jsonl('e5_training') if r.get('code') == BUILDER]
    ch = E._choices(rows, BUILDER, task)
    steps = ch['plain_tmg']['steps']
    target = ch['freeze_fixed']['extra']['target_saving']
    D = E.make_data(task, E.TUNE_SEEDS[0])
    sizes = E.layer_sizes(C.MLP(D['d_in'], E.WIDTHS, D['n_out'], seed=0))
    L = len(sizes)
    scheds = {'bu_lin': lin_sched(target, sizes, steps, list(range(L))),
              'td_lin': lin_sched(target, sizes, steps, list(range(L - 1, -1, -1)))}
    for arm, (sc, sv) in scheds.items():
        print(f'{task} {arm}: schedule {sc}, saving {sv:.4f} (target {target:.4f})', flush=True)
        val = {}
        for lr in E.LRS:
            v = []
            for s in E.TUNE_SEEDS:
                r = E.train(task, 'freeze_fixed', s, lr, steps, {'sched': sc})
                rec.write(kind='tune', task=task, arm=arm, seed=s, lr=lr, steps=steps, extra={'sched': sc}, **r)
                v.append(r['val_acc'])
            val[lr] = float(np.mean(v))
        best = max(E.LRS, key=lambda a: (val[a], -E.LRS.index(a)))
        rec.write(kind='choice', task=task, arm=arm, lr=best, steps=steps, extra={'sched': sc, 'saving': sv},
                  table={str(k): v for k, v in val.items()})
        print(f'{task} {arm}: LR table {val} -> {best}', flush=True)
        for s in E.FINAL_SEEDS:
            r = E.train(task, 'freeze_fixed', s, best, steps, {'sched': sc}, read_test=True)
            rec.write(kind='final', task=task, arm=arm, seed=s, lr=best, steps=steps, extra={'sched': sc}, **r)
            print(f'final {task} {arm} seed {s} val {r["val_acc"]:.4f} test {r["test_acc"]:.4f}', flush=True)
    return 0


def ctrl_report():
    mine = [r for r in C.read_jsonl(REC_NAME) if r.get('kind') == 'final' and r['arm'] in ('bu_lin', 'td_lin')]
    main = [r for r in C.read_jsonl('e5_training') if r.get('kind') == 'final' and r.get('code') == BUILDER]
    expl = [r for r in C.read_jsonl('e5_explore') if r.get('kind') == 'final' and r.get('code') == EXPLORE]
    for task in ('digits10', 'planted'):
        T = {}
        for r in main + mine + [r for r in expl if r['arm'] == 'stop_equal']:
            if r['task'] == task and r['seed'] in range(10):
                T.setdefault(r['arm'], {})[r['seed']] = r
        if 'bu_lin' not in T:
            continue
        print(f'\n## {task}')
        for arm in ('bu_lin', 'td_lin'):
            rs = [T[arm][s] for s in range(10)]
            print(f'{arm}: lr {rs[0]["lr"]} sched {rs[0]["sched"]} saving {np.mean([r["saving"] for r in rs]):.3f} '
                  f'test {100 * np.mean([r["test_acc"] for r in rs]):.2f}')
            for ref in ('plain_tmg', 'freeze', 'stop_equal'):
                d = [100 * (T[arm][s]['test_acc'] - T[ref][s]['test_acc']) for s in range(10)]
                c = C.paired_ci(d)
                extra = ''
                if ref == 'plain_tmg':
                    extra = ' compute mark ' + E.verdict_compute(np.mean([r['saving'] for r in rs]), c)
                print(f'   {arm} - {ref}: {c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] {c["wins"]}/{c["losses"]}{extra}')
        d = [100 * (T['freeze'][s]['test_acc'] - T['bu_lin'][s]['test_acc']) for s in range(10)]
        c = C.paired_ci(d)
        print(f'   freeze - bu_lin (SPEC control, non-degenerate): {c["mean"]:+.2f} [{c["lo"]:+.2f}, {c["hi"]:+.2f}] '
              f'{c["wins"]}/{c["losses"]} {E.verdict_gain(c)}')
    return 0


# ----------------------------------------------------------------------------- explore re-runs

def explore():
    C.setup(1)
    import e5_explore as X
    rec = C.Recorder(REC_NAME, code_paths() + [os.path.abspath(X.__file__)])
    theirs = {(r['task'], r['arm'], r['seed']): r for r in C.read_jsonl('e5_explore')
              if r.get('kind') == 'final' and r.get('code') == EXPLORE}
    ch_x = {(r['task'], r['arm']): r for r in C.read_jsonl('e5_explore') if r.get('kind') == 'choice'}
    main_ch = X.main_choices('planted')
    jobs = [('planted', 'stop_equal', 0), ('planted', 'stop_equal', 7), ('planted', 'freeze0', 0),
            ('digits10', 'prune_low', 0), ('planted', 'small_fixed', 7)]
    bad = 0
    for task, arm, s in jobs:
        c = ch_x[(task, arm)]
        with X.variant(arm):
            r = E.train(task, X.BASE_ARM.get(arm, arm), s, c['lr'], c['steps'], None, read_test=True)
        rec.write(kind='explore_rerun', task=task, arm=arm, seed=s, lr=c['lr'], steps=c['steps'], **r)
        b = theirs[(task, arm, s)]
        same = all(r.get(k) == b.get(k) for k in ('val_acc', 'test_acc', 'widths', 'params', 'saving', 'frozen_at'))
        bad += not same
        print(f'{task} {arm} seed {s}: test {r["test_acc"]:.4f} vs builder {b["test_acc"]:.4f} identical={same}', flush=True)
    c = main_ch['gate']
    r = E.train('planted', 'gate', 10, c['lr'], c['steps'], c.get('extra'), read_test=True)
    rec.write(kind='explore_rerun', task='planted', arm='gate', seed=10, lr=c['lr'], steps=c['steps'], **r)
    b = theirs[('planted', 'gate', 10)]
    same = r['test_acc'] == b['test_acc'] and r['gated_frac'] == b['gated_frac']
    bad += not same
    print(f'planted gate seed 10: test {r["test_acc"]:.4f} vs builder {b["test_acc"]:.4f} identical={same}', flush=True)
    return 0 if bad == 0 else 3


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    cmd = argv[1] if argc >= 2 else ''
    if cmd == 'unit':
        return unit()
    if cmd == 'stats':
        return stats()
    if cmd == 'ctrl' and argc >= 3:
        return ctrl(argv[2])
    if cmd == 'ctrl_report':
        return ctrl_report()
    if cmd == 'explore':
        return explore()
    print(__doc__)
    return 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
