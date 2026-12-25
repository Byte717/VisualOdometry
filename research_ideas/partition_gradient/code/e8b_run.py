"""E8b (SPEC_E8.md, section E8b): precision chosen per layer by the K-FAC model.

Usage
  e8b_run.py tune    tuning seeds 100-102: base nets, error tables E_l(r, b), every arm in both budget modes
                     (val only), built-in checks -> results/e8b_tune.jsonl, results/e8b_tables_tune.jsonl
  e8b_run.py final   first writes the picks made on val from results/e8b_tune.jsonl (kind 'pick'), then final
                     seeds 0-9: base nets (checked against E7b's and E6c's rows), tables, every arm (val + test),
                     built-in checks -> results/e8b_final.jsonl, results/e8b_tables_final.jsonl
  e8b_run.py smoke   one net (digits10, seed 100), nothing recorded

All arms are seed + K-FAC truncation of Delta W with balanced factors (E7b), stored at b bits per value:
  q{b}         one precision b for all layers, E7b's greedy by sigma^2 / cost (cost = component_bytes(m, n, b))
  q{b}-refit   the ranks of q{b}; quantise U per column, refit V in the K-FAC metric, quantise V per row
  qmix         (r_l, b_l) per layer by exact DP on the measured E_l(r, b) (after quantisation), bytes <= budget
  qmix-refit   the same with E_l measured after the refit
best-fixed and best-fixed-refit are picks among the q{b} (q{b}-refit) arms; they add no new evaluation.

Budget modes: 'weights' (primary; E7b's accounting: seed 8 bytes + factor bytes <= budget, biases stored in full
and not counted) and 'all' (secondary, for HE8: the 5 x 64 net's fp32 biases are counted as well).
"""
import math
import time

import numpy as np
import torch

import common as C
import e7b_lib as E
import e8b_lib as Q
from e7b_posthoc import Net

TUNE, FINAL = [100, 101, 102], list(range(10))
TASKS = ['digits10', 'planted', 'global']
BETAS8 = [1 / 32, 0.05, 0.1]
MODES = {'weights': False, 'all': True}  # mode -> biases counted
FIXED = [f'q{b}' for b in Q.BITS] + [f'q{b}-refit' for b in Q.BITS]
ARMS = FIXED + ['qmix', 'qmix-refit']
NOQUANT_COSTS = {'fp32': lambda m, n: E.lowrank_component_bytes(m, n, 'fp32'),
                 **{f'b{b}': (lambda m, n, b=b: Q.component_bytes(m, n, b)) for b in Q.BITS}}


class NullRec:
    """Smoke mode: keeps the rows in memory and records nothing."""
    code = 'smoke'

    def __init__(self):
        self.rows = []

    def write(self, **row):
        self.rows.append(row)


def bname(beta):
    return E.BETA_NAMES[beta]


def arm_spec(arm):
    """-> (family, b, refit)."""
    refit = arm.endswith('-refit')
    if arm.startswith('qmix'):
        return 'mix', None, refit
    return 'fixed', int(arm[1:].split('-')[0]), refit


class Tables:
    def __init__(self, net):
        self.svd = net.svd('dW', 'kfac')
        self.spectra = [s[1] for s in self.svd]
        self.G = [B.T @ B for (_, _), (B, _) in net.metric]
        self.plain, self.refit, self.viol, self.npairs, self.max_excess = [], [], 0, 0, -math.inf
        t0 = time.time()
        for l in range(len(net.shapes)):
            (A, Ai), (B, Bi) = net.metric[l]
            p, r, v, npairs, mx = Q.layer_tables(self.svd[l], A, B, net.dW[l])
            self.plain.append(p)
            self.refit.append(r)
            self.viol += v
            self.npairs += npairs
            self.max_excess = max(self.max_excess, mx)
        self.secs = time.time() - t0

    def kind(self, refit):
        return self.refit if refit else self.plain

    def err(self, l, r, b, refit):
        tab = self.kind(refit)[l]
        return tab[Q.BITS[0]][0] if r == 0 else tab[b][r]


def build_weights(net, T, ranks, bits, refit):
    """W_l = W_0,l + U_q V_q at (r_l, b_l); returns (Ws, per-layer recomputed errors, factors)."""
    Ws, errs, facs = [], [], []
    for l, (r, b) in enumerate(zip(ranks, bits)):
        (A, Ai), (B, Bi) = net.metric[l]
        U, V = Q.layer_factors(T.svd[l], r, b, refit, G=T.G[l], dW=net.dW[l])
        Ws.append(net.W0[l] + U @ V)
        errs.append(Q.werr(B, A, net.dW[l] - U @ V))
        facs.append((U, V))
    return Ws, errs, facs


def run_arm(net, T, arm, mode, beta):
    family, b, refit = arm_spec(arm)
    budget, bias_counted, avail = Q.avail_bytes(net.shapes, beta, MODES[mode])
    caps = [min(m, n) for m, n in net.shapes]
    extra = {}
    if family == 'fixed':
        costs = [Q.component_bytes(m, n, b) for m, n in net.shapes]
        ranks, used = E.greedy(T.spectra, costs, caps, avail)
        bits = [b if r > 0 else None for r in ranks]
        alloc = 'greedy'
    else:
        opts = Q.mix_options(net.shapes, T.kind(refit))
        idx, dp_e, used = Q.dp_alloc(opts, avail)
        ranks = [opts[l][i][2][0] for l, i in enumerate(idx)]
        bits = [opts[l][i][2][1] for l, i in enumerate(idx)]
        alloc = 'dp'
        extra['dp_pred_E'] = dp_e
    factor_bytes = sum(r * Q.component_bytes(m, n, bb) for r, bb, (m, n) in zip(ranks, bits, net.shapes) if r > 0)
    if factor_bytes != used:
        raise RuntimeError(f'byte mismatch {factor_bytes} vs {used}')
    Ws, errs, facs = build_weights(net, T, ranks, bits, refit)
    pred = [T.err(l, r, bb, refit) for l, (r, bb) in enumerate(zip(ranks, bits))]
    rec_gap = max(abs(e - p) / max(p, 1e-300) for e, p in zip(errs, pred))
    nbytes = E.SEED_BYTES + factor_bytes + bias_counted
    info = dict(arm=arm, family=family, b=b, refit=refit, alloc=alloc, mode=mode, count_bias=MODES[mode],
                beta=beta, beta_name=bname(beta), budget=budget, avail=avail, seed_bytes=E.SEED_BYTES,
                bias_bytes_counted=bias_counted, bias_bytes=E.bias_bytes(net.shapes), factor_bytes=factor_bytes,
                bytes=nbytes, leftover=budget - nbytes, budget_ok=nbytes <= budget, ranks=ranks, bits=bits,
                values=sum(r * (m + n) for r, (m, n) in zip(ranks, net.shapes)),
                pred_E=float(sum(pred)), pred_E_layers=pred, E0=float(sum(T.err(l, 0, None, False)
                                                                           for l in range(len(ranks)))),
                tail_unquant=float(sum(Q.tail_of(S, r) for S, r in zip(T.spectra, ranks))),
                recompute_rel_gap=rec_gap, **extra)
    return Ws, info, facs


def e7b_check(net, T, facs, info, ref):
    """q4 / q8 (weights mode) against E7b's seed+kfac-dW-q4 / -q8 row; my quantised factors against e7b_lib's."""
    b = info['b']
    qeq = True
    for l, r in enumerate(info['ranks']):
        if r == 0:
            continue
        P, S, Qh, Bi, Ai = T.svd[l]
        U, V = E.factors_from_svd(P, S, Qh, r, Bi=Bi, Ai=Ai)
        Uq, Vq = E.quantise_factors(U, V, b)
        qeq = qeq and torch.equal(Uq, facs[l][0]) and torch.equal(Vq, facs[l][1])
    return dict(e7b_arm=ref['arm'], e7b_ranks=ref['ranks'], ranks_match=(ref['ranks'] == info['ranks']),
                e7b_bytes=ref['bytes'], bytes_match=(ref['bytes'] == info['bytes']), quant_equal_e7b=bool(qeq),
                e7b_val=ref['val'], e7b_test=ref.get('test'))


def checks_noquant(net, T, rec, phase):
    """Built-in check 4: with quantisation off, the DP's sigma^2 tail <= greedy's, per cost model."""
    caps = [min(m, n) for m, n in net.shapes]
    nbad = 0
    for mode in MODES:
        for beta in BETAS8:
            budget, bias_counted, avail = Q.avail_bytes(net.shapes, beta, MODES[mode])
            for cname, cfn in NOQUANT_COSTS.items():
                costs = [cfn(m, n) for m, n in net.shapes]
                gr, gused = E.greedy(T.spectra, costs, caps, avail)
                gtail = float(sum(Q.tail_of(S, r) for S, r in zip(T.spectra, gr)))
                opts = Q.noquant_options(net.shapes, T.spectra, cfn)
                idx, dtail, dused = Q.dp_alloc(opts, avail)
                dr = [opts[l][i][2] for l, i in enumerate(idx)]
                ok = dtail <= gtail * (1 + 1e-12)
                # the measured unquantised error at the DP's ranks equals its sigma^2 tail
                meas = 0.0
                for l, r in enumerate(dr):
                    (A, Ai), (B, Bi) = net.metric[l]
                    P, S, Qh, Bi_, Ai_ = T.svd[l]
                    U, V = E.factors_from_svd(P, S, Qh, r, Bi=Bi_, Ai=Ai_)
                    meas += Q.werr(B, A, net.dW[l] - U @ V)
                row = dict(kind='check_dp_noquant', phase=phase, task=net.task, seed=net.seed, mode=mode, beta=beta,
                           beta_name=bname(beta), cost=cname, avail=avail, greedy_ranks=gr, greedy_bytes=gused,
                           greedy_tail=gtail, dp_ranks=dr, dp_bytes=dused, dp_tail=dtail, dp_le_greedy=ok,
                           rel_gain=(gtail - dtail) / gtail if gtail > 0 else 0.0,
                           dp_measured=meas, measured_rel_diff=abs(meas - dtail) / max(dtail, 1e-300))
                if not ok:
                    row['error'] = 'DP tail above greedy tail'
                    nbad += 1
                rec.write(**row)
    return nbad


def check_refit_lstsq(net, T, rec, phase, layer=1, b=3, r=8):
    (A, Ai), (B, Bi) = net.metric[layer]
    P, S, Qh, Bi_, Ai_ = T.svd[layer]
    U, V = E.factors_from_svd(P, S, Qh, r, Bi=Bi_, Ai=Ai_)
    Uq = Q.quantise_cols_b(U, b)
    dW = net.dW[layer]
    Vc = Q.refit_V(Uq, T.G[layer], dW)
    Vl = torch.linalg.lstsq(B @ Uq, B @ dW).solution
    rel = float((Vc - Vl).abs().max() / Vl.abs().max())
    oc, ol = Q.werr(B, A, dW - Uq @ Vc), Q.werr(B, A, dW - Uq @ Vl)
    row = dict(kind='check_refit_lstsq', phase=phase, task=net.task, seed=net.seed, layer=layer, b=b, r=r,
               max_rel_diff=rel, obj_closed=oc, obj_lstsq=ol, obj_rel_diff=abs(oc - ol) / ol,
               obj_original_V=Q.werr(B, A, dW - Uq @ V))
    if not (rel < 1e-5 and abs(oc - ol) / ol < 1e-8):
        row['error'] = 'refit closed form differs from lstsq'
    rec.write(**row)
    return 'error' in row


def full_row(net, rec, phase, test, refs):
    va = C.evaluate(net.m, net.D['Xva'], net.D['yva'], net.D['n_out'])[0]
    row = dict(kind='full', phase=phase, task=net.task, seed=net.seed, lr=net.lr, steps=net.steps, val=va,
               train_s=round(net.train_s, 2), shapes=net.shapes, dense_bytes=4 * E.dense_weight_values(net.shapes),
               bias_bytes=E.bias_bytes(net.shapes))
    if test:
        te = C.evaluate(net.m, net.D['Xte'], net.D['yte'], net.D['n_out'])[0]
        r7, r6 = refs['e7b_full'].get((net.task, net.seed)), refs['e6c_full'].get((net.task, net.seed))
        row.update(test=te, e7b_test=r7, e6c_test=r6, check_e7b=(te == r7), check_e6c=(te == r6))
        if not (te == r7 and te == r6):
            row['error'] = 'base net does not reproduce the E7b / E6c full test accuracy'
    else:
        r7 = refs['e7b_full_tune'].get((net.task, net.seed))
        row.update(e7b_val=r7, check_e7b_val=(va == r7))
        if va != r7:
            row['error'] = 'base net does not reproduce the E7b tuning val accuracy'
    rec.write(**row)
    return row


def table_row(net, T, rec_t, phase):
    rec_t.write(kind='tables', phase=phase, task=net.task, seed=net.seed, shapes=net.shapes,
                spectra=[[float(x) for x in S] for S in T.spectra],
                plain=[{str(b): tab[b] for b in Q.BITS} for tab in T.plain],
                refit=[{str(b): tab[b] for b in Q.BITS} for tab in T.refit])


def one_net(task, seed, rec, rec_t, phase, test, refs):
    t0 = time.time()
    net = Net(task, seed)
    fr = full_row(net, rec, phase, test, refs)
    nerr = int('error' in fr)
    T = Tables(net)
    table_row(net, T, rec_t, phase)
    rec.write(kind='check_refit_mono', phase=phase, task=task, seed=seed, n_pairs=T.npairs, violations=T.viol,
              max_excess=T.max_excess, table_secs=round(T.secs, 2))
    nerr += int(check_refit_lstsq(net, T, rec, phase))
    nerr += checks_noquant(net, T, rec, phase)
    key_ref = 'e7b_final' if test else 'e7b_tune'
    for mode in MODES:
        for beta in BETAS8:
            for arm in ARMS:
                t1 = time.time()
                try:
                    Ws, info, facs = run_arm(net, T, arm, mode, beta)
                    va, te = net.evaluate(Ws, test=test)
                    row = dict(kind='arm', phase=phase, task=task, seed=seed, val=va, test=te,
                               secs=round(time.time() - t1, 3), **info)
                    if mode == 'weights' and arm in ('q4', 'q8'):
                        ref = refs[key_ref][(task, seed, beta, 'seed+kfac-dW-q' + arm[1])]
                        ck = e7b_check(net, T, facs, info, ref)
                        ck['acc_match_e7b'] = (te == ref['test']) if test else (va == ref['val'])
                        row.update(ck)
                        if not (ck['ranks_match'] and ck['bytes_match'] and ck['quant_equal_e7b']
                                and ck['acc_match_e7b']):
                            row['error'] = 'does not reproduce E7b'
                    if not info['budget_ok']:
                        row['error'] = row.get('error', '') + ' over budget'
                    if info['recompute_rel_gap'] > 1e-9:
                        row['error'] = row.get('error', '') + ' recomputed error differs from the table'
                    if 'error' in row:
                        nerr += 1
                    rec.write(**row)
                except Exception as ex:  # recorded, not dropped
                    nerr += 1
                    rec.write(kind='arm', phase=phase, task=task, seed=seed, arm=arm, mode=mode, beta=beta,
                              beta_name=bname(beta), error=repr(ex))
    print(task, seed, phase, 'full val', round(fr['val'], 4), 'test', fr.get('test'), 'errors', nerr,
          'tables', round(T.secs, 1), 's', 'total', round(time.time() - t0, 1), 's', flush=True)
    return nerr


def load_refs():
    fin = C.read_jsonl('e7b_posthoc_final')
    tun = C.read_jsonl('e7b_posthoc_tune')
    refs = {
        'e7b_full': {(r['task'], r['seed']): r['test'] for r in fin if r['kind'] == 'full'},
        'e7b_full_tune': {(r['task'], r['seed']): r['val'] for r in tun if r['kind'] == 'full'},
        'e6c_full': {(r['task'], r['seed']): r['test'] for r in C.read_jsonl('e6c_kfac') if r['kind'] == 'full'},
        'e7b_final': {(r['task'], r['seed'], r['beta'], r['arm']): r for r in fin if r['kind'] == 'posthoc'},
        'e7b_tune': {(r['task'], r['seed'], r['beta'], r['arm']): r for r in tun if r['kind'] == 'posthoc'},
    }
    return refs


def picks_from_tune():
    """Per (task, mode, beta): mean val over tuning seeds of every arm; best-fixed among q{b}, best-fixed-refit
    among q{b}-refit, and HE8's best among all E8b arms. Ties go to the earlier arm in the fixed order."""
    rows = [r for r in C.read_jsonl('e8b_tune') if r.get('kind') == 'arm']
    out = []
    for task in TASKS:
        for mode in MODES:
            for beta in BETAS8:
                means = {}
                for arm in ARMS:
                    v = [r['val'] for r in rows if r['task'] == task and r['mode'] == mode and r['beta'] == beta
                         and r['arm'] == arm and 'error' not in r]
                    if len(v) != len(TUNE):
                        raise RuntimeError(f'tune rows missing {task} {mode} {beta} {arm}: {len(v)}')
                    means[arm] = float(np.mean(v))

                def best(cands):
                    b = None
                    for a in cands:
                        if b is None or means[a] > means[b]:
                            b = a
                    return b
                out.append(dict(kind='pick', task=task, mode=mode, beta=beta, beta_name=bname(beta),
                                best_fixed=best([f'q{b}' for b in Q.BITS]),
                                best_fixed_refit=best([f'q{b}-refit' for b in Q.BITS]),
                                he8_best=best(ARMS), val_means=means))
    return out


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    part = argv[1]
    refs = load_refs()
    if part == 'smoke':
        rec = NullRec()
        nerr = one_net(argv[2] if argc > 2 else 'digits10', 100, rec, rec, 'smoke', False, refs)
        for r in rec.rows:
            if r['kind'] == 'arm':
                print(r['mode'], r['beta_name'], r['arm'], 'val', round(r['val'], 4), 'ranks', r['ranks'], 'bits',
                      r['bits'], 'bytes', r['bytes'], '/', r['budget'], 'predE', f"{r['pred_E']:.3e}",
                      'e7b', r.get('ranks_match'), r.get('acc_match_e7b'), r.get('quant_equal_e7b'), r.get('error', ''))
            elif r['kind'] != 'tables':
                print({k: v for k, v in r.items() if k not in ('greedy_ranks', 'dp_ranks')})
        print('EXIT', 0 if nerr == 0 else 1, flush=True)
        return 0 if nerr == 0 else 1
    paths = [__file__, C.__file__, E.__file__, Q.__file__, __file__.replace('e8b_run.py', 'e7b_posthoc.py'),
             __file__.replace('e8b_run.py', 'e6c_kfac.py')]
    rec = C.Recorder('e8b_' + part, paths)
    rec_t = C.Recorder('e8b_tables_' + part, paths)
    print('code', rec.code, flush=True)
    nerr = 0
    if part == 'tune':
        for task in TASKS:
            for s in TUNE:
                nerr += one_net(task, s, rec, rec_t, 'tune', False, refs)
    elif part == 'final':
        for p in picks_from_tune():
            rec.write(**p)
            print('pick', p['task'], p['mode'], p['beta_name'], p['best_fixed'], p['best_fixed_refit'], p['he8_best'],
                  flush=True)
        for task in TASKS:
            for s in FINAL:
                nerr += one_net(task, s, rec, rec_t, 'final', True, refs)
    else:
        raise ValueError(part)
    print('rows with errors:', nerr, flush=True)
    print('EXIT 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
