"""E7b repair after review round 1: small exploratory checks. Tuning seeds 100-102, val only (no test is read).

Usage (from code/): OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python e7b_r1_checks.py
-> results/e7b_r1_checks.jsonl

Three parts, all exploratory (added after seeing the results; no pre-registered hypothesis or mark changes):
  int4_codes  For every task and tuning seed: the int4 codes of `seed+kfac-dW-q4` at beta 0.05. Counts the
              distinct code values (symmetric int4 with qmax 7 allows -7..7, i.e. 15 levels).
  q4ft        digits10, beta 0.05, R = 1000, lr 0.01 (the recorded +ft pick), arms `seed+kfac-dW-q4` and
              `seed+kfac-dW-q8`. Tests the RESULT's hypothesis "re-quantising undoes the small fp updates":
              val of the post-hoc net; val after tuning, re-quantised (as recorded; reproduction check);
              val after tuning with the unquantised factors; val with post-hoc factors and tuned biases;
              training loss before and after; relative change of the factors; fraction of quantisation codes
              that differ after tuning.
  lr_edge     The three primary +ft picks at beta 0.05 sit at an edge of the lr grid {0.001, 0.003, 0.01}.
              Rerun the picked arm at the recorded edge lr (reproduction check against the tune file) and
              one or two lrs beyond the edge (digits10 q4: 0.03; planted and global q8: 0.0003, 0.0001).
              Val at R = 250 and 1000. Informational only; the HB6 pick and verdict are not changed.
"""
import time

import numpy as np
import torch

import common as C
import e7b_lib as E
import e7b_posthoc as PH

TUNE = [100, 101, 102]
TASKS = ['digits10', 'planted', 'global']
BETA = 0.05
R = 1000
EDGE = {  # task -> (picked arm at beta 0.05, R = 1000; recorded edge lr; extra lrs beyond the edge)
    'digits10': ('seed+kfac-dW-q4', 0.01, [0.03]),
    'planted': ('seed+kfac-dW-q8', 0.001, [0.0003, 0.0001]),
    'global': ('seed+kfac-dW-q8', 0.001, [0.0003, 0.0001]),
}


def codes_of(Us, Vs, bits):
    """Integer codes and scales of every factor vector (columns of U, rows of V) of layers with rank > 0."""
    codes, scales = [], []
    for U, V in zip(Us, Vs):
        if U is None or U.shape[1] == 0:
            continue
        for k in range(U.shape[1]):
            for vec in (U[:, k], V[k, :]):
                _, q, s = E.quantise_vec(vec.detach().double(), bits)
                codes.append(q.flatten())
                scales.append(s)
    return codes, scales


def full_loss(model, net):
    with torch.no_grad():
        return float(C.loss_fn(model(net.D['Xtr']), net.D['ytr'], net.D['n_out']))


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = C.Recorder('e7b_r1_checks', [__file__, C.__file__, E.__file__, PH.__file__,
                                       __file__.replace('e7b_r1_checks.py', 'e6c_kfac.py')])
    print('code', rec.code, flush=True)
    tune_rows = [r for r in C.read_jsonl('e7b_posthoc_tune') if r.get('kind') == 'ft_tune']

    def recorded(task, s, arm, lr):
        rr = [r for r in tune_rows if r['task'] == task and r['seed'] == s and r['beta'] == BETA
              and r['arm'] == arm and r['lr'] == lr]
        return rr[0] if len(rr) == 1 else None

    nerr = 0
    for task in TASKS:
        for s in TUNE:
            t0 = time.time()
            net = PH.Net(task, s)
            # ---------------------------------------------------------------- int4 codes
            try:
                _, info, parts = PH.lowrank_arm(net, 'seed+kfac-dW-q4', BETA)
                codes, _ = codes_of(parts[1], parts[2], 4)
                allc = torch.cat(codes)
                vals = sorted(int(v) for v in torch.unique(allc).tolist())
                rec.write(kind='int4_codes', task=task, seed=s, beta=BETA, beta_name=PH.bname(BETA),
                          arm='seed+kfac-dW-q4', ranks=info['ranks'], n_codes=int(allc.numel()),
                          distinct_values=vals, n_distinct=len(vals))
            except Exception as ex:  # recorded, not dropped
                nerr += 1
                rec.write(kind='int4_codes', task=task, seed=s, beta=BETA, arm='seed+kfac-dW-q4', error=repr(ex))
            # ---------------------------------------------------------------- q4ft (digits10 only)
            if task == 'digits10':
                for arm, bits in (('seed+kfac-dW-q4', 4), ('seed+kfac-dW-q8', 8)):
                    lr = 0.01
                    t1 = time.time()
                    try:
                        Ws, info, parts = PH.lowrank_arm(net, arm, BETA)
                        bases, Us, Vs, _ = parts
                        va_post = net.evaluate(Ws)[0]
                        model = E.FactorNet(bases, Us, Vs, net.b, bits=bits)
                        loss0 = full_loss(model, net)
                        U0 = [u.detach().clone() for u in model.U]
                        V0 = [v.detach().clone() for v in model.V]
                        codes0, sc0 = codes_of(U0, [v for v in V0], bits)
                        batches = C.Batches(len(net.D['Xtr']), 64, 2000 + net.seed)  # as PH.run_ft
                        C.sgd_steps(model, net.D['Xtr'], net.D['ytr'], net.D['n_out'], batches, R, lr)
                        loss1 = full_loss(model, net)
                        Wq, bq = model.eval_weights()
                        va_q = net.evaluate(Wq, bq)[0]
                        Wf = [model.weight(i, quant=False).detach() for i in range(len(bases))]
                        va_f = net.evaluate(Wf, bq)[0]
                        va_b = net.evaluate(Ws, bq)[0]
                        relU = max(float((u.detach() - u0).norm() / u0.norm()) for u, u0 in zip(model.U, U0))
                        relV = max(float((v.detach() - v0).norm() / v0.norm()) for v, v0 in zip(model.V, V0))
                        codes1, sc1 = codes_of(list(model.U), list(model.V), bits)
                        n_changed = int(sum(int((a != b).sum()) for a, b in zip(codes0, codes1)))
                        n_codes = int(sum(a.numel() for a in codes0))
                        max_rel_scale = max(abs(b - a) / a for a, b in zip(sc0, sc1) if a > 0)
                        ref = recorded(task, s, arm, lr)
                        row = dict(kind='q4ft', task=task, seed=s, beta=BETA, beta_name=PH.bname(BETA), arm=arm,
                                   bits=bits, lr=lr, R=R, ranks=info['ranks'], val_posthoc=va_post,
                                   val_tuned_requant=va_q, val_tuned_fp=va_f, val_posthoc_factors_tuned_bias=va_b,
                                   train_loss_before=loss0, train_loss_after=loss1, max_rel_change_U=relU,
                                   max_rel_change_V=relV, codes_changed=n_changed, n_codes=n_codes,
                                   max_rel_scale_change=max_rel_scale,
                                   recorded_val_posthoc=None if ref is None else ref['posthoc_val'],
                                   recorded_val_tuned=None if ref is None else ref['val_by_R'][str(R)],
                                   repro_posthoc=(ref is not None and ref['posthoc_val'] == va_post),
                                   repro_tuned=(ref is not None and ref['val_by_R'][str(R)] == va_q),
                                   finite=all(bool(torch.isfinite(p).all()) for p in model.parameters()),
                                   secs=round(time.time() - t1, 2))
                        if not (row['repro_posthoc'] and row['repro_tuned']):
                            row['error'] = 'does not reproduce the recorded ft_tune row'
                            nerr += 1
                        rec.write(**row)
                    except Exception as ex:
                        nerr += 1
                        rec.write(kind='q4ft', task=task, seed=s, beta=BETA, arm=arm, lr=lr, R=R, error=repr(ex))
            # ---------------------------------------------------------------- lr_edge
            arm, lr_edge, extra = EDGE[task]
            _, _, parts = PH.lowrank_arm(net, arm, BETA)
            for lr in [lr_edge] + extra:
                t1 = time.time()
                try:
                    out, finite = PH.run_ft(net, parts, lr, R, eval_at={0, 250, R})
                    ref = recorded(task, s, arm, lr) if lr == lr_edge else None
                    row = dict(kind='lr_edge', task=task, seed=s, beta=BETA, beta_name=PH.bname(BETA), arm=arm,
                               lr=lr, is_recorded_lr=(lr == lr_edge), val0=out[0][0],
                               val_by_R={'250': out[250][0], str(R): out[R][0]}, finite=finite,
                               secs=round(time.time() - t1, 2))
                    if ref is not None:
                        row['recorded_val_by_R'] = ref['val_by_R']
                        row['repro'] = (ref['val_by_R'] == row['val_by_R'] and ref['posthoc_val'] == out[0][0])
                        if not row['repro']:
                            row['error'] = 'does not reproduce the recorded ft_tune row'
                            nerr += 1
                    if not finite:
                        row['error'] = row.get('error', '') + ' diverged (non-finite parameters)'
                    rec.write(**row)
                except Exception as ex:
                    nerr += 1
                    rec.write(kind='lr_edge', task=task, seed=s, beta=BETA, arm=arm, lr=lr, error=repr(ex))
            print(task, s, 'done', round(time.time() - t0, 1), 's', flush=True)
    print('errors', nerr, flush=True)
    print('EXIT 0', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
