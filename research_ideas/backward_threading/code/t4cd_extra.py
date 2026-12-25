"""T4c exploratory follow-ups, decided AFTER seeing the T4c finals (not pre-registered; labelled as such).

Usage (from code/):  t4cd_extra.py neartie | hops
  neartie  For each variant, every stage-2 recipe whose val total is within 50 of the pick's (of 18,000 val
           answers; about the median float-rounding movement of a stage-1 total that T3's round-2 review measured,
           49 of 15,000) and that has no final run yet in results/t4cd_extrap.jsonl, trained on seeds 0-9 exactly
           as the T4c finals (t4cd_extrap.run_stack, 10-net stacks). Rows: results/t4cd_extrap_neartie.jsonl.
  hops     Does a trained loop compute one hop per pass? For the saved final nets (protocols final, shared,
           check-t3; results/t4cd_nets/), on each test set K = 1..8: the share of examples whose prediction after
           T passes equals pi^T(s) (decoded from the input), T = 1..12; and the base rate b(K, T) = share with
           pi^T(s) = pi^K(s), i.e. the accuracy a net that does exactly one hop per pass would score with T passes.
           Built-in check: the loaded net reproduces its recorded test accuracy at T = K for every K (exact).
           Rows: results/t4cd_hops.jsonl.
"""
import os
import time

import numpy as np
import torch

import tcommon as T
from tcommon import C
import t3_stack as S
import t3_extrap as E
import t4cd_lib as LB
import t4cd_extrap as X

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = X.CODE + [os.path.abspath(__file__)]
GAP = 50
TMAX = 12
log = E.log


def neartie():
    name = 't4cd_extrap_neartie'
    rec = T.Recorder(name, CODE)
    data = X.Data()
    d_in = data(0)['P']['d_in']
    i, j = X.PAIR
    have = {(r['cfg'], r['opt'], r['lr'], r['steps']) for r in LB.read('t4cd_extrap')
            if r['protocol'] in ('final', 'shared') and 'error' not in r}
    have |= {(r['cfg'], r['opt'], r['lr'], r['steps']) for r in LB.read(name) if 'error' not in r}
    for v in LB.VARIANTS:
        o0, lr0, st0, tot0, table = X.pick(v)
        for (o, lr, st), tot in table:
            if tot0 - tot > GAP:
                continue
            cfg = X.cfg_of(v, i, j)
            if (cfg, o, lr, st) in have:
                log(f'neartie {cfg} {o} {lr} {st} ({tot}, gap {tot0 - tot}): already run')
                continue
            metas = [X.meta('neartie', v, i, j, stage='final', opt=o, lr=lr, seed=s, tuning_val_count=tot,
                            gap_to_pick=tot0 - tot, pick=[o0, lr0, st0]) for s in LB.FINAL]
            mods = [E.make_loop(v, i, j, 3 + X.C0, s, d_in) for s in LB.FINAL]
            t0 = time.time()
            X.run_stack(rec, metas, mods, [o] * len(mods), [lr] * len(mods), data, st, [st], read_test=True)
            log(f'neartie {cfg} {o} {lr} {st} ({tot}, gap {tot0 - tot}) done in {time.time() - t0:.0f}s')


def decode(Xin):
    n = E.N
    pi = Xin[:, :n * n].view(-1, n, n).argmax(-1)
    s = Xin[:, n * n:n * n + n].argmax(-1)
    return pi, s


def walk(pi, s, TT):
    out, cur = [], s.clone()
    ar = torch.arange(len(s))
    for _ in range(TT):
        cur = pi[ar, cur]
        out.append(cur.clone())
    return out          # out[t - 1] = pi^t(s)


@torch.no_grad()
def hops():
    name = 't4cd_hops'
    rec = T.Recorder(name, CODE)
    data = X.Data()
    d_in = data(0)['P']['d_in']
    done = {(r['protocol'], r['cfg'], r['seed']) for r in LB.read(name) if 'error' not in r}
    rows = [r for r in LB.read('t4cd_extrap') if r['protocol'] in ('final', 'shared', 'check-t3') and 'error' not in r]
    for r in rows:
        key = (r['protocol'], r['cfg'], r['seed'])
        if key in done:
            continue
        s = r['seed']
        m = E.make_loop(r['variant'], r['i'], r['j'], 3 + X.C0, s, d_in)
        m.load_state_dict(torch.load(os.path.join(X.NETS, r['net_file']), weights_only=True))
        m.eval()
        out = dict(item='t4c-hops', protocol=r['protocol'], cfg=r['cfg'], variant=r['variant'], i=r['i'], j=r['j'],
                   opt=r['opt'], lr=r['lr'], steps=r['steps'], seed=s, net_file=r['net_file'], Tmax=TMAX)
        ok = True
        for K in X.TEST_KS:
            Xin, y = data(s)['test'][K]
            pi, st = decode(Xin)
            w = walk(pi, st, TMAX)
            assert torch.equal(w[K - 1], y), (s, K)          # decoded labels equal the stored labels
            agree, base, acc = [], [], []
            for TT in range(1, TMAX + 1):
                pred = m(Xin, T=TT).argmax(-1)
                agree.append(float((pred == w[TT - 1]).float().mean()))
                base.append(float((w[TT - 1] == y).float().mean()))
                acc.append(float((pred == y).float().mean()))
            ref = S.score(E.AtT(m, K + X.C0), Xin, y, E.N, S.majority_rate(y))[0]
            ok &= (ref == r[f'test_K{K}'])
            out[f'agree_K{K}'] = agree
            out[f'base_K{K}'] = base
            out[f'acc_K{K}'] = acc
        out['reload_check'] = bool(ok)
        rec.write(**out)
        log(f"hops {r['protocol']} {r['cfg']} s{s}: reload check {'ok' if ok else 'FAILED'}")


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    if argv[1] == 'neartie':
        neartie()
    elif argv[1] == 'hops':
        hops()
    else:
        raise SystemExit('mode: neartie | hops')
    log('done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
