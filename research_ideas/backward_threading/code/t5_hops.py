"""T5 post-hoc diagnostic (decided AFTER seeing the first T5 results; not pre-registered; labelled as such).

Question: how many hops does a trained T5 loop compute? For each saved T5 net (protocols multiT, randT,
scalarK-multiT, scalarK-randT; results/t5_nets/) and each test set K = 1..8, at T = K and T = K + 4 passes:
the share of predictions equal to pi^h(s) for h = 1..12 (decoded from the input). Because pi^h(s) can equal
pi^h'(s) for h != h' (cycles), the shares for different h overlap; 'excl' is the share whose prediction equals
pi^h(s) for exactly one h in 1..12 and that h (histogram). Also the same at T = K with the one-hot K bit set to
the K = 3 bit (the largest trained K), as a test of 'the net stops after the K it reads'.
Built-in check: each reloaded net reproduces its recorded test accuracy at (K, T = K) exactly.
Usage (from code/): t5_hops.py      Rows: results/t5_hops.jsonl (one per (net, K, T, input)).
"""
import os

import numpy as np
import torch

import tcommon as T
from tcommon import C
import t3_stack as S
import t3_extrap as E
import t4cd_lib as LB
import t4cd_extra as XH
import t5_run as R

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = R.CODE + [os.path.abspath(__file__)]
HMAX = 12
log = E.log


@torch.no_grad()
def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = T.Recorder('t5_hops', CODE)
    data = R.X4.Data()
    done = {(r['protocol'], r['cfg'], r['seed']) for r in LB.read('t5_hops') if 'error' not in r}
    runs = [r for name in ('t5_multiT', 't5_randT') for r in LB.read(name) if r.get('kind') == 'run'
            and 'error' not in r]
    evals = {}
    for name in ('t5_multiT', 't5_randT'):
        for r in LB.read(name):
            if r.get('kind') == 'eval':
                evals[(r['protocol'], r['cfg'], r['seed'], r['K'], r['T'])] = r['test_acc']
    n_ok = 0
    for r in runs:
        key = (r['protocol'], r['cfg'], r['seed'])
        if key in done:
            continue
        scalar = r['input'] == 'onehot+scalarK'
        m = E.make_loop(r['variant'], r['i'], r['j'], 3, r['seed'], r['d_in'])
        m.load_state_dict(torch.load(os.path.join(R.NETS, r['net_file']), weights_only=True))
        m.eval()
        ok = True
        for K in R.TEST_KS:
            Xt, yt = data(r['seed'])['test'][K]
            pi, s0 = XH.decode(Xt)
            walk = torch.stack(XH.walk(pi, s0, HMAX))          # (HMAX, n): walk[h - 1] = pi^h(s)
            Xi = R.xform(Xt, K, scalar)
            ref = S.score(E.AtT(m, K), Xi, yt, E.N, S.majority_rate(yt))[0]
            ok &= ref == evals[(r['protocol'], r['cfg'], r['seed'], K, K)]
            variants = [('normal', K, Xi), ('normal', K + R.E_MAX, Xi)]
            if K > 3:
                X3 = Xi.clone()
                X3[:, R.KBIT] = 0.0
                X3[:, R.KBIT.start + 2] = 1.0       # one-hot of K - 1 = 2, i.e. K = 3 (scalar, if any, unchanged)
                variants.append(('Kbit_set_to_3', K, X3))
            for inp, TT, Xin in variants:
                pred = m(Xin, T=TT).argmax(-1)
                match = (walk == pred.unsqueeze(0))                  # (HMAX, n)
                share = match.float().mean(1).tolist()
                n_match = match.sum(0)
                uniq = n_match == 1
                h_uniq = match.float().argmax(0) + 1
                hist = [float(((h_uniq == h) & uniq).float().mean()) for h in range(1, HMAX + 1)]
                rec.write(item='t5-hops', protocol=r['protocol'], cfg=r['cfg'], variant=r['variant'],
                          input=r['input'], seed=r['seed'], net_file=r['net_file'], K=K, T=TT, probe=inp,
                          share_pi_h=share, excl_share=float(uniq.float().mean()), excl_hist=hist,
                          none_share=float((n_match == 0).float().mean()),
                          acc=float((pred == yt).float().mean()))
        rec.write(item='t5-hops', kind='reload', protocol=r['protocol'], cfg=r['cfg'], seed=r['seed'],
                  reload_check=bool(ok))
        n_ok += ok
        log(f"hops {r['protocol']} {r['cfg']} s{r['seed']}: reload check {'ok' if ok else 'FAILED'}")
    log(f'done; reload checks ok {n_ok} of {len([r for r in runs if (r["protocol"], r["cfg"], r["seed"]) not in done])}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
