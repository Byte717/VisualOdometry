"""Reviewer T5 round 1: read-only checks on the builder's saved T5 nets (results/t5_nets/, loaded with
weights_only=True; nothing is written outside verify/T5_r1/).

1. reload: each net of seeds 0, 1 (6 primary arms) reproduces its recorded acc(K, K), K = 1..8 (exact);
2. K-bit columns: in every T5 net (100) and every T4c final net (30) the layer-1 weight columns of the one-hot
   K bits for K = 4..8 still equal their init (they never get a gradient), so on unseen K the stopping cue is an
   untrained random input (the mechanism of SPEC_T5's prediction);
3. my own K-bit probe (independent of t5_hops.py): on unseen K = 4..8 at T = K, share of predictions equal to
   pi^3(s) with the K bit set to the K = 3 bit (compare RESULT 4.6);
4. reviewer probe (post hoc, mine): on the TRAINED K = 1..3 test sets at T = K passes, swap the K bit to another
   trained value K' and count predictions equal to pi^K'(s). A net that reads its hop count from the bit follows
   K'; a net that counts passes (T4c) stays at pi^K(s).
Rows: extra_checks.jsonl. Usage (from verify/T5_r1/): extra_checks.py
"""
import os

import numpy as np
import torch

import vrec as V
import t3_extrap as E
import t4cd_extrap as X4
import t5_run as R

HERE = V.HERE
CODE = [os.path.abspath(__file__), os.path.join(HERE, 'vrec.py')] + R.CODE
SEEDS = list(range(10))


def walk(Xin, H):
    pi = Xin[:, :36].view(-1, 6, 6).argmax(-1)
    s = Xin[:, 36:42].argmax(-1)
    cur, out = s.clone(), []
    ar = torch.arange(len(s))
    for _ in range(H):
        cur = pi[ar, cur]
        out.append(cur.clone())
    return torch.stack(out)       # out[h - 1] = pi^h(s)


def setbit(X, K):
    X2 = X.clone()
    X2[:, 42:50] = 0.0
    X2[:, 42 + K - 1] = 1.0
    return X2


@torch.no_grad()
def main(argc: int, *argv: str) -> int:
    R.C.setup(1)
    rec = V.VRec('extra_checks', CODE)
    data = X4.Data()
    evals = {}
    runs = []
    for n in ('t5_multiT', 't5_randT'):
        for r in V.builder(n):
            if r.get('kind') == 'eval':
                evals[(r['protocol'], r['variant'], r['seed'], r['K'], r['T'])] = r['test_acc']
            elif r.get('kind') == 'run':
                runs.append(r)
    hops = {}
    for r in V.builder('t5_hops'):
        if r.get('probe') == 'Kbit_set_to_3':
            hops[(r['protocol'], r['variant'], r['seed'], r['K'])] = r['share_pi_h'][2]
    n_reload = n_reload_ok = 0
    n_cols = n_cols_ok = 0
    probe3 = {}
    swap = {}
    for r in runs:
        pr, v, s = r['protocol'], r['variant'], r['seed']
        scalar = r['input'] == 'onehot+scalarK'
        m = E.make_loop(v, 2, 3, 3, s, r['d_in'])
        init_w = m.base.layers[0].weight.detach().clone()
        m.load_state_dict(torch.load(os.path.join(R.NETS, r['net_file']), weights_only=True))
        m.eval()
        cols_ok = torch.equal(m.base.layers[0].weight[:, 45:50], init_w[:, 45:50])
        moved_trained = float((m.base.layers[0].weight[:, 42:45] - init_w[:, 42:45]).abs().max())
        n_cols += 1
        n_cols_ok += cols_ok
        rec.write(check='Kbit columns K 4-8 at init', protocol=pr, variant=v, seed=s, equal=bool(cols_ok),
                  max_move_trained_K_cols=moved_trained)
        if pr not in ('multiT', 'randT'):
            continue
        for K in range(1, 9):
            Xt, yt = data(s)['test'][K]
            w = walk(Xt, 12)
            if s in (0, 1):
                a = float((m(Xt, T=K).argmax(-1) == yt).float().mean())
                n_reload += 1
                n_reload_ok += a == evals[(pr, v, s, K, K)]
            if K >= 4:
                p = m(setbit(Xt, 3), T=K).argmax(-1)
                sh = float((p == w[2]).float().mean())
                probe3.setdefault((pr, v), []).append(sh)
                rec.write(check='Kbit set to 3, unseen K', protocol=pr, variant=v, seed=s, K=K, share_pi3=sh,
                          builder=hops[(pr, v, s, K)], equal=sh == hops[(pr, v, s, K)])
            else:
                for K2 in (1, 2, 3):
                    p = m(setbit(Xt, K2), T=K).argmax(-1)
                    swap.setdefault((pr, v, K2 == K), []).append(float((p == w[K2 - 1]).float().mean()))
    # T4c nets: columns and swap probe
    for v in ('add', 'lin', 'mlp'):
        for s in SEEDS:
            m = E.make_loop(v, 2, 3, 3, s, 50)
            init_w = m.base.layers[0].weight.detach().clone()
            m.load_state_dict(torch.load(os.path.join(X4.NETS, f't4c_final_{v}_23_s{s}.pt'), weights_only=True))
            m.eval()
            cols_ok = torch.equal(m.base.layers[0].weight[:, 45:50], init_w[:, 45:50])
            n_cols += 1
            n_cols_ok += cols_ok
            for K in (1, 2, 3):
                Xt, yt = data(s)['test'][K]
                w = walk(Xt, 12)
                for K2 in (1, 2, 3):
                    p = m(setbit(Xt, K2), T=K).argmax(-1)
                    swap.setdefault(('T4c', v, K2 == K), []).append(float((p == w[K2 - 1]).float().mean()))
    print(f'1. reload: {n_reload_ok} of {n_reload} (net, K) acc(K, K) equal to the recorded rows (seeds 0, 1)')
    print(f'2. K-bit columns K 4-8 at init: {n_cols_ok} of {n_cols} nets (100 T5 + 30 T4c)')
    print('3. K bit set to 3 on unseen K 4-8, T = K: share = pi^3(s), % (mean over K 4-8 and seeds); equal to t5_hops rows:')
    nb = [r for r in V.mine('extra_checks') if r.get('check') == 'Kbit set to 3, unseen K']
    print(f'   rows equal to the builder: {sum(r["equal"] for r in nb)} of {len(nb)}')
    for k, vals in sorted(probe3.items()):
        print(f'   {k[1]} {k[0]}: {100 * np.mean(vals):.1f}')
    print('4. trained K 1-3, T = K passes, K bit swapped to K\' != K: share of predictions = pi^K\'(s) (bit followed);'
          ' K\' = K: share = pi^K(s) (= acc), %')
    for pr in ('T4c', 'multiT', 'randT'):
        for v in ('add', 'lin', 'mlp'):
            a = swap.get((pr, v, False))
            b = swap.get((pr, v, True))
            if a:
                print(f'   {v} {pr}: follows the swapped bit {100 * np.mean(a):.1f}; unswapped acc {100 * np.mean(b):.1f}')
                rec.write(check='K bit swap on trained K', protocol=pr, variant=v, follows_swapped=float(np.mean(a)),
                          unswapped=float(np.mean(b)))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
