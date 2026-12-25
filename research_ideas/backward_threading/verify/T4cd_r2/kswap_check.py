"""Review T4cd round 2: independent rerun of the repair's K-input check (t4cd_r1.py kswap) on saved nets.

My own code: load the saved final net (state_dict, weights only), build the K-hop test sets with my own generator
calls (same seed rule 80,000 + 100 s + K, via tcommon.pointer_task), set the one-hot K block to another value K' (or
zero) and compare predictions. Seeds 0 and 9 of each variant (picked recipes) and of the shared-recipe nets.
Rows: verify/T4cd_r2/kswap_check.jsonl; compared with results/t4cd_r1_kswap.jsonl at the end (exact float equality).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402

import torch  # noqa: E402
import tcommon as T  # noqa: E402
from tcommon import C  # noqa: E402

N, KMAX = 6, 8
KB = N * N + N          # first column of the one-hot K block


def make_net(v, s):
    base = C.MLP(N * N + N + KMAX, [64] * 5, N, seed=s)
    return T.Looped(base, 2, 3, 3, v, path_init='zero', alpha0=1.0 if v == 'add' else None, seed=s)


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    rec = V.VRec('kswap_check', [os.path.abspath(__file__), os.path.join(HERE, 'vrec.py')])
    ref = {(r['protocol'], r['variant'], r['seed']): r for r in V.builder('t4cd_r1_kswap')}
    rows = [r for r in V.builder('t4cd_extrap') if r['protocol'] in ('final', 'shared') and r['seed'] in (0, 9)]
    n_eq = n_all = 0
    for r in rows:
        s, v = r['seed'], r['variant']
        m = make_net(v, s)
        m.load_state_dict(torch.load(os.path.join(V.RES, 't4cd_nets', r['net_file']), weights_only=True))
        m.eval()
        P = T.pointer_task(n=N, K=1, seed=s, with_K=True, Kmax=KMAX)
        out = dict(protocol=r['protocol'], variant=v, seed=s, net_file=r['net_file'])
        with torch.no_grad():
            for K in range(1, 9):
                Xin, y = P['make'](5000, torch.Generator().manual_seed(80_000 + 100 * s + K), K)
                assert int(Xin[:, KB + K - 1].sum()) == len(y)          # the K bit is where I expect it
                pred = m(Xin, T=K).argmax(-1)
                out[f'acc_K{K}'] = float((pred == y).float().mean())
                for Kp in (1, 2, 3):
                    if Kp == K:
                        continue
                    X2 = Xin.clone(); X2[:, KB:] = 0.0; X2[:, KB + Kp - 1] = 1.0
                    p2 = m(X2, T=K).argmax(-1)
                    out[f'same_K{K}_as{Kp}'] = float((p2 == pred).float().mean())
                    out[f'acc_K{K}_as{Kp}'] = float((p2 == y).float().mean())
                X0 = Xin.clone(); X0[:, KB:] = 0.0
                out[f'acc_K{K}_zero'] = float((m(X0, T=K).argmax(-1) == y).float().mean())
        rec.write(**out)
        b = ref[(r['protocol'], v, s)]
        keys = [k for k in out if k.startswith(('acc_', 'same_'))]
        eq = sum(out[k] == b[k] for k in keys)
        rec_acc = all(abs(out[f'acc_K{K}'] - r[f'test_K{K}']) < 1e-12 for K in range(1, 9))
        n_eq += eq; n_all += len(keys)
        print(f"{r['protocol']} {v} s{s}: {eq} of {len(keys)} fields equal to the builder's kswap row; "
              f"acc(K, K) equals the recorded test_K: {rec_acc}", flush=True)
    print(f'TOTAL fields equal {n_eq} of {n_all}')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
