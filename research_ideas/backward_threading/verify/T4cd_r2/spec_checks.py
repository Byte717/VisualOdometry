"""Review T4cd round 2: small SPEC checks on the records and code (no training).
- pair (2, 3) in every T4c / T4d loop row (the T3 check uses T3's mlp_12); c = 0; alpha0 = 1 for add only;
- path zero-initialised for lin / mlp (rebuilt modules), alpha = 1 for add at init;
- stage-2 rows hold no test field (T4c) / only test_majority (T4d); repair stage-2 rows likewise;
- val sets K = 1-3 only; test sets K = 1-8 and the seed rule (regenerated here and compared with X.Data);
- U training stream: t3_extrap.batch_fn draws per seed, independent of the stack (same batches in U and stacked).
Usage (from this folder): spec_checks.py -> logs/spec_checks.log
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vrec as V  # noqa: E402
import torch  # noqa: E402
import tcommon as T  # noqa: E402
from tcommon import C  # noqa: E402
import t3_extrap as E  # noqa: E402
import t4cd_extrap as X  # noqa: E402
import t4cd_hard as H  # noqa: E402


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    ext, nt, hard, hx = V.builder('t4cd_extrap'), V.builder('t4cd_extrap_neartie'), V.builder('t4cd_hard'), V.builder('t4cd_hard_extra')
    rc, rd = V.builder('t4cd_r1_c'), V.builder('t4cd_r1_d')
    loops_c = [r for r in ext + nt + rc if r.get('protocol') != 'check-t3']
    print('T4c loop rows with (i, j) != (2, 3):', sum((r['i'], r['j']) != (2, 3) for r in loops_c), 'of', len(loops_c))
    print('T4c rows with c != 0:', sum(r['c'] != 0 for r in ext + nt + rc))
    print('check-t3 rows (i, j):', {(r['i'], r['j'], r['variant']) for r in ext if r['protocol'] == 'check-t3'})
    print('alpha0 by variant (T4c):', {(r['variant'], r['alpha0']) for r in ext + nt + rc})
    lp = [r for r in hard + hx + rd if r.get('arm') == 'hd-loop']
    print('T4d loop rows with (i, j, T) != (2, 3, 6):', sum((r['i'], r['j'], r['T']) != (2, 3, 6) for r in lp), 'of', len(lp))
    print('alpha0 by variant (T4d):', {(r['variant'], r['alpha0']) for r in lp})
    s2c = [r for r in ext + rc if r.get('stage') == 's2']
    print('T4c stage-2 rows with any test field:', sum(any(k.startswith('test') for k in r) for r in s2c), 'of', len(s2c))
    s2d = [r for r in hard + rd if r.get('stage') == 's2']
    print('T4d stage-2 rows with test fields other than test_majority:',
          sum(any(k.startswith('test') and k != 'test_majority' for k in r) for r in s2d), 'of', len(s2d))
    print('T4c val keys K:', sorted({k for r in s2c for k in r if k.startswith('val_K')}))
    for v in ('rep', 'add', 'lin', 'mlp'):
        m = E.make_loop(v, 2, 3, 3, 0, 50)
        z = []
        if v == 'add':
            z.append(f'alpha {float(m.alpha)} trainable {m.alpha.requires_grad}')
        if v == 'lin':
            z.append(f'|F| {float(m.Fp.weight.norm())}')
        if v == 'mlp':
            z.append(f'|G2| {float(m.G2.weight.norm())} |c2| {float(m.G2.bias.norm())} |G1| {float(m.G1.weight.norm()):.3f}')
        mh = H.make_loop(v, 0)
        print(f'init {v}: (i, j) = ({m.i}, {m.j}) T4c; ({mh.i}, {mh.j}, T {mh.T}) T4d; ' + '; '.join(z))
    # data: my own regeneration of the T4c val / test sets for seeds 0 and 101
    D = X.Data()
    for s in (0, 101):
        P = T.pointer_task(n=6, K=1, seed=s, with_K=True, Kmax=8)
        ok = True
        for K in (1, 2, 3):
            a = P['make'](2000, torch.Generator().manual_seed(90_000 + 100 * s + K), K)
            ok &= torch.equal(a[0], D(s)['val'][K][0]) and torch.equal(a[1], D(s)['val'][K][1])
        for K in range(1, 9):
            a = P['make'](5000, torch.Generator().manual_seed(80_000 + 100 * s + K), K)
            ok &= torch.equal(a[0], D(s)['test'][K][0]) and torch.equal(a[1], D(s)['test'][K][1])
            ok &= bool((a[0][:, 42 + K - 1] == 1).all())
        print(f'seed {s}: val K 1-3 and test K 1-8 regenerated equal to t4cd_extrap.Data, K bit correct: {ok}; '
              f'val keys {sorted(D(s)["val"])}, test keys {sorted(D(s)["test"])}')
    # the training stream for seed s does not depend on the other nets in the stack
    b1 = E.batch_fn([100], [0], D)
    b3 = E.batch_fn([100, 101, 102, 100], [0] * 4, D)
    same = all(torch.equal(b1(t)[0][0], b3(t)[0][0]) and torch.equal(b1(t)[2][0], b3(t)[2][3]) for t in range(1, 6))
    print('T4c stream of seed 100 alone equals its stream inside a stack:', same)
    # T4d data seeds
    tk = H.Tasks()
    P = tk(6, 5)
    Q = T.pointer_task(n=8, K=6, seed=5)
    print('T4d task regenerated equal (val, test):', torch.equal(P['Xva'], Q['Xva']) and torch.equal(P['yte'], Q['yte']),
          'sizes', len(P['yva']), len(P['yte']), 'input', P['Xva'].shape[1])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
