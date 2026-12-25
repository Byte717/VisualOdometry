"""Review T4ab round 1 (extra check, not in the SPEC): T1-style bases for fresh seeds 10-19, so that T4a's
HT9-HT11 can be checked on seeds that played no part in T1-T4.

Base for seed s (as t1_base.py documents it): init seed s, data C.TASKS[task](s), minibatch stream
C.Batches(n, 64, s), SGD momentum 0.9 via t1_lib.train, at the T1 pick recipe of (arch, task).
Step 1 (trainer check): retrain the final-seed bases s = 0, 1 of every (arch, task) and require bit-equal weights
with results/t1_nets/ (read only). Step 2: train seeds 10-19 into verify/T4ab_r1/nets/ (git-ignored size, ~3 MB).

Usage (from this folder): fresh_bases.py <worker> <n_workers>
"""
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'code'))
import t1_lib as L1   # noqa: E402  (read only)

NETS = os.path.join(HERE, 'nets')
ARCHS = ['mlp64', 'res64']
TASKS = ['planted', 'global', 'digits2', 'digits10']


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(1)
    w, n = int(argv[1]), int(argv[2])
    os.makedirs(NETS, exist_ok=True)
    rec = L1.base_recipes()
    items = [('check', a, t, s) for a in ARCHS for t in TASKS for s in (0, 1)]
    items += [('fresh', a, t, s) for a in ARCHS for t in TASKS for s in range(10, 20)]
    fo = open(os.path.join(HERE, f'fresh_bases_w{w}.jsonl'), 'a', buffering=1)
    n_ok = n_chk = 0
    for k, (kind, arch, task, s) in enumerate(items):
        if k % n != w:
            continue
        lr, st = rec[(arch, task)]
        out = os.path.join(NETS, f'{arch}_{task}_s{s}_lr{lr}_st{st}.pt')
        if kind == 'fresh' and os.path.exists(out):
            continue
        t0 = time.time()
        D = L1.data(task, s)
        m = L1.make_base(arch, D, s)
        res = L1.train(m, D, s, st, lr)
        va, fva = L1.evaluate(m, D['Xva'], D['yva'], D['n_out'])
        te, fte = L1.evaluate(m, D['Xte'], D['yte'], D['n_out'])
        row = dict(kind=kind, arch=arch, task=task, seed=s, lr=lr, steps=st, val=va, test=te, diverged=res['diverged'],
                   seconds=round(time.time() - t0, 2))
        if kind == 'check':
            sd = torch.load(L1.base_file(arch, task, s, lr, st), weights_only=True)
            mine = m.state_dict()
            row['bit_equal_t1_net'] = bool(all(torch.equal(sd[q], mine[q]) for q in sd))
            n_chk += 1
            n_ok += int(row['bit_equal_t1_net'])
        else:
            torch.save(m.state_dict(), out)
        fo.write(json.dumps(row) + '\n')
        print(kind, arch, task, s, row.get('bit_equal_t1_net', ''), round(va, 4), row['seconds'], flush=True)
    fo.close()
    print(f'EXIT fresh_bases {w} 0 (checks equal {n_ok}/{n_chk})', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
