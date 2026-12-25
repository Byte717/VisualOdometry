"""Reviewer sensitivity checks (read-only): bootstrap-seed dependence of marginal verdicts; neighbouring baselines."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'code'))
import common as C
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_e2 import cells, verdict


def main(argc, *argv):
    _, cs = cells()
    cases = [(('global', 'cap'), 'stack', 'plain@5'), (('global', 'mid'), 'region', 'plain@10'),
             (('planted', 'mid'), 'region', 'plain@10'), (('digits2', 'mid'), 'rec3_avg', 'plain@9'),
             (('digits2', 'cap'), 'stack', 'plain@3'), (('global', 'cap'), 'region', 'region_shuf')]
    for key, a, b in cases:
        ps = cs[key]['ps']
        d = [100 * (ps[a][s]['test_acc'] - ps[b][s]['test_acc']) for s in sorted(ps[a])]
        vs = [verdict(C.paired_ci(d, seed=k)) for k in range(200)]
        los = [C.paired_ci(d, seed=k)['lo'] for k in range(200)]
        his = [C.paired_ci(d, seed=k)['hi'] for k in range(200)]
        print(key, a, '-', b, 'per-seed', [round(x, 2) for x in d])
        print('   bootstrap seeds 0-199 verdicts:', {v: vs.count(v) for v in set(vs)},
              f'lo range [{min(los):+.2f},{max(los):+.2f}] hi range [{min(his):+.2f},{max(his):+.2f}]')
    for key in (('planted', 'mid'), ('global', 'mid')):
        ps = cs[key]['ps']
        for a in ('region', 'stack', 'rec3_avg'):
            for b in ('plain@8', 'plain@9', 'plain@10', 'plain@11'):
                d = [100 * (ps[a][s]['test_acc'] - ps[b][s]['test_acc']) for s in sorted(ps[a])]
                ci = C.paired_ci(d)
                print(key, f'{a:9s} - {b:9s} {ci["mean"]:+.2f} [{ci["lo"]:+.2f},{ci["hi"]:+.2f}] {verdict(ci)}  (lr {list(ps[b].values())[0]["lr"]}, params {list(ps[b].values())[0]["params"]})')
    # untied3 / mlp3 vs plain_eq1
    for key, c in cs.items():
        ps, roles, var = c['ps'], c['plan']['roles'], c['done']['variant']
        b = f'plain@{roles["plain_eq1"]}'
        for a in (var['untied3'], 'mlp3'):
            d = [100 * (ps[a][s]['test_acc'] - ps[b][s]['test_acc']) for s in sorted(ps[a])]
            ci = C.paired_ci(d)
            print(key, f'{a} - {b}: {ci["mean"]:+.2f} [{ci["lo"]:+.2f},{ci["hi"]:+.2f}]')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
