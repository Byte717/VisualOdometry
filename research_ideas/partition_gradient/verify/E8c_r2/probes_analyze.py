"""E8c review round 2: summarise the confound probes and checks of rerun_indep.jsonl (exploratory, mine).

Per (task, decay), non-collapsed nets (collapse flags from the builder's records, train accuracy < chance + 0.05):
per net the mean over hidden layers 1-4, then the mean over nets; d = c(W0) - c(W0') paired over seeds with
common.paired_ci and the SPEC's marks (REAL mean >= 0.5 and CI lower > 0; ARTIFACT CI upper < 0.2; else UNCLEAR).

Run from this folder: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python probes_analyze.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PG = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PG, 'code'))
import common as C  # noqa: E402

TASKS = ['digits10', 'planted', 'global']
DEC = ['wd0', 'wd0.001', 'wd0.01', 'wd0.03']
HID = (1, 2, 3, 4)


def mark(ci):
    if ci['mean'] >= 0.5 and ci['lo'] > 0:
        return 'REAL'
    if ci['hi'] < 0.2:
        return 'ARTIFACT'
    return 'UNCLEAR'


def fmt(ci):
    return f"{ci['mean']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}] {ci['wins']}/{ci['n']} {mark(ci)}"


def main(argc: int, *argv: str) -> int:
    rows = [json.loads(l) for l in open(os.path.join(HERE, 'rerun_indep.jsonl')) if l.strip()]
    coll = {}
    for name in ('e8c_nets_a', 'e8c_nets_b'):
        for l in open(os.path.join(PG, 'results', name + '.jsonl')):
            r = json.loads(l)
            if r['kind'] == 'net':
                coll[(r['task'], r['decay_id'], r['seed'])] = r['collapsed']
    nets = {(r['task'], r['decay_id'], r['seed']): r for r in rows if r['kind'] == 'net'}
    pr = {}
    for r in rows:
        if r['kind'] == 'probe':
            pr[(r['task'], r['decay_id'], r['seed'], r['layer'])] = r
    print('nets', len(nets), 'errors', sum('error' in r for r in nets.values()), 'probe rows', len(pr))

    # ---- checks
    ag = [r['chk_autograd_rel'] for r in nets.values()]
    fd = [r['chk_fd_rel'] for r in nets.values() if r['chk_fd_n']]
    print(f'per-example gradient d_i h_i^T vs autograd of the float64 single-example loss (layer 2, 3 examples per '
          f'net): max relative {max(ag):.2e} over {len(ag)} nets')
    print(f'central finite differences (eps 1e-6, 3 largest entries x 3 examples): {sum(r["chk_fd_n"] for r in nets.values())} '
          f'done, max relative {max(fd):.2e}')
    print('c_TF label draws: share of drawn labels equal to the true label vs mean p(true label), non-collapsed:')
    dev = [abs(r['tf_draw_agree'] - r['mean_p_true']) for k, r in nets.items() if not coll[k]]
    print(f'  max |agree - mean p_true| {max(dev):.4f} over {len(dev)} nets (binomial sd at n = 8 N is about 0.003)')
    for t in TASKS:
        x = [(round(nets[(t, 'wd0', s)]['tf_draw_agree'], 4), round(nets[(t, 'wd0', s)]['mean_p_true'], 4))
             for s in range(3)]
        print(f'  {t} wd0 seeds 0-2 (agree, mean p_true): {x}')

    def per_net(t, d, s, key):
        v = [pr[(t, d, s, l)].get(key) for l in HID]
        if any(x is None for x in v):
            return None
        return float(np.mean(v))

    def cellv(t, d, k0, k1=None):
        a, b, ds = [], [], []
        for s in range(10):
            if (t, d, s) not in nets or coll[(t, d, s)]:
                continue
            x = per_net(t, d, s, k0)
            y = per_net(t, d, s, k1) if k1 else 0.0
            if x is None or y is None:
                continue
            a.append(x); b.append(y); ds.append(x - y)
        if not ds:
            return None
        return np.mean(a), np.mean(b), C.paired_ci(ds), np.std(a, ddof=1) if len(a) > 1 else float('nan')

    print('\n== P1 metric concentration (HE12 metric: traj30, delta 0.01). Pairs (i, j) of eigenvectors of S_g\', S_h\' '
          'sorted by the metric weight mu_i lam_j alone (not by W0). share = share of den(W0) in the top K pairs; '
          'c_top / c_rest = c restricted to the top K pairs / to the other 4096 - K pairs. Mean over non-collapsed nets '
          'of the layers 1-4 mean.')
    for t in TASKS:
        for d in DEC:
            if cellv(t, d, 'P1_W0_c_all') is None:
                continue
            parts = []
            for K in (1, 4, 16, 64, 256):
                sh = cellv(t, d, f'P1_W0_share_top{K}')
                cr = cellv(t, d, f'P1_W0_c_rest{K}', f'P1_W0null_c_rest{K}')
                ct = cellv(t, d, f'P1_W0_c_top{K}')
                parts.append(f'K={K}: share {sh[0]:.2f} c_top {ct[0]:+.2f} c_rest {cr[0]:+.2f} (null {cr[1]:+.2f}, '
                             f'd {cr[2]["mean"]:+.2f} {mark(cr[2])})' if cr else f'K={K}: undefined')
            ne = cellv(t, d, 'P1_W0_neff_pairs', 'P1_W0null_neff_pairs')
            print(f'  {t} {d}: c_all {cellv(t, d, "P1_W0_c_all")[0]:+.3f}; effective number of pairs in den(W0) '
                  f'{ne[0]:.1f} (W0\': {ne[1]:.1f})')
            for p in parts:
                print('     ', p)

    print('\n== P2 mean-activation direction and P3 bias in the metric (traj30, delta 0.01): c(W0), c(W0\'), d')
    for t in TASKS:
        for d in DEC:
            base = cellv(t, d, 'P1_W0_c_all', 'P1_W0null_c_all')
            if base is None:
                continue
            out = [f'base {base[0]:+.3f} d {fmt(base[2])}']
            for k in ('P2_{}_c_hcentred', 'P2_{}_c_bothcentred', 'P2_{}_c_meanonly', 'P3_{}_c_bias'):
                v = cellv(t, d, k.format('W0'), k.format('W0null'))
                out.append(f'{k[3:].format("")[1:]}: {v[0]:+.3f} / {v[1]:+.3f}, d {fmt(v[2])}' if v else
                           f'{k}: undefined')
            print(f'  {t} {d}:')
            for o in out:
                print('     ', o)

    print('\n== P4 c_EF without the heaviest examples (ranked by (d_i^T W0 h_i)^2): c(W0), c(W0\'), d; effective '
          'number of examples in den(W0)')
    for t in TASKS:
        for d in DEC:
            if cellv(t, d, 'P4_W0_ef_drop0') is None:
                continue
            out = []
            for f in ('0', '0.01', '0.1'):
                v = cellv(t, d, f'P4_W0_ef_drop{f}', f'P4_W0null_ef_drop{f}')
                out.append(f'drop {f}: {v[0]:+.3f} / {v[1]:+.3f} d {fmt(v[2])}')
            ne = cellv(t, d, 'P4_W0_neff_examples')
            n_ex = {'digits10': None}.get(t)
            print(f'  {t} {d}: n_eff {ne[0]:.0f} | ' + ' | '.join(out))

    print('\n== P5 metric cosines (HE12 metric): cos_M(W, W0), cos_M(W, W0\'), and |W|_M / |W0|_M; c(W0) = cos x ratio')
    for t in TASKS:
        for d in DEC:
            v = cellv(t, d, 'P5_W0_cos', 'P5_W0null_cos')
            if v is None:
                continue
            nr = cellv(t, d, 'P5_W0_normratio')
            print(f'  {t} {d}: cos(W, W0) {v[0]:+.3f} (between-net sd {v[3]:.3f}), cos(W, W0\') {v[1]:+.3f}, '
                  f'paired d {fmt(v[2])}; |W|_M/|W0|_M {nr[0]:.3f}')
    print('EXIT 0')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
