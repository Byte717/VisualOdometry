"""L04 check 3: where .0407 comes from. Refit c1_score.shift on the stop rows (v == 0) of the three seeds; list families and places; compare with a place-equal weighting (info only)."""
import collections, os, sys
import numpy as np
RA = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..'))
sys.path.insert(0, RA+'/code')
import c1_score as c1


def main(argc: int, *argv: str) -> int:
    S = c1.rows([f'{RA}/results/r4_C1/runs/b{i}/gate.jsonl' for i in range(3)], lambda r: r['role'] == 'stop'); G = c1.rows([f'{RA}/results/r4_C1/runs/b{i}/gate.jsonl' for i in range(3)], lambda r: r['role'] == 'gate')
    print('stop families and places:', {f: len({r['site'] for r in R}) for f, R in S.items()}, 'total', sum(len({r['site'] for r in R}) for R in S.values()))
    print('stop/gate place overlap per family:', {f: len({r['site'] for r in S[f]} & {r['site'] for r in G.get(f, [])}) for f in S})
    print('shift, families equal: %.6f' % c1.shift(S))
    e = np.array([-r['old'] for R in S.values() for r in R]); site = [(f, r['site']) for f, R in S.items() for r in R]; c = collections.Counter(site); w = np.array([1/c[s] for s in site]); o = np.argsort(e); q = np.cumsum(w[o]); print('shift, 165 places equal: %.6f' % e[o][np.searchsorted(q, q[-1]/2)])
    print('per family:', {f: round(c1.shift({f: R}), 4) for f, R in S.items()})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
