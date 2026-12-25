"""Diagnosis of L509.*: the replicator's primary reading R1 (places of all old sets of a kind pooled) but with the
source's own redraw (2 photos per truck place in 55 map cells; up to 3 photos per group, 29 groups levelled) and
the source's verdict functions (x6_odds.redraw, x6_odds.end, imported unchanged). Shows whether pooling alone
decides the replicator's 0 / .99. tau .020 and .025, FIORD on foot.
usage: python -I run_pooled_q23.py <N> <out.json>"""
import gzip
import json
import os
import sys

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../../code'))
sys.path.insert(0, CODE)
import numpy as np  # noqa: E402
import x6_odds  # noqa: E402


def main(argc: int, *argv: str) -> int:
    N, out = int(argv[1]), argv[2]
    Z = json.load(gzip.open(x6_odds.ERRORS, 'rt'))['sets']
    taus = [dict(trucks=dict(tau_total=t, tau_place=t), foot=dict(tau_total=t, tau_place=t)) for t in (.020, .025)]

    def pooled(S):
        e = np.hstack([np.array(Z[s]['e']) for s in S]); off = np.cumsum([0]+[np.array(Z[s]['place']).max()+1 for s in S])
        return e, np.hstack([np.array(Z[s]['place'])+o for s, o in zip(S, off)])
    kinds = {'trucks': (x6_odds.ROAD, x6_odds.CELLS, 0, 2), 'foot': (x6_odds.WALK+('FIORD',), [1]*104, 29, 3)}
    R = {}
    for k, (S, units, quarter, q) in kinds.items():
        e, p = pooled(S); D = np.repeat(np.arange(len(units)), units); O = []
        for r in range(N):
            g = np.random.default_rng([x6_odds.SEED, r, 99]); X = x6_odds.redraw(g, e, p, len(D), q); small = np.zeros(len(D), bool)
            small[g.choice(len(D), quarter, replace=False)] = True; O.append([x6_odds.end(X, D, small if quarter else None, t[k]) for t in taus])
        O = np.array(O); R[k] = dict(holds=[float(((O[:, i, 0] == 0) & (O[:, i, 1] == 0)).mean()) for i in range(2)], refuted=[float((O[:, i, 1] == 1).mean()) for i in range(2)])
        print(k, R[k], flush=True)
    res = {t: dict(both_hold=R['trucks']['holds'][i]*R['foot']['holds'][i], refuted_somewhere=1-(1-R['trucks']['refuted'][i])*(1-R['foot']['refuted'][i])) for i, t in enumerate(('0.020', '0.025'))}
    print(res, flush=True); json.dump(dict(N=N, per_kind=R, combined=res, note='kinds independent; product as in x6_odds.py'), open(out, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
