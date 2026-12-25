"""Diagnosis of L509.1/.3/.4/.6/.7/.9/.10: rerun the source's own simulation (code/x6_odds.py, runs()) for the
first N runs per exposed set at tau .020 and .025, FIORD on foot, no place lost (built-in counts 75/55, 104/29).
The per-run seeds of x6_odds.py are [SEED, r, set], so runs 0..N-1 here are exactly the first N of the 1000 runs
behind ruler_check/ODDS.md. Nothing in code/ is changed; the module is only imported.
usage: python -I run_source_odds.py <N> <out.json>"""
import json
import os
import sys
import time

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../../code'))
sys.path.insert(0, CODE)
import numpy as np  # noqa: E402
import x6_odds  # noqa: E402


def main(argc: int, *argv: str) -> int:
    N, out = int(argv[1]), argv[2]
    taus = [dict(trucks=dict(tau_total=t, tau_place=t), foot=dict(tau_total=t, tau_place=t)) for t in (.020, .025)]
    kinds = {'trucks': (x6_odds.CELLS, 0, 2), 'foot': ([1]*104, 29, 3)}
    sets = [('trucks', s) for s in x6_odds.ROAD]+[('foot', s) for s in x6_odds.WALK+('FIORD',)]
    R = {}
    for k, s in sets:
        t0 = time.time(); O = np.array(x6_odds.runs((k, s, range(N)), taus, kinds))      # runs x taus x (row, refuted)
        R[s] = dict(kind=k, holds=[float(((O[:, i, 0] == 0) & (O[:, i, 1] == 0)).mean()) for i in range(2)], refuted=[float((O[:, i, 1] == 1).mean()) for i in range(2)], secs=time.time()-t0)
        print(s, R[s], flush=True)
    res = {}
    for i, t in enumerate(('0.020', '0.025')):
        P = {k: np.mean([R[s]['holds'][i] for kk, s in sets if kk == k]) for k in ('trucks', 'foot')}
        Q = {k: np.mean([R[s]['refuted'][i] for kk, s in sets if kk == k]) for k in ('trucks', 'foot')}
        res[t] = dict(P_trucks=P['trucks'], P_foot=P['foot'], both_hold=P['trucks']*P['foot'], R_trucks=Q['trucks'], R_foot=Q['foot'], refuted_somewhere=1-(1-Q['trucks'])*(1-Q['foot']))
        print(t, res[t], flush=True)
    json.dump(dict(N=N, per_set=R, combined=res), open(out, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
