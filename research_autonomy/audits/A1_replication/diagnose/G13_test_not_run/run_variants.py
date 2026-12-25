"""Diagnosis of L509.*: which of the source's unstated choices moves the odds. Uses x6_odds.runs() of code/x6_odds.py
unchanged (imported only), but with other 'kinds' (places per draw unit, quarter-size groups, photos per place):
  V1  photos per place = all (the replicator's place value), map cells and levelling kept
  V2  photos per place = all, no map cells (75 single places), no levelling: the replicator's R2 in the source's code
  V3  photos per place = 2 / 3 as in the source, no map cells, no levelling
FIORD on foot, no place lost, tau .020 and .025, first N runs per exposed set (seeds as in x6_odds.py).
usage: python -I run_variants.py <N> <out.json>"""
import json
import os
import sys

CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../../code'))
sys.path.insert(0, CODE)
import numpy as np  # noqa: E402
import x6_odds  # noqa: E402

ALL = 10**6
VARIANTS = {'V1_allphotos_cells_level': {'trucks': (x6_odds.CELLS, 0, ALL), 'foot': ([1]*104, 29, ALL)},
            'V2_allphotos_nocells_nolevel': {'trucks': ([1]*75, 0, ALL), 'foot': ([1]*104, 0, ALL)},
            'V3_q23_nocells_nolevel': {'trucks': ([1]*75, 0, 2), 'foot': ([1]*104, 0, 3)}}


def main(argc: int, *argv: str) -> int:
    N, out = int(argv[1]), argv[2]
    taus = [dict(trucks=dict(tau_total=t, tau_place=t), foot=dict(tau_total=t, tau_place=t)) for t in (.020, .025)]
    sets = [('trucks', s) for s in x6_odds.ROAD]+[('foot', s) for s in x6_odds.WALK+('FIORD',)]
    res = {}
    for name, kinds in VARIANTS.items():
        R = {}
        for k, s in sets:
            O = np.array(x6_odds.runs((k, s, range(N)), taus, kinds))
            R[s] = dict(kind=k, holds=[float(((O[:, i, 0] == 0) & (O[:, i, 1] == 0)).mean()) for i in range(2)], refuted=[float((O[:, i, 1] == 1).mean()) for i in range(2)])
        comb = {}
        for i, t in enumerate(('0.020', '0.025')):
            P = {k: float(np.mean([R[s]['holds'][i] for kk, s in sets if kk == k])) for k in ('trucks', 'foot')}
            Q = {k: float(np.mean([R[s]['refuted'][i] for kk, s in sets if kk == k])) for k in ('trucks', 'foot')}
            comb[t] = dict(P_trucks=P['trucks'], P_foot=P['foot'], both_hold=P['trucks']*P['foot'], refuted_somewhere=1-(1-Q['trucks'])*(1-Q['foot']))
        res[name] = dict(per_set=R, combined=comb)
        print(name, json.dumps(comb), flush=True)
        print('   per set .020 holds/refuted:', ', '.join(f"{s} {R[s]['holds'][0]:.2f}/{R[s]['refuted'][0]:.2f}" for _, s in sets), flush=True)
    json.dump(dict(N=N, variants=res), open(out, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
