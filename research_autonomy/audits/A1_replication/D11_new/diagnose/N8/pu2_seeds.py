"""Diagnosis N8 (M756.14): rerun PU2's own room test (pu2.room_test, PU1 pair_test: p = share of 2,000 permuted eta2 >= observed, no +1),
in memory; nothing written outside this folder. Registered order: one default_rng(1) used for raw MoGe, raw Uni, then (a) MoGe, (a) Uni.
Then (a) MoGe with fresh generators default_rng(s), s = 2..(1+K), to show the permutation spread."""
import json, os, sys
HERE = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/reasonedIdeas/other_directions_checks/place_units/pu2'
sys.path.insert(0, HERE)
import numpy as np
import pu2 as P
L = P.L


def main(argc: int, *argv: str) -> int:
    K = int(argv[1]) if argc > 1 else 200
    idx, lines, t, room = P.load()
    n = P.check_inputs(idx, t, room)
    all_t = sorted(n)
    rng = np.random.default_rng(L.LADDER_SEED)
    reg = {v: {k: P.room_test(idx, y, room, t, w, rng) for k, y in lines.items()} for v, w in (('raw', []), ('a_all_types_centred', all_t))}
    a = reg['a_all_types_centred']
    print('registered sequence: (a) MoGe eta2 %.4f p %.4f (k=%d); (a) Uni eta2 %.4f p %.4f' % (
        a['MoGe line']['eta2'], a['MoGe line']['p'], round(a['MoGe line']['p']*L.N_PERM), a['Uni line']['eta2'], a['Uni line']['p']), flush=True)
    ps = np.array([P.room_test(idx, lines['MoGe line'], room, t, all_t, np.random.default_rng(s))['p'] for s in range(2, 2+K)])
    k = np.round(ps*L.N_PERM).astype(int)
    pooled = (k.sum()+0.0)/(K*L.N_PERM)
    summ = dict(K=K, p_mean=float(ps.mean()), p_sd=float(ps.std(ddof=1)), p_min=float(ps.min()), p_max=float(ps.max()),
                share_p_le_0035=float((ps <= .0035).mean()), share_rounds_to_004=float(((ps >= .0035) & (ps < .0045)).mean()),
                pooled_p_over_all_perms=float(pooled), pooled_n_perm=K*L.N_PERM, p_plus1_pooled=float((k.sum()+1)/(K*L.N_PERM+1)))
    print('(a) MoGe line over %d fresh seeds:' % K, json.dumps({a_: round(b, 5) if isinstance(b, float) else b for a_, b in summ.items()}), flush=True)
    json.dump(dict(registered={v: {kk: vv for kk, vv in d.items()} for v, d in reg.items()}, spread=summ, ps=ps.tolist()),
              open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pu2_seeds_out.json'), 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
