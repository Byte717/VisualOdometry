"""X32 verdict (RULES.md section 5) from records.jsonl alone. CPU only.
usage: python analyze.py <records.jsonl> [<out json>]"""
import json

import numpy as np

B_REDRAWS, SEED, N_HELD = 10_000, 20261225, 200
PROTO = ('protocol: KITTI held-out 200 photos / 21 drives of 2011-09-26; MoGe benchmark cut 750x375 (native, MoGe loader); 3600 tokens; fp32; '
         'raw metric depth, no alignment; K = true intrinsics given, U = intrinsics unknown')
FAMILIES = {'A': dict(C='C', D='D_A', E=('E_A0', 'E_A1', 'E_A2')), 'B': dict(C='C_B', D='D_B', E=('E_B0', 'E_B1', 'E_B2'))}
PRIMARY = 'K_absrel'
WRECK_RATIO, WRECK_BAD = 3.0, 0.01     # a family is uninformative if its uniform arm has AbsRel_K >= 3x full or > 1 % bad K pixels
LITTLE_LOSS = 1.10                      # description: "little loss" if the upper bound of AbsRel_K(arm)/AbsRel_K(full) is <= 1.10


def load(path):
    """Keeps only lines that parse; returns (records by arm and id, number of lines skipped)."""
    R, bad = {}, 0
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            bad += 1; continue
        R.setdefault(r['arm'], {})[r['id']] = r
    return R, bad


def complete(R):
    """Arms with exactly the full arm's photo ids; the others are dropped and named."""
    ids = sorted(R['full']) if 'full' in R and len(R['full']) == N_HELD else None
    if ids is None:
        return {}, sorted(R), None
    keep = {a: v for a, v in R.items() if sorted(v) == ids}
    return keep, sorted(set(R)-set(keep)), ids


class Boot:
    """Place-clustered bootstrap: redraw the held-out drives with replacement; every statistic is a ratio of drive sums."""
    def __init__(self, places):
        u = sorted(set(places)); self.cid = np.array([u.index(p) for p in places])
        rng = np.random.default_rng(SEED)
        self.W = np.stack([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(B_REDRAWS)]).astype(np.float64)
        self.n = np.bincount(self.cid, minlength=len(u)).astype(np.float64)

    def means(self, x):
        s = np.bincount(self.cid, weights=x, minlength=len(self.n))
        return self.W@s/(self.W@self.n)


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def bad_frac(R, a, ids, cam='K'):
    return float(sum(R[a][i][f'{cam}_bad'] for i in ids)/max(1, sum(R[a][i][f'{cam}_n'] for i in ids)))


def verdict(R, ids, places, metric=PRIMARY):
    bt = Boot(places)
    x = {a: np.array([R[a][i][metric] for i in ids]) for a in R}
    mean = {a: float(v.mean()) for a, v in x.items()}
    out = dict(metric=metric, mean=mean, arms={})
    for X, f in FAMILIES.items():
        C, D, E = f['C'], f['D'], f['E']
        Ebar = np.mean([x[e] for e in E], axis=0)
        wreck_c = mean[C] >= WRECK_RATIO*mean['full'] or bad_frac(R, C, ids, metric[0]) > WRECK_BAD
        wreck_profile = min([mean[X]]+[mean[e] for e in E]) >= WRECK_RATIO*mean['full']   # X's own profile wrecks every ordering
        wreck = wreck_c or wreck_profile
        rel = 1-mean[X]/mean[C]; rel_ci = ci(1-bt.means(x[X])/bt.means(x[C]))
        dc = mean[D]-mean[C]; dc_ci = ci(bt.means(x[D])-bt.means(x[C]))
        xe = mean[X]-float(Ebar.mean()); xe_ci = ci(bt.means(x[X])-bt.means(Ebar))
        de = mean[D]-float(Ebar.mean()); de_ci = ci(bt.means(x[D])-bt.means(Ebar))
        beats_c = rel >= 0.10 and rel_ci[0] > 0
        d_worse = dc_ci[0] > 0
        beyond = mean[X] < min(mean[e] for e in E) and xe_ci[1] < 0
        within_noise = xe_ci[1] >= 0          # the interval of X - mean(E) includes 0 or lies above it
        lit_rel = 1-mean[X]/mean['C']; lit_ci = ci(1-bt.means(x[X])/bt.means(x['C'])); lit_d = ci(bt.means(x[D])-bt.means(x['C']))
        ratio = mean[X]/mean['full']; ratio_ci = ci(bt.means(x[X])/bt.means(x['full']))
        out['arms'][X] = dict(ref_C=C, informative=not wreck, wrecked_uniform=wreck_c, wrecked_profile=wreck_profile, C_over_full=mean[C]/mean['full'], C_bad_frac=bad_frac(R, C, ids, metric[0]),
                              rel_vs_C=rel, rel_vs_C_ci=rel_ci, beats_C=beats_c, D_minus_C=dc, D_minus_C_ci=dc_ci, D_worse=d_worse,
                              E_seeds={e: mean[e] for e in E}, X_minus_Ebar=xe, X_minus_Ebar_ci=xe_ci, beyond_E=beyond, within_noise_of_E=within_noise,
                              D_minus_Ebar=de, D_minus_Ebar_ci=de_ci, passes=bool((not wreck) and beats_c and d_worse and beyond),
                              over_full=ratio, over_full_ci=ratio_ci, little_loss=bool(ratio_ci[1] <= LITTLE_LOSS),
                              owner_literal=dict(rel_vs_uniform_rank=lit_rel, ci=lit_ci, D_minus_uniform_rank_ci=lit_d,
                                                 met=bool(lit_rel >= 0.10 and lit_ci[0] > 0 and lit_d[0] > 0)))
    A = out['arms']
    passing = [X for X, a in A.items() if a['passes']]
    if passing:
        v = 'PASS'
    elif all(a['informative'] for a in A.values()) and all(a['within_noise_of_E'] for a in A.values()):
        v = 'KILL'
    elif not any(a['informative'] for a in A.values()):
        v = 'UNINFORMATIVE'
    else:
        v = 'NEITHER'
    out.update(verdict=v, passing_arms=passing)
    if passing:
        out['best_arm'] = min(passing, key=lambda X: mean[X])
    return out


def main(argc: int, *argv: str) -> int:
    R0, skipped = load(argv[1])
    R, dropped, ids = complete(R0)
    need = ['full', 'A', 'B'] + [v for f in FAMILIES.values() for v in (f['C'], f['D'], *f['E'])]
    if skipped or dropped:
        print(f'lines skipped (did not parse): {skipped}; arms dropped (incomplete): {dropped}')
    missing = [a for a in need if a not in R]
    if missing:
        print('NOT DECIDED: verdict-bearing arms missing or incomplete:', missing); return 2
    places = [R['full'][i]['place'] for i in ids]
    res = {m: verdict(R, ids, places, m) for m in (PRIMARY, 'U_absrel')}
    res.update(skipped_lines=skipped, dropped_arms=dropped)
    for a in R:
        for c in 'UK':
            res.setdefault('abs_e', {})[f'{a}_{c}'] = float(np.mean([abs(R[a][i][f'{c}_e']) for i in ids]))
            res.setdefault('bad_frac', {})[f'{a}_{c}'] = bad_frac(R, a, ids, c)
    print(PROTO)
    print(f"{'arm':6s} {'AbsRel K':>9s} {'AbsRel U':>9s} {'|e| K':>7s} {'|e| U':>7s} {'bad K':>7s} {'bad U':>7s}")
    for a in R:
        print(f"{a:6s} {res[PRIMARY]['mean'][a]:9.4f} {res['U_absrel']['mean'][a]:9.4f} {res['abs_e'][a+'_K']:7.4f} {res['abs_e'][a+'_U']:7.4f} "
              f"{res['bad_frac'][a+'_K']:7.4f} {res['bad_frac'][a+'_U']:7.4f}")
    r3 = lambda v: np.round(v, 4).tolist()
    for m in (PRIMARY, 'U_absrel'):
        v = res[m]; print(f'\n[{m}] ({"PRIMARY, verdict" if m == PRIMARY else "secondary, description only"}; true camera {"given (K)" if m[0] == "K" else "not given (U)"}; {PROTO})')
        for X, a in v['arms'].items():
            print(f"  {X}: informative={a['informative']} ({a['ref_C']}/full {a['C_over_full']:.2f}, bad {a['C_bad_frac']:.4f}, profile wrecked {a['wrecked_profile']}); "
                  f"rel vs {a['ref_C']} {a['rel_vs_C']:+.3f} {r3(a['rel_vs_C_ci'])} beats_C={a['beats_C']}; "
                  f"{FAMILIES[X]['D']}-{a['ref_C']} {a['D_minus_C']:+.4f} {r3(a['D_minus_C_ci'])} D_worse={a['D_worse']}; "
                  f"{X}-mean(E) {a['X_minus_Ebar']:+.4f} {r3(a['X_minus_Ebar_ci'])} E seeds {r3(list(a['E_seeds'].values()))} "
                  f"beyond_E={a['beyond_E']} within_noise={a['within_noise_of_E']}; passes={a['passes']}")
            print(f"     description: {FAMILIES[X]['D']}-mean(E) {a['D_minus_Ebar']:+.4f} {r3(a['D_minus_Ebar_ci'])}; {X}/full {a['over_full']:.3f} "
                  f"{r3(a['over_full_ci'])} little_loss(<= {LITTLE_LOSS})={a['little_loss']}; owner-literal (vs uniform rank C) "
                  f"met={a['owner_literal']['met']} rel {a['owner_literal']['rel_vs_uniform_rank']:+.3f} {r3(a['owner_literal']['ci'])}")
        print(f"  verdict on {m}: {v['verdict']}" + (f" (best arm {v['best_arm']})" if v.get('best_arm') else ''))
    print(f"\nVERDICT (primary, {PRIMARY}): {res[PRIMARY]['verdict']}")
    if argc > 2:
        json.dump(res, open(argv[2], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
