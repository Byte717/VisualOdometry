"""Second-pair-of-eyes check of driver-9, driver-10 and driver-12, written from PLAN.md without importing test.py.
usage: python check_a.py main|bounds|control|maps|all [log]      `log` also sends the frozen rules through lib.judge (note contains "check")
Each part writes its block into check_a_result.json."""
import fcntl
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent)); import lib

SWEEP = Path('/private/tmp/claude-501/s/926784174036/scratchpad/r3/sweep'); M = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
V = ['base', 'jpeg30', 'jpeg60', 'half_area', 'half_lanczos', 'sharpen', 'blur', 'gamma', 'noise', 'zoom1.25', 'zoom1.5', 'zoom2', 'cut_top', 'cut_bottom', 'cut_left', 'cut_right', 'hflip']
ZO, CU, PI = [0, 9, 10, 11], [0, 12, 13, 14, 15, 16], list(range(1, 9)); DRAWS = 4000
R = {m: {(r['family'], r['scene'], r['id'], r['var']): r for r in map(json.loads, open(SWEEP/f'{m}.jsonl')) if r['var'] != 'END' and r['reg'] == 'U'} for m in M}
KS = sorted({k[:3] for k in R[M[0]]}); assert len(KS) == 400 and all({k[:3] for k in R[m]} == set(KS) for m in M)
FAM, SC, HALF = np.array([k[0] for k in KS]), np.array([k[1] for k in KS]), np.array([lib.half_map()[k[:2]] for k in KS])
get = lambda f: np.array([[[R[m][k+(v,)][f] for v in V] for m in M] for k in KS], float)      # image, member, variant
E, DL, DT, FOV = get('e')[:, :, 0], get('dl'), get('e')-get('eb'), get('fov'); assert np.isfinite(E).all() and np.isfinite(DL).all() and np.isfinite(DT).all() and (DL[:, :, 0] == 0).all()
e, d, u = E.mean(1), DL.mean(1), DL.std(2); I = np.arange(len(KS)); SCENES = sorted({(f, s) for f, s in zip(FAM, SC)}); SID = np.array([SCENES.index((f, s)) for f, s in zip(FAM, SC)]); SF = np.array([s[0] for s in SCENES]); SH = np.array([lib.half_map()[s] for s in SCENES]); N = np.bincount(SID)
ps = lambda x: np.bincount(SID, abs(x))/N                                                      # mean |x| per scene


def gain(b, n, keep, draws=DRAWS, three=False):
    """Scene means, then families, then the mean over families; scene bootstrap inside families."""
    F = np.where(np.char.startswith(SF.astype(str), 'ETH'), 'ETH3D', SF) if three else SF; B, C = ps(b), ps(n); A = [np.stack([B, C], 1)[keep & (F == f)] for f in sorted(set(F[keep]))]; p = np.mean([a.mean(0) for a in A], 0); g = 100*(1-p[1]/p[0])
    if not draws:
        return float(g)
    r = np.random.default_rng(7); q = np.mean([a[r.integers(0, len(a), (draws, len(a)))].mean(1) for a in A], 0); return [round(float(x), 2) for x in (g, *np.percentile(100*(1-q[:, 1]/q[:, 0]), [2.5, 97.5]))]


def pick(z, gap=None, read='mean', cols=ZO):
    y = z[:, cols]; g = abs(np.diff(y, axis=1)) if gap is None else gap; j = g.argmin(1); return dict(mean=(y[I, j]+y[I, j+1])/2, left=y[I, j], right=y[I, j+1])[read]


def weighted(t, U=u, p=2.):
    w = 1/(U**p+t**p+1e-12); return w/w.sum(1, keepdims=True)


def rho(x, y, q):
    a, b = rankdata(x[q]), rankdata(y[q]); return float(np.corrcoef(a, b)[0, 1])


J, D = SH == 'judge', SH == 'dev'; HV = dict(dev=D, judge=J, both=D | J); new9, new9m, new10, W12 = e+pick(d), e+d[:, ZO].mean(1), e+d[:, CU].mean(1), weighted(.003); new12 = (W12*E).sum(1)


def part_main():
    o = {}; T = {'driver-9 chosen': new9, 'driver-9 plain mean': new9m, 'driver-10': new10, 'driver-12 t=.003': new12}
    for n, x in T.items():
        o[n] = {h: dict(four_families=gain(e, x, k), three_families=gain(e, x, k, three=True), by_family={f: gain(e, x, k & (SF == f), 0) for f in sorted(set(SF))}) for h, k in HV.items()}
        g0 = {h: gain(e, x, k, 0) for h, k in HV.items()}; lo = {h: {'/'.join(SCENES[i])[:28]: round(gain(e, x, k & (np.arange(len(SCENES)) != i), 0), 1) for i in np.where(k)[0]} for h, k in HV.items()}
        o[n]['leave_one_scene_out'] = {h: dict(min=min(v.items(), key=lambda a: a[1]), max=max(v.items(), key=lambda a: a[1])) for h, v in lo.items()}
        # contribution of each scene to the change of the family-macro |e| (sums to base - new)
        o[n]['largest_scene_shares_of_change'] = {}
        for h in ('dev', 'judge'):
            k = HV[h]; c = np.array([(ps(e)-ps(x))[i]/(k & (SF == SF[i])).sum()/4 for i in np.where(k)[0]]); top = np.argsort(-abs(c))[:4]; o[n]['largest_scene_shares_of_change'][h] = dict(total=round(float(c.sum()), 4), top={SCENES[np.where(k)[0][i]][1][:12]: round(float(c[i]), 4) for i in top})
        # random halves of the same shape: how often do two halves differ this much?
        r = np.random.default_rng(3); dif = []
        for _ in range(2000):
            a = np.zeros(len(SCENES), bool)
            for f in set(SF):
                s = np.where(SF == f)[0]; a[r.choice(s, (D & (SF == f)).sum(), False)] = True
            dif.append(gain(e, x, a, 0)-gain(e, x, ~a, 0))
        o[n]['halves_differ_by'] = round(g0['dev']-g0['judge'], 1); o[n]['share_of_random_splits_at_least_as_far_apart'] = round(float(np.mean(abs(np.array(dif)) >= abs(g0['dev']-g0['judge'])-1e-9)), 3); o[n]['sd_of_difference_over_random_splits'] = round(float(np.std(dif)), 1)
    # why driver-9 flips: zoom always pulls nearer, so it helps where the base is too far
    m = lambda x: np.bincount(SID, x)/N; me, mp = m(e), m(new9-e); dg = ps(e)-ps(new9)
    o['driver-9 mechanism'] = dict(scenes_where_pick_moves_nearer=[int((mp < 0).sum()), len(mp)], mean_shift={h: {f: round(float(mp[k & (SF == f)].mean()), 3) for f in sorted(set(SF))} for h, k in HV.items() if h != 'both'}, mean_base_e={h: {f: round(float(me[k & (SF == f)].mean()), 3) for f in sorted(set(SF))} for h, k in HV.items() if h != 'both'},
        corr_scene_benefit_with_scene_base_e={h: round(float(np.corrcoef(dg[k], me[k])[0, 1]), 2) for h, k in HV.items()}, corr_shift_with_base_e_inside_family={f: round(float(np.corrcoef((new9-e)[FAM == f], e[FAM == f])[0, 1]), 2) for f in sorted(set(SF))}, scenes_better={h: [int((dg[k] > 0).sum()), int(k.sum())] for h, k in HV.items()})
    # driver-12: rank correlation with scene bootstrap
    F3 = np.where(np.char.startswith(FAM.astype(str), 'ETH'), 'ETH3D', FAM); r = np.random.default_rng(5); mem = [np.where(SID == i)[0] for i in range(len(SCENES))]
    def rc(ids):
        return float(np.mean([rho(u[:, a], abs(E[:, a]), q) for a in range(4) for q in [ids[F3[ids] == f] for f in ('ARKitScenes-video', 'Argoverse2', 'ETH3D')]]))
    o['driver-12 rank correlation'] = {}
    for h, k in HV.items():
        s = np.where(k)[0]; b = []
        for _ in range(2000):
            t = np.concatenate([r.choice(s[SF[s] == f], (SF[s] == f).sum()) for f in sorted(set(SF))]); b.append(rc(np.concatenate([mem[i] for i in t])))
        o['driver-12 rank correlation'][h] = [round(rc(np.where(k[SID])[0]), 3), *[round(float(x), 3) for x in np.percentile(b, [2.5, 97.5])]]
    pg = SC == 'playground'; o['playground'] = dict(member_e=dict(zip(M, E[pg].mean(0).round(3).tolist())), member_u=dict(zip(M, u[pg].mean(0).round(3).tolist())), mean_weight=dict(zip(M, W12[pg].mean(0).round(3).tolist())), foundationgeo_e_each=E[pg, 1].round(2).tolist(), base=float(abs(e[pg]).mean()), new=float(abs(new12[pg]).mean()))
    o['driver-12 mean weights'] = {h: dict(zip(M, W12[HALF == h].mean(0).round(3).tolist())) for h in ('dev', 'judge')}; o['driver-12 median effective members'] = round(float(np.median(1/(W12**2).sum(1))), 2)
    return o


def part_bounds():
    """Best gain with the free choices made on the scored scenes themselves."""
    o = {}; w = np.array([1, .8, 1/1.5, .5]); f = np.log(w/np.tan(np.radians(FOV[:, :, ZO])/2)); fe = f.mean(1); ln = np.log([1.25, 1.2, 4/3]); G = {}
    dt = DT.mean(1)
    for src, z in (('all pixels', d), ('truth pixels', dt)):
        y = z[:, ZO]; gap = abs(np.diff(y, axis=1)); foc = abs(np.diff(fe, axis=1)); mg = abs(np.diff(DL[:, :, ZO], axis=2)).mean(1); sp = DL[:, :, ZO].std(1)
        for rule, g in (('smallest step', gap), ('per ln zoom', gap/ln), ('focal step', foc), ('scale+focal step', gap+foc), ('member steps', mg), ('member disagreement', (sp[:, 1:]+sp[:, :-1])/2)):
            for read in ('mean', 'left', 'right'):
                G[src, rule, read] = pick(z, g, read)
        for read in ('mean', 'left', 'right'):
            zz = (DL if src == 'all pixels' else DT); G[src, 'each member picks its own', read] = np.mean([pick(zz[:, a], None, read) for a in range(4)], 0)
    for h, k in HV.items():
        a = {n: gain(e, e+x, k, 0) for n, x in G.items()}; b = max(a, key=a.get); lam = np.linspace(0, 1.5, 31); L = [gain(e, e+x*pick(d), k, 0) for x in lam]; i = int(np.argmax(L)); c = np.linspace(-.3, .1, 81); C = [gain(e, e+x, k, 0) for x in c]; ci = int(np.argmax(C)); best_all = max(((gain(e, e+l*x, k, 0), n, float(l)) for n, x in G.items() for l in lam), key=lambda q: q[0])
        o.setdefault('driver-9', {})[h] = dict(rules_tried=len(G), best_rule=[*b], best_rule_gain=gain(e, e+G[b], k), share_of_rules_with_gain_over_5=round(float(np.mean([v > 5 for v in a.values()])), 2), rule_gain_range=[round(min(a.values()), 1), round(max(a.values()), 1)], plan_rule_shrunk=dict(factor=round(float(lam[i]), 2), gain=round(L[i], 1)), best_rule_and_factor=dict(rule=[*best_all[1]], factor=round(best_all[2], 2), gain=round(best_all[0], 1)), constant_shift=dict(shift=round(float(c[ci]), 3), gain=round(C[ci], 1)), oracle_zoom_by_truth=round(gain(e, np.take_along_axis(e[:, None]+d[:, ZO], abs(e[:, None]+d[:, ZO]).argmin(1)[:, None], 1)[:, 0], k, 0), 1))
    # honest value of tuning: over random halves of scenes, choose rule and factor (or a constant shift) on one half, score the other
    r = np.random.default_rng(13); base = ps(e); names = [(n, l) for n in G for l in lam]; A1 = np.array([ps(e+l*G[n]) for n, l in names]); A2 = np.array([ps(e+x) for x in c]); fs = sorted(set(SF)); mac = lambda X, k: np.mean([X[..., k & (SF == f)].mean(-1) for f in fs], 0); res = []
    for _ in range(2000):
        t = np.zeros(len(SCENES), bool)
        for f in fs:
            i = np.where(SF == f)[0]; t[r.choice(i, len(i)//2, False)] = True
        b0 = mac(base, ~t); z1 = mac(A1[mac(A1, t).argmin()], ~t); z2 = mac(A2[mac(A2, t).argmin()], ~t); zp = mac(ps(e+pick(d)), ~t); res.append([100*(1-z1/b0), 100*(1-z2/b0), 100*(1-zp/b0), 100*(1-z1/z2)])
    q = np.array(res); o['driver-9']['tuned on a random half, scored on the other half'] = {n: dict(mean=round(float(q[:, i].mean()), 1), p5_p95=[round(float(x), 1) for x in np.percentile(q[:, i], [5, 95])]) for i, n in enumerate(('rule and factor', 'constant shift', 'plan rule', 'rule and factor against constant shift'))}
    i = int(np.argmin(mac(A1, D))); o['driver-9']['rule and factor chosen on dev, judged'] = dict(choice=[*names[i][0], round(float(names[i][1]), 2)], judge=gain(e, e+names[i][1]*G[names[i][0]], J))
    # constant shift and shrink factor chosen on dev, scored on judge
    c = np.linspace(-.3, .1, 81); lam = np.linspace(0, 1.5, 31); cb = c[np.argmax([gain(e, e+x, D, 0) for x in c])]; lb = lam[np.argmax([gain(e, e+x*pick(d), D, 0) for x in lam])]; o['driver-9']['dev-tuned, judged'] = dict(constant_shift=[round(float(cb), 3), gain(e, e+cb, D), gain(e, e+cb, J)], shrink_factor=[round(float(lb), 2), gain(e, e+lb*pick(d), J)])
    n = ('all pixels', 'focal step', 'left'); o['driver-9']['rule best on dev and on both (focal step, left)'] = {h: gain(e, e+G[n], k) for h, k in HV.items()}; b = o['driver-9']['judge']['best_rule_and_factor']; o['driver-9']['judge best rule and factor, all halves'] = {h: gain(e, e+b['factor']*G[tuple(b['rule'])], k) for h, k in HV.items()}; o['driver-9']['shift best on judge, with interval'] = gain(e, e+o['driver-9']['judge']['constant_shift']['shift'], J)
    o['driver-10'] = {'cut_bottom and cut_left': {h: gain(e, e+d[:, [0, 13, 14]].mean(1), k) for h, k in HV.items()}}
    # driver-10
    sub = [s for n in range(1, 6) for s in itertools.combinations(CU[1:], n)]; lam = np.linspace(-1, 4, 51)
    for h, k in HV.items():
        a = {s: gain(e, e+d[:, [0, *s]].mean(1), k, 0) for s in sub}; s = max(a, key=a.get); L = [gain(e, e+x*d[:, CU].mean(1), k, 0) for x in lam]; i = int(np.argmax(L))
        o.setdefault('driver-10', {})[h] = dict(best_subset=[V[x] for x in s], best_subset_gain=gain(e, e+d[:, [0, *s]].mean(1), k), scaled=[round(float(lam[i]), 1), round(L[i], 1)], truth_pixels=gain(e, e+dt[:, CU].mean(1), k), with_zooms=gain(e, e+d[:, CU+ZO[1:]].mean(1), k), median_sd_over_framings=round(float(np.median(d[:, CU].std(1)[k[SID]])), 4), median_abs_e=round(float(np.median(abs(e[k[SID]]))), 3))
    # driver-12
    ts = np.concatenate([[0], np.geomspace(.001, 1, 25)]); S = dict(all=list(range(17)), pipe=[0, *PI], cuts=CU, zooms=ZO, no_zoom=[i for i in range(17) if i not in ZO[1:]]); ST = dict(sd=lambda x: x.std(2), rms_from_base=lambda x: np.sqrt((x**2).mean(2)), mad=lambda x: np.median(abs(x-np.median(x, 2, keepdims=True)), 2), largest=lambda x: abs(x).max(2)); X = {(a, b, p): (st(DL[:, :, s]), p) for a, s in S.items() for b, st in ST.items() for p in (1., 2., 4.)}
    rel = u/np.array([np.median(u[HALF == 'dev'][:, a]) for a in range(4)])
    for h, k in HV.items():
        L = [gain(e, (weighted(t)*E).sum(1), k, 0) for t in ts]; i = int(np.argmax(L)); a = {(*n, float(t)): gain(e, (weighted(t*np.median(U), U, p)*E).sum(1), k, 0) for n, (U, p) in X.items() for t in (0, .1, .3, 1, 3, 10)}; b = max(a, key=a.get); U, p = X[b[:3]]
        o.setdefault('driver-12', {})[h] = dict(plan_form_best_t=round(float(ts[i]), 3), plan_form_best_gain=gain(e, (weighted(ts[i])*E).sum(1), k), t0_gain=gain(e, (weighted(0.)*E).sum(1), k), forms_tried=len(a), best_form=[str(x) for x in b], best_form_gain=gain(e, (weighted(b[3]*np.median(U), U, p)*E).sum(1), k), share_of_forms_over_4=round(float(np.mean([v > 4 for v in a.values()])), 2), member_normalised_u=gain(e, (weighted(.003, rel)*E).sum(1), k), always_most_stable_model=gain(e, E[I, u.argmin(1)], k))
        if h != 'both':
            fx = weighted(.003)[HALF == 'dev'].mean(0); o['driver-12'][h]['fixed_dev_mean_weights'] = gain(e, E@fx, k)
    a = {(*n, t): gain(e, (weighted(t*np.median(U[HALF == 'dev']), U, p)*E).sum(1), D, 0) for n, (U, p) in X.items() for t in (0, .1, .3, 1, 3, 10)}; b = max(a, key=a.get); U, p = X[b[:3]]; o['driver-12']['form chosen on dev, judged'] = dict(form=[str(x) for x in b], dev=round(a[b], 1), judge=gain(e, (weighted(b[3]*np.median(U[HALF == 'dev']), U, p)*E).sum(1), J))
    o['dl on all pixels against dl on truth pixels'] = {f: dict(median_abs_difference=round(float(np.median(abs(d-dt)[FAM == f][:, 1:])), 4), at_zoom2=round(float(np.mean((d-dt)[FAM == f][:, 11])), 4)) for f in sorted(set(FAM))}
    o['frozen rules with truth-pixel dl'] = {h: {'driver-9': gain(e, e+pick(dt), k), 'driver-9 choice on all pixels': gain(e, e+pick(dt, abs(np.diff(d[:, ZO], axis=1))), k), 'driver-10': gain(e, e+dt[:, CU].mean(1), k)} for h, k in HV.items()}
    return o


def part_control():
    """Fair controls: does the per-image choice carry information beyond an average shift or an average weight?"""
    o = {}; r = np.random.default_rng(11); s9, c10 = pick(d), d[:, CU].mean(1); mfam = lambda x: np.array([x[FAM == f].mean() for f in FAM])
    for n, x in {'driver-9': s9, 'driver-10': c10}.items():
        o[n] = {}
        for h, k in HV.items():
            q = k[SID]; g0 = gain(e, e+x, k, 0); per = []
            for _ in range(2000):                                             # give each image the shift of a random other image of the same family and half
                y = x.copy()
                for f in set(FAM):
                    i = np.where(q & (FAM == f))[0]; y[i] = x[r.permutation(i)]
                per.append(gain(e, e+y, k, 0))
            o[n][h] = dict(rule=round(g0, 1), global_mean_shift=[round(float(x[HALF == 'dev'].mean()), 3), gain(e, e+x[HALF == 'dev'].mean(), k)], shifts_shuffled_inside_family=dict(mean=round(float(np.mean(per)), 1), p95=round(float(np.percentile(per, 95)), 1), share_at_least_as_good=round(float(np.mean(np.array(per) >= g0)), 3)))
    blk = [np.where(SID == i)[0] for i in range(len(SCENES))]                 # whole scenes swap their shifts: respects correlated images
    for h, k in HV.items():
        per = []
        for _ in range(4000):
            y = s9.copy()
            for f in set(SF):
                a = np.where(k & (SF == f))[0]
                for i, j in zip(a, r.permutation(a)):
                    y[blk[i]] = s9[r.permutation(blk[j])]
            per.append(gain(e, e+y, k, 0))
        o['driver-9'][h]['shifts_swapped_between_whole_scenes'] = dict(mean=round(float(np.mean(per)), 1), share_at_least_as_good=round(float(np.mean(np.array(per) >= gain(e, e+s9, k, 0))), 4)); o['driver-9'][h]['rule_against_constant_shift_-0.03'] = gain(e-.03, e+s9, k); o['driver-9'][h]['rule_against_plain_mean'] = gain(new9m, e+s9, k)
        o['driver-9'][h]['family_parts_of_macro_change'] = {f: round(float((ps(e)-ps(e+s9))[k & (SF == f)].mean()/4), 4) for f in sorted(set(SF))}; o['driver-12_'+h+'_family_parts'] = {f: round(float((ps(e)-ps(new12))[k & (SF == f)].mean()/4), 4) for f in sorted(set(SF))}
    o['driver-9']['both_without_meadow'] = gain(e, e+s9, HV['both'] & np.array([s[1] != 'meadow' for s in SCENES])); o['driver-9']['dev_without_meadow_and_electro'] = gain(e, e+s9, D & np.array([s[1] not in ('meadow', 'electro') for s in SCENES]))
    for v in CU[1:]:
        o['driver-10'].setdefault('base averaged with one cut', {})[V[v]] = dict(mean_shift=round(float(d[:, v].mean()), 4), dev=gain(e, e+d[:, v]/2, D), judge=gain(e, e+d[:, v]/2, J), judge_with_the_same_mean_shift_for_all=gain(e, e+d[HALF == 'dev', v].mean()/2, J))
    # driver-12: sd including the token variants, which only the two MoGe-type members have; and one fixed weight vector
    T = {m: {(r_['family'], r_['scene'], r_['id'], r_['var']): r_['dl'] for r_ in map(json.loads, open(SWEEP/f'{m}.jsonl')) if r_['var'].startswith('tok')} for m in M[:2]}; ut = u.copy()
    for a, m in enumerate(M[:2]):
        ut[:, a] = np.concatenate([DL[:, a], np.array([[T[m][k+(f'tok{n}',)] for n in (600, 1200, 2400)] for k in KS])], 1).std(1)
    fx = W12[HALF == 'dev'].mean(0); npg = J & np.array([s[1] != 'playground' for s in SCENES]); o['driver-12'] = dict(token_variants_in_sd={h: gain(e, (weighted(.003, ut)*E).sum(1), k) for h, k in HV.items()}, fixed_mean_weights=dict(weights=fx.round(3).tolist(), **{h: gain(e, E@fx, k) for h, k in HV.items()}), stability_against_fixed_weights={h: gain(E@fx, new12, k) for h, k in HV.items()}, judge_without_playground=gain(e, new12, npg), both_without_playground=gain(e, new12, HV['both'] & np.array([s[1] != 'playground' for s in SCENES])))
    sh = []; q = J[SID]
    for _ in range(2000):                                                     # weights of another image of the same family
        W = W12.copy()
        for f in set(FAM):
            i = np.where(FAM == f)[0]; W[i] = W12[r.permutation(i)]
        sh.append([gain(e, (W*E).sum(1), k, 0) for k in HV.values()])
    sh = np.array(sh); o['driver-12']['weights_shuffled_inside_family'] = {h: dict(mean=round(float(sh[:, i].mean()), 1), share_at_least_as_good=round(float(np.mean(sh[:, i] >= gain(e, new12, k, 0))), 3)) for i, (h, k) in enumerate(HV.items())}
    # the same fixed weights on the public benchmarks, where no zoom or weight was looked at here
    try:
        pub = [lib.published(m) for m in M]; ks = sorted(set.intersection(*[set(p) for p in pub])); X = np.array([[p[k] for p in pub] for k in ks]); c = lib.compare({k: float(x.mean()) for k, x in zip(ks, X)}, {k: float(x@fx) for k, x in zip(ks, X)}, draws=DRAWS); o['driver-12']['fixed_weights_on_seven_public_sets'] = dict(images=len(ks), macro=[round(c['macro']['gain_pct'], 1), *[round(x, 1) for x in c['macro']['ci']]], sets={f: round(v['gain_pct'], 1) for f, v in c['families'].items()})
        for sft in (-.03,):
            c = lib.compare({k: float(x.mean()) for k, x in zip(ks, X)}, {k: float(x.mean()+sft) for k, x in zip(ks, X)}, draws=DRAWS); o['driver-9']['constant shift on seven public sets'] = dict(shift=sft, macro=[round(c['macro']['gain_pct'], 1), *[round(x, 1) for x in c['macro']['ci']]], sets={f: round(v['gain_pct'], 1) for f, v in c['families'].items()})
    except Exception as x:
        o['public_sets_error'] = repr(x)
    return o


def part_maps():
    """The pack's saved maps: is the mean of the members' medians a good stand-in for the median error of the averaged map? Lookup is rounded; lib.sample floors, which reads half a cell off."""
    P = {(r['family'], r['scene'], r['id']): r for x in lib.VIDEO for r in lib.pack(x, 'all')}; full = np.empty(len(KS)); mm = np.empty(len(KS)); w12 = np.empty(len(KS)); pe = np.empty((len(KS), 4)); rd = np.empty(len(KS))
    for i, k in enumerate(KS):
        z = P[k].load(); uv = z['truth_uvz']; h, w = z[f'{M[0]}_U'].shape; y, x = np.clip(np.round(uv[:, 1]*h).astype(int), 0, h-1), np.clip(np.round(uv[:, 0]*w).astype(int), 0, w-1)
        with np.errstate(all='ignore'):
            r = np.stack([np.log(z[f'{m}_U'].astype(np.float32))[y, x] for m in M])-np.log(uv[:, 2])
            y2, x2 = np.clip((uv[:, 1]*h).astype(int), 0, h-1), np.clip((uv[:, 0]*w).astype(int), 0, w-1); rd[i] = np.nanmean([np.nanmedian(np.log(z[f'{m}_U'].astype(np.float32))[y2, x2]-np.log(uv[:, 2])) for m in M])
        r[~np.isfinite(r)] = np.nan; pe[i] = np.nanmedian(r, 1); full[i] = np.nanmedian(r.mean(0)); mm[i] = pe[i].mean(); w12[i] = np.nanmedian(W12[i]@r)
    o = dict(pack_member_against_sweep_member=dict(median_abs=round(float(np.median(abs(pe-E))), 4), max_abs=round(float(abs(pe-E).max()), 4))); df = full-mm
    o['averaged map minus mean of medians'] = {f: dict(mean=round(float(df[FAM == f].mean()), 4), median_abs=round(float(np.median(abs(df[FAM == f]))), 4), p95_abs=round(float(np.percentile(abs(df[FAM == f]), 95)), 4), max_abs=round(float(abs(df[FAM == f]).max()), 4), r=round(float(np.corrcoef(full[FAM == f], mm[FAM == f])[0, 1]), 4)) for f in sorted(set(FAM))}
    mac = lambda x, k: float(np.mean([ps(x)[k & (SF == f)].mean() for f in sorted(set(SF))])); o['macro |e|'] = {h: dict(averaged_map=round(mac(full, k), 4), mean_of_medians_pack=round(mac(mm, k), 4), mean_of_medians_sweep=round(mac(e, k), 4)) for h, k in HV.items()}
    o['gains with mean of medians on the same pack pixels'] = {n: {h: gain(mm, mm+x-e, k) for h, k in HV.items()} for n, x in (('driver-9 chosen', new9), ('driver-9 plain mean', new9m), ('driver-10', new10))}; o['gains with mean of medians on the same pack pixels']['driver-12'] = {h: gain(mm, (W12*pe).sum(1), k) for h, k in HV.items()}; o['pack minus sweep, mean of medians, mean by family'] = {f: round(float((mm-e)[FAM == f].mean()), 4) for f in sorted(set(FAM))}; o['the same with the floored lookup of lib.sample'] = {f: round(float((rd-e)[FAM == f].mean()), 4) for f in sorted(set(FAM))}; o['image with the largest gap'] = dict(image=KS[int(abs(df).argmax())], averaged_map=round(float(full[abs(df).argmax()]), 3), mean_of_medians=round(float(mm[abs(df).argmax()]), 3))
    new = {'driver-9 chosen': full+new9-e, 'driver-9 plain mean': full+new9m-e, 'driver-10': full+new10-e, 'driver-12 weighted map': w12}; o['gains with averaged maps as the base'] = {n: {h: gain(full, x, k) for h, k in HV.items()} for n, x in new.items()}; pg = SC == 'playground'; o['playground on maps'] = dict(base=round(float(abs(full[pg]).mean()), 3), driver12=round(float(abs(w12[pg]).mean()), 3))
    o['driver-12 weighted map, best t on judge'] = None; T = [0, .003, .01, .03, .1, .3, 1]; res = {}
    big = np.zeros((len(T), len(KS)))
    for i, k in enumerate(KS):
        z = P[k].load(); uv = z['truth_uvz']; h, w = z[f'{M[0]}_U'].shape; y, x = np.clip(np.round(uv[:, 1]*h).astype(int), 0, h-1), np.clip(np.round(uv[:, 0]*w).astype(int), 0, w-1)
        with np.errstate(all='ignore'):
            r = np.stack([np.log(z[f'{m}_U'].astype(np.float32))[y, x] for m in M])-np.log(uv[:, 2])
        r[~np.isfinite(r)] = np.nan
        for a, t in enumerate(T):
            big[a, i] = np.nanmedian(weighted(t)[i]@r)
    o['driver-12 weighted map, best t on judge'] = {str(t): {h: round(gain(full, big[a], k, 0), 1) for h, k in HV.items()} for a, t in enumerate(T)}
    return o, full, new


def main(argc, *argv):
    what, log = argv[1], 'log' in argv[2:]; out = {}
    if what in ('main', 'all'):
        out['main'] = part_main()
    if what in ('bounds', 'all'):
        out['bounds'] = part_bounds()
    if what in ('control', 'all'):
        out['control'] = part_control()
    if what in ('maps', 'all'):
        out['maps'], full, new = part_maps()
    if log:
        q = np.where(HALF == 'judge')[0]; f = lambda x: {KS[i]: float(x[i]) for i in q}; out['lib.judge'] = {}
        for n, x in {'driver-9 chosen': new9, 'driver-9 plain mean': new9m, 'driver-10': new10, 'driver-12': new12}.items():
            r = lib.judge(n.split()[0], f(e), f(x), f'check: ENSEMBLE {n}, own code')['macro']; out['lib.judge'][n] = [r['base'], r['new'], r['gain_pct'], *r['ci']]
    with open(HERE/'check_a_result.json', 'a+') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX); fh.seek(0); s = fh.read(); old = json.loads(s) if s.strip() else {}; old.update(out); fh.seek(0); fh.truncate(); fh.write(json.dumps(old, indent=1))
    print(json.dumps(out, indent=1)); return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
