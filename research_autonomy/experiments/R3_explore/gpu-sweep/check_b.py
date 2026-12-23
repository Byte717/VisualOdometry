"""Second check of shared-bias-3, error-model-5 and test-time-3, written from PLAN.md without importing test.py.

usage: python check_b.py <sweep dir> <part: data|shared|token|framing|merge> <partial dir> [log]
Each part writes <partial dir>/<part>.json; merge writes check_b_result.json next to this file. `log` sends judge-half gains through lib.judge (note "check")."""
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); import lib

MODELS = lib.ENS+['moge2']
LOOKS = ['jpeg30', 'jpeg60', 'half_area', 'half_lanczos', 'sharpen', 'blur', 'gamma', 'noise']
DRAWS = 5000
LOG = False


def fam3(k):
    return 'ETH3D' if k[0].startswith('ETH3D') else k[0]


class Sweep:
    """Long-form arrays: e[m][var, reg] etc. aligned to self.keys."""
    def __init__(self, d):
        raw = {m: {} for m in MODELS}
        for m in MODELS:
            for line in open(Path(d)/f'{m}.jsonl'):
                r = json.loads(line)
                if r['var'] != 'END':
                    raw[m][(r['family'], r['scene'], r['id']), r['var'], r['reg']] = r
        sets = [sorted({q[0] for q in raw[m]}) for m in MODELS]; assert all(s == sets[0] for s in sets); self.keys = sets[0]; self.raw = raw
        H = lib.half_map(); self.half = np.array([H[k[:2]] for k in self.keys]); self.f4 = np.array([k[0] for k in self.keys]); self.f3 = np.array([fam3(k) for k in self.keys]); self.scene = np.array([k[1] for k in self.keys])

    def get(self, m, var, reg, field):
        if m == 'ENSEMBLE':
            return np.mean([self.get(x, var, reg, field) for x in lib.ENS], 0)
        return np.array([self.raw[m][k, var, reg][field] for k in self.keys], float)

    def mask(self, half):
        return np.ones(len(self.keys), bool) if half == 'all' else self.half == half


def gain(S, m, base, new, seed=1):
    """Percent cut in |e|: images -> scenes -> four families -> mean. Scene bootstrap inside family."""
    rng = np.random.default_rng(seed); pt, bt, fam = [], [], {}
    for f in np.unique(S.f4[m]):
        q = m & (S.f4 == f); sc = np.unique(S.scene[q]); a = np.array([[np.abs(base[q & (S.scene == s)]).mean(), np.abs(new[q & (S.scene == s)]).mean()] for s in sc])
        pt.append(a.mean(0)); bt.append(a[rng.integers(0, len(a), (DRAWS, len(a)))].mean(1)); fam[str(f)] = round(float(100*(1-a[:, 1].mean()/a[:, 0].mean())), 1)
    p, b = np.mean(pt, 0), np.mean(bt, 0); return dict(base=float(p[0]), new=float(p[1]), gain=[float(100*(1-p[1]/p[0])), *map(float, np.percentile(100*(1-b[:, 1]/b[:, 0]), [2.5, 97.5]))], fam=fam)


def scored(S, idea, base, new, note):
    m = S.mask('judge') & np.isfinite(base); r = gain(S, m, base, new)
    if LOG:
        ix = np.flatnonzero(m); q = lib.judge(idea, {S.keys[i]: float(base[i]) for i in ix}, {S.keys[i]: float(new[i]) for i in ix}, f'check {note}'); assert abs(q['macro']['gain_pct']-r['gain'][0]) < 1e-6; r['lib_ci'] = q['macro']['ci']
    return r


def ci(x):
    x = np.asarray(x); return [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]


def corr3(S, m, x, y, seed=2):
    """Three readings of a family correlation, each with a scene bootstrap."""
    rng = np.random.default_rng(seed); sc = np.unique(S.scene[m]); G = [np.flatnonzero(m & (S.scene == s)) for s in sc]; n = len(G); r = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan
    M = np.array([[x[g].mean(), y[g].mean()] for g in G]); W = np.array([r(x[g], y[g]) for g in G]); I = [rng.integers(0, n, n) for _ in range(2000)]; al = np.concatenate(G)
    with np.errstate(all='ignore'):
        return dict(scenes=n, images=int(m.sum()), scene_means=[r(M[:, 0], M[:, 1]), *ci([r(M[i, 0], M[i, 1]) for i in I])], within_scene=[float(np.nanmean(W)), *ci([np.nanmean(W[i]) for i in I])], within_each=[round(float(w), 2) for w in W] if n <= 6 else None,
                    pooled=[r(x[al], y[al]), *ci([r(x[np.concatenate([G[j] for j in i])], y[np.concatenate([G[j] for j in i])]) for i in I])], pooled_rank=float(spearmanr(x[al], y[al])[0]))


def part_data(S):
    """Do the sweep's base errors agree with the pack's own maps, and is mean-of-medians a fair stand-in for the averaged map?"""
    P = {r['id']: r for d in lib.VIDEO for r in lib.pack(d, 'all')}; o = {}; D = collections.defaultdict(list)
    for i, k in enumerate(S.keys):
        z = P[k[2]].load(); t = z['truth_uvz']; e = [lib.err(np.log(z[f'{m}_U'].astype(np.float32)), t) for m in lib.ENS]; D['true_ens'].append(lib.err(lib.ensemble(z), t)); D['mean_med'].append(np.mean(e))
        for m, v in zip(lib.ENS, e):
            D[m].append(v)
    for m in lib.ENS:
        d = np.array(D[m])-S.get(m, 'base', 'U', 'e'); o[m] = dict(median_abs_diff_to_pack=float(np.median(abs(d))), p95=float(np.quantile(abs(d), .95)))
    R = {d: lib.records(d) for d in lib.VIDEO}; ds = lambda f: 'eth3d' if f.startswith('ETH3D') else 'arkv' if f.startswith('ARKit') else 'av2'
    for m in MODELS:
        for reg in 'UK':
            v = np.array([R[ds(k[0])][m][k[2], reg]['e_med']-S.raw[m][k, 'base', reg]['e'] for k in S.keys]); o[f'{m} {reg} against saved records'] = dict(median_abs=float(np.median(abs(v))), p95=float(np.quantile(abs(v), .95)), max=float(abs(v).max()))
    d = np.array(D['true_ens'])-np.array(D['mean_med']); o['ensemble_vs_mean_of_medians'] = dict(median=float(np.median(abs(d))), p95=float(np.quantile(abs(d), .95)), max=float(abs(d).max()), by_family={f: [float(np.abs(np.array(D[c])[S.f4 == f]).mean()) for c in ('true_ens', 'mean_med')] for f in np.unique(S.f4)})
    o['dl_shortcut_vs_direct_error'] = {m: float(np.quantile([abs(S.get(m, 'base', 'U', 'e')+S.get(m, v, 'U', 'dl')-S.get(m, v, 'U', 'e')) for v in LOOKS], .95)) for m in MODELS}
    o['images'] = {h: {f: [int((S.mask(h) & (S.f4 == f)).sum()), sorted(set(S.scene[S.mask(h) & (S.f4 == f)].tolist())) if 'ETH' in f else len(set(S.scene[S.mask(h) & (S.f4 == f)]))] for f in np.unique(S.f4)} for h in ('dev', 'judge')}
    return o


def part_shared(S):
    o = {}
    for m in ['ENSEMBLE']+MODELS:
        e0 = S.get(m, 'base', 'U', 'e'); L = np.stack([S.get(m, v, 'U', 'dl') for v in LOOKS], 1); direct = np.stack([S.get(m, v, 'U', 'e') for v in LOOKS], 1); r = o[m] = {}
        r['repro'] = scored(S, 'shared-bias-3', e0, e0+L.mean(1), f'{m} rerun'); J = S.mask('judge'); r['direct_error'] = gain(S, J, e0, direct.mean(1))
        r['without_ETH3D'] = gain(S, J & (S.f3 != 'ETH3D'), e0, e0+L.mean(1)); r['with_base'] = gain(S, J, e0, e0+L.sum(1)/9)
        for h in ('dev', 'judge', 'all'):
            q = S.mask(h); rng = np.random.default_rng(3); sc = [(f, s) for f, s in sorted(set(zip(S.f4[q], S.scene[q])))]; sd = L.std(1); by = collections.defaultdict(list)
            for f, s in sc:
                by[f].append(sd[q & (S.f4 == f) & (S.scene == s)])
            bs = [np.median(np.concatenate([a[j] for a in by.values() for j in rng.integers(0, len(a), len(a))])) for _ in range(2000)]
            c = r[h] = dict(median_sd=[float(np.median(sd[q])), *ci(bs)], median_sd_n_minus_1=float(np.median(L[q].std(1, ddof=1))), mean_shift={f: [round(float(e0[q & (S.f4 == f)].mean()), 3), round(float(L[q & (S.f4 == f)].mean()), 3)] for f in np.unique(S.f4)})
            for nm, F in (('move4', S.f4), ('move3', S.f3)):
                mv = {}
                for f in np.unique(F):
                    g = [q & (F == f) & (S.scene == s) for s in np.unique(S.scene[q & (F == f)])]; B = np.array([e0[x].mean() for x in g]); V = np.array([L[x].mean(0) for x in g]); I = rng.integers(0, len(g), (2000, len(g)))
                    for j, v in enumerate(LOOKS):
                        mv[f'{f}/{v}'] = [float(abs(B.mean())-abs(B.mean()+V[:, j].mean())), *ci(abs(B[I].mean(1))-abs(B[I].mean(1)+V[I, j].mean(1))), len(g)]
                t = sorted(mv, key=lambda a: -mv[a][0]); c[nm] = {a: [round(x, 3) for x in mv[a]] for a in t[:3]}; c[nm+'_over_.03'] = [a for a in t if mv[a][0] >= .03]
            c['gain_average'] = gain(S, q, e0, e0+L.mean(1))
        # upper bounds with everything chosen on the judge scenes
        mac = lambda n: gain_pt(S, J, e0, n); one = {v: mac(e0+L[:, j]) for j, v in enumerate(LOOKS)}; b1 = max(one, key=one.get); subs = [c for k in range(1, 9) for c in itertools.combinations(range(8), k)]; g = [mac(e0+L[:, list(c)].mean(1)) for c in subs]; b2 = subs[int(np.argmax(g))]; A = np.linspace(-3, 3, 121); ga = [mac(e0+a*L.mean(1)) for a in A]; a = A[int(np.argmax(ga))]; C = np.linspace(-.3, .3, 241); gc = [mac(e0+x) for x in C]; cst = C[int(np.argmax(gc))]
        r['upper'] = dict(best_single=[b1, one[b1]], all_single={k: round(v, 1) for k, v in one.items()}, best_subset=[[LOOKS[i] for i in b2], scored(S, 'shared-bias-3', e0, e0+L[:, list(b2)].mean(1), f'{m} upper bound: best subset on judge')], best_weight_on_mean=[float(a), gain(S, J, e0, e0+a*L.mean(1))], constant_shift_on_judge=[float(cst), gain(S, J, e0, e0+cst)])
        jd = {h: {c: gain_pt(S, S.mask(h), e0, e0+L[:, list(c)].mean(1)) for c in subs} for h in ('dev',)}; bd = max(jd['dev'], key=jd['dev'].get); r['subset_chosen_on_dev'] = [[LOOKS[i] for i in bd], jd['dev'][bd], gain(S, J, e0, e0+L[:, list(bd)].mean(1))]
    return o


def gain_pt(S, m, base, new):
    a = []
    for f in np.unique(S.f4[m]):
        q = m & (S.f4 == f); sc, inv = np.unique(S.scene[q], return_inverse=True); n = np.bincount(inv); a.append([(np.bincount(inv, abs(x[q]))/n).mean() for x in (base, new)])
    p = np.mean(a, 0); return float(100*(1-p[1]/p[0]))


def part_token(S):
    o = {}; J, D = S.mask('judge'), S.mask('dev'); K = np.linspace(-3, 3, 241)
    for m in ('moge2', 'metricanything_pointmap', 'foundationgeo'):
        e = S.get(m, 'tok2400', 'U', 'e'); T = {n: S.get(m, f'tok{n}', 'U', 'dl') for n in (600, 1200, 2400)}; Z = {'2400-600': T[2400]-T[600], '2400-1200': T[2400]-T[1200], '2400-600 direct e': e-S.get(m, 'tok600', 'U', 'e')}; r = o[m] = {}
        eb = S.get(m, 'base', 'U', 'e'); r['corr_with_error_of_default_run'] = {h: {f: corr3(S, S.mask(h) & (S.f3 == f), Z['2400-600'], eb) for f in np.unique(S.f3)} for h in ('judge', 'all')}
        for nm, d in Z.items():
            c = r[nm] = dict(corr={h: {f: corr3(S, S.mask(h) & (S.f3 == f), d, e) for f in np.unique(S.f3)} for h in ('judge', 'dev', 'all')}, median_abs_d=float(np.median(abs(d[J]))))
            for h in c['corr']:
                for rd in ('scene_means', 'within_scene', 'pooled'):
                    c.setdefault('families_passing', {})[f'{h}/{rd}'] = [f for f, v in c['corr'][h].items() if v[rd][0] <= -.2 and v[rd][2] < 0]
            c['opposite_sign_share'] = {h: {f: round(float(np.mean([(np.sign(d[q]) != np.sign(e[q])).mean() for s in np.unique(S.scene[S.mask(h) & (S.f3 == f)]) for q in [S.mask(h) & (S.f3 == f) & (S.scene == s)]])), 2) for f in np.unique(S.f3)} for h in ('judge', 'all')}
            k = np.zeros(len(e)); kk = {}
            for f in np.unique(S.f3):
                tr = D & (S.f3 != f); g = [gain_pt(S, tr, e, e+x*d) for x in K]; kk[f] = float(K[int(np.argmax(g))]); k[S.f3 == f] = kk[f]
            c['k_from_other_families_dev'] = kk; c['transfer'] = scored(S, 'error-model-5', e, e+k*d, f'{m} dose {nm} rerun') if nm == '2400-600' else gain(S, J, e, e+k*d)
            g = [gain_pt(S, J, e, e+x*d) for x in K]; b = K[int(np.argmax(g))]; ub = scored(S, 'error-model-5', e, e+b*d, f'{m} upper bound: k on judge') if nm == '2400-600' else gain(S, J, e, e+b*d); kf = np.zeros(len(e)); kfd = {}
            for f in np.unique(S.f3):
                q = J & (S.f3 == f); x = K[int(np.argmax([gain_pt(S, q, e, e+x*d) for x in K]))]; kf[S.f3 == f] = x; kfd[f] = float(x)
            c['upper_one_k_on_judge'] = [float(b), ub]; g = [gain_pt(S, J, e, e+x*d) for x in K[K >= 0]]; b = K[K >= 0][int(np.argmax(g))]; c['upper_one_k_idea_sign'] = [float(b), gain(S, J, e, e+b*d)]; c['transfer_without_ETH3D'] = gain(S, J & (S.f3 != 'ETH3D'), e, e+k*d); c['upper_k_per_family_on_judge'] = [kfd, gain(S, J, e, e+kf*d)]
            gall = [gain_pt(S, S.mask('all'), e, e+x*d) for x in K]; b = K[int(np.argmax(gall))]; c['upper_one_k_all_scenes'] = [float(b), gain(S, S.mask('all'), e, e+b*d)]; b = K[int(np.argmax([gain_pt(S, D, e, e+x*d) for x in K]))]; c['k_all_dev_families'] = [float(b), gain(S, J, e, e+b*d)]
    return o


def lad(x, y):
    """min mean |y - a - b x| over a grid of b, with the best offset (median) at each b."""
    B = np.linspace(-3, 3, 601); R = y[None]-B[:, None]*x[None]; a = np.median(R, 1); i = int(np.argmin(np.abs(R-a[:, None]).mean(1))); return float(a[i]), float(B[i])


def part_framing(S):
    o = {}; F = ['ARKitScenes-video', 'ETH3D']; two = S.f3 != 'Argoverse2'; J, D = S.mask('judge') & two, S.mask('dev') & two; other = {F[0]: F[1], F[1]: F[0]}
    for m in MODELS:
        e = S.get(m, 'base', 'K', 'e'); s = {v: S.get(m, f'keep_{v}', 'K', 'slope') for v in ('top', 'bottom', 'left', 'right')}; low = {v: [int((x[two] < .3).sum()), float(x[two].min())] for v, x in s.items()}; L = {v: np.log(np.maximum(x, 1e-3)) for v, x in s.items()}; dl = {v: S.get(m, f'keep_{v}', 'K', 'dl') for v in s}
        X = {'V': L['top']-L['bottom'], 'H': L['left']-L['right'], 'V clipped .3': np.clip(L['top']-L['bottom'], -.3, .3), 'V from median ratio': dl['top']-dl['bottom'], 'H from median ratio': dl['left']-dl['right']}; r = o[m] = {"slopes_below_.3": low}
        for nm, x in X.items():
            c = r[nm] = dict(corr={h: {f: corr3(S, S.mask(h) & (S.f3 == f), x, e) for f in np.unique(S.f3)} for h in ('judge', 'dev', 'all')}, mean_and_sd={f: [round(float(x[S.f3 == f].mean()), 3), round(float(x[S.f3 == f].std()), 3)] for f in np.unique(S.f3)})
            # as planned: offset = median e, mean of the response and b from the other family's dev scenes; then a joint fit as an alternative
            con, new, jo, ub = (np.full(len(e), np.nan) for _ in range(4)); con2 = con.copy(); bs = {}
            for f in F:
                tr, q = D & (S.f3 == other[f]), two & (S.f3 == f); off, xm = np.median(e[tr]), x[tr].mean(); B = np.linspace(-3, 3, 601); b = float(B[int(np.argmin(np.abs(e[tr][None]-off-B[:, None]*(x[tr]-xm)[None]).mean(1)))]); con[q] = e[q]-off; new[q] = e[q]-off-b*(x[q]-xm); a, b2 = lad(x[tr]-xm, e[tr]); jo[q] = e[q]-a-b2*(x[q]-xm)
                t = J & (S.f3 == f); a3, b3 = lad(x[t], e[t]); ub[q] = e[q]-a3-b3*x[q]; con2[q] = e[q]-np.median(e[t]); bs[f] = dict(planned=b, joint=b2, judge_only=b3)
            r[nm]['b'] = bs; r[nm]['transfer'] = scored(S, 'test-time-3', con, new, f'{m} {nm} rerun') if nm in ('V', 'H') else gain(S, J, con, new); r[nm]['transfer_joint_fit'] = gain(S, J, con, jo)
            r[nm]['upper_b_and_offset_per_family_on_judge'] = scored(S, 'test-time-3', con2, ub, f'{m} V upper bound: offset and b on judge') if nm == 'V' else gain(S, J, con2, ub)
            if nm in ('V', 'H'):
                rng = np.random.default_rng(5); nul = []
                for _ in range(200):
                    u = np.full(len(e), np.nan)
                    for f in F:
                        t = np.flatnonzero(J & (S.f3 == f)); z = x[t][rng.permutation(len(t))]; a5, b5 = lad(z, e[t]); u[t] = e[t]-a5-b5*z
                    nul.append(gain_pt(S, J, con2, u))
                r[nm]['upper_with_shuffled_response'] = [float(np.median(nul)), float(np.quantile(nul, .95))]
            r[nm]['by_two_families'] = {n: {f: round(float(100*(1-abs(b[J & (S.f3 == f)]).mean()/abs(a[J & (S.f3 == f)]).mean())), 1) for f in F} for n, a, b in (('transfer', con, new), ('upper', con2, ub))}
            B = np.linspace(-3, 3, 241); xc = x-np.where(S.f3 == F[0], x[D & (S.f3 == F[1])].mean(), x[D & (S.f3 == F[0])].mean()); g = [gain_pt(S, J, con, con-b*xc) for b in B]; b = B[int(np.argmax(g))]; r[nm]['upper_one_b_on_judge'] = [float(b), gain(S, J, con, con-b*xc)]
            A = S.mask('all') & two; uo, uc = np.full(len(e), np.nan), np.full(len(e), np.nan)
            for f in F:
                t = A & (S.f3 == f); a4, b4 = lad(x[t], e[t]); uo[t] = e[t]-a4-b4*x[t]; uc[t] = e[t]-np.median(e[t])
            r[nm]['upper_all_scenes_per_family'] = gain(S, A, uc, uo)
        r['against_no_correction'] = gain(S, J, e, e-np.where(S.f3 == F[0], np.median(e[D & (S.f3 == F[1])]), np.median(e[D & (S.f3 == F[0])])))
    return o


def main(argc: int, *argv: str) -> int:
    global LOG
    sweep, part, tmp = argv[1], argv[2], Path(argv[3]); LOG = argc > 4 and argv[4] == 'log'; tmp.mkdir(parents=True, exist_ok=True); names = ['data', 'shared', 'token', 'framing']
    if part == 'merge':
        json.dump({n: json.load(open(tmp/f'{n}.json')) for n in names}, open(HERE/'check_b_result.json', 'w'), indent=1); return 0
    r = dict(data=part_data, shared=part_shared, token=part_token, framing=part_framing)[part](Sweep(sweep)); json.dump(r, open(tmp/f'{part}.json', 'w'), indent=1); print(part, 'done')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
