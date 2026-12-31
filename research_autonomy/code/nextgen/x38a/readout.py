"""X38a step 7 (CPU): power (positive control) first, then the verdict and every reported number. Statistics are C1's own code:
c1_score.compare (gain %, places equal within a family, families equal, 10,000 place redraws, |e| averaged over seeds) and c1_audit (transfer slope).

usage: python readout.py calibrate --c1 RUNS_DIR --out calib.json [--sets ZEDD,RELLIS-3D,FIORD]   the planted control's noise from C1's stored records (frozen.json)
       python readout.py power    --manifest M (--b-records GLOB | --dev DIR) --out power.json     B's errors only (moge2_vitb records, or a B-only dev pass); before any arm's dev output
       python readout.py validity --manifest M --decision decision.json --dev DIR --out validity.json   arm a's home slope only (exit 0 passes, 4 fails, 2 refused)
       python readout.py verdict  --manifest M --decision decision.json --dev DIR --power power.json --out readout.json [--controls name=glob,...] [--targets T --root $NG] [--b-params N]
       python readout.py export   --manifest M --decision decision.json --dev DIR --out RECORDS_DIR    records for nextgen/judge.py (the recount; RULES §7)
--manifest: the frozen prep_dev.py manifest; refused unless its sha256 is frozen.json's (x38a_common.pinned_manifest). Ranked = its role 'rank'; home = role
  'report' sets of the five C1 training families (C1 gate and stop sites); other non-ranked sets are reported apart. Coverage = scored photos / manifest photos.
--decision: the current decision file (D1's cuts, the run tag); the readout reads exactly those runs (x38a_common.decision_runs) and refuses a dev dir without them.
--dev DIR: dev_score.py output; parts are named by run tag and run-list hash, so one DIR may hold several run lists.
--controls: nextgen/evaluate.py records (frame W, camera U, top level): moge2, metricanything_pointmap, moge2_vitb (cross-check of e_B) and the teachers
  (foundationgeo, unik3d, unidepth_v2); 'moge2+.0407' and 'consensus' (mean of the five teachers' e per photo, X37's approximation; AbsRel not measured) are derived.
--targets/--root: the reported CLS probe (ridge on B's frozen class token; X38a design option i).

Transfer slope (C1's definition, c1_audit): needed n = -e_B, applied a = mean over seeds of c; photos equal within a place, places equal within a family;
slope = sum_f Cov_f(n, a) / sum_f Var_f(n) (each family centred on its own means, no intercept; a family weighs by Var_f(n), printed). Interval: 2,000 place
redraws within each family with the seeds redrawn with them (arms paired seed by seed), then both half-widths x sqrt(k/(k-1)) for k seeds (seed-widened).
Marks (RULES §7), arm c on ranked dev, a's ranked slope printed with every mark:
  PASS    slope >= .35 and its widened lower bound > .15; the paired slope difference c - a has a widened interval above 0; size error >= 5% below
          B + k_own(c) with widened interval above 0; and all of that survives leaving out any one ranked family (slope >= .25, gain interval above 0).
          'recipe' if a's ranked slope is also >= .35, else 'consensus'.
  KILL    slope <= .15 and the gain over B + k_own(c) not ahead (widened interval not above 0), only if power.json says the kill is powered.
  UNCLEAR otherwise (incl. 'kill not powered', and slope <= .15 with the gain ahead: between-family transfer only).
  INVALID ranked coverage < 99% of the manifest, seeds 0-2 (x38a_common.SEEDS) missing for a, b or c, arm a's home slope < .20 or its interval not above 0,
          runs that differ in targets, code, tower weights or settings other than arm and seed, or power.json written after the arms' dev output."""
import argparse
import collections
import glob
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x38a_common as xc  # noqa: E402
import c1_audit  # noqa: E402
import c1_score  # noqa: E402

PASS_SLOPE, KILL_SLOPE, PASS_GAIN, HOME_SLOPE, COVERAGE, LOFO_SLOPE = .35, .15, 5., .20, .99, .25
MARGIN_SLOPE, MARGIN_GAIN = .005, .5          # RULES §7 recount: a bound this close to its threshold is listed (gain in % points: .005 as a fraction)
MAIN = ('a', 'b', 'c', 'd')


# ---------------------------------------------------------------- loading
def load_dev(d, runs):
    """The dev parts (dev_score.py) that scored exactly the runs named (a DIR may hold several run lists, e.g. a0-a2 and a0_lr3-a2_lr3).
    A part counts only once its .jsonl exists (written last). -> R, Q, QZ, CLS, meta {run: ...}, info {parts, finished}.
    STOP (exit 2) if no part scored that list, or if two checkpoints were scored under the same names."""
    want = sorted(runs); P = []
    for p in sorted(glob.glob(f'{d}/dev_*of*.jsonl')):
        m = json.load(open(p[:-6]+'.meta.json'))
        if sorted(m['runs']) == want:
            P.append((p[:-6], m))
    if not P:
        xc.stop(f'no dev part in {d} scored exactly the runs {want}')
    ids = {json.dumps({n: v.get('final_sha256') for n, v in m['runs'].items()}, sort_keys=True) for _, m in P}
    if len(ids) > 1:
        xc.stop(f'the runs {want} were scored with different checkpoints in {d}')
    R, Q, QZ, CLS, meta = [], {}, {}, {}, {}
    for stem, m in P:
        R += xc.read_jsonl(stem+'.jsonl'); z = np.load(stem+'.npz'); meta.update(m['runs'])
        for k, (s, i) in enumerate(zip(z['set'].tolist(), z['id'].tolist())):
            Q[s, i], QZ[s, i], CLS[s, i] = z['q'][k], z['qz'][k], z['cls'][k]
    keys = [(r['set'], r['id']) for r in R]; assert len(keys) == len(set(keys)), 'a dev photo in two parts'
    for r in R:
        r['site'] = f"{r['set']}/{r['place']}"
    info = dict(parts=sorted(f"{os.path.basename(s)} ({m.get('part')})" for s, m in P), finished=[m.get('finished') for _, m in P])
    return R, Q, QZ, CLS, meta, info


def coverage(R, manifest, pick):
    """Scored photos (no failure) over the frozen manifest's photos, per family and overall, for the sets pick(dict(role, family)) selects.
    A photo of a part that is missing or never ran counts as missing (RULES §7: ranked coverage < 99% is INVALID)."""
    M = json.load(open(manifest)); exp, got, keys = collections.Counter(), collections.Counter(), set()
    for s, v in M['sets'].items():
        f = v.get('family', s)
        if pick(dict(role=v['role'], family=f)):
            exp[f] += len(v['photos']); keys |= {(s, i) for i, _ in v['photos']}
    for r in R:
        if (r['set'], r['id']) in keys and 'fail' not in r:
            got[r['family']] += 1
    n, k = sum(exp.values()), sum(got.values())
    return dict(share=k/n if n else 0., expected=n, scored=k, families={f: dict(expected=e, scored=got[f], share=got[f]/e) for f, e in sorted(exp.items())})


def regroup(rows, manifest, rule):
    """copies of rows whose places follow the manifest's other grouping alt_places[rule] where a set has one (InSpaceType 'h2'; judge.py --regroup)"""
    M = json.load(open(manifest)); alt = {s: (v.get('alt_places') or {}).get(rule) or {} for s, v in M['sets'].items()}
    return [dict(r, site=f"{r['set']}/{alt[r['set']][r['id']]}") if r['id'] in alt.get(r['set'], {}) else r for r in rows], sum(r['id'] in alt.get(r['set'], {}) for r in rows)


def run_check(meta, tag):
    """Review B F6: every run used the same targets, code and tower weights, ran to the last step with its arm's head, and has the settings of
    train_tower.DEFAULTS except arm and seed (lr 3e-5 only under the run tag '_lr3', RULES §6). -> list of differences (empty = consistent)."""
    import train_tower
    bad = [f'{k}: {sorted(map(str, v))}' for k in ('targets_sha256', 'code_digest', 'tower_weights_digest') if len(v := {m.get(k) for m in meta.values()}) != 1 or None in v]
    want = dict({k: v for k, v in train_tower.DEFAULTS.items() if k not in train_tower.VOLATILE}, lr=3e-5 if tag == '_lr3' else train_tower.DEFAULTS['lr'])
    for n, m in sorted(meta.items()):
        arm = m.get('arm'); seed = n[len(arm or ''):len(n)-len(tag)] if n.endswith(tag) else None
        if arm not in xc.ARMS or not n.startswith(arm) or seed != str(m.get('seed')):
            bad.append(f'{n}: name, arm {arm} and seed {m.get("seed")} disagree (tag {tag!r})'); continue
        diff = {k: m.get(k) for k, v in want.items() if k != 'seed' and not (isinstance(m.get(k), (int, float)) and math.isclose(m[k], v, rel_tol=1e-9, abs_tol=1e-12))}
        diff.update({k: m.get(k) for k, v in (('step', want['steps']), ('head', xc.ARMS[arm]['head']), ('limit', 0)) if m.get(k) != v})
        if diff:
            bad.append(f'{n}: {diff}')
    return bad


def arms_of(meta):
    A = collections.defaultdict(list)
    for name, m in sorted(meta.items(), key=lambda kv: (kv[1].get('arm'), kv[1].get('seed'))):
        A[m['arm']].append(name)
    return dict(A)


def by_family(rows):
    D = collections.OrderedDict()
    for r in rows:
        D.setdefault(r['family'], []).append(r)
    return D


def load_controls(spec):
    C = {}
    for item in filter(None, (spec or '').split(',')):
        name, _, pat = item.partition('='); C[name] = {}; seen = set()
        for p in sorted(glob.glob(os.path.expandvars(pat))):
            for r in xc.read_jsonl(p):
                seen.add(r.get('model')); assert len(seen) == 1, f'control {name}: records of several models {sorted(map(str, seen))} (use a narrower glob, e.g. moge2_[0-9]*.jsonl)'
                if r.get('frame', 'W') == 'W' and r.get('cam', 'U') == 'U' and r.get('level', 'top') == 'top' and r.get('e') is not None:
                    C[name][r['set'], r['id']] = dict(e=r['e'], rel=r.get('rel'), rel_c=r.get('rel_c'))
    if 'moge2' in C:
        C['moge2+.0407'] = {k: dict(e=v['e']+.0407, rel=v.get('rel_c')) for k, v in C['moge2'].items()}
    T = [t for t in xc.TEACHERS if t in C]
    if len(T) == len(xc.TEACHERS):
        keys = set.intersection(*(set(C[t]) for t in T)); C['consensus'] = {k: dict(e=float(np.mean([C[t][k]['e'] for t in T])), rel=None) for k in keys}
    return C


# ---------------------------------------------------------------- statistics
def seed_weights(k, draws, seed):
    """Row 0: 1/k each (the seed mean). Rows 1..draws: k seed indices drawn with replacement, as weights (DEV_TIER.md rule 4). Every arm with k seeds
    gets the same rows, so arms are paired seed by seed (seed s of one arm with seed s of the other)."""
    if k < 2:
        return np.ones((draws+1, 1))
    g = np.random.default_rng([seed, k]); return np.vstack([np.full(k, 1/k), g.multinomial(k, np.full(k, 1/k), size=draws)/k])


def slope_draws(D, applied, draws=2000, seed=0, parts=False):
    """Pooled within-family slope of applied on needed (= c1_audit's 'within_family') for several models on the same place redraws, seeds redrawn
    with the places. slope = sum_f Cov_f(n, a) / sum_f Var_f(n): photos equal within a place, places equal within a family, each family centred on its
    own means, no intercept; a family weighs by its Var_f(n). D: {family: rows with site, e_B}; applied: {name: fn(row) -> per-seed array (k,) or
    scalar}. -> {name: (point, draws array)}; parts=True also returns ({family: Cxx draws}, {name: {family: Cxy draws}}) (leave-one-family-out)."""
    g = np.random.default_rng(seed); Cxx, Cxy, W = {}, {m: {} for m in applied}, {}
    for f, R in D.items():
        S = collections.defaultdict(list); [S[r['site']].append(r) for r in R]; S = list(S.values()); ns = len(S)
        n = [np.array([-r['e_B'] for r in s]) for s in S]; sx, sxx = np.array([v.mean() for v in n]), np.array([(v*v).mean() for v in n])
        M = np.vstack([np.ones(ns), g.multinomial(ns, np.full(ns, 1/ns), size=draws)])/ns; mx = M @ sx; Cxx[f] = M @ sxx-mx*mx
        for m, fn in applied.items():
            V = [np.array([np.atleast_1d(np.asarray(fn(r), np.float64)) for r in s]) for s in S]; k = V[0].shape[1]
            Wk = W[k] if k in W else W.setdefault(k, seed_weights(k, draws, seed))
            SY, SXY = np.array([v.mean(0) for v in V]), np.array([(u[:, None]*v).mean(0) for u, v in zip(n, V)])
            Cxy[m][f] = ((M @ SXY-mx[:, None]*(M @ SY))*Wk).sum(1)
    tx = sum(Cxx.values()); out = {m: (float(sum(v.values())[0]/tx[0]), sum(v.values())[1:]/tx[1:]) for m, v in Cxy.items()}
    return (out, Cxx, Cxy) if parts else out


def slope_without(Cxx, Cxy, f):
    """point slope with family f left out (from slope_draws(..., parts=True))"""
    return float(sum(v[0] for q, v in Cxy.items() if q != f)/sum(v[0] for q, v in Cxx.items() if q != f))


def widen(point, lo, hi, k):
    """Seed-widened interval (RULES §7): both half-widths x sqrt(k/(k-1)) for k >= 2 seeds, because a bootstrap over k seeds understates seed noise
    by sqrt((k-1)/k). One seed: unchanged."""
    f = math.sqrt(k/(k-1)) if k >= 2 else 1.; return [float(point-(point-lo)*f), float(point+(hi-point)*f)]


def word(lo, hi):
    """DEV_TIER.md rule 5"""
    return 'ahead' if lo > 0 else 'behind' if hi < 0 else 'not shown'


def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def site_mean_ci(D, fn, draws=2000, seed=0):
    """mean of fn(row) (photos equal within a place, places within a family, families equal) and a place-redraw interval; rows where fn is None are left out"""
    g = np.random.default_rng(seed); tot = np.zeros(draws+1); F = 0
    for R in D.values():
        S = collections.defaultdict(list); [S[r['site']].append(v) for r in R if (v := fn(r)) is not None]
        if not S:
            continue
        m = np.array([np.mean(v) for v in S.values()]); ns = len(m); M = np.vstack([np.ones(ns), g.multinomial(ns, np.full(ns, 1/ns), size=draws)])/ns; tot += M @ m; F += 1
    tot /= max(F, 1); return dict(mean=float(tot[0]), ci=ci(tot[1:]), families=F)


def gain(D, a, b, seeds=True):
    """c1_score.compare restricted to rows where both are defined: % by which b's mean |.| is below a's, 95% interval from place redraws and, with
    seeds=True, b's seeds redrawn with them (DEV_TIER.md rule 4). Adds the seed-widened interval gain_w = [point, lo, hi] (k = b's seeds), its word
    (ahead / behind / not shown) and MDE80 = (1.96 + 0.84) x the widened SE (the smallest difference this interval detects 80% of the time)."""
    E = {f: [r for r in R if a(r) is not None and b(r) is not None] for f, R in D.items()}; E = {f: R for f, R in E.items() if R}
    if not E:
        return None
    k = int(np.size(b(next(iter(E.values()))[0]))); o = c1_score.compare(E, a, b, seeds and k > 1); p, lo, hi = o['gain']; w = widen(p, lo, hi, k)
    return dict(o, photos=sum(len(R) for R in E.values()), seeds=k, gain_w=[p]+w, word=word(*w), mde80=float((1.96+.8416)*(w[1]-w[0])/(2*1.96)))


def gain_parts(D, a, b, draws, g):
    """{family: (A_f, B_f)}: place-redraw arrays (row 0 = point) of the family's mean |a| and |b| (photos equal within a place); fast, no seeds"""
    P = {}
    for f, R in D.items():
        S = collections.defaultdict(list); [S[r['site']].append((abs(a(r)), abs(b(r)))) for r in R]; v = np.array([np.mean(x, 0) for x in S.values()]); ns = len(v)
        M = np.vstack([np.ones(ns), g.multinomial(ns, np.full(ns, 1/ns), size=draws)])/ns; P[f] = (M @ v[:, 0], M @ v[:, 1])
    return P


def gain_from(P, drop=None):
    """gain % = 100 (1 - sum_f B_f / sum_f A_f) (families equal), point and 95% interval; drop: a family left out"""
    A = sum(v[0] for f, v in P.items() if f != drop); B = sum(v[1] for f, v in P.items() if f != drop); G = 100*(1-B/A); return float(G[0]), ci(G[1:])


def noise_grid(sigma_cal, base=(.5, 1., 2.)):
    return sorted(set(base) | ({round(float(sigma_cal), 3)} if sigma_cal else set()))


def power(D, betas=(0., .15, .25, .35, .5), sigma_cal=None, place_share=.5, k_seeds=3, beta_a=(.11, .284), noise=None, reps=200, draws=400, seed=1):
    """Planted positive control on the ranked tier's places, from B's errors only (no arm value).
    Planted correction a = k + beta (n - k) + u_place + v_photo, n = -e_B, k = the best constant on this tier (power only).
    u, v ~ normal with variances place_share (sigma sd_f)^2 and (1 - place_share) (sigma sd_f)^2, sd_f = within-family SD of n (place-equal).
    sigma: the grid {.5, 1, 2, sigma_cal}; sigma_cal and place_share calibrated on C1's stored records (readout.py calibrate; frozen.json).
    Each replicate applies the marks of RULES §7 to the planted arm c: slope point and seed-widened lower bound, the gain over B + k (seed-widened),
    leave-one-family-out (slope >= .25 and gain still ahead without any one family), KILL (slope <= .15 and gain not ahead). The contrast c - a uses
    a planted arm a at each beta_a (C1's .11 on the benchmarks; .284 on ZEDD, RELLIS-3D and FIORD), with independent noise, the same redraws and
    seed widening as the marks."""
    g = np.random.default_rng(seed); W = []
    for R in D.values():
        c = collections.Counter(r['site'] for r in R); W += [(-r['e_B'], 1/len(D)/len(c)/c[r['site']]) for r in R]
    k = xc.weighted_median(*np.array(W).T); sd = {}
    for f, R in D.items():
        c = collections.Counter(r['site'] for r in R); w = np.array([1/c[r['site']] for r in R]); n = np.array([-r['e_B'] for r in R]); m = (w*n).sum()/w.sum(); sd[f] = math.sqrt((w*(n-m)**2).sum()/w.sum())
    grid = list(noise) if noise else noise_grid(sigma_cal); s_star = max(1., round(float(sigma_cal), 3)) if sigma_cal else 1.; out = {}

    def plant(key, b, s):
        for f, R in D.items():
            u = {q: g.normal(0, s*sd[f]*math.sqrt(place_share)) for q in {r['site'] for r in R}}
            for r in R:
                r[key] = k+b*(-r['e_B']-k)+u[r['site']]+g.normal(0, s*sd[f]*math.sqrt(1-place_share))
    for s in grid:
        for b in betas:
            Z = collections.defaultdict(list)
            for _ in range(reps):
                plant('_c', b, s); [plant(f'_a{ba}', ba, s) for ba in beta_a]
                sl, Cxx, Cxy = slope_draws(D, {'c': lambda r: r['_c'], **{f'a{ba}': (lambda r, ba=ba: r[f'_a{ba}']) for ba in beta_a}}, draws, int(g.integers(2**31)), parts=True)
                p, d = sl['c']; lo = widen(p, *ci(d), k_seeds)[0]
                P = gain_parts(D, lambda r: r['e_B']+k, lambda r: r['e_B']+r['_c'], draws, g); gp, gci = gain_from(P); glo = widen(gp, *gci, k_seeds)[0]
                lofo = len(D) < 2 or all(slope_without(Cxx, Cxy['c'], f) >= LOFO_SLOPE and widen(*(lambda q: (q[0], *q[1]))(gain_from(P, f)), k_seeds)[0] > 0 for f in D)
                pc = p >= PASS_SLOPE and lo > KILL_SLOPE and gp >= PASS_GAIN and glo > 0 and lofo
                Z['est'].append(p); Z['lo'].append(lo); Z['gain'].append(gp); Z['gain_ok'].append(gp >= PASS_GAIN and glo > 0); Z['lofo'].append(lofo); Z['pass_c'].append(pc)
                Z['kill'].append(p <= KILL_SLOPE and glo <= 0)
                for ba in beta_a:
                    pa, da = sl[f'a{ba}']; con = widen(p-pa, *ci(d-da), k_seeds)[0] > 0; Z[f'contrast_{ba}'].append(con); Z[f'pass_{ba}'].append(pc and con)
            est = np.array(Z['est'])
            out[f'noise {s}, beta {b}'] = dict(mean=float(est.mean()), sd=float(est.std()), p_slope_point=float((est >= PASS_SLOPE).mean()), p_slope_le_kill=float((est <= KILL_SLOPE).mean()),
                                               p_lb_above_kill=float(np.mean(np.array(Z['lo']) > KILL_SLOPE)), p_gain=float(np.mean(Z['gain_ok'])), p_lofo=float(np.mean(Z['lofo'])),
                                               p_pass_c=float(np.mean(Z['pass_c'])), p_kill=float(np.mean(Z['kill'])), mean_gain=float(np.mean(Z['gain'])),
                                               **{f'p_contrast_a{ba}': float(np.mean(Z[f'contrast_{ba}'])) for ba in beta_a}, **{f'p_pass_a{ba}': float(np.mean(Z[f'pass_{ba}'])) for ba in beta_a})
    for R in D.values():
        for r in R:
            for key in [q for q in r if q.startswith('_')]:
                r.pop(key)
    q, z = out.get(f'noise {s_star}, beta 0.35'), out.get(f'noise {s_star}, beta 0.0'); sees = bool(q and abs(q['mean']-.35) <= .05 and q['p_slope_le_kill'] <= .05 and q['p_lb_above_kill'] >= .80)
    pp = {f'c beta {b}': dict(c_conditions_only=qc['p_pass_c'], **{f'with_contrast_a_beta_{ba}': qc[f'p_pass_a{ba}'] for ba in beta_a})
          for b in (.15, .35, .5) if sigma_cal and (qc := out.get(f'noise {round(float(sigma_cal), 3)}, beta {b}'))} or None
    false_pass = max(pp.get('c beta 0.15', {}).get(f'with_contrast_a_beta_{ba}', 1.0) for ba in beta_a) if pp else 1.0
    return dict(table=out, k_dev_power_only=k, sd_needed=sd, families=len(D), places=sum(len({r['site'] for r in R}) for R in D.values()), photos=sum(len(R) for R in D.values()),
                sigma_cal=sigma_cal, place_share=place_share, sigma_star=s_star, k_seeds=k_seeds, beta_a=list(beta_a), created=time.time(),
                positive_control_passes=sees, kill_powered=bool(sees and z and z['p_kill'] >= .80),
                p_pass_at_cal=pp, false_pass_at_015=false_pass,
                design_can_pass=bool(pp and pp.get('c beta 0.5', {}).get(f'with_contrast_a_beta_{beta_a[0]}', 0) >= .8 and false_pass <= .05),
                rule=f'at noise max(1, sigma_cal) = {s_star}: passes if |mean - .35| <= .05, P(slope <= .15) <= .05 and P(widened lower bound > .15) >= .80 at beta .35; '
                     'kill powered if also P(KILL | beta 0) >= .80 (KILL = slope <= .15 and gain over B + k not ahead). P(PASS) at sigma_cal is printed for c at beta .35 '
                     '(at most about .5 by construction: the point must reach .35) and .5; design_can_pass: P(PASS | c beta .5, a beta '
                     f'{beta_a[0]}, sigma_cal) >= .8 and P(PASS | c beta .15, any a beta, sigma_cal) <= .05, PASS with every condition of RULES §7 (the gain against the tier\'s best constant, power only)')


def pvar(S):
    """S: one array per place. -> (variance with places equal and photos equal within a place, its between-place part)"""
    m = np.array([v.mean() for v in S]); mu = m.mean(); return float(np.mean([((v-mu)**2).mean() for v in S])), float(((m-mu)**2).mean())


def calibrate(run_dirs, sets, draws=2000):
    """Review A F4: the planted control's noise from C1's stored away records (RUNS/b<seed>/panel/<set>.jsonl: id, v, scene, e_old, e_new; whole photos v = 0).
    Per photo n = -e_old (C1's base error), a = mean over seeds of (e_new - e_old) (C1's applied correction; seeds averaged as in the slope).
    Places: scene, except RELLIS-3D by drive (the tier's place, DEV_TIER.md §2). beta = the pooled within-family slope (slope_draws).
    Residual u = (a - abar_f) - beta (n - nbar_f), means place-equal within family f.
    sigma_cal = sqrt(sum_f Var_f(u) / sum_f Var_f(n)); place_share = sum_f Var_between_f(u) / sum_f Var_f(u) (Var_f: places equal, photos equal within a place).
    n_place_share = the same split of n (used only by the Mac projection). Truth noise in n is inside both (it is not separated)."""
    E = {}
    for d in run_dirs:
        for s in sets:
            for r in xc.read_jsonl(f'{d}/panel/{s}.jsonl'):
                if r.get('v', 0) == 0:
                    q = E.setdefault((s, r['id']), dict(family=s, site=f"{s}/{r['scene'].rsplit('_b', 1)[0] if s == 'RELLIS-3D' else r['scene']}", e_B=r['e_old'], new=[]))
                    assert q['e_B'] == r['e_old'], 'C1 seeds disagree on the base error'; q['new'].append(r['e_new'])
    assert all(len(q['new']) == len(run_dirs) for q in E.values()), 'a photo without every seed'
    rows = [dict(q, a=float(np.mean(q['new']))-q['e_B']) for q in E.values()]; D = by_family(rows)
    (b, bd), = slope_draws(D, {'a': lambda r: r['a']}, draws).values(); V = collections.defaultdict(float); per = {}
    for f, R in D.items():
        S = collections.defaultdict(list); [S[r['site']].append((-r['e_B'], r['a'])) for r in R]; S = [np.array(v) for v in S.values()]
        mn, ma = np.mean([v[:, 0].mean() for v in S]), np.mean([v[:, 1].mean() for v in S])
        vn, bn = pvar([v[:, 0] for v in S]); vu, bu = pvar([v[:, 1]-ma-b*(v[:, 0]-mn) for v in S])
        V['n'] += vn; V['n_between'] += bn; V['u'] += vu; V['u_between'] += bu
        per[f] = dict(places=len(S), photos=len(R), sd_n=math.sqrt(vn), sigma=math.sqrt(vu/vn), place_share=bu/vu if vu else None, n_place_share=bn/vn)
    return dict(sets=list(sets), runs=[os.path.abspath(d) for d in run_dirs], slope=b, slope_ci=ci(bd), sigma_cal=math.sqrt(V['u']/V['n']), place_share=V['u_between']/V['u'],
                n_place_share=V['n_between']/V['n'], families=per, photos=len(rows), places=sum(p['places'] for p in per.values()))


def probe(targets, root, arm, CLS, keys):
    """Ridge on B's frozen class token -> c*, fitted on the arm's whole training photos (weights of the sampler), lambda by 5-fold place-grouped CV on them."""
    rows = xc.arm_rows(xc.read_jsonl(targets), arm); cls = {}
    for s in sorted({r['shard'] for r in rows}):
        z = np.load(f'{root}/x38a/base/shard-{s:06d}.npz'); cls.update({k: c for k, j, c in zip(z['key'].tolist(), z['j'].tolist(), z['cls']) if j == 0})
    X = np.array([cls[r['key']] for r in rows], np.float64); y = np.array([r['cstar'] for r in rows]); w = xc.row_weights(rows); mu, sd = X.mean(0), X.std(0)+1e-6; X = (X-mu)/sd
    fold = np.array([int(xc.hashlib.sha256(r['place'].encode()).hexdigest()[:8], 16) % 5 for r in rows])

    def solve(Xa, ya, wa, lam):
        xm, ym = (wa[:, None]*Xa).sum(0)/wa.sum(), (wa*ya).sum()/wa.sum(); Xc = Xa-xm; beta = np.linalg.solve(Xc.T @ (wa[:, None]*Xc)+lam*np.eye(Xa.shape[1]), Xc.T @ (wa*(ya-ym))); return beta, ym-xm @ beta
    cv = {}
    for lam in 10.**np.arange(-2, 5):
        err = 0.
        for k in range(5):
            tr = fold != k; b, c0 = solve(X[tr], y[tr], w[tr], lam); err += (w[~tr]*np.abs(X[~tr] @ b+c0-y[~tr])).sum()
        cv[float(lam)] = err/w.sum()
    lam = min(cv, key=cv.get); b, c0 = solve(X, y, w, lam); Xd = (np.array([CLS[k] for k in keys], np.float64)-mu)/sd
    return dict(zip(keys, (Xd @ b+c0).tolist())), dict(arm=arm, rows=len(rows), lam=lam, cv_mae=cv)


# ---------------------------------------------------------------- verdict
def is_home(r):
    """C1 gate/stop sites of the five training families (prep_dev.py heldout, or ingest_c1.py's home.json): reported, never ranked"""
    return r['role'] != 'rank' and r['family'].split(':')[-1].split('-')[0] in xc.KEEP_FAMILIES


def per_seed(names):
    return lambda r: np.array([r['c'][n] for n in names])


def oracle_k(D):
    """the constant that minimises B's mean |e| on these photos (places equal within a family, families equal): a dev-oracle, diagnostic only"""
    W = []
    for R in D.values():
        c = collections.Counter(r['site'] for r in R); W += [(-r['e_B'], 1/len(D)/len(c)/c[r['site']]) for r in R]
    return xc.weighted_median(*np.array(W).T)


def validity(a):
    """RULES §6-7 validity check, early: arm a's home slope from runs a0-a2 (with the decision file's run tag) only, before any other arm is trained.
    Reads no ranked row. Exit 0 passes, 4 fails (the §6 amendment), 2 refused (home coverage < 99%, runs that differ, no such dev parts)."""
    runs, tag = xc.decision_runs(a.decision, 'validity'); man = xc.pinned_manifest(a.manifest)
    R, _, _, _, meta, info = load_dev(a.dev, runs); A = arms_of(meta); cov = coverage(R, man, is_home); bad = run_check(meta, tag)
    if cov['share'] < COVERAGE:
        xc.stop(f'home coverage {cov["share"]:.4f} < {COVERAGE} ({cov["scored"]} of {cov["expected"]} photos): score the missing dev parts first')
    if bad:
        xc.stop(f'the runs differ: {bad}')
    D = by_family([r for r in R if 'fail' not in r and is_home(r)]); sl = slope_draws(D, {arm: per_seed(names) for arm, names in A.items()})
    o = dict(runs=runs, dev_parts=info, coverage=cov, families={f: dict(photos=len(R_), places=len({r['site'] for r in R_})) for f, R_ in D.items()},
             slope={arm: dict(point=p, ci=widen(p, *ci(d), len(A[arm])), ci_unwidened=ci(d), seeds=sorted(meta[n]['seed'] for n in A[arm])) for arm, (p, d) in sl.items()})
    ha = o['slope'].get('a'); o['passes'] = bool(ha and ha['seeds'] == list(xc.SEEDS) and ha['point'] >= HOME_SLOPE and ha['ci'][0] > 0)
    xc.write_atomic(a.out, json.dumps(o, indent=1, default=float)); print('VALIDITY', json.dumps(dict(passes=o['passes'], a=ha), default=float), flush=True); return 0 if o['passes'] else 4


def verdict(a):
    runs, tag = xc.decision_runs(a.decision, 'verdict'); man = xc.pinned_manifest(a.manifest)
    R, Q, QZ, CLS, meta, info = load_dev(a.dev, runs); A = arms_of(meta); P = json.load(open(a.power)); C = load_controls(a.controls)
    o = dict(runs=meta, arms=A, dev_parts=info, power=dict(file=os.path.abspath(a.power), sha256=xc.file_sha256(a.power),
                                                           **{k: P.get(k) for k in ('positive_control_passes', 'kill_powered', 'design_can_pass', 'p_pass_at_cal', 'sigma_cal', 'created')}))
    ok = [r for r in R if 'fail' not in r]; o['photos'] = {role: dict(total=sum(r['role'] == role for r in R), failed=sum(r['role'] == role and 'fail' in r for r in R)) for role in sorted({r['role'] for r in R})}
    o['coverage'] = dict(rank=coverage(R, man, lambda v: v['role'] == 'rank'), home=coverage(R, man, is_home)); o['run_check'] = run_check(meta, tag)
    for r in ok:
        r['q'] = Q[r['set'], r['id']]; r['qz'] = QZ[r['set'], r['id']]
        for name, cc in C.items():
            if (r['set'], r['id']) in cc:
                r.setdefault('ctl', {})[name] = cc[r['set'], r['id']]
    groups = dict(rank=by_family([r for r in ok if r['role'] == 'rank']), home=by_family([r for r in ok if is_home(r)]), report=by_family([r for r in ok if r['role'] != 'rank' and not is_home(r)]))
    bad = [f for f in groups['rank'] if any(k.lower() in f.lower() for k in xc.KEEP_FAMILIES)]; assert not bad, f'ranked families that X38a trains on: {bad}'
    seeds = {arm: [meta[n]['seed'] for n in names] for arm, names in A.items()}; k = {arm: meta[names[0]]['k_own'] for arm, names in A.items()}
    o['probe'] = {}
    if a.targets:
        keys = [(r['set'], r['id']) for r in ok]
        for arm in ('a', 'c'):
            pr, pinfo = probe(a.targets, a.root, arm, CLS, keys); o['probe'][f'probe_{arm}'] = pinfo
            for r in ok:
                r['c'][f'probe_{arm}'] = pr[r['set'], r['id']]
    models = {arm: per_seed(names) for arm, names in A.items()}; models.update({p: per_seed([p]) for p in o['probe']}); ns = {m: len(A.get(m, [m])) for m in models}
    for arm, names in A.items():        # review B F8: the untrained tower with its arm's head bias, c0 = ln S0 + bias0 - ln s_B (reported)
        if all(meta[n].get('head') == 'reg' and meta[n].get('bias0') is not None for n in names):
            models[f'S0_{arm}'] = lambda r, b=np.array([meta[n]['bias0'] for n in names]): r['ln_S0']+b-r['ln_s_B']; ns[f'S0_{arm}'] = len(names)
    e = lambda m: (lambda r: r['e_B']+models[m](r)); ab = lambda m: (lambda r: xc.absrel_q(r['q'], models[m](r)))
    for gname, D in groups.items():
        if not D:
            continue
        G = o[gname] = dict(families={f: dict(photos=len(R_), places=len({r['site'] for r in R_})) for f, R_ in D.items()}); ko = oracle_k(D)
        sl, Cxx, Cxy = slope_draws(D, models, parts=True); tx = sum(v[0] for v in Cxx.values()); G['family_weight'] = {f: float(v[0]/tx) for f, v in Cxx.items()}
        G['slope'] = {m: dict(point=p, ci=widen(p, *ci(d), ns[m]), ci_unwidened=ci(d), seeds=ns[m],
                              family_average=c1_audit.audit({f: [dict(site=r['site'], old=r['e_B'], new=r['e_B']+models[m](r)) for r in R_] for f, R_ in D.items()}, 200)['family_average'] if len(D) > 2 else None)
                      for m, (p, d) in sl.items()}
        G['slope_per_seed'] = {f'{arm}{s}': slope_draws(D, {'x': lambda r, n=n: r['c'][n]})['x'][0] for arm, names in A.items() for s, n in zip(seeds[arm], names)}
        G['slope_diff'] = {f'{x}-{y}': dict(point=sl[x][0]-sl[y][0], ci=widen(sl[x][0]-sl[y][0], *ci(sl[x][1]-sl[y][1]), max(ns[x], ns[y])), paired_seeds=ns[x] == ns[y])
                           for x, y in (('c', 'a'), ('c', 'b'), ('b', 'a'), ('d', 'b'), ('d', 'c'), ('c48', 'c')) if x in sl and y in sl}
        G['size'] = {m: dict(over_B=gain(D, lambda r: r['e_B'], e(m)), over_B_own_constant=gain(D, lambda r, q=k.get(m, 0.): r['e_B']+q, e(m)) if m in k else None,
                             over_B_dev_oracle_constant_diagnostic=gain(D, lambda r: r['e_B']+ko, e(m)),
                             **{f'over_{c}': gain(D, lambda r, c=c: r.get('ctl', {}).get(c, {}).get('e'), e(m)) for c in C}) for m in models}
        G['absrel'] = {m: dict(over_B=gain(D, lambda r: xc.absrel_q(r['q'], 0.)[0], ab(m)), over_B_own_constant=gain(D, lambda r, q=k.get(m, 0.): xc.absrel_q(r['q'], q)[0], ab(m)) if m in k else None,
                               **{f'over_{c}': gain(D, lambda r, c=c: r.get('ctl', {}).get(c, {}).get('rel'), ab(m)) for c in C}) for m in models}
        G['effects'] = {n: dict(size=gain(D, e(y), e(x)), absrel=gain(D, ab(y), ab(x))) for n, (x, y) in dict(label_b_over_a=('b', 'a'), diversity_c_over_b=('c', 'b'), union_d_over_b=('d', 'b'),
                                                                                                    union_d_over_c=('d', 'c'), categorical_c48_over_c=('c48', 'c')).items() if x in models and y in models}
        if (q := G['effects'].get('label_b_over_a', {}).get('size')):     # review A F6: equivalent only if the widened interval lies within +-MDE80
            q['equivalent_within_mde80'] = bool(-q['mde80'] <= q['gain_w'][1] and q['gain_w'][2] <= q['mde80'])
        G['controls'] = {c: dict(size_vs_B=gain(D, lambda r: r['e_B'], lambda r, c=c: r.get('ctl', {}).get(c, {}).get('e'))) for c in C}
        G['k'] = dict(own=k, dev_oracle_diagnostic=ko)
        G['size_error'] = dict(B=site_mean_ci(D, lambda r: abs(r['e_B'])), **{f'B+k_own_{m}': site_mean_ci(D, lambda r, q=q: abs(r['e_B']+q)) for m, q in k.items()},
                               B_k_dev_oracle_diagnostic=site_mean_ci(D, lambda r: abs(r['e_B']+ko)),
                               **{m: site_mean_ci(D, lambda r, m=m: float(np.mean(np.abs(e(m)(r))))) for m in models}, **{c: site_mean_ci(D, lambda r, c=c: (lambda v: None if v is None else abs(v))(r.get('ctl', {}).get(c, {}).get('e'))) for c in C})
        fz = lambda m: (lambda r: None if r['zoom']['dz_B'] is None else float(np.mean([1+(r['zoom']['dz_B']+r['zoom']['c'][n]-r['c'][n])/math.log(xc.DEV_ZOOM) for n in A.get(m, [m])])))
        G['zoom_follow'] = dict(B=site_mean_ci(D, lambda r: None if r['zoom']['dz_B'] is None else 1+r['zoom']['dz_B']/math.log(xc.DEV_ZOOM)), **{m: site_mean_ci(D, fz(m)) for m in A})
        ez = lambda m: (lambda r: None if r['zoom']['e_B'] is None else r['zoom']['e_B']+np.array([r['zoom']['c'][n] for n in A[m]]))
        G['zoom_size'] = {m: gain(D, lambda r: r['zoom']['e_B'], ez(m)) for m in A}
        if 'moge2_vitb' in C:
            d = np.array([r['e_B']-r['ctl']['moge2_vitb']['e'] for R_ in D.values() for r in R_ if 'moge2_vitb' in r.get('ctl', {})])
            G['check_e_B_vs_evaluate'] = dict(n=int(len(d)), median_abs=float(np.median(np.abs(d))) if len(d) else None, p99_abs=float(np.percentile(np.abs(d), 99)) if len(d) else None)
        G['check_absrel_quantiles'] = dict(p99_abs=float(np.percentile([abs(xc.absrel_q(r['q'], 0.)[0]-r['rel_B']) for R_ in D.values() for r in R_], 99)))
        if gname == 'rank' and 'c' in models:       # review A F3: the mark must survive leaving out any one ranked family; InSpaceType by H2 type (reported)
            bk = lambda r: r['e_B']+k['c']; G['leave_one_family_out'] = {}
            for f in D:
                s_wo, g_wo = slope_without(Cxx, Cxy['c'], f), gain({q: R_ for q, R_ in D.items() if q != f}, bk, e('c'))
                G['leave_one_family_out'][f] = dict(slope_c=s_wo, gain_c_over_B_own_constant=g_wo and g_wo['gain_w'], ok=bool(s_wo >= LOFO_SLOPE and g_wo and g_wo['gain_w'][1] > 0))
            rr, nre = regroup([r for R_ in D.values() for r in R_], man, 'h2')
            if nre:
                Dh = by_family(rr); (ph, dh), = slope_draws(Dh, {'c': models['c']}).values()
                G['regroup_h2'] = dict(photos_regrouped=nre, slope_c=dict(point=ph, ci=widen(ph, *ci(dh), ns['c'])), gain_c_over_B_own_constant=gain(Dh, bk, e('c'))['gain_w'])
    rk = o.get('rank', {}); hm = o.get('home', {}); why = []; cov = o['coverage']['rank']['share']
    if cov < COVERAGE:
        why.append(f'ranked coverage {cov:.4f} < {COVERAGE} of the frozen manifest ({o["coverage"]["rank"]["scored"]} of {o["coverage"]["rank"]["expected"]} photos)')
    for arm in ('a', 'b', 'c'):
        if sorted(seeds.get(arm, [])) != list(xc.SEEDS):
            why.append(f'arm {arm} seeds {seeds.get(arm)} (need {list(xc.SEEDS)})')
    ha = hm.get('slope', {}).get('a')
    if not ha or ha['point'] < HOME_SLOPE or ha['ci'][0] <= 0:
        why.append(f'arm a home slope {ha and round(ha["point"], 3)} {ha and [round(v, 3) for v in ha["ci"]]}: the tower does not learn at home (recipe failure)')
    if o['run_check']:
        why.append(f'the runs differ: {o["run_check"]}')
    if P.get('created') is None or any(t is None or t <= P['created'] for t in info['finished']):
        why.append('power.json was not written before the arms\' dev output (RULES §7)')
    sc, sa, con = rk.get('slope', {}).get('c'), rk.get('slope', {}).get('a'), rk.get('slope_diff', {}).get('c-a')
    gc = (rk.get('size', {}).get('c') or {}).get('over_B_own_constant'); lofo = rk.get('leave_one_family_out') or {}
    if why or not (sc and sa and con and gc):
        o['verdict'] = dict(mark='INVALID', why=why or ['arm a or c missing on ranked dev'], slope_a_ranked=sa)
    else:
        g = gc['gain_w']; cond = dict(slope_point=sc['point'] >= PASS_SLOPE, slope_lower_bound=sc['ci'][0] > KILL_SLOPE, contrast_c_minus_a=con['ci'][0] > 0,
                                      gain_point=g[0] >= PASS_GAIN, gain_lower_bound=g[1] > 0, leave_one_family_out=bool(lofo) and all(v['ok'] for v in lofo.values()))
        if all(cond.values()):
            mark, note = 'PASS', ('recipe' if sa['point'] >= PASS_SLOPE else 'consensus')
        elif sc['point'] <= KILL_SLOPE and not g[1] > 0:
            mark, note = ('KILL', None) if P.get('kill_powered') else ('UNCLEAR', 'kill not powered')
        else:
            mark, note = 'UNCLEAR', ('slope <= .15 with the gain ahead: between-family transfer only' if sc['point'] <= KILL_SLOPE else f'not met: {[c for c, v in cond.items() if not v]}')
        near = [dict(bound=n, value=v, threshold=t) for n, v, t, m in [('slope c, lower bound', sc['ci'][0], KILL_SLOPE, MARGIN_SLOPE), ('slope c - a, lower bound', con['ci'][0], 0., MARGIN_SLOPE),
                                                                     ('gain c over B + k_own(c), lower bound', g[1], 0., MARGIN_GAIN)]
                + [(f'without {f}: gain lower bound', v['gain_c_over_B_own_constant'][1], 0., MARGIN_GAIN) for f, v in lofo.items() if v['gain_c_over_B_own_constant']] if abs(v-t) <= m]
        o['verdict'] = dict(mark=mark, attributed_to=note if mark == 'PASS' else None, note=None if mark == 'PASS' else note, conditions=cond, slope_c=sc, slope_a_ranked=sa, contrast_c_minus_a=con,
                            gain_c_over_B_own_constant=g, k_own_c=k['c'], leave_one_family_out=lofo, near_threshold=near)
    o['params'] = {n: m.get('params_used') for n, m in meta.items()}
    bp = sorted({q['b_params'] for q in (json.load(open(p_)) for p_ in glob.glob(f'{a.dev}/dev_*of*.meta.json')) if sorted(q['runs']) == sorted(runs) and q.get('b_params')})   # counted by dev_score.py
    o['b_params_measured'] = bp or None; o['b_params'] = a.b_params or (bp[0] if len(bp) == 1 else None)
    if o['b_params']:
        o['params_total_max'] = o['b_params']+max(v for v in o['params'].values() if v); o['params_within_cap'] = o['params_total_max'] <= xc.PARAM_CAP
    o['code_digest'] = xc.code_identity()[0]; o['manifest_sha256'] = xc.frozen()['MANIFEST_SHA256']
    xc.write_atomic(a.out, json.dumps(o, indent=1, default=float)); print(json.dumps(o['verdict'], default=float), flush=True)
    if o['run_check']:
        xc.stop(f'the runs differ (readout written, mark INVALID): {o["run_check"]}')
    return 0


def export(a):
    """evaluate.py-style records for nextgen/judge.py (the recount): models x38a_B, x38a_<run>, x38a_Bk_<arm> (B + its own constant); frames W and Z (the 1.5x zoom)."""
    runs, _ = xc.decision_runs(a.decision, 'verdict'); xc.pinned_manifest(a.manifest)
    R, Q, QZ, _, meta, _ = load_dev(a.dev, runs); A = arms_of(meta); k = {arm: meta[names[0]]['k_own'] for arm, names in A.items()}; out = []
    for r in R:
        if 'fail' in r:
            continue
        for fr, src, q in (('W', r, Q[r['set'], r['id']]), ('Z', r['zoom'], QZ[r['set'], r['id']])):
            if src.get('e_B') is None:
                continue
            base = dict(set=r['set'], id=r['id'], place=r['place'], frame=fr, cam='U', level='top', n=src['n'], n_truth=src['n_truth'], last=True)
            out.append(dict(base, model='x38a_B', e=src['e_B'], rel=src['rel_B']))
            out += [dict(base, model=f'x38a_{n}', e=src['e_B']+src['c'][n], rel=float(xc.absrel_q(q, src['c'][n])[0])) for n in meta]
            out += [dict(base, model=f'x38a_Bk_{arm}', e=src['e_B']+v, rel=float(xc.absrel_q(q, v)[0])) for arm, v in k.items()]
    os.makedirs(a.out, exist_ok=True); xc.write_atomic(f'{a.out}/x38a_records.jsonl', ''.join(json.dumps(x)+'\n' for x in out)); print(len(out), 'records', flush=True); return 0


def power_cmd(a):
    """RULES §7: B's errors on the frozen manifest's ranked photos (Y3's moge2_vitb evaluate.py records, or a B-only dev pass), never an arm value;
    noise calibration from frozen.json. Refused below 99% coverage."""
    man = xc.pinned_manifest(a.manifest); M = json.load(open(man)); F = xc.frozen()
    rank = {(s, i): (v.get('family', s), f'{s}/{pl}') for s, v in M['sets'].items() if v['role'] == 'rank' for i, pl in v['photos']}
    if a.b_records:
        E, seen = {}, set()
        for p_ in sorted(glob.glob(os.path.expandvars(a.b_records))):
            for r in xc.read_jsonl(p_):
                seen.add(r.get('model'))
                if r.get('frame', 'W') == 'W' and r.get('cam', 'U') == 'U' and r.get('level', 'top') == 'top' and r.get('e') is not None:
                    E[r['set'], r['id']] = r['e']
        if seen != {xc.B_NAME}:
            xc.stop(f'--b-records hold the models {sorted(map(str, seen))}, not {xc.B_NAME} alone')
        src = dict(b_records=a.b_records)
    elif a.dev:
        Rd, _, _, _, _, info = load_dev(a.dev, [])          # a B-only pass: it holds no run, so no arm value is read
        E = {(r['set'], r['id']): r['e_B'] for r in Rd if 'fail' not in r}; src = dict(dev=os.path.abspath(a.dev), parts=info['parts'])
    else:
        xc.stop('power needs --b-records or --dev (a B-only dev pass)')
    R = [dict(set=s, id=i, family=f, site=site, e_B=E[s, i]) for (s, i), (f, site) in rank.items() if (s, i) in E]; cov = len(R)/max(len(rank), 1)
    if cov < COVERAGE:
        xc.stop(f'B errors for {len(R)} of {len(rank)} ranked photos ({cov:.4f} < {COVERAGE})')
    o = power(by_family(R), sigma_cal=F['sigma_cal'], place_share=F['place_share']); o.update(source=src, coverage=cov, manifest_sha256=F['MANIFEST_SHA256'], code_digest=xc.code_identity()[0])
    xc.write_atomic(a.out, json.dumps(o, indent=1)); print(json.dumps({q: o[q] for q in ('positive_control_passes', 'kill_powered', 'design_can_pass', 'p_pass_at_cal', 'families', 'places', 'photos')}), flush=True)
    print(json.dumps(o['table'][f"noise {o['sigma_star']}, beta 0.35"]), flush=True); return 0


def main(argc: int, *argv: str) -> int:
    p = argparse.ArgumentParser(prog='readout.py'); p.add_argument('cmd', choices=('calibrate', 'power', 'verdict', 'export', 'validity')); p.add_argument('--out', required=True)
    p.add_argument('--dev'); p.add_argument('--manifest'); p.add_argument('--decision'); p.add_argument('--power'); p.add_argument('--controls'); p.add_argument('--targets'); p.add_argument('--root')
    p.add_argument('--b-params', type=int); p.add_argument('--b-records'); p.add_argument('--c1'); p.add_argument('--sets', default='ZEDD,RELLIS-3D,FIORD'); a = p.parse_args(list(argv[1:]))
    if a.cmd == 'calibrate':
        o = calibrate(sorted(glob.glob(f'{a.c1}/b[0-9]')), a.sets.split(',')); xc.write_atomic(a.out, json.dumps(o, indent=1)); print(json.dumps({q: o[q] for q in ('slope', 'slope_ci', 'sigma_cal', 'place_share', 'n_place_share', 'photos', 'places')}), flush=True); return 0
    if not a.manifest:
        p.error(f'{a.cmd} needs --manifest (the frozen dev manifest)')
    if a.cmd == 'power':
        return power_cmd(a)
    if not (a.dev and a.decision):
        p.error(f'{a.cmd} needs --dev and --decision')
    if a.cmd == 'export':
        return export(a)
    if a.cmd == 'validity':
        return validity(a)
    if not a.power:
        p.error('verdict needs --power (run "power" first)')
    return verdict(a)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
