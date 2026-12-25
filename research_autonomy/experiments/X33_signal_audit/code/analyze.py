"""X33 verdict and tables (RULES.md sections 5-7), from the job's files only.
usage: python analyze.py <out dir> <verdict.json> [<X32 results/run1/fisher.json>]
The verdict of record is this program run with X32's fisher.json (the gradient-pass cross-check); without it the check is 'not run'."""
import json
import math
import os

import numpy as np
from scipy.stats import rankdata

N, SEED, B = 24, 20261225, 10000
VERDICT = ('a_fisher', 'b_obd', 'c_delta', 'd_influence')
RANDOM, BASE = 'e_random', 'f_index'
DESC = ('b_full', 'g_gate', 'h_svd_obd', 'h_svd_full', 't1_w', 't1_gate', 'taps', 'planted_04')
PHOTO_SIGNALS = ('a_fisher', 'b_obd', 'd_influence', 'b_full', 'g_gate', 'h_svd_obd', 'h_svd_full', 't1_w', 't1_gate')
FIELDS = ('K_absrel', 'U_absrel', 'K_lns', 'U_lns', 'K_absmed', 'U_absmed')
TAPS = (5, 11, 17, 23)
PROTOCOL = ('MoGe-2 ViT-L, 3600 tokens, fp32; KITTI 750x375 (X32 photos), NYUv2 640x480; raw metric depth, no alignment '
            '(absmed: scale removed per photo, description); K = true camera given, U = not given; cost = metric(arm) - metric(full), '
            'mean over photos; Spearman over the 24 blocks; intervals: 10,000 redraws of blocks and places, percentile')
MIN_INDOOR, MIN_HELD = 48, 21


# ---------------------------------------------------------------- loading
def raw(r, field):
    cam, what = field.split('_')
    return r[f'{cam}_absrel'] if what == 'absrel' else abs(r[f'{cam}_e']) if what == 'lns' else r[f'{cam}_absrel_med']


def load_records(path):
    """R[phase][arm][id] = line. order[phase] = ids whose full pass succeeded, in file order. A failed arm (line with 'error') later takes
    the phase's worst finite value of the metric (RULES section 2); a photo whose full pass failed is left out and counted."""
    R, order, place = {}, {}, {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            R.setdefault(r['phase'], {}).setdefault(r['arm'], {})[r['id']] = r
            if r['arm'] == 'full' and 'error' not in r:
                order.setdefault(r['phase'], []).append(r['id']); place.setdefault(r['phase'], {})[r['id']] = r['place']
    for ph, A in R.items():
        ok = [r for arm in A.values() for r in arm.values() if 'error' not in r]
        A['_worst'] = {f: max(raw(r, f) for r in ok) for f in FIELDS} if ok else {}
    return R, order, place


def value(A, r, field):
    return A['_worst'][field] if 'error' in r else raw(r, field)


def cost(R, order, place, phase, kind, field='K_absrel'):
    """Per photo and block: metric(arm kind_b) - metric(full), on the photos with a full pass and all 24 arms of the kind."""
    if phase not in R or phase not in order:
        return [], [], np.zeros((0, N))
    A = R[phase]; ids = [i for i in order[phase] if all(i in A.get(f'{kind}{b}', {}) for b in range(N))]
    D = np.array([[value(A, A[f'{kind}{b}'][i], field)-value(A, A['full'][i], field) for b in range(N)] for i in ids]).reshape(len(ids), N)
    return ids, [place[phase][i] for i in ids], D


def failures(R, phase):
    if phase not in R:
        return {}
    return {arm: sum('error' in r for r in rs.values()) for arm, rs in R[phase].items() if arm != '_worst' and any('error' in r for r in rs.values())}


def bad_pixels(R, phase):
    """Description (AGENTS section 6): per arm, the share of valid pixels whose prediction was not finite or <= 0, K and U."""
    if phase not in R:
        return {}
    out = {}
    for arm, rs in R[phase].items():
        if arm == '_worst':
            continue
        ok = [r for r in rs.values() if 'error' not in r]
        n = sum(r['K_n'] for r in ok)
        out[arm] = dict(K=sum(r['K_bad'] for r in ok)/n if n else None, U=sum(r['U_bad'] for r in ok)/n if n else None)
    return out


def photo_signals(sig, ids):
    """Per-photo, per-block quantities whose mean over photos is the signal. Rows follow ids."""
    out = {}
    if 'ids' in sig:
        ix = [sig['ids'].index(i) for i in ids]
        st = {k: np.asarray(sig[k], dtype=float)[ix] for k in ('g2', 'g2w2', 'gw', 'g2dw2', 'gdw')}
        nm = np.asarray(sig['numel'], dtype=float); gate = np.asarray(sig['gate'], dtype=float)[ix]
        out = dict(a_fisher=(st['g2']*nm).sum(-1)/nm.sum(), b_obd=st['g2w2'].sum(-1), b_full=0.5*st['gw'].sum(-1)**2,
                   g_gate=0.5*gate.sum(-1)**2, h_svd_obd=st['g2dw2'].sum(-1), h_svd_full=0.5*st['gdw'].sum(-1)**2,
                   t1_w=-st['gw'].sum(-1), t1_gate=-gate.sum(-1))
    if sig.get('bi'):
        bix = [sig['bi_ids'].index(i) for i in ids]
        out['d_influence'] = np.asarray(sig['bi'], dtype=float)[bix]
    return out


def fixed_signals(dino, planted):
    out = dict(e_random=np.random.default_rng([SEED, 33, 5]).random(N), f_index=float(N-1)-np.arange(N, dtype=float),
               taps=np.array([1.0 if b in TAPS else 0.0 for b in range(N)]))
    if dino.get('ok'):
        out['c_delta'] = np.asarray(dino['delta'], dtype=float)
    for k in ('planted', 'planted_04'):
        if k in (planted or {}):
            out[k] = np.asarray(planted[k]['signal'], dtype=float)
    return out


# ---------------------------------------------------------------- statistics
def spearman(x, y):
    a, b = rankdata(x), rankdata(y); a = a-a.mean(); b = b-b.mean()
    d = math.sqrt((a*a).sum()*(b*b).sum())
    return float((a*b).sum()/d) if d > 0 else float('nan')


def row_spearman(X, Y):
    a, b = rankdata(X, axis=1), rankdata(Y, axis=1)
    a = a-a.mean(1, keepdims=True); b = b-b.mean(1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))


def cluster_weights(places, rng, b=B):
    """Each redraw draws the places with replacement; a photo's weight is the number of times its place was drawn."""
    u = {p: k for k, p in enumerate(dict.fromkeys(places))}; pc = np.array([u[p] for p in places]); k = len(u)
    cnt = np.zeros((b, k)); np.add.at(cnt, (np.repeat(np.arange(b), k), rng.integers(k, size=b*k)), 1)
    return cnt[:, pc]


def wmean(Wt, P):
    return (Wt@P)/Wt.sum(1, keepdims=True)


def gather(X, bidx):
    return X[np.arange(X.shape[0])[:, None], bidx]


def interval(r, level=95.0):
    if np.all(np.isnan(r)):
        return float('nan'), float('nan')
    lo, hi = np.nanpercentile(r, [(100-level)/2, 100-(100-level)/2])
    return float(lo), float(hi)


def perm_p(g, s, rng, n=B):
    obs = spearman(g, s)
    if not np.isfinite(obs):
        return float('nan')
    rg = rankdata(g); rg = rg-rg.mean(); rs = rankdata(s)
    P = np.array([rng.permutation(rs) for _ in range(n)]); P = P-P.mean(1, keepdims=True)
    r = (P@rg)/np.sqrt((P*P).sum(1)*(rg*rg).sum())
    return float((1+(r >= obs-1e-12).sum())/(n+1))


def partial(r_sg, r_sd, r_gd):
    d = (1-r_sd**2)*(1-r_gd**2)
    return (r_sg-r_sd*r_gd)/math.sqrt(d) if d > 0 else float('nan')     # nan: the signal (or the cost) is a monotone function of depth


def partial_boot(gb, sb, db):
    r_sg, r_sd, r_gd = row_spearman(sb, gb), row_spearman(sb, db), row_spearman(gb, db)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (r_sg-r_sd*r_gd)/np.sqrt((1-r_sd**2)*(1-r_gd**2))


class Domain:
    """One photo set: removal costs from one phase, SVD costs from another (or the same), per-photo signals, and one fixed set of
    redraw weights over the removal phase's photos, shared by every comparison."""
    def __init__(self, R, order, place, ph_skip, ph_svd, sig, rng):
        self.ids, self.D = {}, {}
        for kind, ph in (('skip', ph_skip), ('svd', ph_svd)):
            for field in FIELDS:
                ids, pl, D = cost(R, order, place, ph, kind, field)
                self.ids[kind] = ids; self.D[kind, field] = D
        self.base = self.ids['skip'] or self.ids['svd']
        bset = set(self.base)
        for kind in ('skip', 'svd'):                  # SVD photos are a prefix of the removal photos (same order); keep only shared ones
            keep = [k for k, i in enumerate(self.ids[kind]) if i in bset]
            self.ids[kind] = [self.ids[kind][k] for k in keep]
            for field in FIELDS:
                self.D[kind, field] = self.D[kind, field][keep]
        ph0 = ph_skip if self.ids['skip'] else ph_svd
        self.places_base = [place[ph0][i] for i in self.base] if self.base else []
        self.W = cluster_weights(self.places_base, rng) if self.base else None
        self.P = photo_signals(sig, self.base) if sig and self.base else {}

    def n(self, kind):
        return len(self.ids[kind])

    def gt_point(self, kind, field='K_absrel'):
        return self.D[kind, field].mean(0)

    def gt_boot(self, kind, field='K_absrel'):
        ix = [self.base.index(i) for i in self.ids[kind]]
        return wmean(self.W[:, ix], self.D[kind, field])

    def sig_point(self, name, fixed):
        return fixed[name] if name in fixed else self.P[name].mean(0)

    def sig_boot(self, name, fixed):
        return np.broadcast_to(fixed[name], (B, N)) if name in fixed else wmean(self.W, self.P[name])

    def has(self, name, fixed):
        return name in fixed or name in self.P


def corr_table(dom, kind, field, names, fixed, bidx, rng_perm, levels=(95.0, 98.75)):
    g, gb = dom.gt_point(kind, field), gather(dom.gt_boot(kind, field), bidx); t = {}
    db = gather(np.broadcast_to(fixed[BASE], (B, N)), bidx)
    for s in names:
        if not dom.has(s, fixed):
            t[s] = dict(measured=False); continue
        sp, sb = dom.sig_point(s, fixed), gather(dom.sig_boot(s, fixed), bidx); rb = row_spearman(gb, sb)
        pb = partial_boot(gb, sb, db)
        t[s] = dict(measured=True, rho=spearman(g, sp), lo=interval(rb, levels[0])[0], hi=interval(rb, levels[0])[1],
                    lo_bonf=interval(rb, levels[1])[0], hi_bonf=interval(rb, levels[1])[1], nan_draws=int(np.isnan(rb).sum()),
                    p_perm=perm_p(g, sp, rng_perm), finite=bool(np.all(np.isfinite(sp))), boot=rb,
                    partial_given_index=dict(rho=partial(spearman(sp, g), spearman(sp, fixed[BASE]), spearman(g, fixed[BASE])),
                                             lo=interval(pb)[0], hi=interval(pb)[1]))
    if BASE in t and t[BASE].get('measured'):
        for s in names:
            if t[s].get('measured') and s != BASE:
                lo, hi = interval(t[s]['boot']-t[BASE]['boot'])
                t[s]['minus_index'] = dict(mean=float(np.nanmean(t[s]['boot']-t[BASE]['boot'])), lo=lo, hi=hi, beats=bool(lo > 0))
    return t


def brief_bar(v):
    return bool(v.get('measured') and v['rho'] >= 0.6 and v['lo'] > 0.3 and v['p_perm'] < 0.05)


def judge(t, names):
    """RULES section 5 over the measured verdict signals. Returns (outcome, passing, brief_only)."""
    meas = [s for s in names if t[s].get('measured')]
    brief = [s for s in meas if brief_bar(t[s])]
    passing = [s for s in brief if t[s].get('minus_index', {}).get('beats')]
    zero = bool(meas) and all(t[s]['lo'] <= 0 <= t[s]['hi'] for s in meas)
    if passing:
        out = 'PASS' if any(t[s]['lo_bonf'] > 0.3 for s in passing) else 'PASS (95 %), not robust to testing four signals'
    else:
        out = 'DEPTH ONLY' if brief else 'KILL' if zero else 'NEITHER'
    return out, passing, [s for s in brief if s not in passing]


def three_way(d):
    lo, hi = interval(d)
    return ('HOLDS' if lo > 0 else 'REVERSED' if hi < 0 else 'NOT SHOWN'), float(np.nanmean(d)), lo, hi


def split_half(D):
    r = spearman(D[0::2].mean(0), D[1::2].mean(0))
    return r, (2*r/(1+r) if r > -1 else float('nan'))


def domain_class(r, lo, hi, sb_k, sb_n):
    if r >= 0.8 and lo >= 0.6:
        return 'MODEL'
    if hi < 0.6 and sb_k >= 0.8 and sb_n >= 0.8:
        return 'DOMAIN'
    return 'UNRESOLVED'


def strip(t):
    return {k: {a: b for a, b in v.items() if a != 'boot'} for k, v in t.items()}


def x32_check(sig, path):
    """Gradient-pass cross-check against X32's fisher.json (same definition, same 64 photos, same order)."""
    if not path or not os.path.exists(path) or 'ids' not in sig:
        return dict(run=False)
    per = np.asarray(json.load(open(path))['per_photo_block_mat'], dtype=float)
    nm = np.asarray(sig['numel'], dtype=float)
    a32 = ((per*nm).sum(2)/nm.sum()).mean(0); a33 = ((np.asarray(sig['g2'], dtype=float)*nm).sum(2)/nm.sum()).mean(0)
    rel = float(np.max(np.abs(a33-a32)/np.abs(a32))); rho = spearman(a32, a33)
    return dict(run=True, max_rel_diff=rel, spearman=rho, ok=bool(rel <= 1e-2 and rho >= 0.99))


# ---------------------------------------------------------------- verdict
def analyze(outdir, x32_fisher=None):
    R, order, place = load_records(os.path.join(outdir, 'records.jsonl'))
    rd = lambda f: json.load(open(os.path.join(outdir, f))) if os.path.exists(os.path.join(outdir, f)) else {}
    dino, planted, status = rd('dino.json'), rd('planted.json'), rd('status.json')
    fixed = fixed_signals(dino, planted)
    sigK, sigN = rd('signals_cal.json'), rd('signals_nyu.json')
    K = Domain(R, order, place, 'cal', 'cal_svd', sigK, np.random.default_rng([SEED, 1]))
    Nd = Domain(R, order, place, 'nyu', 'nyu_svd', sigN, np.random.default_rng([SEED, 2]))
    H = Domain(R, order, place, 'held', 'held', rd('signals_held.json'), np.random.default_rng([SEED, 3]))
    bidx = np.random.default_rng([SEED, 4]).integers(N, size=(B, N))
    names = VERDICT+(RANDOM, BASE)+DESC+('planted',)
    out = dict(protocol=PROTOCOL, checks={}, tables={}, failures={ph: failures(R, ph) for ph in R},
               bad_pixels={ph: bad_pixels(R, ph) for ph in ('cal', 'cal_svd')}, status=status)
    xc = x32_check(sigK, x32_fisher); out['checks']['x32_fisher'] = xc
    grad_ok = sigK.get('done') == 64 and len(sigK.get('bi', [])) == 64
    res = {}
    for kind, phase in (('skip', 'cal'), ('svd', 'cal_svd')):
        complete = K.n(kind) == 64 and grad_ok
        out['checks'][f'complete_{phase}'] = dict(ok=complete, photos=K.n(kind), grad=sigK.get('done'), bi=len(sigK.get('bi', [])))
        if K.n(kind) < 4:
            res[kind] = dict(verdict='NOT DECIDED', reasons=['no ground truth']); continue
        t = corr_table(K, kind, 'K_absrel', [s for s in names if not s.startswith('planted') or kind == 'skip'], fixed, bidx,
                       np.random.default_rng([SEED, 5]))
        v, passing, depth_only = judge(t, VERDICT)
        sh, sb = split_half(K.D[kind, 'K_absrel'])
        reasons = []
        if not complete:
            reasons.append('calibration phase incomplete')
        if brief_bar(t[RANDOM]):
            reasons.append('the random signal meets the brief bar')
        if any(t[s].get('measured') and not t[s]['finite'] for s in VERDICT):
            reasons.append('a verdict signal is not finite')
        if xc.get('run') and not xc['ok']:
            reasons.append('gradient pass disagrees with X32')
        if kind == 'skip':
            pc = t.get('planted', {}); pj = planted.get('planted', {})
            rec = bool(pj) and pc.get('measured') and abs(pc['rho']-pj['rho_job']) <= 1e-6 and abs(pc['rho']-pj['target']) <= pj['tol']
            out['checks']['planted'] = dict(recovered=bool(rec), rho=pc.get('rho'), rho_job=pj.get('rho_job'), lo=pc.get('lo'), hi=pc.get('hi'),
                                            meets_brief_bar=brief_bar(pc) if pc.get('measured') else None)
            p4 = t.get('planted_04', {})
            out['checks']['planted_04'] = dict(rho=p4.get('rho'), lo=p4.get('lo'), hi=p4.get('hi'), rho_job=planted.get('planted_04', {}).get('rho_job'))
            if not rec:
                reasons.append('planted control not recovered')
        final = 'NOT DECIDED' if reasons else 'UNINFORMATIVE' if not sb >= 0.36 else v
        meas = [s for s in VERDICT if t[s].get('measured') and t[s]['finite']]
        best = max(meas, key=lambda s: t[s]['rho']) if meas else None
        runner = max([s for s in meas if s != best], key=lambda s: t[s]['rho']) if len(meas) > 1 else None
        res[kind] = dict(verdict=final, rule_outcome=v, passing=passing, meets_brief_bar_but_not_index=depth_only, reasons=reasons,
                         split_half=sh, spearman_brown=sb, best=best, runner_up=runner,
                         best_minus_runner=dict(zip(('outcome', 'mean', 'lo', 'hi'), three_way(t[best]['boot']-t[runner]['boot']))) if runner else None,
                         not_measured=[s for s in VERDICT if not t[s].get('measured')])
        if kind == 'skip':
            out['prediction_P1_obd_beats_fisher'] = dict(zip(('outcome', 'mean', 'lo', 'hi'), three_way(t['b_obd']['boot']-t['a_fisher']['boot'])))
            out['prediction_P2_influence_best'] = dict(holds=best == 'd_influence', best=best)
            c = t['c_delta']
            out['prediction_P3_delta_negative'] = (dict(holds=c['rho'] < 0, rho=c['rho'], interval_below_0=c['hi'] < 0) if c.get('measured')
                                                   else dict(holds='not measured'))
        out['tables'][f'cal_{kind}_K_absrel'] = strip(t)
        for field in FIELDS[1:]:                       # description: the other protocols
            out['tables'][f'cal_{kind}_{field}'] = strip(corr_table(K, kind, field, VERDICT+(RANDOM, BASE), fixed, bidx, np.random.default_rng([SEED, 5])))
        out['tables'][f'cost_cal_{kind}'] = {f: K.gt_point(kind, f).tolist() for f in FIELDS}
    out['verdict_removal'], out['verdict_svd'] = res['skip'], res['svd']
    out['signals_cal'] = {s: (K.sig_point(s, fixed).tolist() if K.has(s, fixed) else None) for s in names}

    # domain: indoor ground truth and signals against KITTI's
    dom = {}
    for kind in ('skip', 'svd'):
        if Nd.n(kind) < MIN_INDOOR or K.n(kind) < 4:
            dom[kind] = dict(outcome='NOT MEASURED', n_indoor=Nd.n(kind)); continue
        gk, gn = K.gt_point(kind), Nd.gt_point(kind)
        rb = row_spearman(gather(K.gt_boot(kind), bidx), gather(Nd.gt_boot(kind), bidx)); r = spearman(gk, gn); lo, hi = interval(rb)
        shn = split_half(Nd.D[kind, 'K_absrel'])[1]; shk = split_half(K.D[kind, 'K_absrel'])[1]
        dom[kind] = dict(outcome=domain_class(r, lo, hi, shk, shn), rho=r, lo=lo, hi=hi, spearman_brown_kitti=shk, spearman_brown_indoor=shn,
                         disattenuated=r/math.sqrt(shk*shn) if shk > 0 and shn > 0 else None, n_indoor=Nd.n(kind), cost_indoor=gn.tolist())
        t = corr_table(Nd, kind, 'K_absrel', VERDICT+(RANDOM, BASE)+DESC[:-1], fixed, bidx, np.random.default_rng([SEED, 5]))
        out['tables'][f'nyu_{kind}_K_absrel'] = strip(t)
        cross = {}
        for s in PHOTO_SIGNALS:
            if s in K.P and s in Nd.P:
                rb2 = row_spearman(gather(K.sig_boot(s, fixed), bidx), gather(Nd.sig_boot(s, fixed), bidx))
                rb3 = row_spearman(gather(K.sig_boot(s, fixed), bidx), gather(Nd.gt_boot(kind), bidx))
                cross[s] = dict(signal_kitti_vs_indoor=spearman(K.sig_point(s, fixed), Nd.sig_point(s, fixed)), lo=interval(rb2)[0], hi=interval(rb2)[1],
                                kitti_signal_vs_indoor_cost=spearman(K.sig_point(s, fixed), gn), lo2=interval(rb3)[0], hi2=interval(rb3)[1])
        dom[kind]['signals'] = cross
    out['domain'] = dom
    out['prediction_P4_domain_model'] = (dict(holds=dom['skip']['rho'] >= 0.8, rho=dom['skip']['rho']) if 'rho' in dom['skip']
                                         else dict(holds='not measured'))

    # held-out check (description): KITTI calibration ranking against the 2011-09-26 drives
    held = {}
    for kind in ('skip', 'svd'):
        if H.n(kind) < MIN_HELD or K.n(kind) < 4:
            held[kind] = dict(outcome='NOT MEASURED', n=H.n(kind)); continue
        rb = row_spearman(gather(K.gt_boot(kind), bidx), gather(H.gt_boot(kind), bidx))
        ix = [H.base.index(i) for i in H.ids[kind]]
        held[kind] = dict(rho=spearman(K.gt_point(kind), H.gt_point(kind)), lo=interval(rb)[0], hi=interval(rb)[1], n=H.n(kind),
                          drives=len({H.places_base[k] for k in ix}), cost_held=H.gt_point(kind).tolist(),
                          signals={s: spearman(K.sig_point(s, fixed), H.gt_point(kind)) for s in VERDICT+(RANDOM, BASE)+DESC[:-1] if K.has(s, fixed)})
    out['held_out_check'] = held
    return out


def show(out):
    p = print
    p(f"X33 verdict — removal (primary, AbsRel K): {out['verdict_removal']['verdict']} {out['verdict_removal'].get('passing')}; "
      f"SVD (secondary): {out['verdict_svd']['verdict']} {out['verdict_svd'].get('passing')}")
    p('protocol:', out['protocol'])
    for key in ('cal_skip_K_absrel', 'cal_svd_K_absrel', 'nyu_skip_K_absrel', 'nyu_svd_K_absrel'):
        if key in out['tables']:
            p(f'\n| {key} | rho | 95% | 98.75% | p_perm | partial given index | minus (f) |\n|---|---|---|---|---|---|---|')
            for s, v in out['tables'][key].items():
                if v.get('measured'):
                    pd, mi = v['partial_given_index'], v.get('minus_index')
                    p(f"| {s} | {v['rho']:+.3f} | [{v['lo']:+.3f}, {v['hi']:+.3f}] | [{v['lo_bonf']:+.3f}, {v['hi_bonf']:+.3f}] | {v['p_perm']:.4f} | "
                      f"{pd['rho']:+.3f} [{pd['lo']:+.3f}, {pd['hi']:+.3f}] | " + (f"{mi['mean']:+.3f} [{mi['lo']:+.3f}, {mi['hi']:+.3f}]" if mi else '') + ' |')
                else:
                    p(f'| {s} | not measured | | | | | |')
    p('\nchecks:', json.dumps(out['checks'], default=str)[:2500])
    for k in ('prediction_P1_obd_beats_fisher', 'prediction_P2_influence_best', 'prediction_P3_delta_negative', 'prediction_P4_domain_model'):
        p(k, out.get(k))
    p('domain:', json.dumps({k: {a: b for a, b in v.items() if a not in ('cost_indoor', 'signals')} for k, v in out['domain'].items()}))
    p('held-out check:', json.dumps({k: {a: b for a, b in v.items() if a not in ('cost_held', 'signals')} for k, v in out['held_out_check'].items()}))
    p('arm failures:', json.dumps(out['failures']))


def main(argc: int, *argv: str) -> int:
    out = analyze(argv[1], argv[3] if argc > 3 else None)
    json.dump(out, open(argv[2], 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    show(out)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
