"""X38 (NEXTGEN) judge for evaluate.py records (and the X22/X25/X36 records.jsonl.gz). No model is run; truth enters only through the stored per-photo numbers.
Counting as Table 5, X22 and X25 (functions of code/x12/e28_without_diode.py, imported): photos equal in a place, places equal in a set, sets equal; intervals from
10,000 redraws of whole places within each set (sets fixed), seed 20261223; the same draws for every column, and for each set the same draws as
Table 5 / e28 (set s uses rng [20261223, its place in SEVEN] whatever sets are judged; other sets a fixed number from the name: stream()). Words (code/x22/judge.py side): ahead = interval above 0, behind = below 0, else not shown.
Marks: size error |e| (gain % = 100(1 - cand/ref), > 0 = cand better), AbsRel, aligned AbsRel (diagnostic), focal error |ln f/f_true| (read it on camera U; same gain %),
d1 and boundary F1 (difference in points, > 0 = cand better).
Arms: <model> | <seed1>+<seed2>+... (per-photo value averaged over seeds, C1's rule) | const (= moge2 + .0407 ln: e + .0407, rel_c, d1_c) | avg:<a>/<b>/... (equal-log average of e, size error only).
Each mark also gets: every set alone, each set left out (LOSO, with the word it would get), sets as the sample (X29b: t interval of the mean per-set ln ratio, exact Wilcoxon),
and a planted power control: the candidate is rescaled so that its mark over the reference on these photos is exactly g; the same 10,000 place redraws stand in for new
dev tiers, and a redraw detects g when it minus the interval's lower half-width is above 0; power(g) = share detecting; MDE80 = smallest g with power >= .8 (check: 2.80 x SD).
(A nested design, places redrawn and each judged with its own redraws, was tried and dropped: with 4-5 places per set a redrawn tier has fewer distinct places, so
its own interval is too narrow and the slope is biased; see DEV_TIER.md.) Seeds: an arm given as s0+s1+... has its seeds drawn with replacement in every place redraw
as well (c1_score.compare seeds=True), so its interval holds training-seed noise (understated by sqrt((k-1)/k) for k seeds); a one-seed arm carries none: give 2+ seeds.
Transfer slope (--slope=<base>:<student>): C1's readout (code/c1_audit.py, imported): applied a = e_student - e_base (mean over seeds), needed n = -e_base, per photo;
sites equal in a set, photos equal in a site; 'within' = sets centred on their own means, pooled (C1: .48 gate sites, .11 benchmarks). Added: 10,000 place redraws for
the pooled slopes, and planted slopes (the within slope replaced by b, residuals kept) giving the smallest slope told apart from .11 at 80% power.
usage: python judge.py <records: folders, .jsonl or .jsonl.gz> ... --cand=<arm> [--ref=<arm>,...] [--sets=a,b,...] [--frame=W] [--level=top] [--cams=U,K] [--diode-k=J]
                       [--metrics=e,rel,d1,al,bf1,f] [--no-power] [--regroup=<manifest>:<rule>] [--out=<json>]
       python judge.py <records> ... --slope=<base>:<student> [--home=<set>,...] [--sets=...] [--frame=W] [--cams=U] [--out=<json>]"""
import collections
import glob
import gzip
import importlib.util
import json
import math
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); RA = os.path.dirname(CODE)
_miss = [p for p in (f'{CODE}/x12/e28_without_diode.py', f'{CODE}/x22/judge.py', f'{RA}/results/r4_C1/verdict.json') if not os.path.isfile(p)]
if _miss: raise ImportError(f'judge.py needs the repo layout research_autonomy/code/nextgen (it imports code/x12 and code/x22, and e28 reads results/r4_C1); '
                            f'it sits in {HERE} and these are missing: {_miss}. Run it in a checkout of the repo (the records are small).')
sys.path.insert(0, f'{CODE}/x12')
import e28_without_diode as D        # noqa: E402  (mean, gain, t, SEED, DRAWS, SEVEN; means() is mirrored below with fixed set streams)


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


J = _load('x22_judge', f'{CODE}/x22/judge.py')            # CONST .0407, value(), side()
METRICS = dict(e=('size error |e|', 'lower'), rel=('AbsRel', 'lower'), al=('aligned AbsRel, diagnostic', 'lower'), d1=('d1', 'higher'), bf1=('boundary F1', 'higher'),
               f=('focal error |ln f/f_true|, camera U', 'lower'))
Z80 = 1.959964+0.841621; C1_AWAY = .11


def focal(r):
    """|ln f_pred/f_true| from the record's horizontal angles (degrees): f is proportional to 1/tan(fov/2) at a fixed width. H4's direct measure (REVIEW_PLAN_v1 section 3)."""
    a, b = r.get('fov'), r.get('fov_true'); return abs(math.log(math.tan(math.radians(b)/2)/math.tan(math.radians(a)/2))) if a and b else None


def stream(s):
    """The redraw stream of set s: rng [SEED, stream(s)]. The seven benchmarks keep their place in e28's SEVEN (Table 5, e28, X22's seven-set tables) whatever sets
    are judged and in whatever order; any other set gets a fixed number from its name. (X22's and X25's subset tables, e.g. 'without DIODE', number the sets by their
    place in the subset instead, so there HAMMER's draws differ; e28's six-set column uses SEVEN's draws, as here.)"""
    return D.SEVEN.index(s) if s in D.SEVEN else 1000+zlib.crc32(s.encode())


def means(X, ds, pl, sets):
    """e28's means() (photos equal in a place, places equal in a set; row 0 = the data, rows 1.. = 10,000 place redraws), with set s drawn from stream(s)
    instead of its position in `sets`: equal to e28_without_diode.means(..., sets=SEVEN) set by set (tested), and a set's draws never move."""
    out = {}
    for s in sets:
        k = ds == s; _, j = np.unique(pl[k], return_inverse=True); n = j.max()+1; S = np.zeros((n, X.shape[1])); np.add.at(S, j, X[k]); c = np.bincount(j).astype(float)
        W = np.vstack([np.ones(n), np.random.default_rng([D.SEED, stream(s)]).multinomial(n, np.full(n, 1/n), D.DRAWS)]); out[s] = W@(S/c[:, None])/n
    return out


def word(q): return J.side(q, 'ahead', 'behind')


def ci(v): return (float(v[0]), *map(float, np.percentile(v[1:], [2.5, 97.5])))


# ---------------------------------------------------------------- records
def read(sources):
    """{(model, set, id, frame, level, cam): record}; X22 records have no level: top."""
    R = {}
    for src in sources:
        for p in (sorted(glob.glob(f'{src}/*.jsonl')+glob.glob(f'{src}/*.jsonl.gz')) if os.path.isdir(src) else [src]):
            for r in map(json.loads, (gzip.open if p.endswith('.gz') else open)(p, 'rt')):
                k = (r['model'], r['set'], r['id'], r['frame'], r.get('level', 'top'), r['cam']); assert k not in R, ('twice', k, p); R[k] = r
    return R


def regroup(R, manifest, rule):
    """Places replaced by a manifest's other grouping (alt_places[rule] of a set, written by prep_dev.py; e.g. InSpaceType by H2 type instead of type runs):
    the sensitivity check of a place proxy. Returns the number of records changed."""
    M = json.load(open(manifest)); n = 0
    for s, v in M['sets'].items():
        alt = (v.get('alt_places') or {}).get(rule)
        if not alt: continue
        for k, r in R.items():
            if k[1] == s and k[2] in alt: R[k] = dict(r, place=alt[k[2]]); n += 1
    return n


class Table:
    """Per-photo values of one frame, level and camera. DIODE's K is taken from camera --diode-k (J by D139)."""
    def __init__(self, R, frame, level, cam, sets=None, diode_k='J'):
        self.R, self.frame, self.level, self.cam, self.dk = R, frame, level, cam, diode_k; ph = {}
        for (m, s, i, f, l, c), r in R.items():
            if f == frame and l == level and (sets is None or s in sets): ph.setdefault((s, i), r['place'])
        self.sets = [s for s in (sets or sorted({s for s, _ in ph})) if any(t[0] == s for t in ph)]; self.ph = sorted(ph, key=lambda t: (self.sets.index(t[0]), t[1]))
        self.ds = np.array([s for s, _ in self.ph]); self.pl = np.array([str(ph[t]) for t in self.ph])

    def rec(self, m, s, i): return self.R.get((m, s, i, self.frame, self.level, self.dk if (s == 'DIODE' and self.cam == 'K') else self.cam))

    def one(self, m, metric, signed=False):
        out = np.full(len(self.ph), np.nan)
        for j, (s, i) in enumerate(self.ph):
            r = self.rec(m, s, i)
            if J.value(r) is None: continue
            v = r['e'] if metric == 'e' else focal(r) if metric == 'f' else r.get(metric)
            if v is not None: out[j] = v if (signed or metric != 'e') else abs(v)
        return out

    def col(self, arm, metric, signed=False):
        """Per-photo value of an arm; nan where it is missing or the map was lost (X22: < 99% of the measured points)."""
        if arm == 'const':
            if metric == 'e': x = self.one('moge2', 'e', True)+J.CONST; return x if signed else np.abs(x)
            return self.one('moge2', dict(rel='rel_c', d1='d1_c').get(metric, metric))
        if arm.startswith('avg:'):
            assert metric == 'e', 'the equal-log average has a size error only'; x = np.mean([self.one(m, 'e', True) for m in arm[4:].split('/')], 0); return x if signed else np.abs(x)
        return np.mean([self.one(m, metric, signed) for m in arm.split('+')], 0)


# ---------------------------------------------------------------- marks
def seeds(arm): return [arm] if arm == 'const' or arm.startswith('avg:') else arm.split('+')


class Pair:
    """Columns: the candidate's seeds, then the reference's. In every place redraw the seeds of an arm with 2+ seeds are drawn with replacement as well
    (c1_score.compare with seeds=True: one seed draw shared by all sets), so the interval holds training-seed noise; row 0 uses every seed."""
    def __init__(self, ka, kb):
        g = np.random.default_rng([D.SEED, 5]); self.ia, self.ib = list(range(ka)), list(range(ka, ka+kb))
        self.Sa = g.integers(ka, size=(D.DRAWS, ka)) if ka > 1 else None; self.Sb = g.integers(kb, size=(D.DRAWS, kb)) if kb > 1 else None

    @staticmethod
    def pick(m, idx, S):
        v = m[:, idx]; out = v.mean(1)
        if S is not None and len(v) > 1: out[1:] = np.take_along_axis(v[1:], S, 1).mean(1)
        return out

    def scores(self, m): return self.pick(m, self.ia, self.Sa), self.pick(m, self.ib, self.Sb)

    def gains(self, m, kind): a, b = self.scores(m); return 100*(1-a/b) if kind == 'lower' else 100*(a-b)


def gains(M, pair, sets, kind): return pair.gains(D.mean(M, sets), kind)


def over_sets(M, pair, sets):
    """X29b's sets-as-sample interval (experiments/X29b_sets_as_unit/code/x29b_sets.py over_sets, imported): mean of ln(a_s/b_s) over sets, t interval, exact Wilcoxon."""
    sys.path.insert(0, f'{RA}/experiments/X29b_sets_as_unit/code'); import x29b_sets as B
    sc = {s: pair.scores(M[s][:1]) for s in sets}; o = B.over_sets({s: float(v[0][0]) for s, v in sc.items()}, {s: float(v[1][0]) for s, v in sc.items()}, sets); g = B.gain_q(o['ci'])
    return dict(gain=g, word=word(g), p=o['p'], better=o['better'], n=len(sets), prediction=B.gain_q(o['pi']))


def detect(v, null):
    """Power of a planted mark: the place redraws stand in for new dev tiers; a redraw 'detects' when it minus the lower half-width of the interval
    on the planted data is above the null. v: row 0 = planted data, rows 1.. = redraws."""
    hw = v[0]-np.percentile(v[1:], 2.5); return float(np.mean(v[1:]-hw > null))


def mde80(curve):
    xs = sorted(curve); up = [x for x in xs if curve[x] >= .8]
    if not up: return None
    x1 = up[0]; lo = [x for x in xs if x < x1]; return x1 if not lo else lo[-1]+(x1-lo[-1])*(.8-curve[lo[-1]])/(curve[x1]-curve[lo[-1]])


def power(X, ds, pl, sets, kind, ka=1, kb=1, grid=None):
    """Planted power control: the candidate's columns (the first ka) are rescaled (lower-is-better marks) or shifted (d1, F1) so that its mark over the reference
    on these photos is exactly g; the same 10,000 place (and seed) redraws give power(g). MDE80 = smallest g with power >= .8 (interpolated); check: 2.80 x SD."""
    pair = Pair(ka, kb); M = means(X, ds, pl, sets); a0, b0 = (v[0] for v in pair.scores(D.mean(M, sets)[:1])); g0 = gains(M, pair, sets, kind); se = float(np.std(g0[1:], ddof=1)); a = Z80*se; out = {}
    for gp in grid or [round(a*f, 2) for f in (.5, .75, 1, 1.25, 1.5)]+[0.]:
        Y = X.copy()
        if kind == 'lower': Y[:, :ka] *= (1-gp/100)*b0/a0
        else: Y[:, :ka] += gp/100+b0-a0
        v = gains(means(Y, ds, pl, sets), pair, sets, kind); assert abs(v[0]-gp) < 1e-6, (v[0], gp); out[gp] = detect(v, 0.)
    return dict(se=se, mde80_analytic=a, power=out, mde80_planted=mde80({k: v for k, v in out.items() if k > 0}), false_alarm=out[0.], unit='%' if kind == 'lower' else 'points', seeds=[ka, kb])


def mark(T, cand, ref, metric, with_power):
    kind = METRICS[metric][1]; A, B = [T.col(x, metric) for x in seeds(cand)], [T.col(x, metric) for x in seeds(ref)]; E = [T.col(x, 'e') for x in seeds(cand)+seeds(ref)]
    ok = np.logical_and.reduce([np.isfinite(x) for x in A+B+E]); share = {s: float(ok[T.ds == s].mean()) for s in T.sets}; sets = [s for s in T.sets if share[s] >= (.9 if metric == 'bf1' else .99)]
    if not sets: return dict(metric=metric, cand=cand, ref=ref, sets=[], note='no set with values for both arms', share=share)
    k = ok & np.isin(T.ds, sets); X = np.stack([x[k] for x in A+B], 1); ds, pl = T.ds[k], T.pl[k]; M = means(X, ds, pl, sets); pair = Pair(len(A), len(B)); m0 = D.mean(M, sets)[:1]; sa, sb = pair.scores(m0)
    q = ci(gains(M, pair, sets, kind)); o = dict(metric=metric, cand=cand, ref=ref, sets=sets, photos=int(k.sum()), places={s: int(len(np.unique(pl[ds == s]))) for s in sets},
                                              dropped={s: 1-share[s] for s in T.sets if share[s] < 1}, left_out=[s for s in T.sets if s not in sets], score=dict(cand=float(sa[0]), ref=float(sb[0])), gain=q, word=word(q))
    o['by_set'] = {s: dict(gain=(x := ci(gains(M, pair, [s], kind))), word=word(x), cand=float(pair.scores(M[s][:1])[0][0]), ref=float(pair.scores(M[s][:1])[1][0])) for s in sets}
    o['loso'] = {s: dict(gain=(x := ci(gains(M, pair, [z for z in sets if z != s], kind))), word=word(x)) for s in sets} if len(sets) > 1 else {}
    o['hangs_on'] = [s for s, v in o['loso'].items() if v['word'] != o['word']]
    if len(A) > 1: o['single_seeds'] = {x: float(100*(1-m0[0, j]/sb[0]) if kind == 'lower' else 100*(m0[0, j]-sb[0])) for j, x in enumerate(seeds(cand))}
    if kind == 'lower' and len(sets) >= 3: o['sets_as_sample'] = over_sets(M, pair, sets)
    if with_power: o['power'] = power(X, ds, pl, sets, kind, len(A), len(B))
    return o


def judge(R, cand, refs, metrics, frame, level, cams, sets, diode_k, with_power):
    out = {}
    for c in cams:
        T = Table(R, frame, level, c, sets, diode_k)
        for ref in refs:
            for metric in metrics:
                if metric != 'e' and ('avg:' in cand or 'avg:' in ref): continue
                out[f'{frame}/{level}/{c}/{metric}/{cand}/{ref}'] = mark(T, cand, ref, metric, with_power and metric == 'e')
    return out


# ---------------------------------------------------------------- transfer slope
def c1_rows(T, base, student):
    """C1's input to c1_audit.audit: {set: [dict(id, site, old, new = one value per seed)]}; photos where base and every seed have a value."""
    old = T.col(base, 'e', True); new = np.stack([T.col(m, 'e', True) for m in student.split('+')], 1); ok = np.isfinite(old) & np.isfinite(new).all(1); out = collections.defaultdict(list)
    for j in np.flatnonzero(ok): out[T.ds[j]].append(dict(id=T.ph[j][1], site=T.pl[j], old=float(old[j]), new=new[j]))
    return dict(out)


def moments(rows):
    """Per site: photo-equal means of x = needed, y = applied, xx, xy, yy (C1's weights within a set: sites equal, photos equal in a site)."""
    S = collections.defaultdict(list)
    for r in rows: x, y = -r['old'], float(np.mean(r['new']))-r['old']; S[r['site']].append((x, y, x*x, x*y, y*y))
    return np.array([np.mean(v, 0) for _, v in sorted(S.items())])


def slopes(Dr, sets, draws=None):
    """Pooled within-set slope and corr, and slope over set means, for row 0 (the data) and each redraw of places (the marks' draws: rng [SEED, stream(set)])."""
    n = draws or D.DRAWS; C = np.zeros((n+1, 3)); xb, yb = [], []
    for s in sets:
        q = moments(Dr[s]); P = len(q); W = np.vstack([np.ones(P), np.random.default_rng([D.SEED, stream(s)]).multinomial(P, np.full(P, 1/P), n)])/P; mx, my, mxx, mxy, myy = (W@q).T
        C += np.c_[mxx-mx*mx, mxy-mx*my, myy-my*my]; xb.append(mx); yb.append(my)
    xb, yb = np.array(xb), np.array(yb); xc, yc = xb-xb.mean(0), yb-yb.mean(0)
    return dict(within=C[:, 1]/C[:, 0], corr=C[:, 1]/np.sqrt(C[:, 0]*C[:, 2]), family_average=(xc*yc).sum(0)/(xc*xc).sum(0) if len(sets) > 1 else np.full(n+1, np.nan))


def plant_slope(Dr, sets, b):
    """The same photos with the within-set slope replaced by b; every residual of applied about the fitted within line is kept, so the slope of the data is exactly b."""
    s0 = slopes(Dr, sets, 1)['within'][0]; out = {}
    for s in sets:
        q = moments(Dr[s]); xm = q[:, 0].mean(); out[s] = [dict(r, new=np.array([r['old']+(float(np.mean(r['new']))-r['old'])+(b-s0)*(-r['old']-xm)])) for r in Dr[s]]
    return out


def transfer(T, base, student, sets=None):
    sys.path.insert(0, CODE); import c1_audit
    Dr = c1_rows(T, base, student); sets = [s for s in (sets or T.sets) if s in Dr]; Dr = {s: Dr[s] for s in sets}
    if not sets: return dict(note='no photo with both models')
    o = dict(sets=sets, photos=sum(len(v) for v in Dr.values()), c1_audit=c1_audit.audit(Dr)); S = slopes(Dr, sets)
    o['within'] = dict(slope=ci(S['within']), corr=ci(S['corr']), se=float(np.std(S['within'][1:], ddof=1))); o['family_average'] = dict(slope=ci(S['family_average'])) if len(sets) > 2 else None
    o['planted'] = {}
    for b in (0., C1_AWAY, .25, .48):
        P = slopes(plant_slope(Dr, sets, b), sets); o['planted'][b] = dict(recovered=ci(P['within']), se=float(np.std(P['within'][1:], ddof=1)), bias=float(np.mean(P['within'][1:])-b))
    se = o['planted'][C1_AWAY]['se']; curve = {}                          # planted power: power(b) = share of redraws of the planted slope whose lower end is above .11
    for b in sorted({round(C1_AWAY+Z80*se*f, 3) for f in (.5, .75, 1, 1.25, 1.5, 2)}): curve[b] = detect(slopes(plant_slope(Dr, sets, b), sets)['within'], C1_AWAY)
    o['power_over_c1_away'] = curve; o['mde80_over_c1_away'] = mde80(curve); o['mde80_analytic'] = C1_AWAY+Z80*se; return o


# ---------------------------------------------------------------- printing
def show(o):
    u = (o.get('power') or {}).get('unit', '%' if METRICS[o['metric']][1] == 'lower' else 'points')
    if not o['sets']: print(f"  {o['metric']} {o['cand']} over {o['ref']}: {o['note']}"); return
    print(f"  {METRICS[o['metric']][0]}: {o['cand']} over {o['ref']} ({u}): {D.t(o['gain'])} {o['word']}; scores {o['score']['cand']:.4f} | {o['score']['ref']:.4f}; {o['photos']} photos, places {o['places']}"
          + (f"; sets left out for missing values {o['left_out']}" if o['left_out'] else '') + (f"; hangs on {o['hangs_on']}" if o['hangs_on'] else ''))
    print('    by set: '+'; '.join(f"{s} {D.t(v['gain'])} {v['word']}" for s, v in o['by_set'].items()))
    if o['loso']: print('    each set left out: '+'; '.join(f"-{s} {D.t(v['gain'])} {v['word']}" for s, v in o['loso'].items()))
    if 'single_seeds' in o: print('    single seeds (description; the interval above redraws seeds too): '+'; '.join(f'{s} {v:+.1f}' for s, v in o['single_seeds'].items()))
    if 'sets_as_sample' in o: x = o['sets_as_sample']; print(f"    sets as the sample (X29b, t, {x['n']-1} df): {D.t(x['gain'])} {x['word']}; Wilcoxon p {x['p']:.4f}; better on {x['better']} of {x['n']}")
    if 'power' in o: p = o['power']; print(f"    planted power control: MDE80 {p['mde80_planted'] if p['mde80_planted'] is None else round(p['mde80_planted'], 2)} {u} (analytic {p['mde80_analytic']:.2f}); false alarm at 0: {p['false_alarm']:.3f}; power " + ', '.join(f'{g}: {v:.2f}' for g, v in p['power'].items() if g))


def opt(argv, k, d=None): return next((a.split('=', 1)[1] for a in argv if a.startswith(f'--{k}=')), d)


def main(argc: int, *argv: str) -> int:
    src = [a for a in argv[1:] if not a.startswith('--')]
    if not src: print(__doc__); return 2
    R = read(src); frame, level = opt(argv, 'frame', 'W'), opt(argv, 'level', 'top'); sets = opt(argv, 'sets'); sets = sets.split(',') if sets else None; out = opt(argv, 'out')
    print(f'{len(R)} records; models {sorted({k[0] for k in R})}; frame {frame}, level {level}')
    if opt(argv, 'regroup'): mf, _, rule = opt(argv, 'regroup').rpartition(':'); print(f'places of {regroup(R, mf, rule)} records replaced by grouping {rule!r} of {mf}')
    if opt(argv, 'slope'):
        base, student = opt(argv, 'slope').split(':'); home = (opt(argv, 'home') or '').split(','); res = {}
        for c in opt(argv, 'cams', 'U').split(','):
            T = Table(R, frame, level, c, sets, opt(argv, 'diode-k', 'J')); parts = {'all': T.sets} | ({'home': [s for s in T.sets if s in home], 'away': [s for s in T.sets if s not in home]} if home != [''] else {})
            for name, S in parts.items():
                o = transfer(T, base, student, S); res[f'{c}/{name}'] = o
                if 'note' in o: print(f'{c} {name}: {o["note"]}'); continue
                w = o['within']; print(f"\nTRANSFER SLOPE, camera {c}, {name} ({', '.join(S)}; {o['photos']} photos): applied on needed, within sets {D.t(w['slope'], 3)} (C1's number {o['c1_audit']['within_family']['slope']:.3f}), corr {D.t(w['corr'], 3)}"
                      + (f"; over set means {D.t(o['family_average']['slope'], 3)}" if o['family_average'] else ''))
                print('  per set (C1 audit, 2,000 site redraws): '+'; '.join(f"{s} {v['slope']:.3f}" + (f" [{v['slope_ci'][0]:.3f}, {v['slope_ci'][1]:.3f}]" if v['slope_ci'] else '') for s, v in o['c1_audit']['sets'].items()))
                m80 = o['mde80_over_c1_away']; print(f"  planted: "+'; '.join(f"{b} -> {D.t(v['recovered'], 3)}" for b, v in o['planted'].items())+f"; smallest slope told apart from {C1_AWAY} at 80% power: "
                                                      + (f'{m80:.3f}' if m80 is not None else 'beyond the grid')+f" (analytic {o['mde80_analytic']:.3f}; power "+', '.join(f'{b}: {v:.2f}' for b, v in o['power_over_c1_away'].items())+')')
        if out: json.dump(res, open(out, 'w'), indent=1, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x))
        return 0
    cand = opt(argv, 'cand'); assert cand, '--cand is needed'; models = {k[0] for k in R}; refs = opt(argv, 'ref'); refs = refs.split(',') if refs else [m for m in sorted(models) if m not in cand.split('+')]+['const']*('moge2' in models)
    res = judge(R, cand, refs, opt(argv, 'metrics', 'e,rel,d1,al,bf1').split(','), frame, level, opt(argv, 'cams', 'U,K').split(','), sets, opt(argv, 'diode-k', 'J'), '--no-power' not in argv)
    for k, o in res.items(): print(f'\n{k}'); show(o)
    if out: json.dump(res, open(out, 'w'), indent=1, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
