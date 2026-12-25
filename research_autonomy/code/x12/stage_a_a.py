"""X12 Stage A, program A: E12 with N3 (SPEC.md section 2) and E76 (section 3). CPU, numpy and scipy only.

  selftest [part ...]       tests on made-up data (SPEC 2.8 and 3.4); no part = the quick ones, see SELFTESTS
  made <dir> <seed>         writes made-up input files in the format of the real ones
  run <E020 dir> <per_image.csv> <out.json>
                            all numbers under flat names, verdicts, sentences, tables; never overwrites. On the real files it
                            refuses unless SPEC.md and this program are committed unchanged and the sha256 are those of SPEC.md

Names. E12.<model>.<fix>.<symbol>.<family>; fixes A(0.25) A(0.5) A(0.75) A(1) B control, and B@886.81, control@886.81 for the
run with the other DIODE focal. Family 'mean' = five families, equal weight. Suffixes: .lo95 .hi95 .lo99 .hi99 = interval of
rule 5, .df = its degrees of freedom, .pct_lo95 .pct_hi95 = plain percentile interval (decides nothing).
Slopes: eta0 = eta_i0, etaw = eta^w_ik, etak = eta_ik, the last two at k = 1.5. H and AbsRel_harm are in %.
E12.<model>.N3@<1321|886.81|noDIODE>.<symbol>; E76.<family>[.<variant>].<symbol>, 1,728 tokens and U unless the variant is 3600
or K; Pstar = P*, O-P = O - P, a change = R158 minus untouched; offset_mean, a0, a1 = means of c_g, a0_g, a1_g over the scenes.
Everything in E12 after a fix is calculated from two stored points of one curve, not run (SPEC 2.2)."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.special import stdtrit

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
SPEC = ROOT / 'research_autonomy/experiments/X12_reasoned_ideas/SPEC.md'
SEED, DRAWS, BLOCK = 20261223, 10000, 500

MODELS = ('moge2_vitl', 'moge2_vitb', 'metricanything', 'foundationgeo')
BASE = 'moge2_vitl'
SHOWN_NAME = {'moge2_vitl': 'MoGe-2 ViT-L', 'moge2_vitb': 'MoGe-2 ViT-B', 'metricanything': 'MetricAnything', 'foundationgeo': 'FoundationGeo'}
INPUT_SIZE = {m: 'short side 384 px, FP32 on a Mac, ' + ('1,378 tokens of 16 px' if m == 'foundationgeo' else '1,800 tokens of 14 px') for m in MODELS}
SHA = {
    'records_moge2_vitl.jsonl': '6eecede44d4750888bcfec10e1e7b4d2bf9690f7bcdbda9ab77f5cace1404635',
    'records_moge2_vitb.jsonl': 'd293e1206a25d4bce127c0863a20778dd12dfc511ddc72eca3a7ce0427f72c84',
    'records_metricanything.jsonl': '4b3fb09dbb3cdb6c1778ed6a99a6fa944b6b0efb3ede18dd86a103d334a34725',
    'records_foundationgeo.jsonl': '3e7a04ef25c313d3c609ab8c04628935dabef95453ce4e53752a361bff132077',
    'per_image.csv': '86d6a34fcfb7eb4ab3cb3cda355429b26c20e584bf886159949aa17f6ed2bc54',
    'exposed_per_image.csv': 'a76be5bcd197293f500cd74d17e3ca6cbe76ad0281aa9f9f7d985e02073f72a1'}

FAMS = ('nyu', 'kitti', 'eth3d', 'diode_indoor', 'diode_outdoor')
DIODE = ('diode_indoor', 'diode_outdoor')
COUNTS = {'nyu': (40, 40), 'kitti': (40, 28), 'eth3d': (31, 10), 'diode_indoor': (40, 3), 'diode_outdoor': (40, 3)}  # images, scenes
FOCAL = {'nyu': 1.334, 'kitti': (1.104 + 1.112) / 2, 'eth3d': (0.913 + 0.919) / 2, 'diode_indoor': 2.065, 'diode_outdoor': 2.065}
FW = {'nyu': 1., 'kitti': 1., 'eth3d': 1., 'diode_indoor': .5, 'diode_outdoor': .5}       # W_h of SPEC 2.4
TRAIN = {f: tuple(h for h in FAMS if h != f and not (f in DIODE and h in DIODE)) for f in FAMS}
RESERVED = ('delivery_area', 'pipes', 'terrace')
ZOOMS = ('1.25', '1.5', '2')
K15 = 1                                    # place of k = 1.5 in ZOOMS
LNK = np.log([float(k) for k in ZOOMS])
DIODE_SHIFT = 0.3988                       # SPEC 2.6: x lower by this in both DIODE families
STRENGTHS = (.25, .5, .75, 1.)
FIXES = ('A(0.25)', 'A(0.5)', 'A(0.75)', 'A(1)', 'B', 'control', 'B@886.81', 'control@886.81')
FIVE = FIXES[:5]
MARK_H, MARK_Z, MARK_N3, LINE_POINTS = 1., .02, .05, 3.
EPS = 1e-12                                # rounding only: an end within 1e-12 of a mark does not lie beyond it
NEAR = 1e-6                                # rule 9 cannot tell a beta3 this close to 0 or 1 from 0 or 1: not "between"

# Shares of SPEC 2.8 (v), measured by `selftest v` of this program (200 made-up sets per world, seed 20261223, 300 draws).
# all_trip goes into the sentence of 2.6, all_shown into the results (before_rule_9: without moving the interval ends by 5%).
# None = not measured yet: `run` on the real files refuses.
V_SHARES = {'0.82': {'all_trip': 200 / 200, 'all_shown': 7 / 200, 'before_rule_9': 11 / 200},
            '0.70': {'all_trip': 181 / 200, 'all_shown': 1 / 200, 'before_rule_9': 1 / 200}}

# Section 5 of SPEC.md, known before: all 191 images equal, k = 1.5: guess follows, zoom error U, zoom error K
KNOWN_E020 = {'moge2_vitl': (.335, .105, .063), 'moge2_vitb': (.327, .126, .070), 'metricanything': (.361, .107, .075), 'foundationgeo': (.290, .149, .083)}
KNOWN_S12 = {'E76.Booster.confirm.AbsRel0': .1299, 'E76.Booster.confirm.AbsRel1': .1011, 'E76.Booster.confirm.AbsRel_change': -.0288,
             'E76.Booster.final.AbsRel_change': .0007, 'E76.SPECTRA.AbsRel0': .301, 'E76.SPECTRA.AbsRel1': .282}


# ---------------------------------------------------------------- draws and intervals (SPEC 1, rule 5)

def draw_counts(n_scenes: int, n_draws: int, key) -> np.ndarray:
    """How often each scene comes up in each draw with replacement: (draws, scenes)."""
    pick = np.random.default_rng(key).integers(0, n_scenes, (n_draws, n_scenes))
    pick += np.arange(n_draws)[:, None] * n_scenes
    return np.bincount(pick.ravel(), minlength=n_draws * n_scenes).reshape(n_draws, n_scenes).astype(float)


def interval(q, variances, scenes, level: float):
    """Q +- t sqrt(sum u_h). variances: (families, ...) = variance of Q when only family h is redrawn."""
    s = np.asarray(scenes, float).reshape((-1,) + (1,) * (np.ndim(variances) - 1))
    u = np.asarray(variances) * s / (s - 1)
    total = u.sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        df = total ** 2 / (u ** 2 / (s - 1)).sum(0)
        half = np.where(total > 0, stdtrit(df, .5 + level / 200) * np.sqrt(total), 0.)
    return q - half, q + half, df


class Out:
    """The flat numbers."""
    def __init__(self):
        self.n = {}

    def put(self, name, value):
        if name in self.n:
            raise KeyError(f'name used twice: {name}')
        v = value.item() if hasattr(value, 'item') else value
        self.n[name] = None if isinstance(v, float) and not math.isfinite(v) else v

    def put_iv(self, name, q, variances, scenes, joint=None, levels=(95,)):
        self.put(name, q)
        if min(scenes) < 3:                                        # rule 6: described only
            self.put(name + '.interval', 'none, fewer than 3 scenes')
            return
        if not np.all(np.isfinite(variances)):
            self.put(name + '.interval', 'none, not defined in some draws')
            return
        for lv in levels:
            lo, hi, df = interval(q, variances, scenes, lv)
            self.put(f'{name}.lo{lv}', lo), self.put(f'{name}.hi{lv}', hi)
        self.put(name + '.df', df)
        if joint is not None:
            for lv in levels:
                lo, hi = np.percentile(joint, [50 - lv / 2, 50 + lv / 2])
                self.put(f'{name}.pct_lo{lv}', lo), self.put(f'{name}.pct_hi{lv}', hi)

    def iv(self, name, lv=95):
        return self.n.get(f'{name}.lo{lv}'), self.n.get(f'{name}.hi{lv}')


def beyond(lo, hi, above=None, below=None, margin=0.) -> bool:
    """Does the whole interval lie above (below) a mark? margin 0.05 = also after moving its end by 5% of its width (rule 9)."""
    if lo is None or hi is None:
        return False
    w = margin * (hi - lo)
    return bool(lo - w > above + EPS if above is not None else hi + w < below - EPS)


# ---------------------------------------------------------------- one model's records

class Table:
    """Records of one model as arrays, sorted by family; scenes sorted by name, so the draws are the same for all models."""
    def __init__(self, rows):
        """rows: dict with fam, scene, sid (lists), x, y (n,4: whole photo, then ZOOMS), e0 {'U','K'}, w {'U','K'} (n,3),
        ez {'U','K'} (n,3), dz {'U','K'} (n,3), optional ratio (n,3), absrel {'U','K'}, opt."""
        order = sorted(range(len(rows['fam'])), key=lambda i: (FAMS.index(rows['fam'][i]), str(rows['scene'][i]), i))
        take = lambda a: np.asarray(a, float)[order]
        self.fam = [rows['fam'][i] for i in order]
        self.sid = [rows['sid'][i] for i in order]
        self.x, self.y = take(rows['x']), take(rows['y'])
        self.e0 = {c: take(rows['e0'][c]) for c in 'UK'}
        self.w = {c: take(rows['w'][c]) for c in 'UK'}
        self.ez = {c: take(rows['ez'][c]) for c in 'UK'}
        self.dz = {c: take(rows['dz'][c]) for c in 'UK'}
        self.follow = take(rows['follow']) if 'follow' in rows else (self.y[:, 1:] - self.y[:, :1])
        self.ideal = take(rows['ideal']) if 'ideal' in rows else (self.x[:, 1:] - self.x[:, :1])
        self.absrel = {c: take(rows['absrel'][c]) for c in 'UK'} if 'absrel' in rows else None
        self.opt = take(rows['opt']) if 'opt' in rows else None
        self.part, self.scene, self.S, self.A, self.names = {}, {}, {}, {}, {}
        start = 0
        for f in FAMS:
            sc = [str(rows['scene'][i]) for i in order if rows['fam'][i] == f]
            self.part[f] = slice(start, start + len(sc))
            start += len(sc)
            names, inv = np.unique(sc, return_inverse=True)
            a = np.zeros((len(names), len(sc)))
            a[inv, np.arange(len(sc))] = 1
            self.names[f], self.scene[f], self.S[f], self.A[f] = list(names), inv, len(names), a / a.sum(1, keepdims=True)
        # slope of the guess on the truth over the four views, own intercept (2.3)
        dx, dy = self.x - self.x.mean(1, keepdims=True), self.y - self.y.mean(1, keepdims=True)
        self.b = (dx * dy).sum(1) / (dx * dx).sum(1)
        self.slopes = self._slopes()
        # columns of the pooled fits, centred only against rounding
        self.cx, self.cy = self.x.mean(), self.y.mean()
        shift = np.array([DIODE_SHIFT if f in DIODE else 0. for f in self.fam])
        xs = {'1321': self.x - self.cx, '886.81': self.x - shift[:, None] - self.cx}
        y = self.y - self.cy
        self.cols = np.stack([self.b, self.y[:, 0], y.mean(1), (y * y).mean(1),
                              xs['1321'].mean(1), (xs['1321'] * y).mean(1), xs['886.81'].mean(1), (xs['886.81'] * y).mean(1)], 1)

    def _slopes(self):
        """The three kinds of slope at k = 1.5 with the focal at which K was solved: value, usable, reason."""
        gap0, gapk = self.x[:, 0] - self.y[:, 0], self.x[:, 1 + K15] - self.y[:, 1 + K15]
        up = {'eta0': (self.e0['K'] - self.e0['U'], gap0),
              'etaw': (self.w['K'][:, K15] - self.w['U'][:, K15], gap0),
              'etak': (self.ez['K'][:, K15] - self.ez['U'][:, K15], gapk)}
        res = {}
        for kind, (num, gap) in up.items():
            small = np.abs(gap) < .005
            with np.errstate(divide='ignore', invalid='ignore'):
                v = num / gap
            out = ~small & ~((v >= 0) & (v <= 2))
            res[kind] = (np.where(small, np.nan, v), ~small & ~out, small, out)
        return res

    def ones(self):
        return {f: np.ones((1, self.S[f])) for f in FAMS}

    def weights(self, f, counts):
        """Weight of every image of family f in its family mean: images within a scene, then scenes (rule 4)."""
        return counts @ self.A[f] / self.S[f]


def weighted_median(values, counts):
    """Plain median of values, value j taken counts[r, j] times; an even count gives the mean of the two middle values."""
    if len(values) == 0:
        return np.full(len(counts), np.nan)
    o = np.argsort(values, kind='stable')
    v, cs = np.asarray(values)[o], np.cumsum(np.rint(counts[:, o]).astype(np.int64), 1)
    n = cs[:, -1]
    lo, hi = np.argmax(cs > ((n - 1) // 2)[:, None], 1), np.argmax(cs > (n // 2)[:, None], 1)
    return np.where(n > 0, .5 * (v[lo] + v[hi]), np.nan)


def stand_in(t, kind, train, C):
    """Median of the usable slopes of one kind over all images of the training families; copies in a draw count again."""
    val, ok = t.slopes[kind][:2]
    vals, cnt = [], []
    n_draws = max(len(C[h]) for h in train)
    for h in train:
        k = ok[t.part[h]]
        vals.append(val[t.part[h]][k])
        cnt.append(np.broadcast_to(C[h][:, t.scene[h][k]], (n_draws, int(k.sum()))))
    return weighted_median(np.concatenate(vals), np.concatenate(cnt, 1))


def fit_fixes(t, f, C):
    """All fixes fitted on the training families of held-out family f. Returns alpha, gamma with y~ - y = alpha + gamma y,
    each (fixes, draws), and the fitted numbers."""
    tr = TRAIN[f]
    st = sum(FW[h] * (t.weights(h, C[h]) @ t.cols[t.part[h]]) for h in tr) / sum(FW[h] for h in tr)
    beta, c, my, myy, mx, mxy, mx2, mxy2 = st.T
    al, ga = [], []
    for s in STRENGTHS:                                            # A(s): y~ = c + g (y - c)
        g1 = s * (1 / beta - 1)
        al.append(-g1 * c), ga.append(g1)
    var = myy - my ** 2
    for m, mm in ((mx, mxy), (mx2, mxy2)):
        g = (mm - m * my) / var                                    # B: least squares line, y~ = a + g y
        al.append(m + t.cx - g * (my + t.cy)), ga.append(g - 1)
        al.append(m + t.cx - my - t.cy), ga.append(np.zeros_like(g))   # control: offset only
    return np.stack(al), np.stack(ga), beta, c


def after_fix(e_u0, d_uk, eta0, etaw, etak, dy0, dyk):
    """e~_i0 and Delta~_ik of SPEC 2.2, from the change y~ - y of the whole photo (dy0) and the crop (dyk)."""
    return e_u0 + eta0 * dy0, d_uk + etak * dyk - etaw * dy0


def absrel_factor(e, opt):
    return np.sqrt(opt ** 2 + np.expm1(e) ** 2)


def family_mean(m, u):
    """m: (fixes, draws or 1, images), u: (draws or 1, images) -> (fixes, draws)."""
    if u.shape[0] == 1:
        return m @ u[0]
    return m[:, 0] @ u.T if m.shape[1] == 1 else np.einsum('frn,rn->fr', m, u)


def etas(t, f, C):
    """Slopes of the images of family f, own ones or the stand-in of the training families."""
    p, res = t.part[f], []
    for kind in ('eta0', 'etaw', 'etak'):
        val, ok = t.slopes[kind][0][p], t.slopes[kind][1][p]
        res.append(val[None] if ok.all() else np.where(ok, np.where(ok, val, 0.), stand_in(t, kind, TRAIN[f], C)[:, None]))
    return res


def read_fixes(t, C, absrel=True):
    """Every reading of 2.5 on every held-out family, for one set of scene counts C. Arrays (families, fixes, draws)."""
    n = max(len(c) for c in C.values())
    names = ('H', 'D', 'Z', 'AR') if absrel and t.absrel else ('H', 'D', 'Z')
    res = {k: np.empty((len(FAMS), len(FIXES), n)) for k in names}
    for i, f in enumerate(FAMS):
        p, u = t.part[f], t.weights(f, C[f])
        al, ga, _, _ = fit_fixes(t, f, C)
        e_u, d_u = t.e0['U'][p], t.dz['U'][p, K15]
        dy0 = al[..., None] + ga[..., None] * t.y[p, 0]
        dyk = al[..., None] + ga[..., None] * t.y[p, 1 + K15]
        e, d = after_fix(e_u, d_u, *etas(t, f, C), dy0, dyk)
        m0, m1 = u @ np.abs(e_u), family_mean(np.abs(e), u)
        res['H'][i], res['D'][i] = 100 * (m1 / m0 - 1), m1 - 1.01 * m0
        res['Z'][i] = u @ np.abs(d_u) - family_mean(np.abs(d), u)
        if 'AR' in res:
            r = t.absrel['U'][p] / absrel_factor(e_u, t.opt[p])
            res['AR'][i] = 100 * (family_mean(r * absrel_factor(e, t.opt[p]), u) / (u @ t.absrel['U'][p]) - 1)
    return res


def usable_absrel(t):
    """2.5: the estimate with e^K must give the stored K AbsRel within 1% in the family mean. -> ratio - 1 in %, usable."""
    if not t.absrel:
        return np.full(len(FAMS), np.nan), np.zeros(len(FAMS), bool)
    est = t.absrel['U'] * absrel_factor(t.e0['K'], t.opt) / absrel_factor(t.e0['U'], t.opt)
    off = np.array([(lambda u, p: 100 * (u @ est[p] / (u @ t.absrel['K'][p]) - 1))(t.weights(f, np.ones((1, t.S[f])))[0], t.part[f]) for f in FAMS])
    return off, np.abs(off) <= 1


def fix_draws(t, sep, joint, absrel=True):
    """Point values, variances per redrawn family, and the draws with all families redrawn (for the percentiles)."""
    one = t.ones()

    def many(make, total):
        blocks = [read_fixes(t, make(slice(s, min(s + BLOCK, total))), absrel) for s in range(0, total, BLOCK)]
        r = {k: np.concatenate([np.broadcast_to(b[k], b[k].shape) for b in blocks], -1) for k in blocks[0]}
        r['Dmean'], r['Zmean'] = r['D'].mean(0), r['Z'].mean(0)
        return r
    point = {k: v[..., 0] for k, v in many(lambda s: one, 1).items()}
    var = {k: [] for k in point if k != 'H'}
    for h in FAMS:
        r = many(lambda s: {**one, h: sep[h][s]}, len(sep[h]))
        for k in var:
            var[k].append(r[k].var(-1))
    var = {k: np.stack(v) for k, v in var.items()}
    allj = many(lambda s: {h: joint[h][s] for h in FAMS}, len(joint['nyu'])) if joint else None
    return point, var, allj


# ---------------------------------------------------------------- marks of 2.6

def mark_one(H, D99, Z, Z95, Dm95, AR, usable, margin):
    """One fix under one DIODE focal. H, AR in %, D99 = (lo, hi) per family."""
    trip = lambda h: bool(np.any(h > MARK_H) or Z < MARK_Z)
    t0 = trip(H)
    step = np.eye(len(H)) * LINE_POINTS
    line = any(trip(H + s) != t0 for s in np.concatenate([step, -step]))
    harm = [f for i, f in enumerate(FAMS) if beyond(D99[0][i], D99[1][i], above=0., margin=margin) and (not usable[i] or AR[i] > 1)]
    # D shown above 0 but a usable AbsRel estimate that is not worse: not shown, and not "within chance" either (SPEC has no word for it)
    denied = [f for i, f in enumerate(FAMS) if beyond(D99[0][i], D99[1][i], above=0., margin=margin) and f not in harm]
    small = beyond(*Z95, below=MARK_Z, margin=margin)
    clear = beyond(*Z95, above=MARK_Z, margin=margin) and Dm95[1] + margin * (Dm95[1] - Dm95[0]) <= 0
    return {'tripped': t0, 'line': line, 'harm_shown': harm, 'harm_denied': denied, 'small_shown': small, 'shown': t0 and bool(harm or small) and not line,
            'clear': bool(clear), 'harmed': [f for i, f in enumerate(FAMS) if H[i] > MARK_H], 'z_low': bool(Z < MARK_Z),
            'ar_worse': [f for i, f in enumerate(FAMS) if usable[i] and AR[i] > 1]}


def mark_fixes(point, var, S, usable, margin=0.):
    """The five fixes: TRIPPED, SHOWN / TRIPPED, NOT SHOWN / PASSES THE MARKS, with the reasons."""
    sc = [S[f] for f in FAMS]
    d99 = interval(point['D'], var['D'], sc, 99)
    z95 = interval(point['Zmean'], var['Zmean'], sc, 95)
    dm95 = interval(point['Dmean'], var['Dmean'], sc, 95)
    AR = point.get('AR', np.full_like(point['D'], np.nan))
    one = [mark_one(point['H'][:, j], (d99[0][:, j], d99[1][:, j]), point['Zmean'][j], (z95[0][j], z95[1][j]),
                    (dm95[0][j], dm95[1][j]), AR[:, j], usable, margin) for j in range(len(FIXES))]
    res = {}
    for j, name in enumerate(FIVE):
        runs = {'1321': one[j]}
        if name == 'B':
            runs['886.81'] = one[FIXES.index('B@886.81')]
        trips = [k for k, r in runs.items() if r['tripped']]
        some = lambda key: [f for f in FAMS if any(f in r[key] for r in runs.values())]
        m = {'runs': runs, 'why': [], 'tripped': bool(trips), 'harmed': some('harmed'), 'ar_worse': some('ar_worse'), 'line': any(r['line'] for r in runs.values())}
        if not trips:
            m['mark'], m['clear'] = 'PASSES THE MARKS', all(r['clear'] for r in runs.values())
        elif len(trips) == len(runs) and all(r['shown'] for r in runs.values()):
            m['mark'] = 'TRIPPED, SHOWN'
        else:
            m['mark'] = 'TRIPPED, NOT SHOWN'
            tag = lambda k: f' (DIODE at {k})' if name == 'B' else ''
            for k in trips:
                r = runs[k]
                if not (r['harm_shown'] or r['small_shown']):
                    m['why'].append(('is not confirmed by the AbsRel estimate' if r['harm_denied'] else 'is within chance') + tag(k))
                if r['line']:
                    m['why'].append('is within the error of the straight line' + tag(k))
            if len(trips) < len(runs):
                m['why'].append('hangs on the DIODE focal (E28)')
        res[name] = m
    return res


CLOSES_E12 = {
    'All five tripped, all five SHOWN': 'Closes these slope fixes, focal de-shrinkage (E45, already eliminated in the file) and E18 for our base. The rank-1 edit of the size head is not tested by this; it has lost its gate and stays unopened.',
    'All five tripped, at least one NOT SHOWN': 'Stops work on slope fixes, E45 and E18; the rank-1 edit stays unopened. Listed as "stopped", not as a negative result. Only the owner reopens it.',
    'At least one passes': 'Opens one question to the owner: a real run of this fix. Nothing else.'}


def e12_sentences(marks, control):
    """Verdict words and the fixed sentences of 2.6. marks: model -> mark_fixes result."""
    m, name = marks[BASE], SHOWN_NAME[BASE]
    sent, passed = [], [k for k in FIVE if m[k]['mark'].startswith('PASSES')]
    if passed:
        key = 'At least one passes'
        for k in passed:
            s = f"Fix {k} passes the owner's marks on stored, exposed records, best of five tries, calculated and not run; it is {'clear' if m[k]['clear'] else 'not clear'} of chance."
            if m[k]['ar_worse']:
                s += f" Its usable AbsRel estimate is more than 1% worse in {', '.join(m[k]['ar_worse'])}."
            if m[k]['line']:
                s += ' The pass is within the error of the straight line, so it is not readable as a fact about the model.'
            sent.append(s)
        if 'B' in passed:
            sent.append(control + ' The part the control shares is not due to the slope.')
    elif all(m[k]['mark'] == 'TRIPPED, SHOWN' for k in FIVE):
        key = 'All five tripped, all five SHOWN'
        sent.append(f"On stored, exposed records none of the five tested straight-line corrections of the focal guess passes the owner's marks for {name}, and each failure is larger than chance; calculated, not run.")
    else:
        key, same = 'All five tripped, at least one NOT SHOWN', {}
        for k in FIVE:
            if m[k]['mark'] == 'TRIPPED, NOT SHOWN':
                same.setdefault(' and '.join(m[k]['why']), []).append(k)
        why = '; '.join(f"for {', '.join(ks)} the failure {w}" for w, ks in same.items())
        share = ' and '.join(f"{100 * v['all_trip']:.1f}% (response {r})" if v else f'<not measured> (response {r})' for r, v in V_SHARES.items())
        sent.append(f"By the owner's marks, slope fixes are stopped for {name}. {why[0].upper() + why[1:]}. On made-up data where such a fix is right by construction the marks stop all five in {share} of the sets, so this is a stop, not a proof that slope fixes cannot work.")
    lone = [k for k in FIVE if m[k]['harmed'] and set(m[k]['harmed']) <= set(DIODE)]
    if lone:
        sent.append(f"Harm above 1% was seen only on DIODE for {', '.join(lone)}; size errors there hang on axis or ray (E28, mark D), so this harm is conditional.")
    if m['A(0.25)']['mark'].startswith('TRIPPED'):
        sent.append('Fix A(0.25) can hardly reach 0.02 for ViT-L, by arithmetic from section 5 (about 0.25 x 0.17 x 0.405 = 0.017, times a slope near 1). Its trip is not evidence.')
    if not passed:
        for o in MODELS[1:]:
            ok = [k for k in FIVE if marks[o][k]['mark'].startswith('PASSES')]
            if ok:
                sent.append(f"For {SHOWN_NAME[o]} {'one fix' if len(ok) == 1 else str(len(ok)) + ' fixes'} passed ({', '.join(ok)}); that model is not our base.")
    return key, sent, CLOSES_E12[key]


# ---------------------------------------------------------------- N3, SPEC 2.7

N3_RUNS = {'1321': (FAMS, 0.), '886.81': (FAMS, DIODE_SHIFT), 'noDIODE': (FAMS[:3], 0.)}
N3_SYMBOLS = ('beta1', 'beta2', 'beta3', 'T', 'B', 'b', 'V', 'R', 'tau', 'mu')


def n3(t, C, fams, shift):
    """The three estimates over all unzoomed images of the given families. Arrays over draws."""
    tot = sum(FW[f] for f in fams)
    cx, cy = t.x[:, 0].mean(), t.y[:, 0].mean()
    acc = 0.
    for f in fams:
        p = t.part[f]
        x, y = t.x[p, 0] - (shift if f in DIODE else 0.), t.y[p, 0]
        xc, yc = x - cx, y - cy
        acc = acc + FW[f] / tot * (t.weights(f, C[f]) @ np.stack([xc, yc, xc * xc, yc * yc, xc * yc, y - x, (y - x) ** 2], 1))
    mx, my, xx, yy, xy, b, sq = acc.T
    V, vy, cov = xx - mx ** 2, yy - my ** 2, xy - mx * my
    m = cov / V
    R = vy - m ** 2 * V
    r = {'beta1': 1 - sq / V, 'beta2': vy / V, 'beta3': m, 'b': b, 'V': V, 'R': R}
    r['T'], r['B'] = r['beta2'] - r['beta3'], b ** 2 / V
    inside = (m > NEAR) & (m < 1 - NEAR)
    with np.errstate(divide='ignore', invalid='ignore'):
        r['tau'] = np.where(inside, np.sqrt(np.maximum(R, 0) / (m * (1 - m))), np.nan)
        r['mu'] = np.where(inside, mx + cx + b / (1 - m), np.nan)
    return r


def angle_deg(mu):
    """mu as a horizontal angle at 4:3 (2.7). Also for the extreme mu that comes out when beta3 is close to 1."""
    return math.degrees(2 * math.atan2(.8, math.exp(min(mu, 700.)))) if math.isfinite(mu) else None


def n3_all(t, sep, joint, out, name):
    one = t.ones()
    for run, (fams, shift) in N3_RUNS.items():
        q = {k: v[0] for k, v in n3(t, one, fams, shift).items()}
        dr = [n3(t, {**one, h: sep[h]}, fams, shift) for h in fams]
        jt = n3(t, joint, fams, shift)
        for k in N3_SYMBOLS:                                       # joint sampling error: T and B only, never three separate intervals
            if k in ('T', 'B'):
                out.put_iv(f'{name}.N3@{run}.{k}', q[k], np.array([d[k].var() for d in dr]), [t.S[h] for h in fams], jt[k])
            else:
                out.put(f'{name}.N3@{run}.{k}', q[k])
        out.put(f'{name}.N3@{run}.mu_angle_deg', angle_deg(q['mu']))


def n3_verdict(out, name, model, margin, votes=('1321', '886.81')):
    n, runs = out.n, {}
    for run in votes:
        k = f'{name}.N3@{run}.'
        T, B = out.iv(k + 'T'), out.iv(k + 'B')
        runs[run] = beyond(*T, above=MARK_N3, margin=margin) or beyond(*T, below=-MARK_N3, margin=margin) or beyond(*B, above=MARK_N3, margin=margin)
    val = lambda k: f"{n[k]:.3f} [{n[k + '.lo95']:.3f}, {n[k + '.hi95']:.3f}]"
    who, closes = SHOWN_NAME[model], 'Nothing.'
    if all(runs.values()):
        verdict, s = 'DISAGREE', f"On these four cameras the three estimates disagree by more than their joint sampling error; {who}'s guess is not Bayes shrinkage towards this mix of cameras."
        still = []
        for run in runs:
            k = f'{name}.N3@{run}.'
            if NEAR < n[k + 'beta3'] < 1 - NEAR:
                s += f" With DIODE at {run}: another prior (tau = {n[k + 'tau']:.3f}, mu = {n[k + 'mu']:.3f}) would still fit."
                still.append(run)
            else:
                s += f" With DIODE at {run} no Gaussian prior with fixed noise fits (beta3 = {n[k + 'beta3']:.3f})."
        closes = 'Closes "the model\'s prior is this mix of cameras" and the use of beta1 and beta2 as a Bayes weight. '
        closes += f"It does not close shrinkage towards another prior (DIODE at {' and '.join(still)}). " if still else ''
        closes += 'This is narrower than the owner\'s sentence ("then the explanation is wrong"): with an unknown prior any beta3 between 0 and 1 is fitted exactly, so a disagreement rejects only shrinkage towards this mix.'
    elif any(runs.values()):
        verdict, s = 'UNCLEAR, hangs on the DIODE focal (E28)', 'The answer changes with the DIODE focal, which E28 has to settle; N3 decides nothing.'
    else:
        verdict = 'NO DISAGREEMENT SHOWN'
        s = f"For {who} no disagreement beyond sampling error was shown (" + '; '.join(f"T = {val(f'{name}.N3@{r}.T')}, B = {val(f'{name}.N3@{r}.B')} with DIODE at {r}" for r in runs) + '); this is not proof of shrinkage.'
    above = [f for f in FAMS if beyond(*out.iv(f'{name}.beta.{f}', 99), above=1., margin=margin)]
    for f in above:
        s += f' In {f} the guess follows a zoom by more than 100%. Gaussian shrinkage with the same noise at every zoom cannot do this; shrinkage whose noise changes with the zoom could.'
        if f in ('nyu', 'kitti'):
            s += ' Their crops were enlarged, so blur is a second possible cause.'
    if above:
        closes += f" Above 1 closes only the use of one fixed beta as a Bayes weight in {', '.join(above)}."
    return verdict, {r: 'DISAGREE' if v else 'NO DISAGREEMENT SHOWN' for r, v in runs.items()}, above, s, closes


# ---------------------------------------------------------------- E12 for one model

def simple_means(t, sep, joint, out, name):
    """Rule 8 and 2.3: family averages with intervals, five-family mean, and DIODE + ETH3D only (no enlarged crops)."""
    abs15 = {c: np.abs(t.dz[c][:, K15]) for c in 'UK'}
    vecs = {'U.size_error': np.abs(t.e0['U']), 'K.size_error': np.abs(t.e0['K']), 'U.zoom_error': abs15['U'], 'K.zoom_error': abs15['K'],
            'beta': t.b, 'beta_k1.5': t.follow[:, K15] / t.ideal[:, K15]}
    three = ('eth3d',) + DIODE
    mixes = {'mean': {f: .2 for f in FAMS}, 'weighted': {f: FW[f] / 4 for f in FAMS}, 'diode_eth3d': {f: 1 / 3 for f in three}}
    for sym, v in vecs.items():
        q = {f: (t.weights(f, np.ones((1, t.S[f]))) @ v[t.part[f]])[0] for f in FAMS}
        d = {f: t.weights(f, sep[f]) @ v[t.part[f]] for f in FAMS}
        j = {f: t.weights(f, joint[f]) @ v[t.part[f]] for f in FAMS}
        lv = (95, 99) if sym == 'beta' else (95,)
        for f in FAMS:
            out.put_iv(f'{name}.{sym}.{f}', q[f], np.array([d[f].var()]), [t.S[f]], j[f], lv)
        for mix, co in mixes.items():
            if mix == 'mean' or (mix == 'weighted' and sym == 'beta') or (mix == 'diode_eth3d' and 'size' not in sym):
                out.put_iv(f'{name}.{sym}.{mix}', sum(co[f] * q[f] for f in co), np.array([co[f] ** 2 * d[f].var() for f in co]),
                           [t.S[f] for f in co], sum(co[f] * j[f] for f in co))
    out.put(f'{name}.all_images_equal.guess_follows_k1.5', t.follow[:, K15].mean())
    for c in 'UK':
        out.put(f'{name}.all_images_equal.{c}.zoom_error', abs15[c].mean())


def e12_model(t, sep, joint, out, model):
    name = f'E12.{model}'
    simple_means(t, sep, joint, out, name)
    one, sc = t.ones(), [t.S[f] for f in FAMS]
    for kind, (val, ok, small, wrong) in t.slopes.items():
        for f in FAMS:
            p = t.part[f]
            out.put(f'{name}.stand_in.{kind}.{f}', int((~ok[p]).sum()))
            out.put(f'{name}.stand_in_gap.{kind}.{f}', int(small[p].sum()))
            out.put(f'{name}.stand_in_outside_0_2.{kind}.{f}', int(wrong[p].sum()))
            out.put(f'{name}.stand_in_value.{kind}.{f}', stand_in(t, kind, TRAIN[f], one)[0])
    off, usable = usable_absrel(t)
    for i, f in enumerate(FAMS):
        out.put(f'{name}.AbsRel_check_percent.{f}', off[i])
        out.put(f'{name}.AbsRel_usable.{f}', bool(usable[i]))
        al, ga, beta, c = fit_fixes(t, f, one)
        out.put(f'{name}.beta_tr.{f}', beta[0]), out.put(f'{name}.c.{f}', c[0])
        p = t.part[f]
        for j, fx in enumerate(FIXES):
            out.put(f'{name}.{fx}.g.{f}', 1 + ga[j, 0])
            if fx[0] != 'A':
                out.put(f'{name}.{fx}.a.{f}', al[j, 0])
            for tag, col in (('0', 0), ('1.5', 1 + K15)):          # how often y~ leaves the stretch between guess and K focal
                y, x = t.y[p, col], t.x[p, col]
                yt = y + al[j, 0] + ga[j, 0] * y
                outside = (yt < np.minimum(x, y)) | (yt > np.maximum(x, y))
                out.put(f'{name}.{fx}.outside_{tag}.{f}', int(outside.sum()))
                out.put(f'{name}.{fx}.outside_{tag}_share.{f}', float(outside.mean()))
    point, var, allj = fix_draws(t, sep, joint)
    for j, fx in enumerate(FIXES):
        k = f'{name}.{fx}'
        for i, f in enumerate(FAMS):
            out.put(f'{k}.H.{f}', point['H'][i, j])
            out.put_iv(f'{k}.D.{f}', point['D'][i, j], var['D'][:, i, j], sc, allj['D'][i, j], (95, 99))
            out.put_iv(f'{k}.Z.{f}', point['Z'][i, j], var['Z'][:, i, j], sc, allj['Z'][i, j])
            if 'AR' in point:
                out.put_iv(f'{k}.AbsRel_harm.{f}', point['AR'][i, j], var['AR'][:, i, j], sc, allj['AR'][i, j])
        out.put_iv(f'{k}.D.mean', point['Dmean'][j], var['Dmean'][:, j], sc, allj['Dmean'][j], (95, 99))
        out.put_iv(f'{k}.Z', point['Zmean'][j], var['Zmean'][:, j], sc, allj['Zmean'][j])
    n3_all(t, sep, joint, out, name)
    return {mg: mark_fixes(point, var, t.S, usable, mg) for mg in (0., .05)}


# ---------------------------------------------------------------- E76, SPEC section 3

class Pairs:
    """Untouched and R158 on the same images of one family. Scenes sorted by name."""
    def __init__(self, scene, e0, e1, al0=None, al1=None, ar0=None, ar1=None, sid=None):
        self.names, self.g = np.unique([str(s) for s in scene], return_inverse=True)
        self.S, self.n = len(self.names), len(self.g)
        self.e0, self.e1 = np.asarray(e0, float), np.asarray(e1, float)
        z = np.zeros(self.n)
        self.al0, self.al1, self.ar0, self.ar1 = (z if a is None else np.asarray(a, float) for a in (al0, al1, ar0, ar1))
        a = np.zeros((self.S, self.n))
        a[self.g, np.arange(self.n)] = 1
        self.A, self.sid = a / a.sum(1, keepdims=True), sid
        self.d = self.A @ (self.e1 - self.e0)                      # mean move of each scene

    def others(self, C):
        """Mean move over the other scenes, all copies of scene g left out: (draws, scenes)."""
        rest = C.sum(1, keepdims=True) - C
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(rest > 0, ((C @ self.d)[:, None] - C * self.d) / rest, np.nan)

    def best_constant(self, e, C):
        """- median of e over the images of the other scenes: (draws, scenes)."""
        res = np.empty((len(C), self.S))
        for g in range(self.S):
            k = self.g != g
            res[:, g] = -weighted_median(e[k], C[:, self.g[k]]) if k.any() else np.nan
        return res


def e76_values(p, C):
    """G, O, P, P*, the upper limit and the described changes for one set of scene counts. Arrays over draws."""
    u = C @ p.A / C.sum(1, keepdims=True)
    mean = lambda v: u @ v if v.ndim == 1 else np.where(u > 0, u * v, 0.).sum(1)
    m0, m1 = mean(np.abs(p.e0)), mean(np.abs(p.e1))
    c, a0, a1 = (v[:, p.g] for v in (p.others(C), p.best_constant(p.e0, C), p.best_constant(p.e1, C)))
    mc, ma0, ma1 = mean(np.abs(p.e0 + c)), mean(np.abs(p.e0 + a0)), mean(np.abs(p.e1 + a1))
    a = -weighted_median(p.e0, C[:, p.g])
    r = {'G': m0 - m1, 'O': m0 - mc, 'P': mc - m1, 'Pstar': ma0 - ma1, 'upper_limit': m0 - mean(np.abs(p.e0 + a[:, None])),
         'size_error0': m0, 'size_error1': m1, 'AbsRel_aligned_change': mean(p.al1 - p.al0), 'AbsRel0': mean(p.ar0), 'AbsRel1': mean(p.ar1),
         'AbsRel_change': mean(p.ar1 - p.ar0), 'offset_mean': mean(c), 'a0': mean(a0), 'a1': mean(a1)}
    r['O-P'] = r['O'] - r['P']
    return r


def e76_verdict(iv, margin=0.):
    """iv: symbol -> (lo95, hi95). The marks of 3.3, in their order."""
    up = lambda k: beyond(*iv[k], above=0., margin=margin)
    if not up('G'):
        return 'NO GAIN SHOWN, UNCLEAR'
    if up('O-P'):
        return 'BOTH' if up('Pstar') else 'MOSTLY ONE OFFSET'
    return 'MOSTLY PER IMAGE' if beyond(*iv['O-P'], below=0., margin=margin) and up('Pstar') else 'UNCLEAR'


def e76_sentence(verdict, n, iv, margin):
    val = lambda k: f'{n[k]:.4f} [{iv[k][0]:.4f}, {iv[k][1]:.4f}]'
    if verdict.startswith('NO GAIN'):
        return ("On Booster's 24 scenes R158 has no proven gain in size error, so there is nothing to divide.",
                'E76 cannot be settled from these records. R158 may not be cited as proof of per-image learning, nor against it.')
    if verdict == 'MOSTLY ONE OFFSET':
        end = ('its errors spread more than those of the untouched model after each gets its best constant.' if beyond(*iv['Pstar'], below=0., margin=margin)
               else f"a smaller spread of the errors was not shown (P* = {val('Pstar')}), which does not mean there is none.")
        return ("On Booster one constant, R158's own mean move on the other scenes, reproduces more than half of its size gain; " + end,
                'A plan that rests on R158 must beat MoGe-2 plus one constant first. It says nothing about the same constant on other sets.')
    if verdict == 'BOTH':
        return ("On Booster one constant reproduces more than half of R158's size gain, but its errors also spread less than any one constant can explain.",
                'The same duty to beat one constant; R158 may not be called a pure offset.')
    if verdict == 'MOSTLY PER IMAGE':
        return ("Most of R158's size gain on Booster is per image, and its errors spread less than one constant can explain.",
                'Supports broader training data, weakly: one family, one seed, exposed. It opens no run by itself.')
    shown = 'shown' if beyond(*iv['Pstar'], above=0., margin=margin) else 'not shown'
    return (f"R158 gained on Booster, but the records cannot say whether one constant or per-image change gives the larger part (O - P = {val('O-P')}). "
            f"Errors that spread less than any one constant can explain were {shown} (P* = {val('Pstar')}).", 'Nothing.')


def e76_family(p, out, name, draws=DRAWS):
    """All numbers of one family or variant. The draws hang only on the number of scenes: the same for all variants (rule 5)."""
    q = {k: v[0] for k, v in e76_values(p, np.ones((1, p.S))).items()}
    out.put(name + '.scenes', p.S), out.put(name + '.images', p.n)
    if p.S < 3:
        for k, v in q.items():
            out.put(f'{name}.{k}', v)
        out.put(name + '.interval', 'none, fewer than 3 scenes: described only')
        return
    parts = [[e76_values(p, C[s:s + 1000]) for s in range(0, draws, 1000)] for C in (draw_counts(p.S, draws, [SEED, 10, p.S]), draw_counts(p.S, draws, [SEED, 11, p.S]))]
    sep, jnt = ({k: np.concatenate([b[k] for b in bl]) for k in q} for bl in parts)
    for k in q:
        out.put_iv(f'{name}.{k}', q[k], np.array([sep[k].var()]), [p.S], jnt[k] if np.isfinite(jnt[k]).all() else None)
    out.put(name + '.share_O/G', q['O'] / q['G'] if beyond(*out.iv(name + '.G'), above=0., margin=.05) else 'not printed, G not shown above 0')


def one_offset_all(fams):
    """3.2: c = equal-weight mean of the two family means of d, scene g left out. Point values only (second family: 2 blocks)."""
    res = {}
    for f, p in fams.items():
        own = p.others(np.ones((1, p.S)))[0]
        rest = [o.d.mean() for k, o in fams.items() if k != f]
        c = (own + sum(rest)) / (1 + len(rest))
        u = np.ones(p.S) @ p.A / p.S
        m0, mc, m1 = u @ np.abs(p.e0), u @ np.abs(p.e0 + c[p.g]), u @ np.abs(p.e1)
        res[f] = {'O': m0 - mc, 'P': mc - m1, 'c_mean': c.mean()}
    return res


# ---------------------------------------------------------------- reading the files

class Refuse(Exception):
    pass


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*a) -> str:
    return subprocess.run(['git', '-C', str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()


def committed_unchanged(path) -> bool:
    """Is the file in HEAD, byte for byte as on disk, and not staged otherwise?"""
    rel = str(Path(path).resolve().relative_to(ROOT))
    try:
        return git('rev-parse', f'HEAD:{rel}') == git('hash-object', rel) and git('status', '--porcelain', '--', rel) == ''
    except subprocess.CalledProcessError:
        return False


def exposed_place(per_image: Path):
    """TUM and DSEC: beside per_image.csv (made-up files) or in s12/analysis/results (real files)."""
    for p in (per_image.parent.parent / 'analysis/results/exposed_per_image.csv', per_image.parent / 'exposed_per_image.csv'):
        if p.is_file():
            return p
    return None


def guard(e020: Path, per_image: Path):
    """Decides whether the input is real and, if so, checks SPEC 1 rule 9 before one value is read. Reads bytes for the hash only."""
    files = {f'records_{m}.jsonl': e020 / f'records_{m}.jsonl' for m in MODELS} | {'per_image.csv': per_image}
    ex = exposed_place(per_image)
    if ex:
        files['exposed_per_image.csv'] = ex
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise Refuse('input file missing: ' + ', '.join(missing))
    area = (ROOT / 'research_reset').resolve()
    found = {k: sha256(p) for k, p in files.items()}
    real = any(area in p.resolve().parents for p in files.values()) or any(h in SHA.values() for h in found.values())
    if real:
        bad = [str(p.relative_to(ROOT)) for p in (SPEC, HERE) if not committed_unchanged(p)]
        if bad:
            raise Refuse('real input, but not committed in git without changes: ' + ', '.join(bad))
        text = SPEC.read_text()
        if ex is None:
            raise Refuse('real input, but exposed_per_image.csv is missing')
        for k, h in found.items():
            if h != SHA[k] or h not in text:
                raise Refuse(f'sha256 of {k} is not the one in SPEC.md')
        if None in V_SHARES.values():
            raise Refuse('the shares of 2.8 (v) are not filled in')
    return real, files, found


def read_records(path, leave=()):
    """One model's rows -> Table, plus the list of failures and of input checks that did not hold. leave: photos that failed in any model."""
    rows = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    bad, fail = [], []
    for r in rows:
        if r['domain'] not in FAMS or any(x in str(r['scene']).lower() or x in str(r['sample_id']).lower() for x in RESERVED):
            raise Refuse(f"a scene that must not be here: {r['domain']} {r['scene']}")
    good = []
    for r in rows:
        views = [r.get(f'z{k}', {}).get(c, {}) for k in ZOOMS for c in 'UK']
        if not r.get('full_U') or not r.get('full_K') or any(v.get('delta_med') is None or not math.isfinite(v['delta_med']) for v in views):
            fail.append(r['sample_id'])
        elif r['sample_id'] not in leave:
            good.append(r)
    z = lambda c, key: [[r[f'z{k}'][c][key] for k in ZOOMS] for r in good]
    full = lambda key: {c: [r[f'full_{c}'][key] for r in good] for c in 'UK'}
    foc = lambda c: np.log(np.column_stack([[r[f'full_{c}_focal'] for r in good], np.array(z(c, 'focal_zoom'))]))
    d = {'fam': [r['domain'] for r in good], 'scene': [r['scene'] for r in good], 'sid': [r['sample_id'] for r in good],
         'x': foc('K'), 'y': foc('U'), 'e0': full('log_scale'), 'w': {c: z(c, 'e_full_win') for c in 'UK'}, 'ez': {c: z(c, 'e_zoom') for c in 'UK'},
         'dz': {c: z(c, 'delta_med') for c in 'UK'}, 'follow': z('U', 'focal_ratio_log'), 'ideal': z('K', 'focal_ratio_log'),
         'absrel': full('abs_rel'), 'opt': full('absrel_opt')['U']}
    for c, v in (('U', d['y']), ('K', d['x'])):
        if np.abs(v[:, 1:] - v[:, :1] - np.array(z(c, 'focal_ratio_log'))).max() > 1e-5:
            bad.append(f'{c}: focal_ratio_log is not ln(focal_zoom / full focal)')
        if np.abs(np.array(d['ez'][c]) - np.array(d['w'][c]) - np.array(d['dz'][c])).max() > 1e-5:
            bad.append(f'{c}: delta_med is not e_zoom - e_full_win')
    if np.abs(d['x'][:, 1:] - d['x'][:, :1] - LNK).max() > .005:
        bad.append('true focal of a crop is more than 0.005 off ln k')
    if z('U', 'n_pix') != z('K', 'n_pix'):
        bad.append('pixel counts differ between U and K')
    for f, (ni, ns) in COUNTS.items():
        got = [r for r in rows if r['domain'] == f]
        if (len(got), len({r['scene'] for r in got})) != (ni, ns):
            bad.append(f'{f}: images and scenes are not those of SPEC 2.1')
    return Table(d), [(r['sample_id'], r['domain'], r['scene']) for r in rows], fail, bad


def read_pairs(rows, family, tokens='1728', regime='U', role=None, label='measured'):
    """Same images under initial and R158 -> Pairs, names left out, coverage."""
    keep = {}
    for r in rows:
        if (r['family'], r['support'], r['tokens'], r['regime']) == (family, 'paired', tokens, regime) and r['arm'] in ('initial', 'R158') \
                and (label is None or r['label'] == label) and (role is None or r['role'] == role):
            if (r['id'], r['arm']) in keep:
                raise Refuse(f"two rows for {family} {r['id']} {r['arm']}")
            keep[r['id'], r['arm']] = r
    ids = sorted({i for i, _ in keep})
    ok = [i for i in ids if all((i, a) in keep and keep[i, a]['status'] == 'ok' and keep[i, a]['median_log_scale'] != '' for a in ('initial', 'R158'))]
    col = lambda a, k: [float(keep[i, a][k]) for i in ok]
    p = Pairs([keep[i, 'initial']['group'] for i in ok], col('initial', 'median_log_scale'), col('R158', 'median_log_scale'), col('initial', 'aligned_abs_rel'),
              col('R158', 'aligned_abs_rel'), col('initial', 'abs_rel'), col('R158', 'abs_rel'), ok)
    cov = {} if not ok else {f'{k}_{a}': (float(np.mean(col(a, k))), float(np.min(col(a, k)))) for k in ('coverage', 'common_coverage') for a in ('initial', 'R158')}
    return p, [i for i in ids if i not in ok], cov


# ---------------------------------------------------------------- the run

def tables(n, marks, rows76, real):
    """The tables that sections 2, 3 and 5 ask for, as text. Rule 1: raw and aligned, U and K never in one column."""
    t, what = {}, 'Measured, exposed records' if real else 'MADE-UP INPUT'
    val = lambda k, d=3, lv=95: ('-' if n.get(k) is None else f'{n[k]:.{d}f}') + (f" [{n[f'{k}.lo{lv}']:.{d}f}, {n[f'{k}.hi{lv}']:.{d}f}]" if n.get(f'{k}.lo{lv}') is not None else '')
    pct = lambda k, lv=95: f"{val(k, 4, lv)}; [{n[f'{k}.pct_lo{lv}']:.4f}, {n[f'{k}.pct_hi{lv}']:.4f}]" if n.get(f'{k}.pct_lo{lv}') is not None else val(k, 4, lv)
    by_model = lambda text, head, rows: '\n\n'.join(grid(f'{SHOWN_NAME[m]} ({INPUT_SIZE[m]}). {what}. {text}', head, rows(m)) for m in MODELS)

    def grid(title, head, rows):
        return '\n'.join([title, '', '| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] + ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows])
    lab = {'U.size_error': 'size error, raw, camera unknown (U)', 'K.size_error': 'size error, raw, camera known (K)', 'beta': 'beta (four views)',
           'beta_k1.5': 'beta at 1.5x alone', 'U.zoom_error': 'zoom error at 1.5x, U', 'K.zoom_error': 'zoom error at 1.5x, K'}
    t['2.triple'] = by_model('Value [95% interval]', ('family',) + tuple(lab.values()),
                             lambda m: [[name] + [val(f'E12.{m}.{s}.{f}') for s in lab] for f, name in [(f, f) for f in FAMS] + [('mean', 'mean of the five'), ('diode_eth3d', 'DIODE + ETH3D only, no crop enlarged')]])
    t['2.fixes'] = by_model('Fixes on held-out families, U, raw. H in %. Calculated from stored points, not run', ('fix',) + tuple('H ' + f for f in FAMS) + ('Z [95%]', 'mean D [95%]', 'mark', 'reason'),
                            lambda m: [[fx] + [f"{n[f'E12.{m}.{fx}.H.{f}']:+.2f}" for f in FAMS] + [val(f'E12.{m}.{fx}.Z', 4), val(f'E12.{m}.{fx}.D.mean', 4),
                                       marks[m][fx]['mark'] if fx in FIVE else '-', '; '.join(marks[m][fx]['why']) if fx in FIVE else 'no verdict of its own'] for fx in FIXES])
    t['2.harm'] = by_model('D [99% interval], size error, raw, U, whole photo. Calculated, not run', ('fix',) + FAMS, lambda m: [[fx] + [val(f'E12.{m}.{fx}.D.{f}', 4, 99) for f in FAMS] for fx in FIXES])
    t['2.absrel'] = by_model('Estimated change of AbsRel, raw, U, in % [95%]; trips nothing', ('fix',) + FAMS,
                             lambda m: [[fx] + [val(f'E12.{m}.{fx}.AbsRel_harm.{f}', 2) if n[f'E12.{m}.AbsRel_usable.{f}'] else 'not usable' for f in FAMS] for fx in FIXES])
    t['2.absrel_check'] = grid('Check of the AbsRel estimate with the known-camera point: estimated / stored - 1 in %; usable up to 1', ('model',) + FAMS,
                               [[m] + [f"{n[f'E12.{m}.AbsRel_check_percent.{f}']:+.2f}" for f in FAMS] for m in MODELS])
    t['2.stand_in'] = grid('Images whose own slope was replaced by a stand-in (gap below 0.005 + slope outside [0, 2])', ('model', 'slope') + FAMS,
                           [[m, k] + [f"{n[f'E12.{m}.stand_in_gap.{k}.{f}']} + {n[f'E12.{m}.stand_in_outside_0_2.{k}.{f}']}" for f in FAMS] for m in MODELS for k in ('eta0', 'etaw', 'etak')])
    t['2.outside'] = by_model('Images whose corrected focal lies outside the stretch between guess and K focal (whole photo / 1.5x)', ('fix',) + FAMS,
                              lambda m: [[fx] + [f"{n[f'E12.{m}.{fx}.outside_0.{f}']} / {n[f'E12.{m}.{fx}.outside_1.5.{f}']}" for f in FAMS] for fx in FIXES])
    t['2.N3'] = by_model('N3 over the unzoomed images of the cameras; zoom beta beside beta3, described only', ('DIODE focal',) + N3_SYMBOLS + ('mu as angle, degrees', 'zoom beta, weighted'),
                         lambda m: [[r + (' (described only)' if r == 'noDIODE' else '')] + [val(f'E12.{m}.N3@{r}.{k}') for k in N3_SYMBOLS] + [val(f'E12.{m}.N3@{r}.mu_angle_deg', 1), val(f'E12.{m}.beta.weighted')] for r in N3_RUNS])
    share = lambda r: f"{n[f'E76.{r}.share_O/G']:.2f}" if isinstance(n.get(f'E76.{r}.share_O/G'), float) else n.get(f'E76.{r}.share_O/G', '-')
    cover = lambda r, c: ' / '.join(f"{n[f'E76.{r}.{c}_{a}']:.4f} ({n[f'E76.{r}.{c}_{a}.min']:.4f})" for a in ('initial', 'R158'))
    sy = ('G', 'O', 'P', 'O-P', 'offset_mean', 'Pstar', 'a0', 'a1', 'upper_limit', 'AbsRel_aligned_change')
    for regime, text in (('U', 'camera unknown (U). Only the first row decides'), ('K', 'camera known (K). Described only')):
        t[f'3.E76.{regime}'] = grid(f'{what}. E76: R158 against untouched, log units [95%], raw, {text}. S12 input: short side 384 px, 1,728 tokens, 3,600 in rows with 3600. '
                                    'Pstar, a0, a1 = diagnosis with true depth (a0, a1: means over the scenes); upper_limit = fitted on the test images; last change: aligned AbsRel, a diagnosis',
                                    ('data', 'scenes', 'images') + sy + ('share O/G', 'coverage, mean (lowest), untouched / R158', 'common coverage, the same'),
                                    [[r, n[f'E76.{r}.scenes'], n[f'E76.{r}.images']] + [val(f'E76.{r}.{k}', 4) for k in sy] + [share(r), cover(r, 'coverage'), cover(r, 'common_coverage')]
                                     for r in rows76 if r.endswith('.K') == (regime == 'K')])
    t['1.percentiles'] = '\n\n'.join([
        grid(f'{what}. Value [interval of rule 5]; [plain percentiles, all families redrawn together, decide nothing]. D and beta 99%, the others 95%', ('model', 'fix', 'Z', 'mean D') + tuple('D ' + f for f in FAMS),
             [[m, fx, pct(f'E12.{m}.{fx}.Z'), pct(f'E12.{m}.{fx}.D.mean')] + [pct(f'E12.{m}.{fx}.D.{f}', 99) for f in FAMS] for m in MODELS for fx in FIXES]),
        grid('The same for beta', ('model',) + FAMS, [[m] + [pct(f'E12.{m}.beta.{f}', 99) for f in FAMS] for m in MODELS]),
        grid('The same for N3', ('model', 'DIODE focal', 'T', 'B'), [[m, r] + [pct(f'E12.{m}.N3@{r}.{k}') for k in 'TB'] for m in MODELS for r in N3_RUNS]),
        grid('The same for E76 on Booster', sy, [[pct(f'E76.Booster.{k}') for k in sy]])])
    t['5.known'] = grid('Section 5, known before / this program. E020, all images equal, k = 1.5', ('model', 'guess follows, of 0.405', 'zoom error U', 'zoom error K'),
                        [[m] + [f"{KNOWN_E020[m][i]:.3f} / {n[f'E12.{m}.all_images_equal.{k}']:.3f}" for i, k in enumerate(('guess_follows_k1.5', 'U.zoom_error', 'K.zoom_error'))] for m in MODELS]) \
        + '\n\n' + grid('S12, raw AbsRel, 1,728 tokens, U', ('number', 'SPEC section 5', 'here'), [[k, f'{v:.4f}', val(k, 4)] for k, v in KNOWN_S12.items()])
    t['5.made_up'] = grid('2.8 (v), made-up data in which the fix is right: how often the marks stop it', ('world', 'all five trip', 'all five TRIPPED, SHOWN', 'the same before rule 9'),
                          [[f'response {r}'] + ([f"{100 * v['all_trip']:.1f}%", f"{100 * v['all_shown']:.1f}%", f"{100 * v['before_rule_9']:.1f}%"] if v else ['not measured'] * 3) for r, v in V_SHARES.items()])
    return t


NOTES = [
    'All data here is exposed: it can reject an idea, it can only weakly support one.',
    'All means over images, scenes and families are arithmetic.',
    'Every number after a fix is calculated from two stored points (U and K), not a model run. The straight line lies above the true curve between them; SHOWN speaks of sampling chance only, not of this error.',
    'With 3 scenes the 99% factor is 9.92, so DIODE can hardly show harm alone. That is not evidence of no harm.',
    'The interval test on made-up data covers normal data only. With strongly skewed made-up scene values the 95% interval of the five-family mean covered 91.6% (review of SPEC.md).',
    'Four models are not four proofs: they saw the same 191 photos and three of them are relatives. MoGe-2 ViT-L decides.',
    'N3 is undefined within a family; its intervals hold for these four cameras only. The run without DIODE is described only. N3 never changes the marks of 2.6.',
    'beta3 (across cameras) beside the zoom beta: with fixed noise any Gaussian prior predicts that they are equal. Described only.',
    'E020 stores no count of true-depth pixels: coverage there is "not stored".',
    'Pstar and its two constants are a diagnosis with true depth; upper_limit is fitted on the test images and flatters the offset.',
    '"Unclear", "not measured" and "stopped" are not negative results.']


def do_run(e020: str, per_image: str, target: str, draws: int = DRAWS) -> int:
    target, t0 = Path(target), time.time()
    if target.exists():
        raise Refuse(f'{target} exists; nothing is overwritten')
    real, files, found = guard(Path(e020), Path(per_image))
    tests = {}
    for part in QUICK:                                             # rule 9: the tests pass before a value is read
        ok, tests[part] = SELFTESTS[part]()
        if not ok:
            raise Refuse(f'made-up test {part} failed: {tests[part]}')
    out, checks, info, tabs = Out(), [], {}, {}
    ids, leave = None, {i for m in MODELS for i in read_records(files[f'records_{m}.jsonl'])[2]}
    for m in MODELS:
        tabs[m], these, fail, bad = read_records(files[f'records_{m}.jsonl'], leave)
        checks += [f'{m}: {b}' for b in bad] + ([f'{m}: failures {fail}'] if fail else [])
        if ids is not None and these != ids:
            checks.append(f'{m}: images are not the same as in {MODELS[0]}')
        ids = ids or these
        out.put(f'E12.{m}.failures', len(fail)), out.put(f'E12.{m}.images', len(tabs[m].fam))
        info[f'E12.{m}.failures'] = fail
    rows = list(csv.DictReader(open(files['per_image.csv'], newline='')))
    extra = list(csv.DictReader(open(files['exposed_per_image.csv'], newline=''))) if 'exposed_per_image.csv' in files else []
    pairs = {'Booster': dict(), 'SPECTRA': dict(), 'Booster.confirm': dict(role='confirm'), 'Booster.final': dict(role='final'),
             'Booster.3600': dict(tokens='3600'), 'Booster.K': dict(regime='K'), 'SPECTRA.3600': dict(tokens='3600'), 'SPECTRA.K': dict(regime='K')}
    got = {k: read_pairs(rows, k.split('.')[0], **a) for k, a in pairs.items()}
    if extra:
        got |= {k: read_pairs(extra, k, label=None) for k in ('TUM', 'DSEC')}
    else:
        checks.append('exposed_per_image.csv not found: TUM and DSEC not computed')
    checks += [f'{k}: no rows' for k, g in got.items() if not g[0].n]
    got = {k: g for k, g in got.items() if g[0].n}
    if 'Booster' not in got:
        raise Refuse('no Booster rows')
    for k, want in {'Booster': (24, 24), 'SPECTRA': (2, 17), 'Booster.confirm': (10, 10), 'Booster.final': (14, 14)}.items():
        if k in got and (got[k][0].S, got[k][0].n) != want:
            checks.append(f'{k}: scenes and images are not those of SPEC 3.1')
    if real and checks:
        raise Refuse('input checks failed: ' + '; '.join(checks))

    marks = {0.: {}, .05: {}}
    for m in MODELS:
        t = tabs[m]
        sep = {f: draw_counts(t.S[f], draws, [SEED, 0, i]) for i, f in enumerate(FAMS)}
        joint = {f: draw_counts(t.S[f], draws, [SEED, 1, i]) for i, f in enumerate(FAMS)}
        for mg, r in e12_model(t, sep, joint, out, m).items():
            marks[mg][m] = r
    verdicts, sentences = {}, {}
    # rule 9: a verdict that flips when an interval end moves by 5% of the width gives way to the weaker one
    final, n = marks[.05], out.n
    for m in MODELS:
        for fx in FIVE:
            r, k = final[m][fx], f'E12.{m}.{fx}'
            verdicts[k + '.mark'], verdicts[k + '.mark_as_computed'] = r['mark'], marks[0.][m][fx]['mark']
            verdicts[k + '.why'] = r['why']
            verdicts[k + '.within_error_of_straight_line'] = r['line']
            verdicts[k + '.harm_shown'] = {run: x['harm_shown'] for run, x in r['runs'].items()}
            verdicts[k + '.too_small_shown'] = {run: x['small_shown'] for run, x in r['runs'].items()}
            verdicts[k + '.AbsRel_estimate_worse'] = r['ar_worse']
            if 'clear' in r:
                verdicts[k + '.clear_of_chance'] = r['clear']
        v = n3_verdict(out, f'E12.{m}', m, .05)
        verdicts[f'E12.{m}.N3'], verdicts[f'E12.{m}.N3.runs'], verdicts[f'E12.{m}.above_1'] = v[:3]
        verdicts[f'E12.{m}.N3_as_computed'] = n3_verdict(out, f'E12.{m}', m, 0.)[0]
        sentences[f'E12.{m}.N3'], sentences[f'E12.{m}.N3.closes'] = v[3:]
        for run in ('1321', '886.81'):                             # 2.7: used only if E28 settles this focal; nothing is computed again
            sentences[f'E12.{m}.N3.if_{run}_is_settled'] = n3_verdict(out, f'E12.{m}', m, .05, (run,))[3]
        if m != BASE:
            sentences[f'E12.{m}'] = f'{SHOWN_NAME[m]} (not our base, no vote): ' + '; '.join(
                f"{fx} {final[m][fx]['mark']}" + (f" ({'clear' if final[m][fx]['clear'] else 'not clear'} of chance)" if 'clear' in final[m][fx] else '')
                + (f", {' and '.join(final[m][fx]['why'])}" if final[m][fx]['why'] else '') for fx in FIVE) + '. Calculated, not run.'
    ck = lambda c: f"Z = {n[f'E12.{BASE}.{c}.Z']:.4f}, H = " + ', '.join(f"{f} {n[f'E12.{BASE}.{c}.H.{f}']:+.2f}%" for f in FAMS)
    control = 'Control (offset only), DIODE at 1321: ' + ck('control') + '; DIODE at 886.81: ' + ck('control@886.81') + '.'
    key, s, closes = e12_sentences(final, control)
    verdicts['E12.outcome'], sentences['E12'], sentences['E12.closes'] = key, s, closes

    for k, (p, left, cov) in got.items():
        e76_family(p, out, f'E76.{k}', draws)
        for c, (mean, low) in cov.items():
            out.put(f'E76.{k}.{c}', mean), out.put(f'E76.{k}.{c}.min', low)
        out.put(f'E76.{k}.left_out', len(left))
        info[f'E76.{k}.left_out'] = left
    for f, r in one_offset_all({k: got[k][0] for k in ('Booster', 'SPECTRA') if k in got}).items():
        for k, v in r.items():
            out.put(f'E76.{f}.one_offset_all.{k}', v)
    iv = {k: out.iv(f'E76.Booster.{k}') for k in ('G', 'O-P', 'Pstar')}
    verdicts['E76'], verdicts['E76_as_computed'] = e76_verdict(iv, .05), e76_verdict(iv)
    sentences['E76'], sentences['E76.closes'] = e76_sentence(verdicts['E76'], {k: n[f'E76.Booster.{k}'] for k in iv}, iv, .05)
    known = [k for m in MODELS for i, k in enumerate(('guess_follows_k1.5', 'U.zoom_error', 'K.zoom_error')) if abs(n[f'E12.{m}.all_images_equal.{k}'] - KNOWN_E020[m][i]) > .00051]
    known += [k for k, v in KNOWN_S12.items() if abs((n.get(k) or 0) - v) > (.00051 if 'SPECTRA' in k else .000051)]

    sys.path.insert(0, str(ROOT))
    try:
        from depthModelMax.v5.config import code_identity
        digest = code_identity()
    except Exception as err:                                       # noqa: BLE001  the digest is a record, not an input
        digest = f'not available: {type(err).__name__}'
    res = {'meta': {'program': 'A', 'input': 'the files of SPEC.md' if real else 'NOT the files of SPEC.md (made-up)', 'draws': draws, 'seed': SEED,
                    'git_commit': git('rev-parse', 'HEAD'), 'sha256_script': sha256(HERE), 'sha256_spec': sha256(SPEC), 'sha256_input': found,
                    'code_identity': digest, 'numpy': np.__version__, 'scipy': scipy.__version__, 'python': sys.version.split()[0],
                    'input_size': INPUT_SIZE | {'S12': 'short side 384 px, 1,728 or 3,600 tokens'}, 'failed_input_checks': checks,
                    'section_5_numbers_not_reproduced': known if real else 'not compared, made-up input', 'seconds': None},
           'numbers': n, 'verdicts': verdicts, 'sentences': sentences, 'notes': NOTES, 'made_up_tests': tests, 'left_out': info,
           'tables': tables(n, final, list(got), real)}
    res['meta']['seconds'] = round(time.time() - t0, 1)
    text = json.dumps(res, indent=1, allow_nan=False)
    with open(target, 'x') as fh:
        fh.write(text + '\n')
    for k in res['tables']:
        print(res['tables'][k] + '\n')
    print('\n'.join(tests.values()) + '\n')
    print(json.dumps({'verdicts': verdicts, 'sentences': sentences, 'failed_input_checks': checks, 'section 5 not reproduced': res['meta']['section_5_numbers_not_reproduced']}, indent=1))
    print(f"{len(n)} numbers, {res['meta']['seconds']} s, {target}")
    return 0


# ---------------------------------------------------------------- made-up data

def shared_noise(rng, scene, sd, k=1):
    """Normal noise, half of the variance shared by the scene."""
    a = rng.standard_normal((scene.max() + 1, k))[scene] + rng.standard_normal((len(scene), k))
    return (sd * math.sqrt(.5) * a).squeeze(1) if k == 1 else sd * math.sqrt(.5) * a


def made_world(rng, r, sc=1., mu=math.log(1.25), focal=FOCAL):
    """SPEC 2.8 (v): one made-up model, the images and scenes of 2.1, a guess that shrinks towards mu with response r."""
    fam, scene, x0 = [], [], []
    for f in FAMS:
        n, s = COUNTS[f]
        fam += [f] * n
        scene += list(np.concatenate([np.arange(s), rng.integers(0, s, n - s)]))
        x0 += [math.log(focal[f])] * n
    glob = np.unique([f'{f}{s:03d}' for f, s in zip(fam, scene)], return_inverse=True)[1]
    n, x0 = len(fam), np.array(x0)
    lk = np.concatenate([[0.], LNK])
    x = x0[:, None] + lk
    y = mu + r * (x0[:, None] - mu) + (r + shared_noise(rng, glob, .04 * sc))[:, None] * lk + shared_noise(rng, glob, .05 * sc)[:, None] + .02 * sc * rng.standard_normal((n, 4))
    eta = .9 + shared_noise(rng, glob, .08 * sc)
    ek, dk = shared_noise(rng, glob, .10 * sc), shared_noise(rng, glob, .078 * sc, 3)
    move = eta[:, None] * (x - y)                                  # e^K - e^U for each view
    wk = np.repeat(ek[:, None], 3, 1)
    wu = wk - move[:, :1]
    return {'fam': fam, 'scene': [f'{s:03d}' for s in scene], 'sid': [f'{f}_{i:03d}' for i, f in enumerate(fam)], 'x': x, 'y': y,
            'e0': {'K': ek, 'U': ek - move[:, 0]}, 'w': {'K': wk, 'U': wu}, 'ez': {'K': wk + dk, 'U': wk + dk - move[:, 1:]},
            'dz': {'K': dk, 'U': wk + dk - move[:, 1:] - wu}}


def cmd_made(folder: str, seed: str) -> int:
    folder, seed = Path(folder), int(seed)
    if (ROOT / 'research_reset').resolve() in folder.resolve().parents or (folder.exists() and any(folder.iterdir())):
        raise Refuse(f'{folder} is a place of real data or not empty')
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([seed, 77])
    order = ('nyu', 'diode_indoor', 'diode_outdoor', 'kitti', 'eth3d')   # as in the real files
    hw = {'nyu': (464, 624), 'kitti': (375, 1242), 'eth3d': (1365, 2048), 'diode_indoor': (768, 1024), 'diode_outdoor': (768, 1024)}
    spread = {'nyu': 0., 'kitti': .0035, 'eth3d': .003, 'diode_indoor': 0., 'diode_outdoor': 0.}
    layout = made_world(np.random.default_rng([seed, 5]), .8)            # one layout of images and scenes for all models
    n = len(layout['fam'])
    x0 = np.array([math.log(FOCAL[f]) + spread[f] * rng.uniform(-1, 1) for f in layout['fam']])
    x = x0[:, None] + np.concatenate([np.zeros((n, 1)), LNK + rng.uniform(-.001, .001, (n, 3))], 1)
    pix, npix = rng.integers(20000, 90000, n), rng.integers(60, 60000, (n, 3))
    quiet = seed % 2 == 1                                                # odd seeds: little noise and a weak response, so that fixes can pass
    glob = np.unique([a + b for a, b in zip(layout['fam'], layout['scene'])], return_inverse=True)[1]
    for mi, m in enumerate(MODELS):
        r = rng.uniform(.5, .65) if quiet else rng.uniform(.7, 1.05)
        sc, mu = (.25 if quiet else 1.), rng.uniform(.1, .5)
        y = mu + r * (x0[:, None] - mu) + (r + shared_noise(rng, glob, .04 * sc))[:, None] * (x - x0[:, None]) + shared_noise(rng, glob, .05 * sc)[:, None] + .02 * sc * rng.standard_normal((n, 4))
        y[rng.random(n) < .04, 0] = np.nan                               # some guesses almost equal to the truth: stand-in slopes
        y = np.where(np.isnan(y), x + .002, y)
        base = .9 + shared_noise(rng, glob, .08)
        odd = rng.random(n) < .03                                        # some slopes outside [0, 2]
        eta = np.stack([np.where(odd, 2.4, base), base + rng.normal(0, .02, n), base + rng.normal(0, .02, n), base + rng.normal(0, .02, n)], 1)
        ek, dk = shared_noise(rng, glob, .10 * sc), shared_noise(rng, glob, .078 * sc, 3)
        wk = ek[:, None] + rng.normal(0, .02, (n, 3))
        wu = wk - (eta[:, :1] + rng.normal(0, .01, (n, 3))) * (x[:, :1] - y[:, :1])
        zu = wk + dk - eta[:, 1:] * (x[:, 1:] - y[:, 1:])
        eu = ek - eta[:, 0] * (x[:, 0] - y[:, 0])
        opt = rng.uniform(.02, .12, n)
        tilt = np.array([1.04 if FAMS.index(f) == (mi + seed) % 5 else 1. for f in layout['fam']])   # AbsRel estimate not usable in one family
        ar = {'U': absrel_factor(eu, opt) * np.exp(rng.normal(0, .003, n)), 'K': absrel_factor(ek, opt) * np.exp(rng.normal(0, .003, n)) * tilt}
        with open(folder / f'records_{m}.jsonl', 'x') as fh:
            for f in order:
                for j, i in enumerate(k for k in range(n) if layout['fam'][k] == f):
                    row = {'sample_id': f'{f}_{j:03d}', 'domain': f, 'scene': 'made_' + layout['scene'][i], 'native_hw': list(hw[f])}
                    for c, e in (('U', eu), ('K', ek)):
                        row[f'full_{c}'] = {'abs_rel': float(ar[c][i]), 'absrel_opt': float(opt[i] * (1 if c == 'U' else 1.01)), 'log_scale': float(e[i]), 'n_scored': int(pix[i])}
                        row[f'full_{c}_focal'] = math.exp((y if c == 'U' else x)[i, 0])
                    for z, k in enumerate(ZOOMS):
                        up = 1.0 if f in ('eth3d',) + DIODE else float(k)
                        row[f'z{k}'] = {'u_upsample': up}
                        for c, v, w, e in (('U', y, wu, zu), ('K', x, wk, wk + dk)):
                            d = float(e[i, z] - w[i, z])
                            cell = {'n_pix': int(npix[i, z]), 'focal_zoom': math.exp(v[i, 1 + z]), 'focal_ratio_log': float(v[i, 1 + z] - v[i, 0]), 'delta_med': d,
                                    'delta_gm': d + .001, 'delta_S': d / 2, 'delta_Z': d / 2 + .001, 'e_full_win': float(w[i, z]), 'e_zoom': float(e[i, z]),
                                    'absrel_full_win': abs(float(w[i, z])) + .03, 'absrel_zoom': abs(float(e[i, z])) + .03}
                            if up > 1:
                                cell |= {'delta_blur_gm': .01, 'delta_blur_med': .012}
                            row[f'z{k}'][c] = cell
                    fh.write(json.dumps(row) + '\n')

    head = ['family', 'id', 'group', 'role', 'label', 'arm', 'tokens', 'regime', 'support', 'pixels', 'gt_pixels', 'native_pixels', 'rgb_protocol', 'status', 'coverage',
            'common_coverage', 'abs_rel', 'aligned_abs_rel', 'median_log_scale', 'abs_log_scale', 'delta1', 'rmse_m', 'edge_f1', 'wide_error', 'wide_order_error', 'wide_pairs',
            'aligned_rmse_m', 'aligned_delta1']
    images = [('Booster', f'Scene{i:02d}', f'scene{i:02d}', 'confirm' if i < 10 else 'final', 'measured') for i in range(24)]
    images += [('SPECTRA', f'made_{i:02d}', 'route_a' if i < 12 else 'route_b', 'final', lab) for i in range(18) for lab in ('measured', 'dense_diagnostic')]
    kind = seed % 4                                                      # 0 halved, 1 constant plus noise, 2 ten halved, 3 nothing gained

    def write(path, imgs, head, supports, missing=None):
        with open(path, 'x', newline='') as fh:
            w = csv.DictWriter(fh, head)
            w.writeheader()
            for i, (f, sid, g, role, lab) in enumerate(imgs):
                e0 = rng.normal(.15, .10)
                e1 = {0: e0 / 2, 1: e0 - .075 + rng.normal(0, .03), 2: (e0 / 2 if i < 10 else e0) + rng.normal(0, .03), 3: e0 + rng.normal(0, .03)}[kind]
                al = rng.uniform(.02, .06)
                for arm, e in (('initial', e0), ('R50', (e0 + e1) / 2), ('R158', e1)):
                    for tok in ('1728', '3600'):
                        for reg in ('U', 'K', 'K_metric'):
                            for sup in supports:
                                v = e + (0 if (tok, reg, sup) == ('1728', 'U', 'paired') else rng.normal(0, .02))
                                a = al * rng.uniform(.95, 1.05)
                                cov = float(rng.uniform(.98, 1))
                                row = dict(family=f, id=sid, group=g, role=role, label=lab, arm=arm, tokens=tok, regime=reg, support=sup, pixels=100000, gt_pixels=101000,
                                           native_pixels=100500, rgb_protocol='common_short_384', status='ok', coverage=cov, common_coverage=cov)
                                if sid == missing:
                                    row |= {'status': 'missing_reference', 'pixels': 0}
                                else:
                                    row |= dict(abs_rel=float(absrel_factor(v, a)), aligned_abs_rel=a, median_log_scale=v, abs_log_scale=abs(v), delta1=.9, rmse_m=.3, edge_f1='',
                                                wide_error=.02, wide_order_error=.01, wide_pairs=2000, aligned_rmse_m=.1, aligned_delta1=.99)
                                w.writerow({k: row.get(k, '') for k in head})
    write(folder / 'per_image.csv', images, head, ('paired', 'native'), 'made_05')
    write(folder / 'exposed_per_image.csv', [(f, f'{f.lower()}_{i}', f'{f.lower()}_group{i // 3}', 'project_exposed', lab) for f, lab in (('DSEC', 'stereo_disparity'), ('TUM', 'measured')) for i in range(9)],
          head[:26], ('paired',))
    print(f'made-up input for seed {seed} written to {folder}')
    return 0


# ---------------------------------------------------------------- tests on made-up data (SPEC 2.8 and 3.4)

def test_i():
    """y~ = x gives back e^K and Delta^K where the image's own slopes are used."""
    worst, used = 0., 0
    for s in range(20):
        t = Table(made_world(np.random.default_rng([SEED, 21, s]), .82))
        sl = t.slopes
        ok = sl['eta0'][1] & sl['etaw'][1] & sl['etak'][1]
        e, d = after_fix(t.e0['U'], t.dz['U'][:, K15], sl['eta0'][0], sl['etaw'][0], sl['etak'][0], t.x[:, 0] - t.y[:, 0], t.x[:, 1 + K15] - t.y[:, 1 + K15])
        worst = max(worst, np.abs(e - t.e0['K'])[ok].max(), np.abs(d - t.dz['K'][:, K15])[ok].max())
        used += int(ok.sum())
    return worst < 1e-9, f'(i) y~ = x gives back K: largest error {worst:.1e} on {used} of {20 * 191} images with own slopes (allowed 1e-9)'


def test_ii():
    """A(1) finds a known beta; fix B finds a known line; also with noise."""
    beta, bad = .7, []
    d = made_world(np.random.default_rng([SEED, 22]), .82)
    mu = np.array([.1 + .05 * FAMS.index(f) for f in d['fam']])[:, None]    # another level in every family: beta is the zoom slope
    d['y'] = mu + beta * (d['x'] - mu)
    t = Table(d)
    for f in FAMS:
        al, ga, b, _ = fit_fixes(t, f, t.ones())
        p = t.part[f]
        yt = t.y[p] + al[3, 0] + ga[3, 0] * t.y[p]
        if abs(b[0] - beta) > 1e-9 or abs(1 + ga[3, 0] - 1 / beta) > 1e-9 or np.abs(yt[:, 1:] - yt[:, :1] - LNK).max() > 1e-9:
            bad.append(f)
    d['y'] = .2 + beta * (d['x'] - .2)
    t = Table(d)
    line = max(max(abs(ga[4, 0] + 1 - 1 / beta), abs(al[4, 0] - (.2 - .2 / beta))) for al, ga, _, _ in (fit_fixes(t, f, t.ones()) for f in FAMS))
    got = [fit_fixes(t, 'nyu', t.ones())[2][0] for t in (Table(made_world(np.random.default_rng([SEED, 23, s]), .82)) for s in range(100))]
    noisy = abs(np.mean(got) - .82)
    return not bad and line < 1e-9 and noisy < .005, f'(ii) A(1) finds beta exactly in {5 - len(bad)} of 5 held-out families; fix B finds its line to {line:.1e}; with noise the mean of 100 sets is off by {noisy:.4f}'


def test_iv():
    """beta1 + beta2 - 2 beta3 = -b^2/V, and T = R/V - m(1-m); in draws too. Perfect shrinkage gives back tau and mu."""
    worst = 0.
    for s in range(20):
        t = Table(made_world(np.random.default_rng([SEED, 24, s]), .7))
        C = {f: draw_counts(t.S[f], 50, [SEED, 25, s, i]) for i, f in enumerate(FAMS)}
        for fams, shift in N3_RUNS.values():
            for c in (t.ones(), C):
                r = n3(t, c, fams, shift)
                m = r['beta3']
                worst = max(worst, np.abs(r['beta1'] + r['beta2'] - 2 * m + r['b'] ** 2 / r['V']).max(), np.abs(r['T'] - (r['R'] / r['V'] - m * (1 - m))).max(),
                            np.abs(r['B'] - r['b'] ** 2 / r['V']).max())
    rng = np.random.default_rng([SEED, 26])
    d = made_world(rng, .8)                                        # many photos per camera is not possible here, so average over sets
    tau, sig, mu, est = .4, .2, .3, []
    w = tau ** 2 / (tau ** 2 + sig ** 2)
    for _ in range(400):
        x = np.array(d['x'], float)
        x[:, 0] = rng.normal(mu, tau, len(x))
        d['x'], d['y'] = x, np.column_stack([mu + w * (x[:, 0] + rng.normal(0, sig, len(x)) - mu), np.array(d['y'])[:, 1:]])
        r = n3(Table(d), Table(d).ones(), FAMS, 0.)
        est.append([r[k][0] for k in ('beta1', 'beta2', 'beta3', 'T', 'B', 'tau', 'mu')])
    e = np.nanmean(est, 0)
    near = np.abs(e[:3] - w).max() < .02 and abs(e[3]) < .02 and abs(e[4]) < .02 and abs(e[5] - tau) < .02 and abs(e[6] - mu) < .02
    v = [tau ** 2 / (tau ** 2 + s ** 2) for s in (.10, .20)]       # the example of 2.7: noise 0.10 at 1x, 0.20 at 1.5x
    x0, m2 = math.log(.916), math.log(2)
    resp = (m2 + v[1] * (x0 + math.log(1.5) - m2) - m2 - v[0] * (x0 - m2)) / math.log(1.5)
    return worst < 1e-9 and near and abs(resp - 1.07) < .005, (f'(iv) identities of 2.7: largest error {worst:.1e} (allowed 1e-9); perfect shrinkage, weight {w:.2f}: means of 400 sets '
        f'beta1 {e[0]:.3f} beta2 {e[1]:.3f} beta3 {e[2]:.3f} T {e[3]:+.4f} B {e[4]:.4f} tau {e[5]:.3f} mu {e[6]:.3f}; response with growing noise {resp:.3f} (SPEC 1.07)')


def test_copy():
    """A draw must equal the same formulas on a data set in which every drawn scene is really copied (stand-ins included)."""
    worst, rng = 0., np.random.default_rng([SEED, 27])
    for s in range(12):
        d = made_world(rng, .9)
        near = rng.random(191) < .2                                # make stand-ins common
        d['y'][near, 0] = d['x'][near, 0] + .001
        d['e0']['U'][rng.random(191) < .1] += 3
        d |= {'absrel': {c: rng.uniform(.05, .2, 191) for c in 'UK'}, 'opt': rng.uniform(.02, .1, 191)}
        t = Table(d)
        C = {f: draw_counts(t.S[f], 1, [SEED, 28, s, i]) for i, f in enumerate(FAMS)}
        if min((c > 0).sum() for c in C.values()) < 1:
            continue
        pick, scene = [], []
        for f in FAMS:
            for g, m in enumerate(C[f][0]):
                for copy in range(int(m)):
                    k = [i for i in range(191) if d['fam'][i] == f and d['scene'][i] == t.names[f][g]]
                    pick += k
                    scene += [f'{g}_{copy}'] * len(k)
        cut = lambda v: {c: np.asarray(a)[pick] for c, a in v.items()} if isinstance(v, dict) else [v[i] for i in pick] if isinstance(v, list) else np.asarray(v)[pick]
        big = Table({k: cut(v) for k, v in d.items() if k != 'scene'} | {'scene': scene})
        a, b = read_fixes(t, C), read_fixes(big, big.ones())
        worst = max([worst] + [np.abs(a[k] - b[k]).max() for k in a])
        for fams, shift in N3_RUNS.values():
            a, b = n3(t, C, fams, shift), n3(big, big.ones(), fams, shift)
            worst = max([worst] + [np.nanmax(np.abs(a[k] - b[k]), initial=0.) for k in ('T', 'B', 'beta1', 'beta2', 'beta3')])
    return worst < 1e-8, f'(copy) counted draws against really copied scenes, 12 draws with many stand-ins: largest difference {worst:.1e}'


def test_iii(sets=2000, draws=500):
    """The interval routine alone: true mean 0, false 'above 0 in some family at 99%' in at most 5% of the sets."""
    scenes = [40, 28, 10, 3, 3]
    false = cover = 0
    for s in range(sets):
        rng = np.random.default_rng([SEED, 30, s])
        q, v = np.empty(5), np.empty(5)
        for i, k in enumerate(scenes):
            x = rng.standard_normal(k)
            q[i], v[i] = x.mean(), (draw_counts(k, draws, [SEED, 31, s, i]) @ x / k).var()
        lo = [interval(q[i], v[i:i + 1], [scenes[i]], 99)[0] for i in range(5)]
        false += max(lo) > 0
        lo5, hi5, _ = interval(q.mean(), v / 25, scenes, 95)
        cover += lo5 <= 0 <= hi5
    return false / sets <= .05, f'(iii) {sets} made-up normal sets: above 0 in some family at 99% in {100 * false / sets:.2f}% (allowed 5%); 95% interval of the five-family mean covers 0 in {100 * cover / sets:.1f}%'


def test_v(world='0.82', first='0', last='200'):
    """How often the owner's marks stop a right fix. Sets first..last-1; every set has its own seed, so parts add up."""
    first, last, r = int(first), int(last), float(world)
    trip = shown = shown_raw = 0
    each = dict.fromkeys(FIVE, 0)
    zoom, n3dis = [], [0, 0, 0]
    for s in range(first, last):
        t = Table(made_world(np.random.default_rng([SEED, 40, int(round(100 * r)), s]), r))
        sep = {f: draw_counts(t.S[f], 300, [SEED, 41, s, i]) for i, f in enumerate(FAMS)}
        point, var, _ = fix_draws(t, sep, None)
        m, raw = (mark_fixes(point, var, t.S, usable_absrel(t)[1], mg) for mg in (.05, 0.))
        for k in FIVE:
            each[k] += m[k]['tripped']
        trip += all(m[k]['tripped'] for k in FIVE)
        shown += all(m[k]['mark'] == 'TRIPPED, SHOWN' for k in FIVE)
        shown_raw += all(raw[k]['mark'] == 'TRIPPED, SHOWN' for k in FIVE)
        zoom.append(np.mean([(t.weights(f, np.ones((1, t.S[f]))) @ np.abs(t.dz['U'][t.part[f], K15]))[0] for f in FAMS]))
    n = last - first
    return True, (f'(v) response {world}, sets {first} to {last - 1}: all five trip in {trip} of {n}; all five TRIPPED, SHOWN in {shown} (without the 5% of rule 9: {shown_raw}); '
                  f'each trips {each}; zoom error U {np.mean(zoom):.3f}')


def test_n3(first='0', last='40'):
    """N3 on perfect shrinkage towards this very mix (DIODE at 1321): how often each verdict comes. For information (2.7)."""
    votes = {k: 0 for k in N3_RUNS}
    joint = {}
    half = []
    for s in range(int(first), int(last)):
        rng = np.random.default_rng([SEED, 50, s])
        d = made_world(rng, .8)
        x = np.array(d['x'])
        w = np.array([FW[f] / COUNTS[f][0] for f in d['fam']])
        w /= w.sum()
        mu = w @ x[:, 0]
        V = w @ (x[:, 0] - mu) ** 2
        sig = math.sqrt(V * (1 / .82 - 1))
        glob = np.unique([a + b for a, b in zip(d['fam'], d['scene'])], return_inverse=True)[1]
        d['y'] = np.column_stack([mu + .82 * (x[:, 0] + shared_noise(rng, glob, sig) - mu), np.array(d['y'])[:, 1:]])
        t, out = Table(d), Out()
        sep = {f: draw_counts(t.S[f], 300, [SEED, 51, s, i]) for i, f in enumerate(FAMS)}
        n3_all(t, sep, sep, out, 'x')
        for r in N3_RUNS:
            T, B = out.iv(f'x.N3@{r}.T'), out.iv(f'x.N3@{r}.B')
            votes[r] += beyond(*T, above=.05) or beyond(*T, below=-.05) or beyond(*B, above=.05)
        half.append((out.iv('x.N3@1321.T')[1] - out.iv('x.N3@1321.T')[0]) / 2)
        for f in FAMS:
            out.put_iv(f'x.beta.{f}', 1., np.array([.01]), [t.S[f]], None, (95, 99))
        v = n3_verdict(out, 'x', BASE, .05)[0]
        joint[v] = joint.get(v, 0) + 1
    return True, f'(n3, information) perfect shrinkage, sets {first} to {int(last) - 1}: DISAGREE votes {votes}, joint verdicts {joint}, half width of T {np.mean(half):.3f}'


def test_e76():
    """3.4: exact cases."""
    rng = np.random.default_rng([SEED, 60])
    worst = gap = 0.
    for s in range(50):
        e0 = rng.normal(.15, .1, 24)
        v = e76_values(Pairs(range(24), e0, e0 - .075), np.concatenate([np.ones((1, 24)), draw_counts(24, 50, [SEED, 61, s])]))
        worst = max(worst, np.abs(v['P']).max(), np.abs(v['Pstar']).max())
        g = rng.integers(0, 5, 24)
        for p in (Pairs(range(24), e0, rng.normal(0, .1, 24)), Pairs(np.concatenate([np.arange(5), g[5:]]), e0, rng.normal(0, .1, 24))):
            v = e76_values(p, np.ones((1, p.S)))
            gap = max(gap, abs(v['G'] - v['O'] - v['P'])[0])
    half = np.abs(rng.normal(0, .1, 12))
    e0 = np.concatenate([half, -half])
    v = e76_values(Pairs(range(24), e0, e0 / 2), np.ones((1, 24)))
    share = v['O'][0] / v['G'][0]
    med = max(abs(weighted_median(x, c[None])[0] - np.median(np.repeat(x, c.astype(int)))) for x, c in ((rng.normal(size=9), np.maximum(rng.integers(0, 4, 9), 0).astype(float) + (np.arange(9) == 0)) for _ in range(200)))
    return worst < 1e-12 and gap < 1e-12 and abs(share) < .05 and med < 1e-15, (f'(e76) pure offset: largest |P|, |P*| {worst:.1e}; G - O - P at most {gap:.1e}; pure per-image gain, symmetric errors: O/G = {share:+.3f} '
        f'(expected -1/23); weighted median against numpy {med:.1e}')


def test_marks():
    """The words of 2.6, 2.7 and 3.3 on hand-made cases."""
    bad, five = [], np.zeros(5)
    def one(H=five, lo=-1., hi=1., Z=.05, Z95=(.03, .07), Dm=(-.02, -.01), AR=five, usable=five > 0, margin=0.):
        return mark_one(np.asarray(H, float), (np.full(5, lo), np.full(5, hi)), Z, Z95, Dm, np.asarray(AR, float), usable, margin)
    h5, low = [9, -9, -9, -9, -9], np.full(5, -9.)
    for name, got, want in (
            ('pass, clear', one(low), dict(tripped=False, clear=True, line=False)),
            ('pass, H 2 points under the mark', one([-1, -9, -9, -9, -9]), dict(tripped=False, line=True)),
            ('pass, Z not clear', one(low, Z95=(.01, .07)), dict(tripped=False, clear=False)),
            ('pass, D not clear', one(low, Dm=(-.02, .01)), dict(tripped=False, clear=False)),
            ('H trips, chance', one(h5), dict(tripped=True, shown=False, line=False)),
            ('H trips, harm shown', one(h5, lo=.001), dict(tripped=True, shown=True)),
            ('H trips, usable AbsRel disagrees', one(h5, lo=.001, usable=five == 0), dict(tripped=True, shown=False)),
            ('H trips, usable AbsRel agrees', one(h5, lo=.001, AR=five + 2, usable=five == 0), dict(tripped=True, shown=True)),
            ('H trips by 2 points', one([3, -9, -9, -9, -9], lo=.001), dict(tripped=True, shown=False, line=True)),
            ('two families trip by 2 points', one([3, 3, -9, -9, -9], lo=.001), dict(tripped=True, shown=True, line=False)),
            ('Z trips, shown', one(low, Z=.01, Z95=(.005, .015)), dict(tripped=True, shown=True)),
            ('Z trips, chance', one(low, Z=.01, Z95=(.005, .025)), dict(tripped=True, shown=False)),
            ('Z trips, flips within 5%', one(low, Z=.01, Z95=(.0002, .0198), margin=.05), dict(tripped=True, shown=False))):
        bad += [name] if any(got[k] != v for k, v in want.items()) else []
    up, no, dn = (.01, .02), (-.01, .02), (-.02, -.01)
    for g, op, ps, want in ((no, up, up, 'NO GAIN SHOWN, UNCLEAR'), (up, up, no, 'MOSTLY ONE OFFSET'), (up, up, dn, 'MOSTLY ONE OFFSET'), (up, up, up, 'BOTH'),
                            (up, dn, up, 'MOSTLY PER IMAGE'), (up, dn, no, 'UNCLEAR'), (up, no, up, 'UNCLEAR')):
        bad += [want] if e76_verdict({'G': g, 'O-P': op, 'Pstar': ps}, .05) != want else []
    for t1, t2, want in ((.2, .2, 'DISAGREE'), (.2, 0., 'UNCLEAR, hangs on the DIODE focal (E28)'), (0., 0., 'NO DISAGREEMENT SHOWN'), (-.2, .2, 'DISAGREE')):
        out = Out()
        for r, T in (('1321', t1), ('886.81', t2)):
            out.n |= {f'x.N3@{r}.{k}': v for k, v in {'T': T, 'T.lo95': T - .08, 'T.hi95': T + .08, 'B': 0., 'B.lo95': -.01, 'B.hi95': .01, 'beta3': .8, 'tau': 1., 'mu': 0.}.items()}
        bad += ['N3 ' + want] if n3_verdict(out, 'x', BASE, .05)[0] != want else []
    # Fix B under both DIODE focals: (H, D, sd of D in its draws, AbsRel change) of NYU at 1321 and at 886.81; every reason names its focal
    ok, hit, vague, denied = (-9, -.01, 1e-4, 0.), (20, .01, 1e-4, 2.), (20, .01, 1e-1, 2.), (20, .01, 1e-4, .5)
    for a, b, want, why in ((hit, hit, 'TRIPPED, SHOWN', []), (hit, ok, 'TRIPPED, NOT SHOWN', ['hangs on the DIODE focal (E28)']),
                            (vague, ok, 'TRIPPED, NOT SHOWN', ['is within chance (DIODE at 1321)', 'hangs on the DIODE focal (E28)']),
                            (hit, denied, 'TRIPPED, NOT SHOWN', ['is not confirmed by the AbsRel estimate (DIODE at 886.81)'])):
        point = {'H': np.full((5, 8), -9.), 'D': np.full((5, 8), -.01), 'AR': np.zeros((5, 8)), 'Zmean': np.full(8, .05), 'Dmean': np.full(8, -.01)}
        var = {'D': np.full((5, 5, 8), 1e-12), 'Zmean': np.full((5, 8), 1e-12), 'Dmean': np.full((5, 8), 1e-12)}
        for j, (h, d, sd, ar) in ((FIXES.index('B'), a), (FIXES.index('B@886.81'), b)):
            point['H'][0, j], point['D'][0, j], point['AR'][0, j], var['D'][0, 0, j] = h, d, ar, sd ** 2
        got = mark_fixes(point, var, {f: COUNTS[f][1] for f in FAMS}, np.ones(5, bool), .05)['B']
        bad += [f'Fix B: {want} {why}'] if (got['mark'], got['why']) != (want, why) else []
    bad += ['angle of mu'] if np.abs(np.array([angle_deg(v) for v in (-1e8, .3, 1e8)]) - [180, math.degrees(2 * math.atan(.8 / math.exp(.3))), 0]).max() > 1e-9 else []
    return not bad, f'(marks) 29 hand-made cases for the mark words, wrong: {bad or "none"}'


def test_e76w(sets='100'):
    """3.4: the marks of 3.3 in three made-up worlds, 24 scenes, 300 draws."""
    res, sets = {}, int(sets)
    for w, world in enumerate('abc'):
        c = {}
        for s in range(sets):
            rng = np.random.default_rng([SEED, 62, w, s])
            e0 = rng.normal(.15, .1, 24)
            e1 = {'a': e0 / 2, 'b': e0 - .075, 'c': np.where(np.arange(24) < 10, e0 / 2, e0)}[world] + (0 if world == 'a' else rng.normal(0, .03, 24))
            p = Pairs(range(24), e0, e1)
            q, d = e76_values(p, np.ones((1, 24))), e76_values(p, draw_counts(24, 300, [SEED, 63, w, s]))
            iv = {k: interval(q[k][0], np.array([d[k].var()]), [24], 95)[:2] for k in ('G', 'O-P', 'Pstar')}
            v = e76_verdict(iv, .05)
            c[v] = c.get(v, 0) + 1
        res[world] = dict(sorted(c.items(), key=lambda a: -a[1]))
    ok = res['a'].get('MOSTLY ONE OFFSET', 0) <= .05 * sets
    return ok, f'(e76w) verdicts in {sets} made-up sets each: (a) every error halved {res["a"]}; (b) constant plus noise {res["b"]}; (c) 10 of 24 halved {res["c"]}; ONE OFFSET in (a) allowed in 5%'


SELFTESTS = {'i': test_i, 'ii': test_ii, 'copy': test_copy, 'iii': test_iii, 'iv': test_iv, 'v': test_v, 'n3': test_n3, 'marks': test_marks, 'e76': test_e76, 'e76w': test_e76w}
QUICK = ('i', 'ii', 'copy', 'iii', 'iv', 'marks', 'e76', 'e76w')          # all but the long 2.8 (v) and the information on N3


def cmd_selftest(*argv) -> int:
    """selftest | selftest <part> [arguments], e.g. selftest v 0.82 0 50"""
    parts = [(argv[0], argv[1:])] if argv else [(k, ()) for k in QUICK]
    good = True
    for k, a in parts:
        t0 = time.time()
        ok, text = SELFTESTS[k](*a)
        good &= bool(ok)
        print(f"{'pass' if ok else 'FAIL'}  {text}  [{time.time() - t0:.1f} s]", flush=True)
    return 0 if good else 1


def main(argc: int, *argv: str) -> int:
    try:
        if argc >= 2 and argv[1] == 'selftest' and (argc == 2 or argv[2] in SELFTESTS):
            return cmd_selftest(*argv[2:])
        if argc == 4 and argv[1] == 'made':
            return cmd_made(*argv[2:])
        if argc == 5 and argv[1] == 'run':
            return do_run(*argv[2:])
    except Refuse as err:
        print(f'refused: {err}', file=sys.stderr)
        return 3
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
