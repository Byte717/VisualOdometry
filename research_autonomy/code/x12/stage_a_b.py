"""X12 Stage A, program B: E12 with N3 (SPEC.md section 2) and E76 (SPEC.md section 3).

One of two programs written apart from the same frozen rules (experiments/X12_reasoned_ideas/SPEC.md, D100).
CPU, numpy and scipy only. No model is run: every number is arithmetic on stored, exposed records.

  selftest [part]                             tests on made-up data (2.8, 3.4): exact, slow, marks, iii, e76worlds, files, v;
                                              without a part: all but v, which takes about a minute
      selftest v [first last]                 2.8 (v), sets first..last-1 of 200 in both worlds, whole blocks of 25
      selftest iii [first last]               2.8 (iii), sets first..last-1 of 2,000
      selftest files [seed ...]               made and run on these seeds, and the guard
  made <dir> <seed>                           write made-up input files in the format of the real ones
  run <E020 dir> <per_image.csv> <out.json>   all numbers, verdicts and sentences; never overwrites
  compare <stage_a_a.json> <stage_a_b.json>   rule 9: the outputs of the two programs against each other

Names of the numbers in this program: E12.<model>.<symbol>.<family>, E12.<model>.<fix>.<symbol>.<family>,
E12.<model>.N3(<run>).<symbol>, E76.<set>.<symbol>. Fixes: A(0.25), A(0.5), A(0.75), A(1), B, control; "(886.81)" after B or
control is the run with the DIODE focal at 886.81 px. Endings: .lo95 .hi95 .lo99 .hi99 .df = interval of rule 5; .plo95 .phi95
= plain percentiles, which decide nothing. The output file uses the names of program A for all of them (see shared_name) and
the same keys for verdicts and sentences.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / 'research_autonomy/experiments/X12_reasoned_ideas/SPEC.md'
SPEC_SHA = '149e840dfa7b1bae6449bc02439024b86248d9f4078c6c660c88c7c8dc0afa10'
REAL_E020 = ROOT / 'research_reset/experiments/E020_camera_consistency'
REAL_S12 = ROOT / 'research_reset/architecture_v1/s12/results/per_image.csv'
REAL_EXPOSED = ROOT / 'research_reset/architecture_v1/s12/analysis/results/exposed_per_image.csv'
SHA = {
    'records_moge2_vitl.jsonl': '6eecede44d4750888bcfec10e1e7b4d2bf9690f7bcdbda9ab77f5cace1404635',
    'records_moge2_vitb.jsonl': 'd293e1206a25d4bce127c0863a20778dd12dfc511ddc72eca3a7ce0427f72c84',
    'records_metricanything.jsonl': '4b3fb09dbb3cdb6c1778ed6a99a6fa944b6b0efb3ede18dd86a103d334a34725',
    'records_foundationgeo.jsonl': '3e7a04ef25c313d3c609ab8c04628935dabef95453ce4e53752a361bff132077',
    'per_image.csv': '86d6a34fcfb7eb4ab3cb3cda355429b26c20e584bf886159949aa17f6ed2bc54',
    'exposed_per_image.csv': 'a76be5bcd197293f500cd74d17e3ca6cbe76ad0281aa9f9f7d985e02073f72a1',
}

SEED = 20261223
DRAWS = 10_000
MODELS = {'moge2_vitl': 'MoGe-2 ViT-L', 'moge2_vitb': 'MoGe-2 ViT-B', 'metricanything': 'MetricAnything',
          'foundationgeo': 'FoundationGeo'}
BASE = 'moge2_vitl'
FAMILIES = ('nyu', 'kitti', 'eth3d', 'diode_indoor', 'diode_outdoor')
DIODE = ('diode_indoor', 'diode_outdoor')
NO_ENLARGING = ('eth3d', 'diode_indoor', 'diode_outdoor')
COUNTS = {'nyu': (40, 40), 'kitti': (40, 28), 'eth3d': (31, 10), 'diode_indoor': (40, 3), 'diode_outdoor': (40, 3)}
TRUE_F = {'nyu': 1.334, 'kitti': 1.108, 'eth3d': 0.916, 'diode_indoor': 2.065, 'diode_outdoor': 2.065}
FAMILY_WEIGHT = {'nyu': 1.0, 'kitti': 1.0, 'eth3d': 1.0, 'diode_indoor': 0.5, 'diode_outdoor': 0.5}
HELD_OUT = (('nyu',), ('kitti',), ('eth3d',), DIODE)
RESERVED = ('delivery_area', 'pipes', 'terrace')
VIEWS = ('z1.25', 'z1.5', 'z2')
ZOOM = (1.0, 1.25, 1.5, 2.0)
C15 = 2                                   # column of the 1.5x crop among the four views
DIODE_SHIFT = 0.3988                      # SPEC 2.6: x lower by 0.3988 with the DIODE focal at 886.81 px
MIN_GAP, SLOPE_RANGE = 0.005, (0.0, 2.0)
KINDS = ('eta_i0', 'eta_w_i1.5', 'eta_i1.5')
STRENGTHS = {'A(0.25)': 0.25, 'A(0.5)': 0.5, 'A(0.75)': 0.75, 'A(1)': 1.0}
FIVE = (*STRENGTHS, 'B')
RUNS = (*STRENGTHS, 'B', 'B(886.81)', 'control', 'control(886.81)')
HARM_MARK, ZOOM_MARK, LINE_POINTS, N3_MARK = 1.0, 0.02, 3.0, 0.05
N3_RUNS = ('1321', '886.81', 'no DIODE')
SLACK = 0.05                              # rule 9: a verdict must survive moving an interval end by 5% of the width
ROUNDING = 1e-12                          # an end this close to a mark does not lie beyond it
NEAR = 1e-6                               # a beta3 this close to 0 or 1 is not told from 0 or 1 by rule 9: no prior is given
SIZE_TEXT = {'E020': 'short side 384 px, FP32 on a Mac; 1,800 tokens of 14 px (MoGe-2 ViT-B, ViT-L, MetricAnything), '
                     '1,378 tokens of 16 px (FoundationGeo, same area)',
             'S12': 'short side 384 px, 1,728 or 3,600 tokens'}
# SPEC section 5: means over all 191 images with equal weight at 1.5x, three decimals (guess, zoom error U, zoom error K).
KNOWN = {'moge2_vitl': (0.335, 0.105, 0.063), 'moge2_vitb': (0.327, 0.126, 0.070),
         'metricanything': (0.361, 0.107, 0.075), 'foundationgeo': (0.290, 0.149, 0.083)}
# The two shares of 2.8 (v) that stand in the sentence of 2.6: all five fixes trip, 200 made-up sets each, measured with program A.
# The sentence can hold one pair only, so both programs print this one; this program's own counts follow and stand in its tables.
SENTENCE_SHARES = {'0.82': '100.0%', '0.70': '90.5%'}
# 2.8 (v): counts of made-up sets per block of 25 sets, (all five trip, all five TRIPPED, SHOWN), measured with
# "selftest v <first> <last>"; every later selftest of a block has to give the same counts again.
V_SETS, V_BLOCK, V_DRAWS = 200, 25, 300
V_COUNTS = {
    '0.82': [(24, 1), (24, 0), (25, 2), (24, 0), (25, 0), (25, 1), (25, 0), (25, 0)],
    '0.70': [(20, 0), (23, 0), (24, 0), (23, 0), (23, 0), (24, 0), (21, 0), (22, 0)],
}
# 3.4: verdicts in 100 made-up sets per world, measured with "selftest e76worlds".
E76_COUNTS = {
    'a': {'NO GAIN SHOWN, UNCLEAR': 0, 'MOSTLY ONE OFFSET': 0, 'BOTH': 21, 'MOSTLY PER IMAGE': 0, 'UNCLEAR': 79},
    'b': {'NO GAIN SHOWN, UNCLEAR': 3, 'MOSTLY ONE OFFSET': 95, 'BOTH': 0, 'MOSTLY PER IMAGE': 0, 'UNCLEAR': 2},
    'c': {'NO GAIN SHOWN, UNCLEAR': 33, 'MOSTLY ONE OFFSET': 30, 'BOTH': 0, 'MOSTLY PER IMAGE': 0, 'UNCLEAR': 37},
}


class Stop(Exception):
    """A rule of SPEC.md is broken: nothing is computed or written."""


# ---------------------------------------------------------------- rule 5: draws, intervals

def multiplicities(counts, n, seed=SEED):
    """How often each scene is drawn: one (n, S_h) array per family, scenes redrawn with replacement."""
    rng = np.random.default_rng(seed)
    out = []
    for S in counts:
        picks = rng.integers(0, S, (n, S)) + S * np.arange(n)[:, None]
        out.append(np.bincount(picks.ravel(), minlength=n * S).reshape(n, S).astype(float))
    return out


def spread(per_family, counts):
    """sum of u_h and the degrees of freedom of rule 5 from the draws in which one family at a time was redrawn."""
    u = np.array([np.var(q) * S / (S - 1) for q, S in zip(per_family, counts)])
    total = float(u.sum())
    if not total > 0:
        return total, math.inf
    return total, total ** 2 / float(sum(v ** 2 / (S - 1) for v, S in zip(u, counts)))


def half_width(total, df, level):
    if total == 0:
        return 0.0
    return float(student.ppf(0.5 + level / 2, df) * math.sqrt(total)) if total > 0 else math.nan


def bootstrap(stats, counts, n, seed=SEED, joint=True, chunk=1000):
    """stats(M) maps scene multiplicities (draws, all scenes) to {name: value per draw}.

    Returns {name: {value, total, df, undefined, percentile draws}}. Every fit and every fallback sits inside stats, so it is
    repeated in every draw."""
    mult = multiplicities(counts, n, seed)
    ends = np.cumsum([0, *counts])

    def many(M):
        parts = [stats(M[i:i + chunk]) for i in range(0, len(M), chunk)]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    point = stats(np.ones((1, ends[-1])))
    single = []
    for h in range(len(counts)):
        M = np.ones((n, ends[-1]))
        M[:, ends[h]:ends[h + 1]] = mult[h]
        single.append(many(M))
    together = many(np.hstack(mult)) if joint else {}
    out = {}
    for k in point:
        q = [s[k] for s in single]
        bad = int(sum(np.isnan(v).sum() for v in q))
        total, df = spread([v[~np.isnan(v)] for v in q] if bad else q, counts)
        out[k] = {'value': float(point[k][0]), 'total': total, 'df': df, 'undefined': bad, 'joint': together.get(k)}
    return out


def ends_of(entry, level=0.95, slack=0.0):
    """The interval of rule 5; slack = share of its width by which each end is moved outwards (rule 9)."""
    half = (1 + 2 * slack) * half_width(entry['total'], entry['df'], level)
    return entry['value'] - half, entry['value'] + half


def multiset_median(values, copies):
    """Plain median per draw of values taken copies[draw, i] times; an even count gives the mean of the two middle ones."""
    if len(values) == 0:
        return np.full(len(copies), math.nan)
    order = np.argsort(values, kind='stable')
    v = np.asarray(values)[order]
    c = np.cumsum(copies[:, order], axis=1)
    n = np.rint(c[:, -1]).astype(int)
    low = v[np.argmax(c > ((n - 1) // 2)[:, None] + 0.5, axis=1)]
    high = v[np.argmax(c > (n // 2)[:, None] + 0.5, axis=1)]
    return np.where(n > 0, (low + high) / 2, math.nan)


# ---------------------------------------------------------------- E12: data of one model

class Zooms:
    """Arrays of one model, images sorted by family. x: true log focal, y: guessed log focal (n, 4 views).

    e0, w, e: dicts U/K with the size error of the whole photo, of the whole photo on the 1.5x crop's pixels, of the 1.5x crop.
    delta: dict U/K with delta_med at 1.5x. absrel: None or dict U, K, o (full_U.abs_rel, full_K.abs_rel, full_U.absrel_opt).
    beta15: U.focal_ratio_log / K.focal_ratio_log at 1.5x (2.3); None = from the focals."""

    def __init__(self, family, scene, x, y, e0, w, e, delta, absrel=None, beta15=None):
        family = np.asarray(family)
        order = np.concatenate([np.flatnonzero(family == h) for h in FAMILIES])
        if len(order) != len(family):
            raise Stop('unknown family in the records')
        self.order = order
        pick = {c: np.asarray(v, float)[order] for c, v in (('x', x), ('y', y))}
        self.x, self.y = pick['x'], pick['y']
        self.e0, self.w, self.e, self.delta = ({c: np.asarray(v[c], float)[order] for c in 'UK'} for v in (e0, w, e, delta))
        self.absrel = None if absrel is None else {c: np.asarray(v, float)[order] for c, v in absrel.items()}
        family, scene = family[order], np.asarray(scene)[order]
        self.n = len(order)
        self.slices, self.counts, self.images = {}, [], {}
        self.scene = np.zeros(self.n, int)
        self.base = np.zeros(self.n)                                 # 1 / (S_h n_s)
        self.family_weight = np.array([FAMILY_WEIGHT[h] for h in family])
        start = first = 0
        for h in FAMILIES:
            stop = start + int((family == h).sum())
            names, idx, n_s = np.unique(scene[start:stop], return_inverse=True, return_counts=True)
            if len(names) < 3:
                raise Stop(f'{h}: {len(names)} scenes; rule 6 allows no verdict below 3')
            self.slices[h], self.images[h] = slice(start, stop), stop - start
            self.scene[start:stop] = first + idx
            self.base[start:stop] = 1 / (len(names) * n_s[idx])
            self.counts.append(len(names))
            start, first = stop, first + len(names)
        self.is_diode = np.isin(family, DIODE).astype(float)
        self.train = {g: np.flatnonzero(~np.isin(family, g)) for g in HELD_OUT}

        dx = self.x - self.x.mean(1, keepdims=True)
        self.beta = (dx * self.y).sum(1) / (dx * dx).sum(1)
        self.beta15 = ((self.y[:, C15] - self.y[:, 0]) / (self.x[:, C15] - self.x[:, 0]) if beta15 is None
                       else np.asarray(beta15, float)[order])
        gap0, gap1 = self.x[:, 0] - self.y[:, 0], self.x[:, C15] - self.y[:, C15]
        self.eta, self.own, self.small_gap = {}, {}, {}
        for kind, top, gap in (('eta_i0', self.e0['K'] - self.e0['U'], gap0),
                               ('eta_w_i1.5', self.w['K'] - self.w['U'], gap0),
                               ('eta_i1.5', self.e['K'] - self.e['U'], gap1)):
            wide = np.abs(gap) >= MIN_GAP
            slope = np.divide(top, gap, out=np.full(self.n, math.nan), where=wide)
            self.eta[kind], self.small_gap[kind] = slope, ~wide
            self.own[kind] = wide & (slope >= SLOPE_RANGE[0]) & (slope <= SLOPE_RANGE[1])
        self.x886 = self.x - DIODE_SHIFT * self.is_diode[:, None]
        xs, ys = (self.x, self.x886), self.y
        self.fit_columns = np.column_stack([self.beta, ys[:, 0], ys.mean(1), (ys * ys).mean(1),
                                            *(c for v in xs for c in (v.mean(1), (v * ys).mean(1)))])
        self.plain = {f'size_error_{c}': np.abs(self.e0[c]) for c in 'UK'}
        self.plain |= {f'zoom_error_{c}': np.abs(self.delta[c]) for c in 'UK'}
        self.plain |= {'beta': self.beta, 'beta_1.5': self.beta15}


def after_fix(d, s, eta, move0, move1):
    """e~_i0 and Delta~_i,1.5 of 2.2 for the images in slice s; move0, move1 = y~ - y of the whole photo and of the 1.5x crop."""
    return (d.e0['U'][s] + eta['eta_i0'] * move0,
            d.delta['U'][s] + eta['eta_i1.5'] * move1 - eta['eta_w_i1.5'] * move0)


def e12_stats(d, M, keep=None):
    """All numbers of section 2 for each row of scene multiplicities M. keep (a dict) takes fits and per-image values of row 0."""
    copies = M[:, d.scene]
    w = copies * d.base                                              # rule 4: sums to 1 inside each family
    out = {}
    names = list(d.plain)
    columns = np.column_stack([d.plain[k] for k in names])
    fam = {h: w[:, s] @ columns[s] for h, s in d.slices.items()}
    for i, k in enumerate(names):
        for h in FAMILIES:
            out[f'{k}.{h}'] = fam[h][:, i]
        out[f'{k}.mean'] = sum(fam[h][:, i] for h in FAMILIES) / len(FAMILIES)
        if k != 'beta_1.5' and not k.startswith('size'):
            out[f'{k}.DIODE+ETH3D'] = sum(fam[h][:, i] for h in NO_ENLARGING) / len(NO_ENLARGING)
    total = sum(FAMILY_WEIGHT.values())
    out['beta.weighted'] = sum(FAMILY_WEIGHT[h] * fam[h][:, names.index('beta')] for h in FAMILIES) / total

    # fixes, each family held out in turn, both DIODE families together
    before0, before1 = np.abs(d.e0['U']), np.abs(d.delta['U'])
    for group in HELD_OUT:
        tr = d.train[group]
        wt = w[:, tr] * d.family_weight[tr]
        wt /= wt.sum(1, keepdims=True)
        beta_tr, c, my, myy, *rest = (wt @ d.fit_columns[tr]).T
        fits = {}
        for name, s in STRENGTHS.items():
            g = 1 + s * (1 / beta_tr - 1)
            fits[name] = (c * (1 - g), g)
        for tag, mx, mxy in (('', rest[0], rest[1]), ('(886.81)', rest[2], rest[3])):
            g = (mxy - mx * my) / (myy - my * my)
            fits[f'B{tag}'] = (mx - g * my, g)
            fits[f'control{tag}'] = (mx - my, np.ones_like(my))
        stand_in = {}
        for kind in KINDS:
            ok = d.own[kind][tr]
            stand_in[kind] = multiset_median(d.eta[kind][tr][ok], copies[:, tr[ok]])
        if keep is not None:
            for h in group:
                keep[f'beta_tr.{h}'], keep[f'c.{h}'] = beta_tr[0], c[0]
                for kind in KINDS:
                    keep[f'stand_in.{kind}.{h}'] = stand_in[kind][0]
                for name, (a, g) in fits.items():
                    keep[f'{name}.a.{h}'], keep[f'{name}.g.{h}'] = a[0], g[0]
        for h in group:
            s = d.slices[h]
            eta = {}
            for kind in KINDS:
                own, slope = d.own[kind][s], d.eta[kind][s]
                eta[kind] = slope if own.all() else np.where(own, np.nan_to_num(slope), stand_in[kind][:, None])
            size0, zoom0 = w[:, s] @ before0[s], w[:, s] @ before1[s]
            for name, (a, g) in fits.items():
                move0 = a[:, None] + (g - 1)[:, None] * d.y[s, 0]          # y~ - y, whole photo
                move1 = a[:, None] + (g - 1)[:, None] * d.y[s, C15]        # y~ - y, 1.5x crop
                e_new, delta_new = after_fix(d, s, eta, move0, move1)
                size1 = (w[:, s] * np.abs(e_new)).sum(1)
                out[f'{name}.H.{h}'] = 100 * (size1 / size0 - 1)
                out[f'{name}.D.{h}'] = size1 - 1.01 * size0
                out[f'{name}.Z.{h}'] = zoom0 - (w[:, s] * np.abs(delta_new)).sum(1)
                if keep is not None:
                    row = keep.setdefault(name, {k: np.full(d.n, math.nan) for k in ('e', 'delta', 'y0', 'y1')})
                    row['e'][s], row['delta'][s] = e_new[0], delta_new[0]
                    row['y0'][s], row['y1'][s] = d.y[s, 0] + move0[0], d.y[s, C15] + move1[0]
    for name in RUNS:
        out[f'{name}.Z'] = sum(out[f'{name}.Z.{h}'] for h in FAMILIES) / len(FAMILIES)
        out[f'{name}.D.mean'] = sum(out[f'{name}.D.{h}'] for h in FAMILIES) / len(FAMILIES)

    # N3: unzoomed photos, four cameras with equal weight
    for run in N3_RUNS:
        x = (d.x886 if run == '886.81' else d.x)[:, 0]
        y = d.y[:, 0]
        wn = w * d.family_weight * (1 - d.is_diode if run == 'no DIODE' else 1)
        wn = wn / wn.sum(1, keepdims=True)
        mx, my = wn @ x, wn @ y
        rx, ry = x - mx[:, None], y - my[:, None]
        V, cov, var_y = (wn * rx * rx).sum(1), (wn * rx * ry).sum(1), (wn * ry * ry).sum(1)
        b, m = my - mx, cov / V
        for k, v in {'beta1': 1 - (wn @ (y - x) ** 2) / V, 'beta2': var_y / V, 'beta3': m, 'T': var_y / V - m,
                     'B': b * b / V, 'V': V, 'b': b, 'R': var_y - m * m * V, 'mean_x': mx}.items():
            out[f'N3({run}).{k}'] = v
    return out


def absrel_estimate(d, e_new):
    """Per image full_U.abs_rel x q(e~)/q(e^U), the estimate of 2.5."""
    q = lambda e: np.sqrt(d.absrel['o'] ** 2 + np.expm1(e) ** 2)  # noqa: E731
    return d.absrel['U'] * q(e_new) / q(d.e0['U'])


def family_means(d, values):
    return {h: float((d.base[s] * values[s]).sum()) for h, s in d.slices.items()}


# ---------------------------------------------------------------- E12: marks of 2.6 and 2.7

def one_run(H, Z, D_low99, Z_high95, D_mean_high95, Z_low95, absrel):
    """Marks of 2.6 for one fix under one DIODE focal. absrel: family -> change in %, None where not usable.

    2.6 names three reasons for NOT SHOWN. None fits if D_h lies above 0 but a usable AbsRel estimate is not worse: that is not
    chance, so it is said as it is."""
    small = Z < ZOOM_MARK
    trips = lambda h: any(v > HARM_MARK for v in h.values()) or small  # noqa: E731
    tripped = trips(H)
    line = any(trips({**H, h: H[h] + s}) != tripped for h in H for s in (LINE_POINTS, -LINE_POINTS))
    worse = [h for h in H if D_low99[h] > ROUNDING]
    harm = [h for h in worse if absrel[h] is None or absrel[h] > HARM_MARK]
    too_small = Z_high95 < ZOOM_MARK - ROUNDING
    reasons = []
    if tripped and not (harm or too_small):
        reasons.append('is not confirmed by the AbsRel estimate' if worse else 'is within chance')
    if tripped and line:
        reasons.append('is within the error of the straight line')
    return {'tripped': tripped, 'shown': tripped and not reasons, 'line': line, 'reasons': reasons,
            'over_mark': [h for h in H if H[h] > HARM_MARK], 'too_small_point': small, 'harm_shown': harm,
            'too_small_shown': too_small, 'clear': not tripped and Z_low95 > ZOOM_MARK + ROUNDING and D_mean_high95 <= 0,
            'absrel_worse': [h for h in H if absrel[h] is not None and absrel[h] > HARM_MARK]}


def fix_verdict(runs):
    """One verdict from the runs of a fix: one run for A, two DIODE focals for B. Every reason that applies is said."""
    trips = [r['tripped'] for r in runs]
    if not any(trips):
        word = 'PASSES THE MARKS'
    elif all(r['shown'] for r in runs):
        word = 'TRIPPED, SHOWN'
    else:
        word = 'TRIPPED, NOT SHOWN'
    focals = [f' (DIODE at {v})' for v in N3_RUNS[:2]] if len(runs) == 2 else ['']
    reasons = [why + focal for r, focal in zip(runs, focals) for why in r['reasons']]
    if any(trips) and not all(trips):
        reasons.append('hangs on the DIODE focal (E28)')
    over = {h for r in runs for h in r['over_mark']}
    return {'verdict': word, 'reasons': reasons, 'line': any(r['line'] for r in runs),
            'clear': all(r['clear'] for r in runs), 'harm_only_on_diode': bool(over) and over <= set(DIODE),
            'absrel_worse': [h for h in FAMILIES if any(h in r['absrel_worse'] for r in runs)]}


def percent(share):
    return f'{100 * share:.3g}%'


def fix_words(fixes):
    """One line with the marks of a model that is not our base."""
    out = []
    for f in FIVE:
        v = fixes[f]
        chance = f" ({'clear' if v['clear'] else 'not clear'} of chance)" if v['verdict'] == 'PASSES THE MARKS' else ''
        out.append(f"{f} {v['verdict']}{chance}" + (f", {' and '.join(v['reasons'])}" if v['reasons'] else ''))
    return '; '.join(out)


def e12_sentences(fixes, numbers):
    """Fixed sentences of 2.6 from {model: {fix: fix_verdict}}; MoGe-2 ViT-L decides."""
    base, name = fixes[BASE], MODELS[BASE]
    passing = [f for f in FIVE if base[f]['verdict'] == 'PASSES THE MARKS']
    shown = [f for f in FIVE if base[f]['verdict'] == 'TRIPPED, SHOWN']
    out = []
    if passing:
        outcome = 'At least one passes'
        for f in passing:
            v = base[f]
            text = (f"Fix {f} passes the owner's marks on stored, exposed records, best of five tries, calculated and not run; "
                    f"it is {'clear' if v['clear'] else 'not clear'} of chance.")
            if v['absrel_worse']:
                text += f" Its usable AbsRel estimate is more than 1% worse in {', '.join(v['absrel_worse'])}."
            if v['line']:
                text += ' The pass is within the error of the straight line, so it is not readable as a fact about the model.'
            out.append(text)
        if 'B' in passing:
            parts = []
            for tag in ('', '(886.81)'):
                H = ', '.join(f"{h} {numbers[f'E12.{BASE}.control{tag}.H.{h}']:+.2f}%" for h in FAMILIES)
                parts.append(f"DIODE at {'886.81' if tag else '1321'}: Z = {numbers[f'E12.{BASE}.control{tag}.Z']:.4f}, H = {H}")
            out.append(f"Control (offset only), {'; '.join(parts)}. The part the control shares is not due to the slope.")
        closes = 'Opens one question to the owner: a real run of this fix. Nothing else.'
    elif len(shown) == len(FIVE):
        outcome = 'All five tripped, all five SHOWN'
        out.append('On stored, exposed records none of the five tested straight-line corrections of the focal guess passes the '
                   f"owner's marks for {name}, and each failure is larger than chance; calculated, not run.")
        closes = ('Closes these slope fixes, focal de-shrinkage (E45, already eliminated in the file) and E18 for our base. The '
                  'rank-1 edit of the size head is not tested by this; it has lost its gate and stays unopened.')
    else:
        outcome = 'All five tripped, at least one NOT SHOWN'
        why = {}
        for f in FIVE:
            if base[f]['verdict'] == 'TRIPPED, NOT SHOWN':
                why.setdefault(' and '.join(base[f]['reasons']), []).append(f)
        parts = '; '.join(f"for {', '.join(v)} the failure {k}" for k, v in why.items())
        share = ' and '.join(f'{v} (response {r})' for r, v in SENTENCE_SHARES.items())
        out.append(f"By the owner's marks, slope fixes are stopped for {name}. F{parts[1:]}. On made-up data where such a fix is "
                   f'right by construction the marks stop all five in {share} of the sets, so this is a stop, not a proof that '
                   'slope fixes cannot work.')
        closes = ('Stops work on slope fixes, E45 and E18; the rank-1 edit stays unopened. Listed as "stopped", not as a negative '
                  'result. Only the owner reopens it.')
    lone = [f for f in FIVE if base[f]['harm_only_on_diode']]
    if lone:
        out.append(f"Harm above 1% was seen only on DIODE for {', '.join(lone)}; size errors there hang on axis or ray "
                   '(E28, mark D), so this harm is conditional.')
    if base['A(0.25)']['verdict'] != 'PASSES THE MARKS':
        out.append('Fix A(0.25) can hardly reach 0.02 for ViT-L, by arithmetic from section 5 (about 0.25 x 0.17 x 0.405 = 0.017, '
                   'times a slope near 1). Its trip is not evidence.')
    if not passing:
        for m, label in MODELS.items():
            good = [f for f in FIVE if m != BASE and fixes[m][f]['verdict'] == 'PASSES THE MARKS']
            if len(good) == 1:
                out.append(f'For {label} one fix passed ({good[0]}); that model is not our base.')
            elif good:
                out.append(f"For {label} {len(good)} fixes passed ({', '.join(good)}); that model is not our base.")
    return outcome, out, closes


def n3_run_word(T, B):
    """T, B: (low, high) of the 95% intervals."""
    apart = T[0] > N3_MARK + ROUNDING or T[1] < -N3_MARK - ROUNDING or B[0] > N3_MARK + ROUNDING
    return 'DISAGREE' if apart else 'NO DISAGREEMENT SHOWN'


def n3_verdict(words):
    if words[0] == words[1]:
        return words[0]
    return 'UNCLEAR, hangs on the DIODE focal (E28)'


def n3_prior(q):
    """tau and mu of the Gaussian prior that fits exactly, and mu as a horizontal angle at 4:3; None unless 0 < beta3 < 1."""
    m = q['beta3']
    if not NEAR < m < 1 - NEAR:
        return None
    mu = q['mean_x'] + q['b'] / (1 - m)
    return {'tau': math.sqrt(max(q['R'], 0) / (m * (1 - m))), 'mu': mu,          # 0.8 / exp(mu), also where exp(mu) leaves the range
            'mu_angle_deg': math.degrees(2 * math.atan(math.exp(min(math.log(0.8) - mu, 700))))}


def n3_sentences(label, verdict, runs, votes=N3_RUNS[:2]):
    """runs: run -> dict with T, B, their intervals, beta3 and prior. votes: the runs the verdict rests on."""
    out = []
    if verdict == 'DISAGREE':
        out.append('On these four cameras the three estimates disagree by more than their joint sampling error; '
                   f"{label}'s guess is not Bayes shrinkage towards this mix of cameras.")
        for run in votes:
            q, p = runs[run], runs[run]['prior']
            if p:
                out.append(f"With DIODE at {run}: another prior (tau = {p['tau']:.3f}, mu = {p['mu']:.3f}) would still fit.")
            else:
                out.append(f"With DIODE at {run} no Gaussian prior with fixed noise fits (beta3 = {q['beta3']:.3f}).")
    elif verdict == 'NO DISAGREEMENT SHOWN':
        text = '; '.join(f"T = {runs[r]['T']:.3f} [{runs[r]['Ti'][0]:.3f}, {runs[r]['Ti'][1]:.3f}], B = {runs[r]['B']:.3f} "
                         f"[{runs[r]['Bi'][0]:.3f}, {runs[r]['Bi'][1]:.3f}] with DIODE at {r}" for r in votes)
        out.append(f'For {label} no disagreement beyond sampling error was shown ({text}); this is not proof of shrinkage.')
    else:
        out.append('The answer changes with the DIODE focal, which E28 has to settle; N3 decides nothing.')
    return out


def above_one_sentence(h):
    text = (f'In {h} the guess follows a zoom by more than 100%. Gaussian shrinkage with the same noise at every zoom cannot do '
            'this; shrinkage whose noise changes with the zoom could.')
    return text + (' Their crops were enlarged, so blur is a second possible cause.' if h in ('nyu', 'kitti') else '')


def n3_closes(verdict, runs, above):
    """What the verdict of one model closes (last paragraphs of 2.7)."""
    out = []
    if verdict == 'DISAGREE':
        out.append('Closes "the model\'s prior is this mix of cameras" and the use of beta1 and beta2 as a Bayes weight.')
        fits = [r for r in N3_RUNS[:2] if runs[r]['prior']]
        if fits:
            out.append(f"It does not close shrinkage towards another prior (DIODE at {' and '.join(fits)}).")
        out.append('This is narrower than the owner\'s sentence ("then the explanation is wrong"): with an unknown prior any beta3 '
                   'between 0 and 1 is fitted exactly, so a disagreement rejects only shrinkage towards this mix.')
    else:
        out.append('Nothing.')
    if above:
        out.append(f"Above 1 closes only the use of one fixed beta as a Bayes weight in {', '.join(above)}.")
    return ' '.join(out)


# ---------------------------------------------------------------- E12: one model from data to verdict

def e12_model(d, n=DRAWS, seed=SEED, joint=True):
    """Numbers (flat, without the model prefix) and verdicts of one model."""
    keep = {}
    e12_stats(d, np.ones((1, sum(d.counts))), keep)
    boot = bootstrap(lambda M: e12_stats(d, M), d.counts, n, seed, joint)
    q = {k: v['value'] for k, v in boot.items()}
    num = {}
    points_only = ('.H.', 'N3(')
    for k, v in boot.items():
        num[k] = v['value']
        if v['undefined']:
            num[f'{k}.undefined_draws'] = v['undefined']
        if points_only[0] in k or (k.startswith('N3(') and k.rsplit('.', 1)[1] not in ('T', 'B')):
            continue
        levels = (0.95, 0.99) if '.D.' in k or k.startswith('beta') else (0.95,)
        num[f'{k}.df'] = v['df']
        for level in levels:
            tag = round(100 * level)
            num[f'{k}.lo{tag}'], num[f'{k}.hi{tag}'] = ends_of(v, level)
            if joint:
                tail = 50 * (1 - level)
                num[f'{k}.plo{tag}'], num[f'{k}.phi{tag}'] = np.nanpercentile(v['joint'], (tail, 100 - tail))

    for h, s in d.slices.items():
        num[f'images.{h}'] = d.images[h]
        for kind in KINDS:
            num[f'stand_ins.{kind}.{h}'] = int((~d.own[kind][s]).sum())
            num[f'stand_ins_small_gap.{kind}.{h}'] = int(d.small_gap[kind][s].sum())
    num['stand_ins.images_with_any'] = int((~(d.own[KINDS[0]] & d.own[KINDS[1]] & d.own[KINDS[2]])).sum())
    for k, v in keep.items():
        if not isinstance(v, dict) and not k.startswith('control.g') and not k.startswith('control(886.81).g'):
            num[k] = v

    # AbsRel estimate, checked first with the known-camera point (2.5)
    usable = {h: False for h in FAMILIES}
    if d.absrel is not None:
        est, true = family_means(d, absrel_estimate(d, d.e0['K'])), family_means(d, d.absrel['K'])
        start = family_means(d, d.absrel['U'])
        for h in FAMILIES:
            off = 100 * (est[h] / true[h] - 1)
            usable[h] = abs(off) <= 1
            num[f'AbsRel_check.{h}'], num[f'AbsRel_usable.{h}'] = off, usable[h]
            num[f'AbsRel_U.{h}'], num[f'AbsRel_K.{h}'] = start[h], true[h]
    runs, plain_runs = {}, {}                                        # marks after rule 9, and as computed
    for name in RUNS:
        change = {h: None for h in FAMILIES}
        if d.absrel is not None:
            new = family_means(d, absrel_estimate(d, keep[name]['e']))
            for h in FAMILIES:
                pct = 100 * (new[h] / start[h] - 1)
                num[f'{name}.AbsRel_estimate.{h}'] = pct
                change[h] = pct if usable[h] else None
        for k, new_y, col in (('photo', 'y0', 0), ('crop1.5', 'y1', C15)):
            low, high = np.minimum(d.y[:, col], d.x[:, col]), np.maximum(d.y[:, col], d.x[:, col])
            out = (keep[name][new_y] < low) | (keep[name][new_y] > high)
            for h, s in d.slices.items():
                num[f'{name}.outside_{k}.{h}'] = int(out[s].sum())
        for found, slack in ((runs, SLACK), (plain_runs, 0.0)):
            Z_low, Z_high = ends_of(boot[f'{name}.Z'], 0.95, slack)
            found[name] = one_run({h: q[f'{name}.H.{h}'] for h in FAMILIES}, q[f'{name}.Z'],
                                  {h: ends_of(boot[f'{name}.D.{h}'], 0.99, slack)[0] for h in FAMILIES}, Z_high,
                                  ends_of(boot[f'{name}.D.mean'], 0.95, slack)[1], Z_low, change)
    fixes, plain_fixes = ({f: fix_verdict([r[f], r['B(886.81)']] if f == 'B' else [r[f]]) for f in FIVE} for r in (runs, plain_runs))

    n3 = {}
    for run in N3_RUNS:
        r = {k: q[f'N3({run}).{k}'] for k in ('beta1', 'beta2', 'beta3', 'T', 'B', 'V', 'b', 'R', 'mean_x')}
        r['Ti'], r['Bi'] = ends_of(boot[f'N3({run}).T']), ends_of(boot[f'N3({run}).B'])
        r['prior'] = n3_prior(r)
        for k, v in (r['prior'] or {}).items():
            num[f'N3({run}).{k}'] = v
        n3[run] = r
    words, plain_words = ({run: n3_run_word(*(ends_of(boot[f'N3({run}).{k}'], 0.95, slack) for k in 'TB')) for run in N3_RUNS[:2]}
                          for slack in (SLACK, 0.0))
    above = [h for h in FAMILIES if ends_of(boot[f'beta.{h}'], 0.99, SLACK)[0] > 1 + ROUNDING]
    return num, {'runs': runs, 'fixes': fixes, 'plain_fixes': plain_fixes, 'n3': n3, 'n3_words': words,
                 'n3_verdict': n3_verdict(list(words.values())), 'n3_plain_verdict': n3_verdict(list(plain_words.values())),
                 'above_one': above, 'usable': usable}


# ---------------------------------------------------------------- E76

class Pairs:
    """Untouched (0) and R158 (1) errors of one family: median log errors e0, e1 and aligned AbsRel a0, a1."""

    def __init__(self, scene, e0, e1, a0=None, a1=None):
        names, self.scene, n_s = np.unique(np.asarray(scene), return_inverse=True, return_counts=True)
        self.names, self.S = names, len(names)
        self.e0, self.e1 = np.asarray(e0, float), np.asarray(e1, float)
        self.a0, self.a1 = (np.zeros_like(self.e0) if a is None else np.asarray(a, float) for a in (a0, a1))
        self.in_scene = 1 / n_s[self.scene]
        self.d = np.bincount(self.scene, (self.e1 - self.e0) * self.in_scene, self.S)       # mean move per scene


def e76_stats(p, M, other_mean=None):
    """Section 3.2 per row of scene multiplicities M (draws, S). other_mean: mean move of the second family, for the one offset."""
    copies = M[:, p.scene]
    w = copies * p.in_scene / M.sum(1, keepdims=True)
    mean = lambda v: (w * v).sum(1)  # noqa: E731
    left = M.sum(1, keepdims=True) - M
    with np.errstate(invalid='ignore', divide='ignore'):
        c = ((M @ p.d)[:, None] - M * p.d) / left                    # all copies of scene g left out
    c = np.where(left > 0, c, math.nan)
    if other_mean is not None:
        c = (c + other_mean) / 2
    a0, a1 = np.empty_like(M), np.empty_like(M)
    for g in range(p.S):
        rest = copies * (p.scene != g)
        a0[:, g], a1[:, g] = -multiset_median(p.e0, rest), -multiset_median(p.e1, rest)
    c, a0, a1 = c[:, p.scene], a0[:, p.scene], a1[:, p.scene]
    best = -multiset_median(p.e0, copies)[:, None]
    E0, E1, moved = mean(np.abs(p.e0)), mean(np.abs(p.e1)), mean(np.abs(p.e0 + c))
    out = {'size_error_0': E0, 'size_error_1': E1, 'G': E0 - E1, 'O': E0 - moved, 'P': moved - E1}
    out['O-P'] = out['O'] - out['P']
    if other_mean is None:
        out['P*'] = mean(np.abs(p.e0 + a0)) - mean(np.abs(p.e1 + a1))
        out['upper_limit'] = E0 - mean(np.abs(p.e0 + best))
        out['aligned_AbsRel_change'] = mean(p.a1) - mean(p.a0)
        out['offset_mean'], out['a0'], out['a1'] = mean(c), mean(a0), mean(a1)     # means of c_g, a0_g and a1_g over the scenes
    return out


def e76_verdict(G, OP, PS):
    """Marks of 3.3 from the 95% intervals (low, high) of G, O - P and P*."""
    if not G[0] > ROUNDING:
        return 'NO GAIN SHOWN, UNCLEAR'
    if OP[0] > ROUNDING:
        return 'BOTH' if PS[0] > ROUNDING else 'MOSTLY ONE OFFSET'
    if OP[1] < -ROUNDING and PS[0] > ROUNDING:
        return 'MOSTLY PER IMAGE'
    return 'UNCLEAR'


def e76_sentence(verdict, v, wide_PS):
    """v: numbers with their 95% intervals; wide_PS: the interval of P* after rule 9."""
    op, ps = (f"{name} = {v[k]:.4f} [{v[k + '.lo95']:.4f}, {v[k + '.hi95']:.4f}]" for name, k in (('O - P', 'O-P'), ('P*', 'P*')))
    if verdict == 'NO GAIN SHOWN, UNCLEAR':
        return ("On Booster's 24 scenes R158 has no proven gain in size error, so there is nothing to divide.",
                'E76 cannot be settled from these records. R158 may not be cited as proof of per-image learning, nor against it.')
    if verdict == 'MOSTLY ONE OFFSET':
        end = ('its errors spread more than those of the untouched model after each gets its best constant.' if wide_PS[1] < -ROUNDING
               else f'a smaller spread of the errors was not shown ({ps}), which does not mean there is none.')
        return ("On Booster one constant, R158's own mean move on the other scenes, reproduces more than half of its size gain; "
                + end, 'A plan that rests on R158 must beat MoGe-2 plus one constant first. It says nothing about the same constant '
                'on other sets.')
    if verdict == 'BOTH':
        return ("On Booster one constant reproduces more than half of R158's size gain, but its errors also spread less than any "
                'one constant can explain.', 'The same duty to beat one constant; R158 may not be called a pure offset.')
    if verdict == 'MOSTLY PER IMAGE':
        return ("Most of R158's size gain on Booster is per image, and its errors spread less than one constant can explain.",
                'Supports broader training data, weakly: one family, one seed, exposed. It opens no run by itself.')
    return ('R158 gained on Booster, but the records cannot say whether one constant or per-image change gives the larger part '
            f"({op}). Errors that spread less than any one constant can explain were "
            f"{'shown' if wide_PS[0] > ROUNDING else 'not shown'} ({ps}).", 'Nothing.')


def e76_family(p, n=DRAWS, seed=SEED, joint=True, intervals=True):
    """Numbers and, after rule 9 and as computed, the three deciding intervals of one set of pairs."""
    if not intervals:
        return {k: float(v[0]) for k, v in e76_stats(p, np.ones((1, p.S))).items()}, None, None
    boot = bootstrap(lambda M: e76_stats(p, M), [p.S], n, seed, joint, chunk=2500)
    num = {}
    for k, v in boot.items():
        num[k] = v['value']
        if v['undefined']:                                           # a draw of one scene leaves no other scene: no interval
            num[f'{k}.undefined_draws'] = v['undefined']
            continue
        num[f'{k}.lo95'], num[f'{k}.hi95'] = ends_of(v)
        num[f'{k}.df'] = v['df']
        if joint:
            num[f'{k}.plo95'], num[f'{k}.phi95'] = np.percentile(v['joint'], (2.5, 97.5))
    wide, plain = (tuple(ends_of(boot[k], 0.95, slack) for k in ('G', 'O-P', 'P*')) for slack in (SLACK, 0.0))
    if wide[0][0] > ROUNDING:
        num['share'] = num['O'] / num['G']
    return num, wide, plain


# ---------------------------------------------------------------- reading the stored records

def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def e020_failed(r):
    if r.get('full_U') is None or r.get('full_K') is None:
        return True
    return not all(finite(r[z].get(c, {}).get('delta_med')) for z in VIEWS for c in 'UK')


def read_e020(folder, real):
    """Rows of the four models in the same order, failures taken out of all four and named."""
    tables = {}
    for m in MODELS:
        rows = [json.loads(line) for line in (Path(folder) / f'records_{m}.jsonl').read_text().splitlines() if line.strip()]
        tables[m] = {r['sample_id']: r for r in rows}
        if len(tables[m]) != len(rows):
            raise Stop(f'{m}: a sample_id occurs twice')
    ids = list(tables[BASE])
    if any(set(t) != set(ids) for t in tables.values()):
        raise Stop('the four models do not hold the same images')
    seen = {}
    for i in ids:
        first = tables[BASE][i]
        if any((t[i]['domain'], t[i]['scene']) != (first['domain'], first['scene']) for t in tables.values()):
            raise Stop(f'{i}: family or scene differs between the models')
        if any(word in str(first['scene']) or word in i for word in RESERVED):
            raise Stop('a reserved ETH3D scene is in the records')
        images, scenes = seen.setdefault(first['domain'], (set(), set()))
        images.add(i), scenes.add(first['scene'])
    counts = {h: (len(a), len(b)) for h, (a, b) in seen.items()}
    if set(counts) != set(FAMILIES) or (real and counts != COUNTS):
        raise Stop(f'images and scenes per family are not those of 2.1: {counts}')
    failed = {m: [i for i in ids if e020_failed(t[i])] for m, t in tables.items()}
    out = {i for v in failed.values() for i in v}
    return {m: [t[i] for i in ids if i not in out] for m, t in tables.items()}, failed, counts


def check_rows(rows):
    """The checks of 2.2 and 2.1 on one model: names of the rows that break them."""
    bad = []
    for r in rows:
        for z, k in zip(VIEWS, ZOOM[1:]):
            step = {c: math.log(r[z][c]['focal_zoom'] / r[f'full_{c}_focal']) for c in 'UK'}
            if any(abs(step[c] - r[z][c]['focal_ratio_log']) > 1e-6 for c in 'UK') or abs(step['K'] - math.log(k)) > 0.005:
                bad.append(f"{r['sample_id']} {z}: focal of the crop")
            if r[z]['U']['n_pix'] != r[z]['K']['n_pix']:
                bad.append(f"{r['sample_id']} {z}: pixel count differs between U and K")
            for c in 'UK':
                if abs(r[z][c]['delta_med'] - (r[z][c]['e_zoom'] - r[z][c]['e_full_win'])) > 1e-5:
                    bad.append(f"{r['sample_id']} {z} {c}: delta_med is not e_zoom - e_full_win")
    return bad


def zooms_from_rows(rows):
    log = lambda c: np.log([[r[f'full_{c}_focal'], *(r[z][c]['focal_zoom'] for z in VIEWS)] for r in rows])  # noqa: E731
    both = lambda f: {c: [f(r, c) for r in rows] for c in 'UK'}  # noqa: E731
    return Zooms([r['domain'] for r in rows], [r['scene'] for r in rows], log('K'), log('U'),
                 both(lambda r, c: r[f'full_{c}']['log_scale']), both(lambda r, c: r['z1.5'][c]['e_full_win']),
                 both(lambda r, c: r['z1.5'][c]['e_zoom']), both(lambda r, c: r['z1.5'][c]['delta_med']),
                 {'U': [r['full_U']['abs_rel'] for r in rows], 'K': [r['full_K']['abs_rel'] for r in rows],
                  'o': [r['full_U']['absrel_opt'] for r in rows]},
                 [r['z1.5']['U']['focal_ratio_log'] / r['z1.5']['K']['focal_ratio_log'] for r in rows])


def read_pairs(rows, family, tokens, regime, label='measured', role=None):
    """Pairs of 3.1, the images left out (id, group, status) and the coverage per arm."""
    arms = {}
    for r in rows:
        if (r['family'], r['label'], r['support'], r['tokens'], r['regime']) == (family, label, 'paired', str(tokens), regime) \
                and r['arm'] in ('initial', 'R158') and role in (None, r['role']):
            if r['id'] in arms.setdefault(r['arm'], {}):
                raise Stop(f"{family}: {r['id']} occurs twice in arm {r['arm']}")
            arms[r['arm']][r['id']] = r
    if set(arms) != {'initial', 'R158'} or set(arms['initial']) != set(arms['R158']):
        raise Stop(f'{family}, {tokens}, {regime}: the two arms do not hold the same images')
    ids = list(arms['initial'])
    out = [(i, arms['initial'][i]['group'], arms['initial'][i]['status'] if arms['initial'][i]['status'] != 'ok'
            else arms['R158'][i]['status']) for i in ids if any(arms[a][i]['status'] != 'ok' for a in arms)]
    ids = [i for i in ids if i not in {o[0] for o in out}]
    get = lambda arm, key: [float(arms[arm][i][key]) for i in ids]  # noqa: E731
    cover = {f'{key}.{arm}.{word}': float(f(get(arm, key))) for arm in ('initial', 'R158')
             for key in ('coverage', 'common_coverage') for word, f in (('mean', np.mean), ('min', np.min))}
    pairs = Pairs([arms['initial'][i]['group'] for i in ids], get('initial', 'median_log_scale'), get('R158', 'median_log_scale'),
                  get('initial', 'aligned_abs_rel'), get('R158', 'aligned_abs_rel'))
    return pairs, out, cover


# ---------------------------------------------------------------- made-up data (2.8, 3.4)

def layout(rng):
    """Family, scene and true log focal of 191 made-up images: every scene gets one image, the rest fall at random."""
    family, scene = [], []
    for h in FAMILIES:
        n, S = COUNTS[h]
        family += [h] * n
        scene += [*range(S), *rng.integers(0, S, n - S)]
    return np.array(family), np.array(scene), np.log([TRUE_F[h] for h in family])


def shared(rng, family, scene, sd, columns=1):
    """Noise of spread sd, half of its variance common to the images of a scene."""
    keys, inverse = np.unique([f'{h}/{s}' for h, s in zip(family, scene)], return_inverse=True)
    v = sd * math.sqrt(0.5) * (rng.standard_normal((len(keys), columns))[inverse] + rng.standard_normal((len(family), columns)))
    return v[:, 0] if columns == 1 else v


def zoom_world(rng, r, mu=math.log(1.25), sd_r=0.04, sd_p=0.05, sd_q=0.02, sd_e=0.10, sd_delta=0.078, sd_eta=0.08, eta=0.9):
    """The made-up records of 2.8 (v): guess = Bayes shrinkage of response r, sizes and crop changes with mean 0 under K."""
    family, scene, x0 = layout(rng)
    n, k = len(family), np.log(ZOOM)
    x = x0[:, None] + k
    r_i = r + shared(rng, family, scene, sd_r)
    y = (mu + r * (x0 - mu) + shared(rng, family, scene, sd_p))[:, None] + r_i[:, None] * k + sd_q * rng.standard_normal((n, 4))
    eK, dK = shared(rng, family, scene, sd_e), shared(rng, family, scene, sd_delta, 3)
    slope = eta + shared(rng, family, scene, sd_eta)
    return {'family': family, 'scene': scene, 'x': x, 'y': y, 'eK': eK, 'dK': dK, 'eta': slope}


def zooms_from_world(v):
    gap = v['x'] - v['y']
    eU = v['eK'] - v['eta'] * gap[:, 0]
    cropK = v['eK'] + v['dK'][:, C15 - 1]
    cropU = cropK - v['eta'] * gap[:, C15]
    return Zooms(v['family'], v['scene'], v['x'], v['y'], {'U': eU, 'K': v['eK']}, {'U': eU, 'K': v['eK']},
                 {'U': cropU, 'K': cropK}, {'U': cropU - eU, 'K': cropK - v['eK']})


HW = {'nyu': [464, 624], 'kitti': [375, 1242], 'eth3d': [1365, 2048], 'diode_indoor': [768, 1024], 'diode_outdoor': [768, 1024]}


def made_e020(folder, seed):
    """Four record files; the kind of world depends on (seed + model number) mod 5, so five seeds show all branches."""
    rng = np.random.default_rng([seed, 1])
    family, scene, x0 = layout(rng)
    n = len(family)
    x0 = x0 + np.where(np.isin(family, ('kitti', 'eth3d')), rng.uniform(-0.003, 0.003, n), 0)
    x = x0[:, None] + np.log(ZOOM) + np.column_stack([np.zeros(n), rng.uniform(-8e-4, 8e-4, (n, 3))])
    opt = 0.02 + np.abs(shared(rng, family, scene, 0.05))
    order = rng.permutation(n)
    ids = [f'{h}_{i - int(np.argmax(family == h)):03d}' for i, h in enumerate(family)]
    for m, model in enumerate(MODELS):
        kind = (seed + m) % 5
        few = {0: {}, 1: dict(sd_r=0.02, sd_p=0.01, sd_q=0.005, sd_e=0.015, sd_delta=0.02), 2: dict(sd_e=0.03, sd_delta=0.03),
               3: dict(sd_r=0.03, sd_p=0.02, sd_q=0.01, sd_delta=0.05), 4: dict(sd_r=0.02, sd_p=0.01, sd_e=0.02, sd_delta=0.02)}[kind]
        r = (0.82, 0.60, 0.75, float(rng.uniform(0.55, 1.1)), 0.60)[kind]
        local = {h: r + (rng.normal(0, 0.12) if kind == 3 else 0) for h in FAMILIES}
        mu = math.log(1.25) if kind != 4 else float(x0.mean())
        zoom = np.array([local[h] for h in family])
        sd = {'sd_r': 0.04, 'sd_p': 0.05, 'sd_q': 0.02, 'sd_e': 0.10, 'sd_delta': 0.078} | few
        p, r_i = shared(rng, family, scene, sd['sd_p']), zoom + shared(rng, family, scene, sd['sd_r'])
        y = (mu + r * (x0 - mu) + p)[:, None] + r_i[:, None] * (x - x0[:, None]) + sd['sd_q'] * rng.standard_normal((n, 4))
        odd = rng.choice(n, 12, replace=False)
        y[odd[:6], 0] = x[odd[:6], 0] + rng.uniform(-0.004, 0.004, 6)
        y[odd[2:8], C15] = x[odd[2:8], C15] + rng.uniform(-0.004, 0.004, 6)
        eta = 0.9 + shared(rng, family, scene, 0.08)
        eta[odd[8:]] = rng.choice([-0.2, 2.4], 4)
        eta_w, eta_crop = eta + 0.02 * rng.standard_normal(n), eta[:, None] + 0.03 * rng.standard_normal((n, 3))
        eK = shared(rng, family, scene, sd['sd_e'])
        if kind == 2:                                                # the wrong focal hides a size error: fixing it does harm
            eK = eK + 0.9 * (x[:, 0] - y[:, 0])
        gap = x - y
        eU = eK - eta * gap[:, 0]
        wK = eK[:, None] + 0.03 * rng.standard_normal((n, 3))
        wU = wK - (eta_w * gap[:, 0])[:, None]
        cropK = wK + shared(rng, family, scene, sd['sd_delta'], 3)
        cropU = cropK - eta_crop * gap[:, 1:]
        tilt = np.where(family == FAMILIES[(seed + m) % 5], 1.04, 1.0)
        noise = np.exp(0.004 * rng.standard_normal(n))
        lines = []
        for i in order:
            H, W = HW[family[i]]
            row = {'sample_id': ids[i], 'domain': str(family[i]), 'scene': f'made_{scene[i]:03d}', 'native_hw': [H, W]}
            for c, e, f in (('U', eU, y), ('K', eK, x)):
                size = math.sqrt(opt[i] ** 2 + math.expm1(e[i]) ** 2)
                row[f'full_{c}'] = {'abs_rel': size * (noise[i] * tilt[i] if c == 'K' else 1.0), 'absrel_opt': float(opt[i]),
                                    'log_scale': float(e[i]), 'n_scored': 200000}
                row[f'full_{c}_focal'] = math.exp(f[i, 0])
            for j, (z, k) in enumerate(zip(VIEWS, ZOOM[1:])):
                up = max(1.0, 384 / round(H / k))
                row[z] = {'u_upsample': up}
                for c, w, e, f in (('U', wU, cropU, y), ('K', wK, cropK, x)):
                    d = float(e[i, j] - w[i, j])
                    row[z][c] = {'n_pix': int(200000 / k ** 2), 'focal_zoom': math.exp(f[i, j + 1]),
                                 'focal_ratio_log': math.log(math.exp(f[i, j + 1]) / row[f'full_{c}_focal']), 'delta_med': d,
                                 'delta_gm': d, 'delta_S': d / 2, 'delta_Z': d / 2, 'e_full_win': float(w[i, j]),
                                 'e_zoom': float(e[i, j]), 'absrel_full_win': abs(math.expm1(w[i, j])),
                                 'absrel_zoom': abs(math.expm1(e[i, j]))}
                    if up > 1.0001:
                        row[z][c] |= {'delta_blur_gm': 0.0, 'delta_blur_med': 0.0}
            lines.append(json.dumps(row))
        with open(folder / f'records_{model}.jsonl', 'x') as fh:
            fh.write('\n'.join(lines) + '\n')


def gain_world(rng, kind, n=24):
    """3.4: errors of the untouched and of the trained model. a: every error halved; b: one constant; c: 10 of 24 halved;
    d (only for made): centred errors, every one cut to a fifth."""
    e0 = 0.15 + 0.10 * rng.standard_normal(n)
    if kind == 'a':
        return e0, e0 / 2
    if kind == 'b':
        return e0, e0 - 0.075 + 0.03 * rng.standard_normal(n)
    if kind == 'c':
        return e0, np.where(rng.permutation(n) < round(n * 10 / 24), e0 / 2, e0) + 0.03 * rng.standard_normal(n)
    return e0 - 0.15, (e0 - 0.15) / 5


S12_FIELDS = ('family', 'id', 'group', 'role', 'label', 'arm', 'tokens', 'regime', 'support', 'pixels', 'gt_pixels', 'native_pixels',
              'rgb_protocol', 'status', 'coverage', 'common_coverage', 'abs_rel', 'aligned_abs_rel', 'median_log_scale',
              'abs_log_scale', 'delta1', 'rmse_m', 'edge_f1', 'wide_error', 'wide_order_error', 'wide_pairs', 'aligned_rmse_m',
              'aligned_delta1')
EXPOSED_FIELDS = ('family', 'group', 'id', 'role', 'label', 'arm', 'tokens', 'regime', 'support', 'rgb_protocol', 'status', 'pixels',
                  'native_pixels', 'gt_pixels', 'coverage', 'common_coverage', 'abs_rel', 'aligned_abs_rel', 'median_log_scale',
                  'abs_log_scale', 'delta1', 'rmse_m', 'edge_f1', 'wide_error', 'wide_order_error', 'wide_pairs')


def made_s12(folder, seed):
    """per_image.csv and exposed_per_image.csv; the kind of world is letter seed mod 4 of a, b, c, d."""
    rng = np.random.default_rng([seed, 2])
    images = [('Booster', f'made_{i:02d}', f'made_{i:02d}', 'confirm' if i < 10 else 'final', ('measured',)) for i in range(24)]
    images += [('SPECTRA', f'made_s{i:02d}', 'made_block_a' if i < 12 else 'made_block_b', 'final', ('measured', 'dense_diagnostic'))
               for i in range(18)]
    exposed = [(f, f'made_{f.lower()}{i}', f'made_{f.lower()}_{i % 3}', 'project_exposed', (label,))
               for f, label in (('TUM', 'measured'), ('DSEC', 'stereo_disparity')) for i in range(9)]
    kind = 'abcd'[seed % 4]

    def rows(images, supports, fields, missing):
        errors = {}
        for t in ('1728', '3600'):
            for regime in ('U', 'K', 'K_metric'):
                e0, e1 = gain_world(rng, kind, len(images))
                errors[t, regime] = {'initial': e0, 'R50': (e0 + e1) / 2, 'R158': e1}
        shape = np.abs(0.05 + 0.02 * rng.standard_normal(len(images)))
        out = []
        for i, (family, name, group, role, labels) in enumerate(images):
            for label in labels:
                for (t, regime), arms in errors.items():
                    for arm, e in arms.items():
                        for support in supports:
                            v = float(e[i])
                            r = dict.fromkeys(fields, '') | {
                                'family': family, 'id': name, 'group': group, 'role': role, 'label': label, 'arm': arm, 'tokens': t,
                                'regime': regime, 'support': support, 'rgb_protocol': 'common_short_384'}
                            if name == missing:
                                r |= {'status': 'missing_reference', 'pixels': 0, 'gt_pixels': 0, 'native_pixels': 0,
                                      'coverage': 0.0, 'common_coverage': 0.0}
                            else:
                                full = {'status': 'ok', 'pixels': 99000, 'gt_pixels': 100000, 'native_pixels': 99500,
                                        'coverage': 0.995, 'common_coverage': 0.99, 'abs_rel': math.hypot(shape[i], math.expm1(v)),
                                        'aligned_abs_rel': float(shape[i]) * (0.97 if arm == 'R158' else 1.0),
                                        'median_log_scale': v, 'abs_log_scale': abs(v), 'delta1': 0.9, 'rmse_m': 0.1, 'edge_f1': 0.5,
                                        'wide_error': 0.1, 'wide_order_error': 0.1, 'wide_pairs': 2000, 'aligned_rmse_m': 0.1,
                                        'aligned_delta1': 0.95}
                                r |= {k: x for k, x in full.items() if k in fields}
                            out.append(r)
        return out

    for name, table, supports, fields, missing in (('per_image.csv', images, ('paired', 'native'), S12_FIELDS, 'made_s17'),
                                                   ('exposed_per_image.csv', exposed, ('paired',), EXPOSED_FIELDS, None)):
        with open(folder / name, 'x', newline='') as fh:
            writer = csv.DictWriter(fh, fields)
            writer.writeheader()
            writer.writerows(rows(table, supports, fields, missing))


def made(folder, seed):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    made_e020(folder, seed)
    made_s12(folder, seed)


# ---------------------------------------------------------------- guard, identities

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, check=False)


def committed(path):
    """True if git's HEAD holds exactly these bytes and nothing is staged on top."""
    rel = Path(path).resolve().relative_to(ROOT).as_posix()
    blob = git('cat-file', 'blob', f'HEAD:{rel}')
    staged = git('diff', '--cached', '--name-only', 'HEAD', '--', rel)              # no look at the rest of the tree
    return blob.returncode == 0 and blob.stdout == Path(path).read_bytes() and staged.returncode == 0 and staged.stdout == b''


def exposed_path(per_image):
    """The TUM and DSEC file has no place on the command line: it is looked for beside per_image.csv, then where S12 keeps it."""
    here = Path(per_image).resolve().parent
    for p in (here / 'exposed_per_image.csv', here.parent / 'analysis/results/exposed_per_image.csv'):
        if p.exists():
            return p
    return None


def guard(e020, per_image, known=None, is_committed=committed):
    """Returns (real, {file: sha256}). Real records need committed rules and code and the frozen sha256; mixtures are refused.

    Real means: the path of the stored records, or a file with one of their sha256 anywhere."""
    known = known or SHA
    files = {f'records_{m}.jsonl': Path(e020) / f'records_{m}.jsonl' for m in MODELS} | {'per_image.csv': Path(per_image)}
    extra = exposed_path(per_image)
    if extra:
        files['exposed_per_image.csv'] = extra
    lost = [k for k, p in files.items() if not p.is_file()]
    if lost:
        raise Stop(f'missing input: {lost}')
    found = {k: sha256(p) for k, p in files.items()}
    inside = [p.resolve() for p in files.values()]
    real = bool(set(found.values()) & set(known.values())) or any(
        p == q.resolve() for p in inside for q in (*(REAL_E020 / f'records_{m}.jsonl' for m in MODELS), REAL_S12, REAL_EXPOSED))
    if real:
        wrong = [k for k in known if found.get(k) != known[k]]
        if wrong:
            raise Stop(f'sha256 not those of SPEC.md: {wrong}')
        if sha256(SPEC) != SPEC_SHA:
            raise Stop('SPEC.md is not the frozen text of D100')
        for p in (SPEC, Path(__file__)):
            if not is_committed(p):
                raise Stop(f'{p.name} is not committed, or it was changed after the commit')
    return real, found


def code_identity():
    """The digest of depthModelMax/v5/config.py::code_identity(), its own source run without importing the package (torch)."""
    path = ROOT / 'depthModelMax/v5/config.py'
    wanted = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in ('digest', 'code_identity')]
    space = {'hashlib': hashlib, 'json': json, 'Path': Path, '__file__': str(path)}
    exec(compile(ast.Module(wanted, []), str(path), 'exec'), space)
    return space['code_identity']()


def made_up_shares():
    """{world: (share of sets with all five tripped, share with all five TRIPPED, SHOWN)} from the counts stored above."""
    return {r: tuple(sum(c[i] for c in blocks) / (len(blocks) * V_BLOCK) for i in (0, 1)) for r, blocks in V_COUNTS.items()}


# ---------------------------------------------------------------- run

def e76_all(rows, exposed, n, joint=True):
    num = {}
    sets = {'Booster': (rows, 'Booster', 'measured', None)}
    sets |= {f'Booster_{role}': (rows, 'Booster', 'measured', role) for role in ('confirm', 'final')}
    sets['SPECTRA'] = (rows, 'SPECTRA', 'measured', None)
    if exposed:
        sets |= {'TUM': (exposed, 'TUM', 'measured', None), 'DSEC': (exposed, 'DSEC', 'stereo_disparity', None)}
    left_out, main_pairs = [], {}
    for tokens in (1728, 3600):
        for regime in 'UK':
            for name, (table, family, label, role) in sets.items():
                pairs, out, cover = read_pairs(table, family, tokens, regime, label, role)
                left_out += [o for o in out if o not in left_out]
                main = (name, tokens, regime) == ('Booster', 1728, 'U')
                prefix = f'E76.{name}.' if (tokens, regime) == (1728, 'U') else f'E76.{name}({tokens},{regime}).'
                values, wide, plain = e76_family(pairs, n, joint=joint, intervals=pairs.S >= 3)      # rule 6
                num |= {prefix + k: v for k, v in (values | cover).items()}
                num[f'{prefix}scenes'], num[f'{prefix}images'] = pairs.S, len(pairs.e0)
                if (tokens, regime) == (1728, 'U'):
                    main_pairs[name] = pairs
                if main:
                    verdict, as_computed = e76_verdict(*wide), e76_verdict(*plain)
                    sentence, closes = e76_sentence(verdict, values, wide[2])
    a, b = main_pairs['Booster'], main_pairs['SPECTRA']
    for name, p, q in (('Booster', a, b), ('SPECTRA', b, a)):
        v = e76_stats(p, np.ones((1, p.S)), float(q.d.mean()))
        num |= {f'E76.{name}.one_offset_for_all.{k}': float(v[k][0]) for k in ('G', 'O', 'P')}
    for k in ('G', 'O', 'P'):
        num[f'E76.mean_of_two.one_offset_for_all.{k}'] = (num[f'E76.Booster.one_offset_for_all.{k}']
                                                          + num[f'E76.SPECTRA.one_offset_for_all.{k}']) / 2
    return num, verdict, as_computed, sentence, closes, left_out


def tables(num, verdicts):
    """Plain text tables. Every column holds one protocol: raw or aligned, U or K."""
    lines = []
    cell = lambda k, f='+.4f': f"{num[k]:{f}} [{num[k + '.lo95']:{f}}, {num[k + '.hi95']:{f}}]"  # noqa: E731
    title = lambda text: lines.extend(['', text])  # noqa: E731
    title(f"E020 input: {SIZE_TEXT['E020']}. Coverage: not stored. This input holds "
          'for every E12 table. Mean over five families, 95% interval of rule 5. Raw.')
    lines.append(f"{'model':15s} {'size error U':>27s} {'size error K':>27s} {'beta (no unit)':>27s} {'zoom error 1.5x U':>27s} {'zoom error 1.5x K':>27s}")
    for m in MODELS:
        lines.append(f'{m:15s} ' + ' '.join(f"{cell(f'E12.{m}.{k}.mean', '.4f'):>27s}" for k in
                                            ('size_error_U', 'size_error_K', 'beta', 'zoom_error_U', 'zoom_error_K')))
    title('beta per family [95%] {99%}; then beta at 1.5x alone, count of images')
    for m in MODELS:
        for h in FAMILIES:
            k = f'E12.{m}.beta.{h}'
            lines.append(f"{m:15s} {h:14s} {cell(k, '.3f'):>22s} {{{num[k + '.lo99']:.3f}, {num[k + '.hi99']:.3f}}} "
                         f"{cell(f'E12.{m}.beta_1.5.{h}', '.3f'):>22s} {num[f'E12.{m}.images.{h}']}")
        lines.append(f"{m:15s} DIODE + ETH3D (no crop enlarged): beta {cell(f'E12.{m}.beta.DIODE+ETH3D', '.3f')}, zoom error U "
                     f"{cell(f'E12.{m}.zoom_error_U.DIODE+ETH3D', '.4f')}, K {cell(f'E12.{m}.zoom_error_K.DIODE+ETH3D', '.4f')}")
    title('Fixes, held-out families only, U, raw, calculated and not run. H in % (above +1 trips), Z (below 0.02 trips)')
    lines.append(f"{'model':15s} {'fix':16s} " + ' '.join(f'{h:>13s}' for h in FAMILIES) + f" {'Z':>27s} {'mean D':>27s}  verdict")
    for m in MODELS:
        for f in RUNS:
            word = verdicts.get(f'E12.{m}.{f}.mark', 'no verdict' if f.startswith('control') else 'second run of B')
            lines.append(f'{m:15s} {f:16s} ' + ' '.join(f"{num[f'E12.{m}.{f}.H.{h}']:+13.2f}" for h in FAMILIES)
                         + f" {cell(f'E12.{m}.{f}.Z'):>27s} {cell(f'E12.{m}.{f}.D.mean'):>27s}  {word}")
    title('D_h with its 99% interval (above 0: more than 1% worse), and the AbsRel estimate in % where usable')
    for m in MODELS:
        for f in RUNS:
            for h in FAMILIES:
                k = f'E12.{m}.{f}.D.{h}'
                est = f"{num[f'E12.{m}.{f}.AbsRel_estimate.{h}']:+.2f}%" if num[f'E12.{m}.AbsRel_usable.{h}'] else 'not usable'
                lines.append(f"{m:15s} {f:16s} {h:14s} {num[k]:+.4f} [{num[k + '.lo99']:+.4f}, {num[k + '.hi99']:+.4f}]  {est}")
    title('Check of the AbsRel estimate with the known-camera point: estimated / stored - 1 in % (usable up to 1)')
    for m in MODELS:
        lines.append(f'{m:15s} ' + ' '.join(f"{h} {num[f'E12.{m}.AbsRel_check.{h}']:+.2f}" for h in FAMILIES))
    title('Stand-in slopes: images per family, for eta_i0 / eta_w_i1.5 / eta_i1.5')
    for m in MODELS:
        lines.append(f'{m:15s} ' + ' '.join(f"{h} {'/'.join(str(num[f'E12.{m}.stand_ins.{k}.{h}']) for k in KINDS)}" for h in FAMILIES))
    title('Images whose corrected guess lies outside the stretch between guess and true focal, whole photo / crop at 1.5x')
    for m in MODELS:
        for f in RUNS:
            lines.append(f'{m:15s} {f:16s} ' + ' '.join(
                f"{h} {num[f'E12.{m}.{f}.outside_photo.{h}']}/{num[f'E12.{m}.{f}.outside_crop1.5.{h}']}" for h in FAMILIES))
    title('N3, unzoomed photos, four cameras with equal weight (no DIODE: described only, no vote)')
    for m in MODELS:
        for run in N3_RUNS:
            p = f'E12.{m}.N3({run}).'
            prior = (f"tau {num[p + 'tau']:.3f} mu {num[p + 'mu']:.3f} ({num[p + 'mu_angle_deg']:.1f} deg)" if p + 'tau' in num
                     else 'no prior fits')
            lines.append(f"{m:15s} {run:9s} beta1 {num[p + 'beta1']:.3f} beta2 {num[p + 'beta2']:.3f} beta3 {num[p + 'beta3']:.3f} "
                         f"T {cell(p + 'T', '+.3f')} B {cell(p + 'B', '.3f')} {prior}")
        lines.append(f"{m:15s} described only: beta3 at 1321 {num[f'E12.{m}.N3(1321).beta3']:.3f} beside the zoom beta "
                     f"{cell(f'E12.{m}.beta.weighted', '.3f')}")
    keys = [k[:-len('.scenes')] for k in num if k.startswith('E76.') and k.endswith('.scenes')]
    show = lambda k, s: cell(f'{k}.{s}') if f'{k}.{s}.lo95' in num else f"{num[f'{k}.{s}']:+.4f}"  # noqa: E731
    rows = {'raw size error, natural log': ('size_error_0', 'size_error_1', 'G', 'O', 'P', 'O-P'),
            'the one constant c, mean over the scenes': ('offset_mean',),
            'diagnosis with true depth (P*, a0 and a1 as means over the scenes, upper limit)': ('P*', 'a0', 'a1', 'upper_limit'),
            'aligned AbsRel, change R158 - untouched (shape, not size)': ('aligned_AbsRel_change',)}
    for regime, text in (('U', 'camera unknown (U)'), ('K', 'camera known (K), described only')):
        for what, symbols in rows.items():
            title(f"E76, {text}: {what}. S12 input: short side 384 px, tokens in the first column"
                  + ('. Only the row E76.Booster decides' if regime == 'U' else ''))
            for k in keys:
                if (',K)' in k) == (regime == 'K'):
                    tokens = '3,600' if '(3600,' in k else '1,728'
                    lines.append(f"{tokens} {k:27s} {num[k + '.scenes']:2d} scenes {num[k + '.images']:2d} images  "
                                 + '  '.join(f'{s} {show(k, s)}' for s in symbols))
    title('E76: coverage and common coverage, mean over images (smallest), untouched / R158')
    for k in keys:
        lines.append(f'{k:27s} ' + '; '.join(c + ' ' + ' / '.join(
            f"{num[f'{k}.{c}.{arm}.mean']:.4f} ({num[f'{k}.{c}.{arm}.min']:.4f})" for arm in ('initial', 'R158'))
            for c in ('coverage', 'common_coverage')))
    title('E76, 1,728 tokens, U, raw: share and the described-only variant')
    if 'E76.Booster.share' in num:
        lines.append(f"share O/G on Booster: {num['E76.Booster.share']:.3f}")
    for k in ('Booster', 'SPECTRA', 'mean_of_two'):
        lines.append(f"one offset for both families, described only, {'arithmetic mean of the two' if k == 'mean_of_two' else k}: "
                     + ', '.join(f"{s} {num[f'E76.{k}.one_offset_for_all.{s}']:+.4f}" for s in ('G', 'O', 'P')))
    title('Plain percentile intervals (rule 5): they decide nothing. Interval of rule 5 | percentiles')
    both = lambda k, n=95: (f"{num[k]:+.4f} [{num[f'{k}.lo{n}']:+.4f}, {num[f'{k}.hi{n}']:+.4f}] | "  # noqa: E731
                            f"[{num[f'{k}.plo{n}']:+.4f}, {num[f'{k}.phi{n}']:+.4f}]")
    if f'E12.{BASE}.B.Z.plo95' in num:
        for m in MODELS:
            for f in RUNS:
                lines.append(f"{m:15s} {f:16s} Z {both(f'E12.{m}.{f}.Z')}  mean D {both(f'E12.{m}.{f}.D.mean')}")
                lines.append(f"{'':32s} D, 99%: " + '; '.join(f"{h} {both(f'E12.{m}.{f}.D.{h}', 99)}" for h in FAMILIES))
            for run in N3_RUNS:
                lines.append(f"{m:15s} N3({run}) T {both(f'E12.{m}.N3({run}).T')}  B {both(f'E12.{m}.N3({run}).B')}")
            lines.append(f'{m:15s} beta, 99%: ' + '; '.join(f"{h} {both(f'E12.{m}.beta.{h}', 99)}" for h in FAMILIES))
        lines.append('E76.Booster     ' + '; '.join(f"{s} {both(f'E76.Booster.{s}')}" for s in ('G', 'O', 'P', 'O-P', 'P*')))
    title('Check that the files are read as before: means over all images with equal weight at 1.5x (section 5 has 0.335, 0.105, 0.063 '
          'for ViT-L)')
    for m in MODELS:
        lines.append(f"{m:15s} guess follows {num[f'E12.{m}.all_images_equal.focal_follow']:.3f} of 0.405, zoom error U "
                     f"{num[f'E12.{m}.all_images_equal.zoom_error_U']:.3f}, zoom error K "
                     f"{num[f'E12.{m}.all_images_equal.zoom_error_K']:.3f}; section 5: {KNOWN[m]}")
    title('Made-up data, not measurements of a model (2.8 v, 3.4)')
    for r, (trip, shown) in made_up_shares().items():
        lines.append(f'response {r}: all five fixes trip in {percent(trip)} of {V_SETS} sets in which the fix is right; all five '
                     f'TRIPPED, SHOWN in {percent(shown)}. In the sentence of 2.6: {SENTENCE_SHARES[r]}, from the sets of program A')
    for w, c in E76_COUNTS.items():
        lines.append(f"E76 world {w}, 100 sets: " + ', '.join(f'{k} {v}%' for k, v in c.items()))
    return lines


NOTES = [
    'All records are exposed: they can reject an idea, they can only weakly support one.',
    'All means over images, scenes and families are arithmetic.',
    'Marks and verdicts hold after moving every interval end outwards by 5% of the width (rule 9); "as computed" is without it.',
    'All numbers of the fixes are calculated from two stored points per photo (guess and true focal), no model was run.',
    'On strongly skewed made-up scene values the 95% interval of the five-family mean covered 91.6% (review); 2.8 (iii) tests '
    'normal data only.',
    'With 3 scenes the 99% factor is 9.92, so DIODE can hardly show harm alone. That is not evidence of no harm.',
    'The four models saw the same photos and are related: they are reported one by one and never counted as votes.',
    'The intervals of N3 hold for these four cameras only.',
    'E020 records store no count of true-depth pixels: coverage is "not stored".',
]


def clean(v):
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    v = float(v)
    return v if math.isfinite(v) else None


# Own names -> names of program A (patterns, applied in this order).
SHARED = ((r'\((1321|886\.81)\)', r'@\1'), (r'N3\(no DIODE\)', 'N3@noDIODE'), (r'\.(size|zoom)_error_([UK])\b', r'.\2.\1_error'),
          (r'\.beta_1\.5\.', '.beta_k1.5.'), (r'DIODE\+ETH3D', 'diode_eth3d'), ('focal_follow', 'guess_follows_k1.5'),
          (r'\.stand_in\.', '.stand_in_value.'), (r'\.stand_ins_small_gap\.', '.stand_in_gap.'), (r'\.stand_ins\.', '.stand_in.'),
          (r'\.eta_i0\.', '.eta0.'), (r'\.eta_w_i1\.5\.', '.etaw.'), (r'\.eta_i1\.5\.', '.etak.'), (r'AbsRel_check\.', 'AbsRel_check_percent.'),
          ('AbsRel_estimate', 'AbsRel_harm'), ('outside_photo', 'outside_0'), (r'outside_crop1\.5', 'outside_1.5'), ('Booster_', 'Booster.'),
          (r'\(3600,U\)', '.3600'), (r'\(1728,K\)', '.K'), (r'\(3600,K\)', '.3600.K'), (r'\.P\*', '.Pstar'), (r'size_error_([01])', r'size_error\1'),
          ('aligned_AbsRel_change', 'AbsRel_aligned_change'), (r'\.share$', '.share_O/G'), ('one_offset_for_all', 'one_offset_all'),
          (r'(coverage)\.(initial|R158)\.mean$', r'\1_\2'), (r'(coverage)\.(initial|R158)\.min$', r'\1_\2.min'), (r'\.p(lo|hi)(95|99)$', r'.pct_\1\2'))


def shared_name(k):
    for old, new in SHARED:
        k = re.sub(old, new, k)
    return k


def run(e020, per_image, out, n=DRAWS, joint=True, quiet=False):
    out = Path(out)
    if out.exists():
        raise Stop(f'{out.name} exists; nothing is overwritten')
    if not out.parent.is_dir():
        raise Stop('the folder of the output does not exist')
    real, found = guard(e020, per_image)
    if any(len(V_COUNTS.get(r, ())) * V_BLOCK != V_SETS for r in ('0.82', '0.70')) or not E76_COUNTS:
        raise Stop('the shares of 2.8 (v) or 3.4 are not filled in')
    if real:                                                         # rule 9: tests before any real value is read
        failed = [name for part in BEFORE_REAL for name, ok, _ in PARTS[part]() if not ok]
        if failed:
            raise Stop(f'tests on made-up data failed: {failed}')
    started = time.time()
    numbers, verdicts, sentences, details, off_section_5 = {}, {}, {}, {}, []
    rows, failures, counts = read_e020(e020, real)
    broken = {m: check_rows(r) for m, r in rows.items()}
    if real and any(broken.values()):
        raise Stop(f'the checks of 2.2 fail: { {m: b[:5] for m, b in broken.items()} }')
    fixes = {}
    for m in MODELS:
        d = zooms_from_rows(rows[m])
        num, res = e12_model(d, n, joint=joint)
        numbers |= {f'E12.{m}.{k}': v for k, v in num.items()}
        fixes[m] = res['fixes']
        details[m] = {'fixes': res['fixes'], 'runs': res['runs'], 'AbsRel_usable': res['usable']}
        for f, v in res['fixes'].items():
            of_run = {r: res['runs'][k] for r, k in (('1321', f), ('886.81', 'B(886.81)'))[:2 if f == 'B' else 1]}
            verdicts |= {f'E12.{m}.{f}.{k}': word for k, word in {
                'mark': v['verdict'], 'mark_as_computed': res['plain_fixes'][f]['verdict'], 'why': v['reasons'],
                'within_error_of_straight_line': v['line'], 'harm_shown': {r: x['harm_shown'] for r, x in of_run.items()},
                'too_small_shown': {r: x['too_small_shown'] for r, x in of_run.items()}, 'AbsRel_estimate_worse': v['absrel_worse'],
                **({'clear_of_chance': v['clear']} if v['verdict'] == 'PASSES THE MARKS' else {})}.items()}
        above = [above_one_sentence(h) for h in res['above_one']]
        verdicts |= {f'E12.{m}.N3': res['n3_verdict'], f'E12.{m}.N3.runs': res['n3_words'],
                     f'E12.{m}.N3_as_computed': res['n3_plain_verdict'], f'E12.{m}.above_1': res['above_one']}
        sentences[f'E12.{m}.N3'] = ' '.join([*n3_sentences(MODELS[m], res['n3_verdict'], res['n3']), *above])
        sentences[f'E12.{m}.N3.closes'] = n3_closes(res['n3_verdict'], res['n3'], res['above_one'])
        for r, word in res['n3_words'].items():                      # 2.7: stands if E28 settles this focal, nothing is computed again
            sentences[f'E12.{m}.N3.if_{r}_is_settled'] = ' '.join([*n3_sentences(MODELS[m], word, res['n3'], (r,)), *above])
        if m != BASE:
            sentences[f'E12.{m}'] = f"{MODELS[m]} (not our base, no vote): {fix_words(res['fixes'])}. Calculated, not run."
        known = [float(np.mean([r['z1.5']['U']['focal_ratio_log'] for r in rows[m]])),
                 *(float(np.mean([abs(r['z1.5'][c]['delta_med']) for r in rows[m]])) for c in 'UK')]
        for k, v, was in zip(('focal_follow', 'zoom_error_U', 'zoom_error_K'), known, KNOWN[m]):
            numbers[f'E12.{m}.all_images_equal.{k}'] = v
            if real and abs(v - was) > 0.00051:
                off_section_5.append(f'E12.{m}.all_images_equal.{k}')
    verdicts['E12.outcome'], sentences['E12'], sentences['E12.closes'] = e12_sentences(fixes, numbers)

    with open(per_image, newline='') as fh:
        table = list(csv.DictReader(fh))
    extra = exposed_path(per_image)
    exposed = list(csv.DictReader(open(extra, newline=''))) if extra else None
    num, verdicts['E76'], verdicts['E76_as_computed'], sentences['E76'], sentences['E76.closes'], left_out = e76_all(table, exposed, n, joint)
    numbers |= num
    if real and (numbers['E76.Booster.scenes'], numbers['E76.Booster.images'], numbers['E76.SPECTRA.scenes'],
                 numbers['E76.SPECTRA.images'], numbers['E76.Booster_confirm.scenes'], numbers['E76.Booster_final.scenes'],
                 numbers['E76.TUM.scenes'], numbers['E76.DSEC.scenes']) != (24, 24, 2, 17, 10, 14, 3, 3):
        raise Stop('scenes or images of S12 are not those of 3.1')
    text = [f"Input: {'the stored, exposed records of SPEC.md' if real else 'NOT the records of SPEC.md, made-up'}",
            *tables(numbers, verdicts), '', 'Failures (rule 7)',
            *(f'E020 {m}: {len(v)} of {sum(a for a, _ in counts.values())} photos failed {v}' for m, v in failures.items()),
            f'S12, left out of every set: {[" / ".join(o) for o in left_out]}']
    result = {
        'meta': {'program': Path(__file__).name, 'script_sha256': sha256(__file__), 'spec_sha256': sha256(SPEC),
                 'git_commit': git('rev-parse', 'HEAD').stdout.decode().strip(), 'code_identity': code_identity(),
                 'numpy': np.__version__, 'python': sys.version.split()[0], 'real_records': real, 'input_sha256': found,
                 'draws': n, 'seed': SEED, 'seconds': round(time.time() - started, 1), 'input_size': SIZE_TEXT,
                 'section_5_numbers_not_reproduced': off_section_5 if real else 'not compared, made-up input'},
        'counts': {'E020': {h: {'images': a, 'scenes': b} for h, (a, b) in counts.items()}, 'E020_failures': failures,
                   'E020_broken_checks': broken, 'S12_left_out': [dict(zip(('id', 'group', 'status'), o)) for o in left_out]},
        'numbers': {shared_name(k): clean(v) for k, v in numbers.items()}, 'verdicts': verdicts, 'sentences': sentences, 'details': details,
        'made_up': {'2.8v_shares_all_trip_all_shown': made_up_shares(), '3.4_verdicts_in_100_sets': E76_COUNTS},
        'notes': NOTES, 'tables': text}
    if len(result['numbers']) != len(numbers):
        raise Stop('two numbers have the same name')
    with open(out, 'x') as fh:
        json.dump(result, fh, indent=1, allow_nan=False, default=clean)
        fh.write('\n')
    if not quiet:
        print('\n'.join(text))
        for k, v in sentences.items():
            print(f"\n{k}: {v if isinstance(v, str) else ' '.join(v)}")
        print(f"\nE12: {verdicts['E12.outcome']}\nE76: {verdicts['E76']}\nwritten: {out.name}, {len(numbers)} numbers, {result['meta']['seconds']} s")
    return result


# ---------------------------------------------------------------- rule 9: the two outputs against each other

def compare(file_a, file_b):
    """Points to 1e-6 (numbers in %: 1e-4), interval ends to 5% of the width, verdicts and sentences exactly, but without the
    interval ends inside a sentence. Percentile ends and the verdicts before rule 9 decide nothing: counted only.
    Returns the report and the count of differences."""
    a, b = (json.loads(Path(f).read_text()) for f in (file_a, file_b))
    na, nb = a['numbers'], b['numbers']
    both = [k for k in na if k in nb]
    wrong, points, ends, loose = [], [(0.0, '')], [(0.0, '')], 0
    for name, keys in (('input files', ('sha256_input', 'input_sha256')), ('SPEC.md', ('sha256_spec', 'spec_sha256')), ('draws', ('draws',))):
        if len({json.dumps(next((r['meta'][k] for k in keys if k in r['meta']), None), sort_keys=True) for r in (a, b)}) > 1:
            wrong.append(f'the two outputs do not have the same {name}')
    for k in both:
        x, y = na[k], nb[k]
        end = re.search(r'\.(pct_)?(lo|hi)(95|99)$', k)
        if any(v is None or isinstance(v, (str, bool)) for v in (x, y)):
            if x != y:
                wrong.append(f'{k}: {x} | {y}')
        elif end:
            base = k[:end.start()] + '.' + (end[1] or '')
            width = na[f'{base}hi{end[3]}'] - na[f'{base}lo{end[3]}']
            share = abs(x - y) / width if width > ROUNDING else abs(x - y)
            if end[1]:
                loose += share > SLACK
                continue
            ends.append((share, k))
            if not share <= SLACK:
                wrong.append(f'{k}: {x} | {y}, {100 * share:.1f}% of the width')
        elif not k.endswith('.df'):                                  # degrees of freedom act through the interval ends only
            gap = abs(x - y) / (100 if re.search(r'\.H\.|AbsRel_harm|percent|_deg$', k) else 1)
            points.append((gap, k))
            if not gap <= 1e-6:
                wrong.append(f'{k}: {x} | {y}')
    bare = lambda v: re.sub(r'\[[-.\d]+, [-.\d]+\]', '[..]', json.dumps(v))  # noqa: E731
    words, before, by_numbers = 0, 0, len(wrong)
    for part in ('verdicts', 'sentences'):
        for k in sorted(set(a[part]) | set(b[part])):
            x, y, words = bare(a[part].get(k)), bare(b[part].get(k)), words + 1
            if x != y and k.endswith('_as_computed'):                # the verdict before rule 9: it decides nothing
                before += 1
            elif x != y:
                wrong.append(f'{part} {k}:\n    {x}\n    {y}')
    flip = 'all numbers agree, so the words that differ are flips inside the 5% of rule 9: the weaker one is taken'
    far, wide = max(points), max(ends)
    return [f'{len(both)} numbers in both files; only in the first {len(na) - len(both)}, only in the second {len(nb) - len(both)}',
            f'{len(points) - 1} points, largest gap {far[0]:.1e} at {far[1]} (allowed 1e-6)',
            f'{len(ends) - 1} interval ends of rule 5, largest gap {100 * wide[0]:.2f}% of the width at {wide[1]} (allowed 5%)',
            f'percentile ends that differ by more than 5% (they decide nothing): {loose}',
            f'{words} verdicts and sentences; verdicts before rule 9 that differ (they decide nothing): {before}',
            f'differences: {len(wrong)}', *([flip] if wrong and not by_numbers else []), *wrong], len(wrong)


# ---------------------------------------------------------------- tests on made-up data

def near(a, b, tol=1e-9):
    return bool(np.all(np.abs(np.asarray(a, float) - np.asarray(b, float)) <= tol))


def test_exact():
    out = []
    rng = np.random.default_rng([SEED, 10])
    d = zooms_from_world(zoom_world(rng, 0.82))
    # (i) y~ = x gives back e^K and Delta^K where the image's own slopes are used
    own = d.own['eta_i0'] & d.own['eta_w_i1.5'] & d.own['eta_i1.5']
    e_new, delta_new = after_fix(d, slice(None), d.eta, d.x[:, 0] - d.y[:, 0], d.x[:, C15] - d.y[:, C15])
    out.append(('(i) y~ = x gives e^K and Delta^K to 1e-9', near(e_new[own], d.e0['K'][own]) and near(delta_new[own], d.delta['K'][own]),
                f'{int(own.sum())} of {d.n} images with own slopes'))
    # (ii) a known beta, without noise: exact; with noise: within four standard errors
    pure = zooms_from_world(zoom_world(rng, 0.7, sd_r=0, sd_p=0, sd_q=0))
    keep = {}
    e12_stats(pure, np.ones((1, sum(pure.counts))), keep)
    zoomed = keep['A(1)']['y1'] - keep['A(1)']['y0']
    out.append(('(ii) no noise: beta_tr = 0.7, A(1) has g = 1/0.7 and follows the zoom fully, control has g = 1',
                all(near([keep[f'beta_tr.{h}'], keep[f'A(1).g.{h}'], keep[f'control.g.{h}']], [0.7, 1 / 0.7, 1]) for h in FAMILIES)
                and near(zoomed, math.log(1.5)), ''))
    out.append(('(ii) no noise: B finds the line back to the true focal', near(keep['B']['y0'], pure.x[:, 0])
                and near(keep['B']['y1'], pure.x[:, C15]), ''))
    got = []
    for i in range(40):
        keep = {}
        noisy = zooms_from_world(zoom_world(np.random.default_rng([SEED, 11, i]), 0.7))
        e12_stats(noisy, np.ones((1, sum(noisy.counts))), keep)
        got.append(keep['beta_tr.nyu'])
    error = np.std(got, ddof=1) / math.sqrt(len(got))
    out.append(('(ii) noise of 2.8 (v): the mean beta_tr of 40 sets is 0.7', abs(np.mean(got) - 0.7) < 4 * error,
                f'{np.mean(got):.4f} +- {error:.4f}'))
    # (iv) identity of 2.7, points and draws, all three runs
    M = np.vstack([np.ones(sum(d.counts)), np.hstack(multiplicities(d.counts, 200))])
    s = e12_stats(d, M)
    ok = all(near(s[f'N3({r}).beta1'] + s[f'N3({r}).beta2'] - 2 * s[f'N3({r}).beta3'], -s[f'N3({r}).b'] ** 2 / s[f'N3({r}).V'])
             and near(s[f'N3({r}).T'], s[f'N3({r}).R'] / s[f'N3({r}).V'] - s[f'N3({r}).beta3'] * (1 - s[f'N3({r}).beta3']))
             for r in N3_RUNS)
    out.append(('(iv) beta1 + beta2 - 2 beta3 = -b^2/V and T = R/V - m(1-m) to 1e-9', ok, '200 draws, three runs'))
    q = {'beta3': 0.8, 'R': 0.16 * 0.8 * 0.2, 'mean_x': 0.1, 'b': 0.2 * (0.3 - 0.1)}
    p = n3_prior(q)
    out.append(('tau and mu come back (tau 0.4, mu 0.3); none for beta3 outside (0, 1)', near([p['tau'], p['mu']], [0.4, 0.3])
                and all(n3_prior({**q, 'beta3': m}) is None for m in (1.01, 1 - 1e-9, -0.1)), ''))
    far = [n3_prior({**q, 'beta3': 1 - 1e-5, 'b': b})['mu_angle_deg'] for b in (-0.2, 0.2)]
    out.append(('mu as an angle: 2 atan(0.8 / exp(mu)), and 180 or 0 degrees where beta3 is almost 1', near(
        [p['mu_angle_deg'], *far], [math.degrees(2 * math.atan(0.8 / math.exp(0.3))), 180, 0]), ''))
    # interval routine
    v = rng.normal(size=10)
    boot = bootstrap(lambda M: {'q': M @ v / 10}, [10], DRAWS)['q']
    t_half = student.ppf(0.995, 9) * v.std(ddof=1) / math.sqrt(10)
    low, high = ends_of(boot, 0.99)
    out.append(('interval, rule 9: slack 0.05 moves each end by 5% of the width', near(np.array(ends_of(boot, 0.99, 0.05)) - (low, high),
                [-0.05 * (high - low), 0.05 * (high - low)], 1e-12), ''))
    out.append(('interval, one family: the classical t interval with S - 1 degrees of freedom', near(boot['df'], 9)
                and abs((high - low) / 2 / t_half - 1) < 0.03, f'ratio of widths {(high - low) / 2 / t_half:.4f}'))
    total, df = spread([np.array([0.0, 2.0]), np.array([0.0, 4.0])], [3, 5])
    u = (1 * 3 / 2, 4 * 5 / 4)
    out.append(('interval, two families: sum of u and degrees of freedom by hand', near([total, df], [sum(u), sum(u) ** 2 / (
        u[0] ** 2 / 2 + u[1] ** 2 / 4)]), ''))
    out.append(('median: odd, even, copies, copies of none', near(multiset_median(np.array([3.0, 1.0, 2.0]), np.array(
        [[1, 1, 1], [1, 1, 0], [0, 3, 1], [1, 0, 1]])), [2, 2, 1, 2.5]) and math.isnan(multiset_median(np.array([1.0]), np.zeros((1, 1)))[0]), ''))
    # 3.4, exact cases
    e0 = 0.15 + 0.1 * rng.standard_normal(24)
    q = e76_family(Pairs(range(24), e0, e0 - 0.07), intervals=False)[0]
    out.append(('E76 pure offset: P = 0, P* = 0, O = G', near([q['P'], q['P*'], q['O'] - q['G']], 0, 1e-12), ''))
    half = np.abs(0.1 * rng.standard_normal(12))
    even = np.concatenate([half, -half])
    q = e76_family(Pairs(range(24), even, even / 2), intervals=False)[0]
    out.append(('E76 pure per-image gain, symmetric: O near 0 (exact value -G/23)', near(q['O'], -q['G'] / 23, 1e-12), f"O/G {q['O'] / q['G']:.4f}"))
    e1 = e0 / 3 + 0.05 * rng.standard_normal(24)
    s = e76_stats(Pairs(range(24), e0, e1), multiplicities([24], 500)[0])
    out.append(('E76 G = O + P to 1e-12, 500 draws', near(s['G'], s['O'] + s['P'], 1e-12), ''))
    q = e76_family(Pairs([0, 0, 1, 1, 2], e0[:5], e1[:5]), 200)[0]
    out.append(('E76 three scenes: an interval for G, none for O, P, O - P and P*, which a draw of one scene leaves undefined',
                [k for k in ('G', 'O', 'P', 'O-P', 'P*') if f'{k}.lo95' in q] == ['G'] and q['O.undefined_draws'] > 0, ''))
    return out


def slow_e12(d, m):
    """Plain loops over copied scenes, written apart from e12_stats: the same numbers for one draw m (copies of each scene)."""
    copies = {h: [] for h in FAMILIES}
    for h, s in d.slices.items():
        for g in sorted(set(d.scene[s])):
            copies[h] += [[i for i in range(s.start, s.stop) if d.scene[i] == g]] * int(m[g])
    mean = lambda f, h: statistics.fmean(statistics.fmean(f(i) for i in scene) for scene in copies[h])  # noqa: E731
    out = {f'beta.{h}': mean(lambda i: np.polyfit(d.x[i], d.y[i], 1)[0], h) for h in FAMILIES}
    out['zoom_error_U.mean'] = statistics.fmean(mean(lambda i: abs(d.delta['U'][i]), h) for h in FAMILIES)
    gaps = [(d.e0['K'] - d.e0['U'], 0), (d.w['K'] - d.w['U'], 0), (d.e['K'] - d.e['U'], C15)]

    def slope(kind, i):
        gap = d.x[i, gaps[kind][1]] - d.y[i, gaps[kind][1]]
        value = gaps[kind][0][i] / gap if abs(gap) >= 0.005 else None
        return value if value is not None and 0 <= value <= 2 else None

    for held in FAMILIES:
        train = [h for h in FAMILIES if h != held and not (h in DIODE and held in DIODE)]
        images = [(i, (0.5 if h in DIODE else 1) / len(copies[h]) / len(scene)) for h in train for scene in copies[h] for i in scene]
        weight = sum(v for _, v in images)
        beta_tr = sum(v * np.polyfit(d.x[i], d.y[i], 1)[0] for i, v in images) / weight
        c = sum(v * d.y[i, 0] for i, v in images) / weight
        stand = [statistics.median([s for i, _ in images if (s := slope(kind, i)) is not None]) for kind in range(3)]
        lines = {name: (lambda y, s=s: c + (1 + s * (1 / beta_tr - 1)) * (y - c)) for name, s in STRENGTHS.items()}
        for tag, shift in (('', 0.0), ('(886.81)', DIODE_SHIFT)):
            rows = [(math.sqrt(v / 4), d.y[i, j], d.x[i, j] - shift * d.is_diode[i]) for i, v in images for j in range(4)]
            A = np.array([[r, r * y] for r, y, _ in rows])
            a, g = np.linalg.lstsq(A, np.array([r * x for r, _, x in rows]), rcond=None)[0]
            offset = sum(r * r * (x - y) for r, y, x in rows) / weight
            lines[f'B{tag}'] = lambda y, a=a, g=g: a + g * y
            lines[f'control{tag}'] = lambda y, o=offset: y + o
        for name, line in lines.items():
            def new(i, line=line):
                eta = [stand[k] if slope(k, i) is None else slope(k, i) for k in range(3)]
                y0, y1 = d.y[i, 0], d.y[i, C15]
                return (d.e0['U'][i] + eta[0] * (line(y0) - y0),
                        d.delta['U'][i] + eta[2] * (line(y1) - y1) - eta[1] * (line(y0) - y0))
            size0, size1 = mean(lambda i: abs(d.e0['U'][i]), held), mean(lambda i: abs(new(i)[0]), held)
            out[f'{name}.H.{held}'] = 100 * (size1 / size0 - 1)
            out[f'{name}.D.{held}'] = mean(lambda i: abs(new(i)[0]) - 1.01 * abs(d.e0['U'][i]), held)
            out[f'{name}.Z.{held}'] = mean(lambda i: abs(d.delta['U'][i]) - abs(new(i)[1]), held)
    for name in RUNS:
        out[f'{name}.Z'] = statistics.fmean(out[f'{name}.Z.{h}'] for h in FAMILIES)
        out[f'{name}.D.mean'] = statistics.fmean(out[f'{name}.D.{h}'] for h in FAMILIES)
    for run in N3_RUNS:
        use = [h for h in FAMILIES if not (run == 'no DIODE' and h in DIODE)]
        rows = [((0.5 if h in DIODE else 1) / len(copies[h]) / len(scene), d.x[i, 0] - (DIODE_SHIFT if run == '886.81' and h in DIODE else 0),
                 d.y[i, 0]) for h in use for scene in copies[h] for i in scene]
        w, x, y = np.array(rows).T
        C = np.cov(x, y, aweights=w, ddof=0)
        V, b = C[0, 0], np.average(y - x, weights=w)
        out[f'N3({run}).beta1'] = 1 - np.average((y - x) ** 2, weights=w) / V
        out[f'N3({run}).T'], out[f'N3({run}).B'] = C[1, 1] / V - C[0, 1] / V, b * b / V
        out[f'N3({run}).R'] = np.average((y - np.average(y, weights=w) - C[0, 1] / V * (x - np.average(x, weights=w))) ** 2, weights=w)
    return out


def slow_e76(scene, e0, e1, m):
    """Plain loops for one draw m of e76_stats, scenes as copies."""
    names = sorted(set(scene))
    images = {g: [i for i, s in enumerate(scene) if s == g] for g in names}
    drawn = [g for g, k in zip(names, m) for _ in range(int(k))]
    move = {g: statistics.fmean(e1[i] - e0[i] for i in images[g]) for g in names}
    c = {g: statistics.fmean(move[h] for h in drawn if h != g) for g in set(drawn)}
    a = [{g: -statistics.median([e[i] for h in drawn if h != g for i in images[h]]) for g in set(drawn)} for e in (e0, e1)]
    best = -statistics.median([e0[i] for h in drawn for i in images[h]])
    mean = lambda f: statistics.fmean(statistics.fmean(f(g, i) for i in images[g]) for g in drawn)  # noqa: E731
    E0, E1, moved = mean(lambda g, i: abs(e0[i])), mean(lambda g, i: abs(e1[i])), mean(lambda g, i: abs(e0[i] + c[g]))
    return {'G': E0 - E1, 'O': E0 - moved, 'P': moved - E1, 'O-P': E0 - 2 * moved + E1, 'upper_limit': E0 - mean(lambda g, i: abs(e0[i] + best)),
            'P*': mean(lambda g, i: abs(e0[i] + a[0][g])) - mean(lambda g, i: abs(e1[i] + a[1][g]))}


def test_slow():
    out = []
    rng = np.random.default_rng([SEED, 20])
    world = zoom_world(rng, 0.75)
    odd = rng.choice(191, 40, replace=False)
    world['y'][odd[:15], 0] = world['x'][odd[:15], 0] + rng.uniform(-0.004, 0.004, 15)
    world['y'][odd[10:25], C15] = world['x'][odd[10:25], C15] + 0.001
    world['eta'][odd[25:]] = np.where(np.arange(15) % 2, 2.5, -0.3)
    d = zooms_from_world(world)
    M = np.vstack([np.ones(sum(d.counts)), np.hstack(multiplicities(d.counts, 2))])
    fast = e12_stats(d, M)
    worst, count = 0.0, 0
    for row in range(len(M)):
        for k, v in slow_e12(d, M[row]).items():
            worst, count = max(worst, abs(v - fast[k][row])), count + 1
    out.append(('E12 and N3: plain loops over copied scenes give the same numbers to 1e-9', worst < 1e-9,
                f'{count} numbers, largest gap {worst:.1e}, {int((~d.own["eta_i0"]).sum())} stand-ins'))
    keep = {}
    e12_stats(d, np.ones((1, sum(d.counts))), keep)
    num, _ = e12_model(d, 20, joint=False)
    ok = True
    for name in RUNS:
        for k, new, col in (('photo', 'y0', 0), ('crop1.5', 'y1', C15)):
            for h, s in d.slices.items():
                count = sum(not min(d.y[i, col], d.x[i, col]) <= keep[name][new][i] <= max(d.y[i, col], d.x[i, col])
                            for i in range(s.start, s.stop))
                ok &= count == num[f'{name}.outside_{k}.{h}']
    out.append(('2.5: counts outside the stretch, plain loops', ok, ''))
    worst = 0.0
    scene = [*range(8), 0, 0, 3, 5, 5, 5]
    e0 = 0.1 + 0.1 * rng.standard_normal(14)
    e1 = e0 / 2 + 0.05 * rng.standard_normal(14)
    M = np.vstack([np.ones(8), multiplicities([8], 40)[0]])
    fast = e76_stats(Pairs(scene, e0, e1), M)
    for row in range(len(M)):
        worst = max(worst, *(abs(v - fast[k][row]) for k, v in slow_e76(scene, e0, e1, M[row]).items()))
    out.append(('E76: plain loops give the same numbers to 1e-12, several images per scene, 41 draws', worst < 1e-12, f'{worst:.1e}'))
    q = float(np.mean([0.02, -0.04]))
    v = e76_stats(Pairs(range(8), e0[:8], e1[:8]), np.ones((1, 8)), q)
    move = e1[:8] - e0[:8]
    hand = np.mean([abs(e0[g] + (np.mean(np.delete(move, g)) + q) / 2) for g in range(8)])
    out.append(('E76 one offset for both families, by hand', near(v['P'][0], hand - np.mean(np.abs(e1[:8])), 1e-12), ''))
    return out


def test_marks():
    out = []
    zero = dict.fromkeys(FAMILIES, 0.0)
    none = dict.fromkeys(FAMILIES)
    low = dict.fromkeys(FAMILIES, -0.01)

    def case(H=zero, Z=0.05, D=low, Zi=(0.03, 0.07), Dm=-0.001, absrel=none):
        return one_run(H, Z, D, Zi[1], Dm, Zi[0], absrel)

    far = {**zero, 'nyu': -5.0, 'kitti': -5.0, 'eth3d': -5.0, 'diode_indoor': -5.0, 'diode_outdoor': -5.0}
    bad = {**far, 'nyu': 20.0}
    hit = {**low, 'nyu': 0.01}
    r = {'pass': case(far), 'pass, line': case({**far, 'nyu': -1.0}), 'pass, chance': case(far, Zi=(0.01, 0.09)),
         'harm': case(bad, D=hit), 'harm, AbsRel says no': case(bad, D=hit, absrel={**none, 'nyu': 0.5}),
         'harm, AbsRel says yes': case(bad, D=hit, absrel={**none, 'nyu': 1.5}), 'harm, chance': case(bad),
         'harm on the line': case({**far, 'nyu': 3.9}, D=hit), 'harm twice': case({**far, 'nyu': 3.9, 'kitti': 2.0}, D=hit),
         'small': case(far, Z=0.01, Zi=(0.0, 0.019)), 'small, chance': case(far, Z=0.01, Zi=(-0.01, 0.03)),
         'edge': case({**far, 'nyu': 1.0}, Z=0.02)}
    want = {'pass': 'PASSES THE MARKS', 'pass, line': 'PASSES THE MARKS', 'pass, chance': 'PASSES THE MARKS', 'harm': 'TRIPPED, SHOWN',
            'harm, AbsRel says no': 'TRIPPED, NOT SHOWN', 'harm, AbsRel says yes': 'TRIPPED, SHOWN', 'harm, chance': 'TRIPPED, NOT SHOWN',
            'harm on the line': 'TRIPPED, NOT SHOWN', 'harm twice': 'TRIPPED, SHOWN', 'small': 'TRIPPED, SHOWN',
            'small, chance': 'TRIPPED, NOT SHOWN', 'edge': 'PASSES THE MARKS'}
    v = {k: fix_verdict([x]) for k, x in r.items()}
    wrong = [k for k in want if v[k]['verdict'] != want[k]]
    out.append(('2.6: twelve cases of one fix', not wrong, f'wrong: {wrong}' if wrong else ''))
    out.append(('2.6: straight line and chance are flagged', v['pass, line']['line'] and v['edge']['line'] and not v['pass']['line']
                and v['harm on the line']['reasons'] == ['is within the error of the straight line'] and v['pass']['clear']
                and v['harm, chance']['reasons'] == ['is within chance'] and not v['pass, chance']['clear']
                and v['harm, AbsRel says no']['reasons'] == ['is not confirmed by the AbsRel estimate'], ''))
    two = {k: fix_verdict([r[a], r[b]]) for k, (a, b) in {'pp': ('pass', 'pass'), 'ps': ('pass', 'harm'), 'ss': ('harm', 'small'),
                                                          'sc': ('harm', 'harm, chance'), 'cp': ('harm, chance', 'pass')}.items()}
    out.append(('2.6: Fix B under two DIODE focals, every reason with its focal', [two[k]['verdict'] for k in two] == ['PASSES THE MARKS',
                'TRIPPED, NOT SHOWN', 'TRIPPED, SHOWN', 'TRIPPED, NOT SHOWN', 'TRIPPED, NOT SHOWN']
                and two['ps']['reasons'] == ['hangs on the DIODE focal (E28)'] and two['sc']['reasons'] == ['is within chance (DIODE at 886.81)']
                and two['cp']['reasons'] == ['is within chance (DIODE at 1321)', 'hangs on the DIODE focal (E28)'], ''))
    lone = fix_verdict([case({**far, 'diode_indoor': 9.0})])
    out.append(('2.6: harm only on DIODE is marked', lone['harm_only_on_diode'] and not v['harm']['harm_only_on_diode'], ''))
    num = {f'E12.{BASE}.control{t}.{k}': 0.0 for t in ('', '(886.81)') for k in ('Z', *(f'H.{h}' for h in FAMILIES))}
    fixes = lambda **kw: {m: {f: v['harm'] for f in FIVE} | (kw if m == BASE else {}) for m in MODELS}  # noqa: E731
    a = e12_sentences(fixes(), num)
    b = e12_sentences(fixes(**{'A(1)': v['harm, chance'], 'B': two['ps']}), num)
    c = e12_sentences(fixes(B=v['pass'], **{'A(0.5)': v['pass, line']}), num)
    other = fixes()
    other['foundationgeo'] = {**other['foundationgeo'], 'A(1)': v['pass']}
    e = e12_sentences(other, num)
    out.append(('2.6: the outcome and its sentences', a[0] == 'All five tripped, all five SHOWN'
                and b[0] == 'All five tripped, at least one NOT SHOWN' and c[0] == 'At least one passes'
                and 'larger than chance' in a[1][0] and 'For A(1) the failure is within chance; for B the failure hangs on the DIODE' in b[1][0]
                and 'Fix A(0.5) passes' in c[1][0] and 'within the error' in c[1][0] and 'not due to the slope' in ' '.join(c[1])
                and 'For FoundationGeo one fix passed (A(1)); that model is not our base.' in e[1], ''))
    out.append(('2.7: words of a run and the two votes', [n3_run_word(*i) for i in (((0.06, 0.2), (0, 1)), ((-0.2, -0.06), (0, 1)),
                ((0.04, 0.2), (0, 0.1)), ((0, 0), (0.051, 0.2)), ((-0.2, 0.2), (0.05, 0.2)))]
                == ['DISAGREE', 'DISAGREE', 'NO DISAGREEMENT SHOWN', 'DISAGREE', 'NO DISAGREEMENT SHOWN']
                and n3_verdict(['DISAGREE', 'NO DISAGREEMENT SHOWN']).startswith('UNCLEAR') and n3_verdict(['DISAGREE'] * 2) == 'DISAGREE', ''))
    q = {'T': 0.1, 'B': 0.1, 'Ti': (0, 1), 'Bi': (0, 1), 'beta3': 0.8, 'prior': {'tau': 0.4, 'mu': 0.3}}
    text = ' '.join(n3_sentences('X', 'DISAGREE', {'1321': q, '886.81': {**q, 'beta3': 1.1, 'prior': None}}))
    out.append(('2.7: "another prior" only for beta3 between 0 and 1', 'With DIODE at 1321: another prior' in text
                and 'With DIODE at 886.81 no Gaussian prior with fixed noise fits (beta3 = 1.100)' in text, ''))
    closes = [n3_closes(w, {'1321': q, '886.81': {**q, 'prior': None}}, ab) for w, ab in (('DISAGREE', []), ('NO DISAGREEMENT SHOWN', ['nyu']))]
    out.append(('2.7: what a verdict closes', 'another prior (DIODE at 1321).' in closes[0]
                and closes[1] == 'Nothing. Above 1 closes only the use of one fixed beta as a Bayes weight in nyu.', ''))
    got = [e76_verdict(*i) for i in (((-0.01, 1), (1, 2), (1, 2)), ((0.01, 1), (0.01, 2), (-1, 2)), ((0.01, 1), (0.01, 2), (0.01, 2)),
                                     ((0.01, 1), (-2, -0.1), (0.01, 1)), ((0.01, 1), (-2, -0.1), (-0.01, 1)), ((0.01, 1), (-1, 1), (0.01, 1)))]
    out.append(('3.3: marks 1 to 5', got == ['NO GAIN SHOWN, UNCLEAR', 'MOSTLY ONE OFFSET', 'BOTH', 'MOSTLY PER IMAGE', 'UNCLEAR', 'UNCLEAR'], ''))
    n = {f'{k}{e}': 0.1 for k in ('O-P', 'P*') for e in ('', '.lo95', '.hi95')}
    ends = [e76_sentence(w, n, ps)[0] for w, ps in (('MOSTLY ONE OFFSET', (-1, 1)), ('MOSTLY ONE OFFSET', (-2, -1)), ('UNCLEAR', (1, 2)), ('UNCLEAR', (-1, 2)))]
    out.append(('3.3: the ending of ONE OFFSET hangs on P*, UNCLEAR says shown or not shown', 'does not mean there is none' in ends[0]
                and ends[1].endswith('each gets its best constant.') and 'explain were shown (P* = 0.1000 [0.1000, 0.1000])' in ends[2]
                and 'were not shown' in ends[3], ''))
    return out


def test_iii(first=0, last=2000):
    counts = [COUNTS[h][1] for h in FAMILIES]
    ends = np.cumsum([0, *counts])
    above = covered = 0
    for i in range(first, last):
        v = np.random.default_rng([SEED, 30, i]).standard_normal(ends[-1])

        def stats(M, v=v):
            q = [M[:, a:b] @ v[a:b] / (b - a) for a, b in zip(ends, ends[1:])]
            return {**dict(zip(FAMILIES, q)), 'mean': sum(q) / 5}
        boot = bootstrap(stats, counts, 500, [SEED, 31, i], joint=False)
        above += any(ends_of(boot[h], 0.99)[0] > 0 for h in FAMILIES)
        low, high = ends_of(boot['mean'])
        covered += low <= 0 <= high
    n = last - first
    return [(f'(iii) sets {first} to {last - 1}: "above 0 in some family at 99%" in at most 5%', above <= 0.05 * n,
             f'{above} of {n} = {percent(above / n)}; the 95% interval of the five-family mean covers 0 in {percent(covered / n)}')]


def test_e76worlds():
    out, names = [], ('NO GAIN SHOWN, UNCLEAR', 'MOSTLY ONE OFFSET', 'BOTH', 'MOSTLY PER IMAGE', 'UNCLEAR')
    for w, kind in enumerate('abc'):
        got, plain = dict.fromkeys(names, 0), dict.fromkeys(names, 0)
        for i in range(100):
            e0, e1 = gain_world(np.random.default_rng([SEED, 40, w, i]), kind)
            _, *ends = e76_family(Pairs(range(24), e0, e1), 300, [SEED, 41, w, i], joint=False)
            for count, v in zip((got, plain), ends):
                count[e76_verdict(*v)] += 1
        out.append((f'3.4 world {kind}: the same counts as stored in the program', got == E76_COUNTS.get(kind), f'{got}; before rule 9 {plain}'))
        if kind == 'a':
            out.append(('3.4 world a: MOSTLY ONE OFFSET in at most 5 of 100 sets', got['MOSTLY ONE OFFSET'] <= 5, ''))
    return out


def test_v(first=0, last=V_SETS):
    """2.8 (v). Whole blocks of V_BLOCK sets are compared with the counts stored in the program."""
    if first % V_BLOCK or last % V_BLOCK or not 0 <= first < last <= V_SETS:
        raise Stop(f'whole blocks of {V_BLOCK} sets, 0 to {V_SETS}')
    out = []
    for w, r in enumerate((0.82, 0.70)):
        for start in range(first, last, V_BLOCK):
            trip = shown = plain = 0
            for i in range(start, start + V_BLOCK):
                d = zooms_from_world(zoom_world(np.random.default_rng([SEED, 50, w, i]), r))
                _, res = e12_model(d, V_DRAWS, [SEED, 51, w, i], joint=False)
                words = [v['verdict'] for v in res['fixes'].values()]
                plain += all(v['verdict'] == 'TRIPPED, SHOWN' for v in res['plain_fixes'].values())
                trip += all(v != 'PASSES THE MARKS' for v in words)
                shown += all(v == 'TRIPPED, SHOWN' for v in words)
            stored = V_COUNTS.get(f'{r:.2f}', [])
            block = start // V_BLOCK
            same = block < len(stored) and tuple(stored[block]) == (trip, shown)
            out.append((f'(v) response {r:.2f}, sets {start} to {start + V_BLOCK - 1}: the same counts as stored', same,
                        f'({trip}, {shown}); shown before rule 9: {plain}'))
    return out


def test_files(seeds=(0,)):
    out = []

    def stops(f, *a, word=''):
        try:
            f(*a)
        except Stop as e:
            return word in str(e)
        return False

    with tempfile.TemporaryDirectory() as tmp:
        for seed in seeds:
            folder = Path(tmp) / str(seed)
            made(folder, seed)
            args = (folder, folder / 'per_image.csv')
            a = run(*args, folder / 'a.json', 200, quiet=True)
            b = run(*args, folder / 'b.json', 200, quiet=True)
            out.append((f'made and run, seed {seed}: twice the same numbers, words and sentences',
                        all(a[k] == b[k] for k in ('numbers', 'verdicts', 'sentences')) and not a['meta']['real_records']
                        and not any(a['counts']['E020_broken_checks'].values()), f"{len(a['numbers'])} numbers, {a['verdicts']['E12.outcome']}, {a['verdicts']['E76']}"))
            odd = [[h for h in FAMILIES if not a['numbers'][f'E12.{m}.AbsRel_usable.{h}']] for m in MODELS]
            out.append((f'seed {seed}: the AbsRel estimate fails its check only where 4% was put in', odd == [
                [FAMILIES[(seed + m) % 5]] for m in range(len(MODELS))], ''))
            out.append((f'seed {seed}: the image without reference is named', [o['id'] for o in a['counts']['S12_left_out']] == ['made_s17'], ''))
        same = compare(folder / 'a.json', folder / 'b.json')[1]
        b['numbers'][f'E12.{BASE}.B.Z'] += 2e-6
        b['numbers'][f'E12.{BASE}.A(1).Z.lo95'] -= 0.06 * (b['numbers'][f'E12.{BASE}.A(1).Z.hi95'] - b['numbers'][f'E12.{BASE}.A(1).Z.lo95'])
        b['verdicts']['E76'] = 'other'
        (folder / 'c.json').write_text(json.dumps(b, default=clean))
        out.append(('compare: nothing between two equal outputs, and a point, an interval end and a verdict that were changed',
                    (same, compare(folder / 'a.json', folder / 'c.json')[1]) == (0, 3), ''))
        b = json.loads((folder / 'b.json').read_text())
        b['verdicts']['E76_as_computed'] = 'other'
        (folder / 'd.json').write_text(json.dumps(b, default=clean))
        quiet = compare(folder / 'a.json', folder / 'd.json')
        b['verdicts']['E76'] = 'other'
        (folder / 'e.json').write_text(json.dumps(b, default=clean))
        flips = compare(folder / 'a.json', folder / 'e.json')
        out.append(('compare: a verdict before rule 9 decides nothing; words alone are named a flip inside the 5%',
                    quiet[1] == 0 and flips[1] == 1 and any('the weaker one is taken' in t for t in flips[0]), ''))
        out.append(('an existing output is never overwritten', stops(run, *args, folder / 'a.json', 200, word='overwritten'), ''))
        right = {k: sha256(folder / k) for k in SHA}
        yes, no = (lambda p: True), (lambda p: False)
        out.append(('guard: files with the frozen sha256 count as real wherever they lie, and need committed rules and code',
                    guard(*args, right, yes)[0] and stops(guard, *args, right, no, word='not committed'), ''))
        out.append(('guard: one wrong sha256 stops', stops(guard, *args, {**right, 'per_image.csv': '0'}, yes, word='sha256'), ''))
        out.append(('guard: made-up records beside the real S12 file stop', stops(guard, folder, REAL_S12, None, yes, word='sha256'), ''))
        name = folder / f'records_{BASE}.jsonl'
        rows = [json.loads(line) for line in name.read_text().splitlines()]
        del rows[3]['z2']['U']['delta_med']
        name.write_text('\n'.join(map(json.dumps, rows)))
        kept, failed, _ = read_e020(folder, False)
        out.append(('a failed photo is named and leaves all four models', failed[BASE] == [rows[3]['sample_id']]
                    and all(len(r) == 190 for r in kept.values()), ''))
        for m in MODELS:
            p = folder / f'records_{m}.jsonl'
            p.write_text('\n'.join(json.dumps(json.loads(line) | ({'scene': 'pipes'} if 'eth3d_000' in line else {}))
                                   for line in p.read_text().splitlines()))
        out.append(('a reserved scene stops', stops(read_e020, folder, False, word='reserved'), ''))
    return out


PARTS = {'exact': test_exact, 'slow': test_slow, 'marks': test_marks, 'iii': test_iii, 'e76worlds': test_e76worlds, 'v': test_v,
         'files': test_files}
BEFORE_REAL = ('exact', 'slow', 'marks', 'iii', 'e76worlds')


def main(argc: int, *argv: str) -> int:
    command = argv[1] if argc > 1 else ''
    try:
        if command == 'selftest' and (argc < 3 or argv[2] in PARTS) and (argc < 4 or argv[2] == 'files' or (
                argc == 5 and argv[2] in ('iii', 'v'))):
            results = []
            for part in ([argv[2]] if argc > 2 else [p for p in PARTS if p != 'v']):
                start = time.time()
                span = [int(v) for v in argv[3:]]
                got = PARTS[part](*([span] if part == 'files' and span else span))
                for name, ok, detail in got:
                    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  | ' + detail if detail else ''}", flush=True)
                print(f'      {part}: {time.time() - start:.1f} s', flush=True)
                results += got
            bad = sum(not ok for _, ok, _ in results)
            print(f'{len(results)} checks, {bad} failed')
            if argc == 2:
                print('not run: v, about a minute; "selftest v 0 100" and "selftest v 100 200"')
            return int(bad > 0)
        if command == 'made' and argc == 4:
            made(argv[2], int(argv[3]))
            print(f'written; now: run {argv[2]} {Path(argv[2]) / "per_image.csv"} <out.json>')
            return 0
        if command == 'run' and argc == 5:
            run(*argv[2:5])
            return 0
        if command == 'compare' and argc == 4:
            lines, bad = compare(*argv[2:4])
            print('\n'.join(lines))
            return int(bad > 0)
    except Stop as e:
        print(f'STOP: {e}', file=sys.stderr)
        return 2
    print(__doc__, file=sys.stderr)
    return 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
