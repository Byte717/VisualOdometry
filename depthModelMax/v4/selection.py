"""Selection maths: composite score, regression limits, paired scene bootstrap, reliability. numpy only (no torch)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .integrity import paired_manifest

SELECTION_DOMAINS = ('nyu', 'diode_indoor', 'diode_outdoor')


def geomean(values: Sequence[float]) -> float:
    vals = [float(v) for v in values if v is not None and math.isfinite(v) and v > 0]
    if len(vals) != len(list(values)) or not vals:
        return float('inf')
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def selection_score(abs_rel: Dict[str, Optional[float]], domains: Sequence[str] = SELECTION_DOMAINS) -> float:
    """(AbsRel_nyu * AbsRel_diode_indoor * AbsRel_diode_outdoor) ** (1/3); inf if any domain is missing. Lower is better."""
    vals = [abs_rel.get(d) for d in domains]
    if any(v is None or not math.isfinite(v) or v <= 0 for v in vals):
        return float('inf')
    return geomean(vals)


def regression_check(candidate: Dict[str, Optional[float]], reference: Dict[str, Optional[float]], limit_rel: float,
                     domains: Sequence[str] = SELECTION_DOMAINS) -> Dict[str, Any]:
    """Per-domain relative change of AbsRel vs the reference; ``ok`` False if any domain regressed by more than ``limit_rel``."""
    rel, bad = {}, []
    for d in domains:
        c, r = candidate.get(d), reference.get(d)
        if c is None or r is None or not math.isfinite(c) or not math.isfinite(r) or c < 0 or r <= 0:
            bad.append(f'{d}: missing')
            continue
        rel[d] = c / r - 1
        if rel[d] > limit_rel:
            bad.append(f'{d}: {rel[d] * 100:+.1f}% (limit {limit_rel * 100:.0f}%)')
    return {'ok': not bad, 'relative_change': rel, 'violations': bad}


def scene_bootstrap(a: Dict[str, Any], b: Dict[str, Any], n: int = 1000, seed: int = 0,
                    metric: str = 'abs_rel', domains: Sequence[str] = SELECTION_DOMAINS) -> Dict[str, Any]:
    """Paired scene-level bootstrap of the relative change of the selection score, (score_a / score_b - 1).

    ``a`` / ``b``: domain -> explicit expected_ids, dataset identity and complete per-image records. Scenes are
    resampled with replacement inside each domain; each resample recomputes the per-domain means and the geometric mean.
    Returns the point estimate, a 95% interval, and P(a better than b). An interval excluding 0 separates the two."""
    rng = np.random.default_rng(seed)
    if n <= 0:
        return {'ok': False, 'why': 'bootstrap resamples must be positive'}
    prep: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for d in domains:
        check = paired_manifest(a.get(d), b.get(d), metric)
        if not check['ok']:
            return {'ok': False, 'why': f'{d}: {check["why"]}'}
        ra, rb, ids = check['a'], check['b'], check['ids']
        scenes = sorted({str(ra[i]['scene']) for i in ids})
        sidx = {s: k for k, s in enumerate(scenes)}
        sc = np.array([sidx[str(ra[i]['scene'])] for i in ids])
        prep[d] = (sc, np.array([ra[i][metric] for i in ids], float), np.array([rb[i][metric] for i in ids], float))

    def score(draw: Dict[str, np.ndarray]) -> Tuple[float, float]:
        sa, sb = [], []
        for d, (sc, va, vb) in prep.items():
            wt = draw[d][sc]
            sa.append((va * wt).sum() / wt.sum())
            sb.append((vb * wt).sum() / wt.sum())
        return geomean(sa), geomean(sb)

    base = score({d: np.ones(len(np.unique(prep[d][0]))) for d in prep})
    if not all(math.isfinite(x) and x > 0 for x in base):
        return {'ok': False, 'why': 'invalid bootstrap score'}
    deltas = []
    for _ in range(n):
        draw = {}
        for d, (sc, _, _) in prep.items():
            k = len(np.unique(sc))
            draw[d] = np.bincount(rng.integers(0, k, k), minlength=k).astype(float)
        a_, b_ = score(draw)
        if not all(math.isfinite(x) and x > 0 for x in (a_, b_)):
            return {'ok': False, 'why': 'invalid bootstrap resample'}
        deltas.append(a_ / b_ - 1)
    deltas = np.asarray(deltas)
    return {'ok': True, 'point': base[0] / base[1] - 1, 'ci95': [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))],
            'p_a_better': float((deltas < 0).mean()), 'resamples': n,
            'scenes': {d: int(len(np.unique(v[0]))) for d, v in prep.items()}}


def reliability(prob: np.ndarray, outcome: np.ndarray, bins: int = 10) -> Dict[str, Any]:
    """Reliability of a probability forecast: bin table and expected calibration error."""
    prob, outcome = np.asarray(prob, float).ravel(), np.asarray(outcome, float).ravel()
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & ((prob < hi) if hi < 1 else (prob <= hi))
        if m.any():
            rows.append({'lo': float(lo), 'hi': float(hi), 'n': int(m.sum()), 'mean_prob': float(prob[m].mean()), 'frequency': float(outcome[m].mean())})
            ece += m.mean() * abs(prob[m].mean() - outcome[m].mean())
    return {'bins': rows, 'ece': float(ece), 'n': int(prob.size)}


def error_vs_coverage(confidence: np.ndarray, error: np.ndarray, points: int = 10) -> Dict[str, Any]:
    """Mean error of the most confident fraction c of pixels (c = 1/points ... 1) and the oracle curve; AUSE = area between."""
    conf, err = np.asarray(confidence, float).ravel(), np.asarray(error, float).ravel()
    order, oracle = np.argsort(-conf), np.argsort(err)
    cov = np.arange(1, points + 1) / points
    pick = lambda o: [float(err[o[:max(1, int(c * len(err)))]].mean()) for c in cov]
    got, best = pick(order), pick(oracle)
    return {'coverage': cov.tolist(), 'error': got, 'oracle': best, 'ause': float(np.mean(np.array(got) - np.array(best)))}


