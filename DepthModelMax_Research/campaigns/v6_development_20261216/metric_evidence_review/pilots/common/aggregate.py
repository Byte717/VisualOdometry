"""Per-family relative changes with scene-cluster bootstrap, and the session-2 aggregate (geometric mean over ADEQUATE families, each family weight 1).

r_f = mean(new) / mean(base) - 1 within family f (view-level AbsRel). Aggregate = exp(mean_f log(1 + r_f)) - 1. The aggregate CI resamples scene groups WITHIN every
family (paired model/baseline) and recomputes it. Families with < 20 groups are listed as unresolved and excluded from the aggregate and from the pass fractions.
"""
from __future__ import annotations

import numpy as np

from .gate import FamilyResult


def _rel(base, new, idx):
    return float(np.mean(new[idx]) / np.mean(base[idx]) - 1.0)


def family_table(base, new, family, gkey, n_boot=2000, seed=0, min_groups=20):
    base, new, family, gkey = (np.asarray(x) for x in (base, new, family, gkey))
    ok = np.isfinite(base) & np.isfinite(new)
    base, new, family, gkey = base[ok], new[ok], family[ok], gkey[ok]
    rng = np.random.default_rng(seed)
    out = []
    for f in np.unique(family):
        m = np.flatnonzero(family == f)
        groups = np.unique(gkey[m])
        by_g = [m[gkey[m] == g] for g in groups]
        r = _rel(base, new, m)
        bs = []
        for _ in range(n_boot):
            ii = np.concatenate([by_g[j] for j in rng.integers(0, len(groups), len(groups))])
            bs.append(_rel(base, new, ii))
        out.append(FamilyResult(f, len(groups), r, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))))
    return out


def aggregate(base, new, family, gkey, n_boot=2000, seed=0, min_groups=20):
    """Returns (aggregate, lo, hi, n_adequate_families)."""
    base, new, family, gkey = (np.asarray(x) for x in (base, new, family, gkey))
    ok = np.isfinite(base) & np.isfinite(new)
    base, new, family, gkey = base[ok], new[ok], family[ok], gkey[ok]
    fams = [f for f in np.unique(family) if len(np.unique(gkey[family == f])) >= min_groups]
    if not fams:
        return float('nan'), float('nan'), float('nan'), 0
    idx = {f: np.flatnonzero(family == f) for f in fams}
    byg = {f: [idx[f][gkey[idx[f]] == g] for g in np.unique(gkey[idx[f]])] for f in fams}
    point = float(np.exp(np.mean([np.log1p(_rel(base, new, idx[f])) for f in fams])) - 1)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        lr = []
        for f in fams:
            gl = byg[f]
            ii = np.concatenate([gl[j] for j in rng.integers(0, len(gl), len(gl))])
            lr.append(np.log1p(_rel(base, new, ii)))
        bs.append(np.exp(np.mean(lr)) - 1)
    return point, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(fams)


def worst_and_fraction(fam_results):
    ad = [f for f in fam_results if f.adequate]
    if not ad:
        return float('nan'), float('nan')
    return max(f.rel_change for f in ad), sum(f.rel_change < 0 for f in ad) / len(ad)
