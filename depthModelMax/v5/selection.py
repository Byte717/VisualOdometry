"""Candidate selection with strictly separated roles: train | development (ranking) | confirmation (one-shot gate) | final.

Repairs the confirmation-based ranking of `followup.select` and `followup_window.shortlist`, which ranked finalists by the
confirmation score and so used the "untouched" cohort as a second development set (531 windows, 439 qualified; the
development and confirmation scores correlate at r = 0.91, so the confirmation cohort was not independent).

Rules enforced here (historical records are untouched; this module is for new campaigns):
1. Ranking reads ONLY the development score. `rank` never sees confirmation or final values.
2. The confirmation cohort is a single-shot gate on the top-ranked candidate. If it fails, the answer is the baseline.
   No fall-through to the second-best candidate (that would be ranking by confirmation).
3. The final cohort is read only after the selection is frozen (digest recorded) and only for the selected candidate and the
   baseline.
4. Duplicated checkpoints (same SHA-256) and continuations that reproduce their parent's development score exactly count once.
5. Splits must be scene-disjoint and clone-disjoint (documented clone maps such as VKITTI2 -> KITTI drives).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

ROLES = ('train', 'development', 'confirmation', 'final')


class SelectionError(RuntimeError):
    pass


@dataclass
class Candidate:
    name: str
    sha256: str
    parent: str | None = None
    development: float | None = None      # lower is better (for example geometric-mean AbsRel)
    confirmation: float | None = None
    final: float | None = None
    meta: dict = field(default_factory=dict)


def dedupe(candidates):
    """Return (unique, dropped) where dropped maps name -> (kept name, reason)."""
    unique, dropped, by_sha, by_lineage = [], {}, {}, {}
    for c in sorted(candidates, key=lambda c: c.name):
        if c.sha256 in by_sha:
            dropped[c.name] = (by_sha[c.sha256], 'identical checkpoint sha256')
            continue
        key = (c.parent, c.development)
        if c.parent is not None and c.development is not None and key in by_lineage:
            dropped[c.name] = (by_lineage[key], 'continuation with the same parent and identical development score')
            continue
        by_sha[c.sha256] = c.name
        if c.parent is not None:
            by_lineage[key] = c.name
        unique.append(c)
    return unique, dropped


def rank(candidates):
    """Order by development score only. Candidates lacking one are excluded, never imputed."""
    scored = [c for c in candidates if c.development is not None and math.isfinite(c.development)]
    return sorted(scored, key=lambda c: (c.development, c.name))


def select(candidates, baseline, gate, margin=0.0):
    """Pick the best development candidate, then gate it ONCE on confirmation.

    `gate(candidate_confirmation, baseline_confirmation) -> bool` is a pre-registered rule. The baseline (a candidate with
    both scores) always remains available. Returns a record to freeze before any final-cohort access."""
    unique, dropped = dedupe(candidates)
    ordered = rank(unique)
    if baseline.development is None or baseline.confirmation is None:
        raise SelectionError('the baseline needs development and confirmation scores')
    best = next((c for c in ordered if c.name != baseline.name and c.development < baseline.development - margin), None)
    record = {'ranking_source': 'development', 'candidates_considered': len(unique), 'duplicates_dropped': dropped,
              'ranked': [c.name for c in ordered], 'top_candidate': best.name if best else None}
    if best is None:
        record.update(selected=baseline.name, reason='no candidate beats the baseline on development')
    elif best.confirmation is None:
        raise SelectionError('top candidate has no confirmation score; evaluate it before selecting')
    elif gate(best.confirmation, baseline.confirmation):
        record.update(selected=best.name, reason='passed the single confirmation gate')
    else:
        record.update(selected=baseline.name, reason='top candidate failed the single confirmation gate; no fall-through')
    record['digest'] = hashlib.sha256(json.dumps({k: record[k] for k in ('ranked', 'selected', 'ranking_source')},
                                                 sort_keys=True).encode()).hexdigest()
    return record


def final_report(record, candidates, baseline):
    """Final-cohort scores for the frozen selection and the baseline only."""
    if 'digest' not in record:
        raise SelectionError('selection is not frozen')
    index = {c.name: c for c in candidates} | {baseline.name: baseline}
    return {n: index[n].final for n in {record['selected'], baseline.name}}


def check_disjoint(split_scenes, clone_map=None):
    """split_scenes: role -> set of scene ids. clone_map: scene id -> set of scene ids that are documented clones of it.
    Raises on any overlap between roles, including through clone_map."""
    roles = [r for r in ROLES if r in split_scenes]
    problems = []
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            both = set(split_scenes[a]) & set(split_scenes[b])
            if both:
                problems.append((a, b, sorted(both)[:5]))
            for scene in split_scenes[a]:
                if clone_map and set(clone_map.get(scene, ())) & set(split_scenes[b]):
                    problems.append((a, b, f'clone of {scene}'))
    if problems:
        raise SelectionError(f'splits are not disjoint: {problems}')
    return True


def winners_curse(development, confirmation):
    """Mean confirmation gain of the best-development pick versus the mean over all candidates (both relative changes).
    Quantifies how much of a selected candidate's advantage is selection noise when scores are correlated measurements."""
    pairs = sorted(zip(development, confirmation))
    best_conf = pairs[0][1]
    mean_conf = sum(c for _, c in pairs) / len(pairs)
    return {'n': len(pairs), 'best_dev_confirmation': best_conf, 'mean_confirmation': mean_conf,
            'advantage_over_mean': mean_conf - best_conf}
