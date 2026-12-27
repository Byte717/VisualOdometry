"""VOD-E035: gate statistics (G35a, G35b, admission) and verdict rules (H35a, H35b, Use).  Pure functions of tables.
lp = 100 ln.  Group bootstrap within family, equal family weights, one-sided 95 % bounds (teacher_eval's estimator)."""
from __future__ import annotations

import collections
import math

import e035lib as L

G35A_POINT, G35A_FAMILY, G35B_TOL = -15.0, 10.0, 0.3
USE_K_RAW, USE_U_RAW, NULL_ORACLE = 1.5, 3.0, -0.3


def table_analysis(data: dict):
    """teacher_eval.Analysis over ready-made per-frame values: {(key, mode): {id: dict(family, group, <fields>)}}."""
    from research_reset.vodepth import teacher_eval as TE
    A = object.__new__(TE.Analysis)
    A.data, A.weighting = data, 'frame'
    return A


def ratio(data: dict, a, b, field: str, draws: int = L.DRAWS, seed: int = L.SEED) -> dict:
    """100 ln(family mean a / family mean b): pooled with equal family weights, and per family."""
    from research_reset.vodepth import teacher_eval as TE
    A = table_analysis(data)
    if set(data[a]) != set(data[b]):
        raise L.CheckFailed('the two rows do not hold the same frames')
    fams = sorted({r['family'] for r in data[a].values()})
    if fams != sorted(L.FAMILIES):
        raise L.CheckFailed(f'families {fams} are not the registered three')
    per, ok = {}, {}
    for f in fams:
        r, boot = A.paired_ratio(a, b, f, draws, seed, field=field)
        per[f] = dict(lp(r['log_ratio']), n_frames=r['n_frames'], n_groups=r['n_groups'], mean_a=r['m_a'], mean_b=r['m_b'])
        ok[f] = (dict(r, point={'log_ratio': r['log_ratio']['point']}), None if boot is None else {'log_ratio': boot})
    return dict(pooled=lp(TE.pooled(ok, 'log_ratio')), families=per)


def lp(b: dict) -> dict:
    return {k: 100 * float(b[k]) for k in ('point', 'lb95', 'ub95', 'se') if b.get(k) is not None}


def g35a(rows_arm: list, rows_h0: list, draws: int = L.DRAWS, seed: int = L.SEED) -> dict:
    def tab(rows):
        out = {r['id']: dict(family=r['family'], group=r['group'], var=float(r['var'])) for r in rows}
        if len(out) != len(rows):
            raise L.CheckFailed('duplicate frame in a gate row')
        return out
    res = ratio({('arm', 'var'): tab(rows_arm), ('h0', 'var'): tab(rows_h0)}, ('arm', 'var'), ('h0', 'var'), 'var',
                draws, seed)
    p, fam = res['pooled'], {f: v['point'] for f, v in res['families'].items()}
    checks = dict(point=p['point'] <= G35A_POINT, upper=p.get('ub95') is not None and p['ub95'] < 0,
                  arkitscenes=fam['ARKitScenes'] < 0, no_family_above=all(v <= G35A_FAMILY for v in fam.values()))
    return dict(res, checks=checks, passed=all(checks.values()))


def scale_error(rows: list) -> dict:
    """Equal-family rms and |mean| of the log-scale difference to the teacher (lp): family means of d^2 and d are
    averaged over families, then the root / absolute value is taken."""
    d = collections.defaultdict(list)
    for r in rows:
        d[r['family']].append(float(r['dls']))
    mean = lambda v: math.fsum(v) / len(v)
    return dict(rms=math.sqrt(mean([mean([x * x for x in v]) for v in d.values()])),
                abs_mean=abs(mean([mean(v) for v in d.values()])),
                families={f: dict(rms=math.sqrt(mean([x * x for x in v])), mean=mean(v)) for f, v in sorted(d.items())})


def g35b(rows_arm: list, rows_h0: list) -> dict:
    a, h = scale_error(rows_arm), scale_error(rows_h0)
    checks = {k: a[k] - h[k] <= G35B_TOL for k in ('rms', 'abs_mean')}
    return dict(arm=a, h0=h, difference={k: a[k] - h[k] for k in checks}, checks=checks, passed=all(checks.values()))


def admission(passed: dict) -> dict:
    """{'P': bool, 'A': bool} (both gates) -> primary arm and descriptive arms; no arm: no dev read."""
    if passed['P']:
        return dict(primary='P', descriptive=['A', 'W'])
    if passed['A']:
        return dict(primary='A', descriptive=['W'])
    return dict(primary=None, descriptive=[])


def superiority(b: dict) -> str:
    if not all(math.isfinite(b.get(k, float('nan'))) for k in ('point', 'lb95', 'ub95')):
        return 'not estimable'              # no bootstrap bound: never a verdict
    return 'supported' if b['ub95'] < 0 else 'refuted' if b['lb95'] > 0 else 'inconclusive'


def use_rule(h35a: dict, h35b: dict, k_raw: float, u_raw: float, g35b_passed: bool) -> dict:
    checks = dict(h35a_point_below_0=h35a['point'] < 0,
                  h35a_or_h35b_supported='supported' in (superiority(h35a), superiority(h35b)),
                  k_raw_at_most_1_5=k_raw <= USE_K_RAW, g35b_passed=bool(g35b_passed), u_raw_at_most_3=u_raw <= USE_U_RAW)
    return dict(checks=checks, new_lead_candidate=all(checks.values()))


def null_reading(point: float) -> bool:
    """Gate passed and dev U-oracle point >= -0.3 lp: the teacher-distance reduction did not transfer to GT."""
    return point >= NULL_ORACLE
