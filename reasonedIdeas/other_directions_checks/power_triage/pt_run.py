"""PT1: analytic power triage of PA1's reopen items (rules: RULES.md in this folder).

Run from this folder:  ~/.venvs/orin/bin/python -I -B pt_run.py selftest | run
Inputs: ../power_audit/extraction.json (PA1), rule_types.json (frozen rule type per condition), supply.json (units, with citations and flags),
X26's records/controls.json (control P1). Writes result.json (refuses to overwrite).
"""
import hashlib
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EXTRACTION = os.path.join(HERE, '..', 'power_audit', 'extraction.json')
RULE_TYPES = os.path.join(HERE, 'rule_types.json')
SUPPLY = os.path.join(HERE, 'supply.json')
X26_CONTROLS = os.path.join(HERE, '..', '..', '..', 'research_autonomy', 'experiments', 'X26_k44_retest', 'records', 'controls.json')
REOPEN = ['R4.C1', 'K44', 'R3.cam1A', 'R3.d11', 'R3.d15', 'R3.sweep.4', 'K7', 'K13', 'R3.ws3', 'R3.tt1', 'X11.speed', 'TB1']
NO_INTERVAL = {'R3.ws3', 'R3.tt1', 'X11.speed'}
MARGIN, TARGET, DEFAULT_DESIGN_PCT = 1.25, .80, 5.0
K44_SENSITIVITY = (.2, .4, .5)


def phi(x):
    return .5*(1+math.erf(x/math.sqrt(2)))


def zq(level):
    p, lo, hi = 1-(1-level/100)/2, 0., 10.
    for _ in range(100):
        m = (lo+hi)/2
        lo, hi = (m, hi) if phi(m) < p else (lo, m)
    return (lo+hi)/2


def quantity(c, typ, half='deciding'):
    """One failed condition -> rule on its estimate. SE from the half on the deciding side (or the other half, for the sensitivity)."""
    est, lo, hi, side, level = c['estimate'], c['ci_low'], c['ci_high'], c['failing_side'], c.get('ci_level') or 95
    z = zq(level)
    dec = (est-lo) if side == 'below' else (hi-est)
    oth = (hi-est) if side == 'below' else (est-lo)
    se = max((dec if half == 'deciding' else oth)/z, 1e-12)
    return dict(side=side, se=se, z=z, level=level, bar=c['bar'], type=typ, estimate=est, interval=[lo, hi], name=c['name'])


def threshold(q, se=None):
    se = q['se'] if se is None else se
    if q['type'] == 'interval':
        return q['bar']+q['z']*se if q['side'] == 'below' else q['bar']-q['z']*se
    return q['bar']


def power(q, theta, se=None):
    se = q['se'] if se is None else se
    t = threshold(q, se)
    return phi((theta-t)/se) if q['side'] == 'below' else phi((t-theta)/se)


def margin(q, design):
    if q['side'] == 'below':
        return design if q['bar'] == 0 else MARGIN*q['bar']
    return q['bar']*(2-MARGIN)


def mde80(q):
    lo, hi = (q['bar']-50*q['se'], q['bar']+50*q['se'])
    f = (lambda th: power(q, th) - TARGET)
    for _ in range(200):
        m = (lo+hi)/2
        up = f(m) < 0
        if q['side'] == 'below':
            lo, hi = (m, hi) if up else (lo, m)
        else:
            lo, hi = (lo, m) if up else (m, hi)
    return (lo+hi)/2


def joint_power(groups, k=1.):
    """groups: list of (q, theta) per independent quantity; within a group the worse condition was kept. k scales the units (SE / sqrt(k))."""
    p = 1.
    for q, th in groups:
        p *= power(q, th, q['se']/math.sqrt(k))
    return p


def k_needed(groups):
    """Smallest unit factor k so that the joint power (the same criterion as 'readable') reaches .80."""
    if joint_power(groups) >= TARGET:
        return 1.
    lo, hi = 1., 1e6
    if joint_power(groups, hi) < TARGET:
        return math.inf
    for _ in range(200):
        m = (lo*hi)**.5
        lo, hi = (m, hi) if joint_power(groups, m) < TARGET else (lo, m)
    return hi


def build_groups(conds, spec, design, half='deciding'):
    by = {}
    for c in spec['conditions']:
        q = quantity(conds[c['i']], c['type'], half)
        by.setdefault(c['group'], []).append(q)
    groups, rows = [], []
    for g, qs in by.items():
        pairs = [(q, margin(q, design)) for q in qs]
        q, th = min(pairs, key=lambda x: power(x[0], x[1]))          # the worse condition of the group
        groups.append((q, th))
        for qq, tt in pairs:
            rows.append(dict(group=g, name=qq['name'], type=qq['type'], side=qq['side'], bar=qq['bar'], estimate=qq['estimate'], interval=qq['interval'],
                             level=qq['level'], se=qq['se'], margin=tt, power_at_margin=power(qq, tt), mde80=mde80(qq), kept=qq is q))
    return groups, rows


def triage_item(i, units, rules, supply):
    if i == 'TB1':
        return dict(id=i, cls='not applicable', why='a one-sided bound, not a gain; its question is now with PU1 and X20 (RULES)')
    if i in NO_INTERVAL:
        return dict(id=i, cls='not triageable', why='no interval to estimate noise from (PA1: unreadable)')
    spec, sp = rules[i], supply.get(i, {})
    u = units[spec.get('from', i)]
    design, default = None, False
    if any(u['conditions'][c['i']]['bar'] == 0 and u['conditions'][c['i']]['failing_side'] == 'below' for c in spec['conditions']):
        design = sp.get('design_effect')
        if design is None and spec['pct']:
            design, default = DEFAULT_DESIGN_PCT, True
    out = dict(id=i, design_effect=design, design_effect_default=default, supply=sp)
    if design is None and any(u['conditions'][c['i']]['bar'] == 0 for c in spec['conditions']):
        rows = []
        for d in (K44_SENSITIVITY if i == 'K44' else ()):
            g, r = build_groups(u['conditions'], spec, d)
            rows.append(dict(design_effect=d, joint_power=joint_power(g), k_needed=k_needed(g)))
        out.update(cls='closed by X26 (not readable at its own bar)' if i == 'K44' else 'not triageable: no named design effect', sensitivity=rows)
        return out
    groups, rows = build_groups(u['conditions'], spec, design)
    jp, k = joint_power(groups), k_needed(groups)
    ind_min = min(power(q, th) for q, th in groups)
    n, mx = sp.get('n_used'), sp.get('supply_max')
    need = None if (n is None or math.isinf(k)) else math.ceil(n*k)
    other, _ = build_groups(u['conditions'], spec, design, half='other')
    out.update(quantities=rows, joint_power=jp, joint_power_if_fully_dependent=ind_min, k_needed=k, n_used=n, n_needed=need, supply_max=mx,
               power_other_half=joint_power(other), site_scaling_optimistic=bool(rules[i].get('set_equal')))
    if jp >= TARGET:
        cls = 'readable as run'
    elif need is not None and mx is not None and need <= mx:
        cls = 'reopenable' if (sp.get('same_estimand') and sp.get('within_limits')) else 'reopenable only as a new test'
    else:
        cls = 'not readable, stays closed'
    out['cls'] = cls
    return out


def control_p1():
    d = json.load(open(X26_CONTROLS))
    R = d['size_plants']['0.2']['rises']
    lower = sorted(r[0]-r[1] for r in R)[len(R)//2]
    theta = sum(r[0] for r in R)/len(R)
    se = lower/zq(90)
    p = phi((theta-max(.10, zq(90)*se))/se)        # one quantity: point bar .10 and 90% lower end above 0 (X26's home rule)
    return dict(median_lower_half_width_90=lower, se=se, mean_planted_rise=theta, power_at_mean_rise=p, x26_simulated=d['size_plants']['0.2']['go_on_share'])


def control_p2(units, rules):
    g, rows = build_groups(units['R3.cam3']['conditions'], rules['R3.cam3.P2'], None)
    return dict(joint_power=joint_power(g), rows=rows)


def run():
    out = os.path.join(HERE, 'result.json')
    assert not os.path.exists(out), 'result.json exists: one run per rule'
    units = {u['id']: u for b in json.load(open(EXTRACTION)) for u in b['units']}
    rules, supply = json.load(open(RULE_TYPES)), json.load(open(SUPPLY))
    p1, p2 = control_p1(), control_p2(units, rules)
    ok = abs(p1['power_at_mean_rise']-.43) <= .10 and p2['joint_power'] >= TARGET
    res = dict(controls=dict(P1=p1, P2=p2, passed=ok),
               inputs={os.path.basename(p): hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in (EXTRACTION, RULE_TYPES, SUPPLY, X26_CONTROLS)},
               program_sha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest())
    if ok:
        res['items'] = [triage_item(i, units, rules, supply) for i in REOPEN]
    open(out, 'x').write(json.dumps(res, indent=1, default=float))
    print('P1: X26 at the mean planted rise %.3f: %.0f%% (simulated %.0f%%); P2: camera-3 power %.2f -> controls %s'
          % (p1['mean_planted_rise'], 100*p1['power_at_mean_rise'], 100*p1['x26_simulated'], p2['joint_power'], 'pass' if ok else 'FAIL'))
    for r in res.get('items', []):
        print(f"{r['id']:11s} {r['cls']:44s} power {r.get('joint_power', float('nan')):.2f}  k {r.get('k_needed', float('nan')):.1f}  n {r.get('n_used')} -> {r.get('n_needed')} (supply {r.get('supply_max')})")
    return 0 if ok else 1


def selftest():
    q = dict(side='below', se=1., z=1.96, bar=5., type='point')
    assert abs(power(q, 5.)-.5) < 1e-9 and abs(mde80(q)-(5+.8416212)) < 1e-6
    qi = dict(q, bar=0., type='interval')
    assert abs(threshold(qi)-1.96) < 1e-12 and power(qi, 1.96) == .5
    qa = dict(side='above', se=.05, z=1.96, bar=.20, type='point')
    assert abs(power(qa, .20)-.5) < 1e-9 and power(qa, .15) > .8
    g = [(q, 6.25), (dict(q), 6.25)]
    k = k_needed(g)
    assert abs(joint_power(g, k)-.80) < 1e-6 and power(q, 6.25, 1/math.sqrt(k)) > .80       # joint criterion, not per quantity
    units = {'T': dict(conditions=[dict(name='x', bar=0., failing_side='below', estimate=1., ci_low=-9., ci_high=11., ci_level=95),
                                   dict(name='y', bar=0., failing_side='below', estimate=.5, ci_low=-9.5, ci_high=10.5, ci_level=95)])}
    rules = {'T': dict(conditions=[dict(i=0, type='interval', group='A'), dict(i=1, type='interval', group='A')], pct=True)}
    r = triage_item('T', units, rules, {'T': dict(n_used=10, supply_max=1000, same_estimand=False, within_limits=True)})
    assert r['design_effect_default'] and r['cls'] == 'reopenable only as a new test' and sum(x['kept'] for x in r['quantities']) == 1, r['cls']
    r1 = triage_item('T', units, rules, {'T': dict(n_used=10, supply_max=1000, same_estimand=True, within_limits=True)})
    assert r1['cls'] == 'reopenable' and r1['n_needed'] <= 1000
    r3 = triage_item('T', units, rules, {'T': dict(n_used=10, supply_max=20, same_estimand=True, within_limits=True)})
    assert r3['cls'] == 'not readable, stays closed'
    r2 = triage_item('T', units, dict(T=dict(rules['T'], pct=False)), {'T': {}})
    assert r2['cls'].startswith('not triageable')
    assert triage_item('TB1', {}, {}, {})['cls'] == 'not applicable' and triage_item('R3.ws3', {}, {}, {})['cls'] == 'not triageable'
    print('selftest: passes (made-up items only)')
    return 0


def main(argc: int, *argv: str) -> int:
    cmd = argv[1] if argc > 1 else ''
    return {'selftest': selftest, 'run': run}.get(cmd, lambda: (print(__doc__), 2)[1])()


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
