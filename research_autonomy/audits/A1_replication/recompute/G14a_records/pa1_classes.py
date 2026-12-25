"""Recount the 43-test review behind D151 (PA1) from its per-condition records.

Input: reasonedIdeas/other_directions_checks/power_audit/units.csv (one row per failed
condition: bar, failing side, estimate, interval) and units.json (list of the 43 kill units).
The class columns of units.csv (unit_class, recount_class, condition_class) are NOT used;
classes are recomputed here from bar / failing_side / ci_low / ci_high, following the
pre-run rules (power_audit/RULES.md):
  condition informative: the whole interval lies on the failing side of the bar
  condition borderline : the interval contains the bar
  condition unreadable : no interval
  unit informative if any condition informative; else borderline if any borderline; else
  unreadable. 'Inconsistent' if every interval lies on the passing side.
Proxy-limited: the archive's own flag, column proxy_limited (taken as given: it is the
auditing agent's classification with citations, as the paper says).
"""


def main(argc: int, *argv: str) -> int:
    import csv
    import json
    import os
    import collections

    here = os.path.dirname(os.path.abspath(argv[0]))
    repo = os.path.abspath(os.path.join(here, '..', '..', '..', '..', '..'))
    pa = os.path.join(repo, 'reasonedIdeas', 'other_directions_checks', 'power_audit')
    rows = list(csv.DictReader(open(os.path.join(pa, 'units.csv'))))
    uj = json.load(open(os.path.join(pa, 'units.json')))
    kill_ids = [u['id'] for u in uj['kill_units']]

    def fnum(s):
        try:
            return float(s)
        except Exception:
            return None

    def cond_class(r, only95=False, strict=True):
        lo, hi, bar = fnum(r['ci_low']), fnum(r['ci_high']), fnum(r['bar'])
        if only95 and r['ci_level'] not in ('95',):
            lo = hi = None
        if lo is None or hi is None or bar is None:
            return 'unreadable'
        side = r['failing_side']
        if side == 'below':
            fail_all = hi < bar if strict else hi <= bar
            pass_all = lo >= bar if strict else lo > bar
        elif side == 'above':
            fail_all = lo > bar if strict else lo >= bar
            pass_all = hi <= bar if strict else hi < bar
        else:
            return 'side_unknown'
        if fail_all:
            return 'informative'
        if pass_all:
            return 'passing_side'
        return 'borderline'

    def unit_classes(only95=False, strict=True):
        by = collections.defaultdict(list)
        for r in rows:
            by[r['id']].append(r)
        out = {}
        for uid, rs in by.items():
            cs = [cond_class(r, only95, strict) for r in rs]
            if 'informative' in cs:
                c = 'informative'
            elif 'borderline' in cs:
                c = 'borderline'
            elif all(x in ('passing_side',) for x in cs):
                c = 'inconsistent'
            elif 'passing_side' in cs or 'side_unknown' in cs:
                c = 'other(' + ','.join(sorted(set(cs))) + ')'
            else:
                c = 'unreadable'
            proxy = any(r['proxy_limited'] == 'True' for r in rs)
            proxy_all = all(r['proxy_limited'] == 'True' for r in rs)
            out[uid] = {'class': c, 'conds': cs, 'proxy_any': proxy, 'proxy_all': proxy_all,
                        'proxy_on_informative_conds': any(r['proxy_limited'] == 'True' and cs[k] == 'informative'
                                                          for k, r in enumerate(rs))}
        return out

    res = {'n_kill_units_json': len(kill_ids), 'n_units_csv': len({r['id'] for r in rows}),
           'ids_match': sorted(kill_ids) == sorted({r['id'] for r in rows}),
           'n_condition_rows': len(rows)}
    for label, kw in [('primary', {}), ('only95', {'only95': True}), ('nonstrict', {'strict': False})]:
        uc = unit_classes(**kw)
        cnt = collections.Counter(v['class'] for v in uc.values())
        inf = [k for k, v in uc.items() if v['class'] == 'informative']
        res[label] = {
            'class_counts': dict(cnt),
            'informative': len(inf),
            'informative_proxy_any': sum(uc[k]['proxy_any'] for k in inf),
            'informative_proxy_all_rows': sum(uc[k]['proxy_all'] for k in inf),
            'informative_proxy_on_informative_cond': sum(uc[k]['proxy_on_informative_conds'] for k in inf),
            'not_informative': len(uc) - len(inf),
        }
        res[label]['informative_not_proxy'] = res[label]['informative'] - res[label]['informative_proxy_any']
        res[label]['share_informative_pct'] = 100.0 * len(inf) / len(uc)
        if label == 'primary':
            res['units_primary'] = {k: {'class': v['class'], 'proxy_any': v['proxy_any'],
                                        'conds': v['conds']} for k, v in sorted(uc.items())}
    # proxy flag consistency within units
    by = collections.defaultdict(set)
    for r in rows:
        by[r['id']].add(r['proxy_limited'])
    res['units_with_mixed_proxy_flags'] = sorted(k for k, v in by.items() if len(v) > 1)
    with open(os.path.join(here, 'pa1_out.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'units_primary'}, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
