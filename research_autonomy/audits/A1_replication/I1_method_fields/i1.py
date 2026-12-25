"""A1-I1 step 3 (mechanical): load-bearing test of the admissible alternatives, controls, recount agreement and verdict.
Rules: RULES.md. Operational detail fixed before reading any adjudication: a verdict flip needs the end that changed
side to lie more than 1.645 seed SD from 0 in BOTH the primary and the alternative (else 'edge'); exact intervals (SD 0)
flip on any class change. Writes i1_result.json and prints a summary."""
import collections
import json

A1 = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication'
D = A1 + '/I1_method_fields/'
MINUS = '\u2212'
FIELDS = ['F%d' % i for i in range(1, 11)]


def parse(s):
    if s is None:
        return None, None
    t = str(s).strip().replace(MINUS, '-').replace(',', '').replace('%', '').replace('+', '').strip()
    try:
        v = float(t)
    except ValueError:
        return None, None
    return v, 10.0 ** (-(len(t.split('.')[1]) if '.' in t else 0))


def jl(fn):
    try:
        return [json.loads(x) for x in open(fn) if x.strip()]
    except FileNotFoundError:
        return []


def cls(lo, hi):
    return 'above' if lo > 0 else 'below' if hi < 0 else 'includes'


def main(argc: int, *argv: str) -> int:
    L = {r['id']: r for r in json.load(open(A1 + '/LIST.json'))['items']}
    V = json.load(open(D + 'values.json'))
    P = V['primary']
    adj = {x['alt_id']: x for x in jl(D + 'adjudication.jsonl')}
    adjd = {x['row']: x for x in jl(D + 'adjudication_diag.jsonl')}
    rec = {x['alt_id']: x for x in jl(D + 'recount.jsonl')}
    recd = {x['row']: x for x in jl(D + 'recount_diag.jsonl')}
    key = json.load(open(D + 'plant_key.json'))
    res = dict(n_alternatives=len(V['alternatives']), n_adjudicated=len(adj), alts=[])
    for a in V['alternatives']:
        rid = a['row']
        it, pr = L[rid], P.get(rid, {})
        if a.get('auto'):
            adm, field = True, a['auto']
        else:
            j = adj.get(a['alt_id'])
            if j is None:
                res['alts'].append(dict(a, status='not adjudicated'))
                continue
            adm, field = bool(j['admissible']), j['field']
        out = dict(alt_id=a['alt_id'], row=rid, field=field, admissible=adm, digit=False, verdict='none')
        if adm:
            # digit change at printed precision, against the primary recompute
            for f in ('point', 'lo', 'hi'):
                pv, u = parse(it.get(f))
                av, bv = a.get(f), pr.get(f)
                if u is None or av is None or bv is None:
                    continue
                tol = 0.55 * u
                if f in ('lo', 'hi') and pr.get(f + '_sd'):
                    tol = max(tol, 4 * pr[f + '_sd'])
                if round(av / u) != round(bv / u) and abs(av - bv) > tol:
                    out['digit'] = True
                    out.setdefault('digit_fields', []).append(f)
            # verdict class against 0
            if it.get('lo') and it.get('hi') and pr.get('lo') is not None and pr.get('hi') is not None:
                alo = a['lo'] if a.get('lo') is not None else pr['lo']
                ahi = a['hi'] if a.get('hi') is not None else pr['hi']
                if (a.get('lo') is not None or a.get('hi') is not None) and cls(alo, ahi) != cls(pr['lo'], pr['hi']):
                    end = 'lo' if (alo > 0) != (pr['lo'] > 0) else 'hi'
                    sd = pr.get(end + '_sd') or 0.0
                    av, bv = (alo, pr['lo']) if end == 'lo' else (ahi, pr['hi'])
                    out['verdict'] = 'flip' if (abs(av) > 1.645 * sd and abs(bv) > 1.645 * sd) else 'edge'
                    out['verdict_end'] = end
        res['alts'].append(out)
    adm_lb = [x for x in res['alts'] if x.get('admissible') and (x['digit'] or x['verdict'] == 'flip')]
    by = collections.defaultdict(lambda: dict(admissible=0, digit=0, flip=0, edge=0, rows_digit=set(), rows_flip=set()))
    for x in res['alts']:
        if not x.get('admissible'):
            continue
        b = by[x['field']]
        b['admissible'] += 1
        b['digit'] += x['digit']
        b['flip'] += x['verdict'] == 'flip'
        b['edge'] += x['verdict'] == 'edge'
        if x['digit']:
            b['rows_digit'].add(x['row'])
        if x['verdict'] == 'flip':
            b['rows_flip'].add(x['row'])
    res['by_field'] = {k: dict(v, rows_digit=sorted(v['rows_digit']), rows_flip=sorted(v['rows_flip'])) for k, v in sorted(by.items())}
    # controls
    ctrl = {}
    ctrl['planted_inadmissible'] = all(adj.get(k['alt_id'], {}).get('admissible') is False for k in key)
    nocomp = [x for x in res['alts'] if x['row'] == 'L372.1' and 'nocomp' in str(next((a.get('k') for a in V['alternatives'] if a['alt_id'] == x['alt_id']), ''))]
    labels = {b['alt_id']: b['alternative'] for b in json.load(open(D + 'items_blind.json'))}
    nocomp = [x for x in res['alts'] if x['row'] == 'L372.1' and 'nocomp' in labels.get(x['alt_id'], '').lower()]
    ctrl['rellis_nocomp_inadmissible'] = all(not x['admissible'] for x in nocomp) if nocomp else 'not present'
    groups = {'aggregation_F2': (['L257.1', 'L257.2', 'L257.3', 'L257.4'], 'F2'),
              'refit_F8': (['L279.3', 'L287.11', 'L287.13'], 'F8'),
              'share_F9': (['L536.7', 'L536.8', 'L536.9', 'L536.10'], 'F9')}
    for g, (rows, f) in groups.items():
        ctrl[g] = any(x['row'] in rows and x.get('admissible') and x['digit'] and x['field'] == f for x in res['alts'])
    ctrl['percentile_F7_no_flip'] = not any(x['alt_id'].startswith('P-') and x['verdict'] == 'flip' for x in res['alts'])
    res['controls'] = ctrl
    # recount agreement
    common = [k for k in rec if k in adj]
    a_adm = sum(rec[k]['admissible'] == adj[k]['admissible'] for k in common) / max(1, len(common))
    a_fld = sum(rec[k]['field'] == adj[k]['field'] for k in common) / max(1, len(common))
    cd = [k for k in recd if k in adjd]
    d_fld = sum(recd[k]['field'] == adjd[k]['field'] for k in cd) / max(1, len(cd))
    res['recount'] = dict(n=len(common), agree_admissible=a_adm, agree_field=a_fld, n_diag=len(cd), agree_diag_field=d_fld,
                          reliable=a_adm >= 0.80)
    # verdict
    nX = sum(1 for x in adm_lb if x['field'] == 'X')
    diag_mapped = sum(1 for k, v in adjd.items() if v['field'] in FIELDS)
    res['load_bearing'] = dict(n=len(adm_lb), n_X=nX, share_X=nX / max(1, len(adm_lb)), rows=len({x['row'] for x in adm_lb}))
    res['diag'] = dict(n=len(adjd), mapped=diag_mapped, share=diag_mapped / max(1, len(adjd)),
                       by_field=dict(collections.Counter(v['field'] for v in adjd.values())))
    ok_ctrl = all(v is True or v == 'not present' for v in ctrl.values())
    if not res['recount']['reliable']:
        res['verdict'] = 'NOT READ (adjudication unreliable)'
    elif ok_ctrl and res['load_bearing']['share_X'] <= 0.10 and res['diag']['share'] >= 0.95:
        res['verdict'] = 'PASS'
    else:
        res['verdict'] = 'KILL'
    json.dump(res, open(D + 'i1_result.json', 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('verdict', 'controls', 'recount', 'load_bearing', 'diag')}, indent=1))
    for k, v in res['by_field'].items():
        print(k, {kk: (len(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
