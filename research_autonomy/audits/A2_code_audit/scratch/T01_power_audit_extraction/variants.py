"""T01: recount the PA1 printed numbers (43; 31; 72%; 17; 14; 12) under single, rule-based changes. Read-only on power_audit/."""
import copy, json, sys
P = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/reasonedIdeas/other_directions_checks/power_audit/'
sys.path.insert(0, P)
from classify import cond_class, unit_class


def tally(U):
    n = len(U); cls = {i: unit_class(u) for i, u in U.items()}
    inf = sum(c == 'informative' for c in cls.values())
    prox = sum(cls[i] == 'informative' and bool(U[i].get('proxy_flags')) for i in U)
    return f'n {n}; informative {inf} ({100*inf/n:.1f}%) -> {"PASS" if inf/n >= .8 else "KILL"}; of these stand-in {prox}; not stand-in {inf-prox}; other {n-inf}'


def main(argc: int, *argv: str) -> int:
    ext = {u['id']: u for b in json.load(open(P+'extraction.json')) for u in b['units']}
    ids = [u['id'] for u in json.load(open(P+'units.json'))['kill_units']]
    gate = {u['id'] for u in json.load(open(P+'units.json'))['kill_units'] if u['gate_stop']}
    base = {i: ext[i] for i in ids}
    print('as printed      ', tally(base))
    V = {}
    # 1. split bundled units per RULES item 1
    s = dict(base); u = s.pop('R3.sb1-em1'); c = u['conditions']
    s['R3.sb1'] = dict(u, conditions=c[:2]); s['R3.em1'] = dict(u, conditions=c[2:])
    V['split sb1/em1'] = s
    k = dict(s); u = k.pop('K25'); c = u['conditions']
    k['K25.A'] = dict(u, conditions=c[:2]); k['K25.M'] = dict(u, conditions=c[2:])
    V['+ split K25 (A at printed 1.0)'] = k
    k2 = copy.deepcopy(k); k2['K25.A']['conditions'][0]['ci_high'] = 0.9785384326842402
    V['+ split K25 (A unrounded .9785)'] = k2
    V['without gate stops'] = {i: base[i] for i in ids if i not in gate}
    r = copy.deepcopy(base); r['R2.D']['conditions'][0]['bar'] = None; V['R2.D no registered bar'] = r
    V['R3.d5 out (written rule passed)'] = {i: base[i] for i in ids if i != 'R3.d5'}
    V['K23.D out ("not shown")'] = {i: base[i] for i in ids if i != 'K23.D'}
    f = copy.deepcopy(base); f['R3.sweep.6']['proxy_flags'] = []; V['sweep.6 flag dropped'] = f
    a = copy.deepcopy(base); a['R3.sweep.1']['conditions'] = [dict(a['R3.sweep.1']['conditions'][1])]; V['sweep.1 AND-clause (ensemble)'] = a
    for kk, vv in V.items():
        print(f'{kk:32s}', tally(vv))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
