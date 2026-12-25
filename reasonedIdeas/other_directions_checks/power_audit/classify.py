"""PA1: classify the extracted kill conditions by the committed rules (RULES.md, commit 938f499).

Run from the repository root:
    ~/.venvs/orin/bin/python -I reasonedIdeas/other_directions_checks/power_audit/classify.py > reasonedIdeas/other_directions_checks/power_audit/classify_out.txt
Reads extraction.json (four extraction batches, one holding the three planted units) and recount.json (blind recount).
Writes units.csv.
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PLANTED = {'X9.K90': 'informative', 'X9.K91': 'borderline', 'X9.K92': 'unreadable'}
ORDER = ['informative', 'borderline', 'unreadable', 'inconsistent']


def cond_class(c: dict) -> str:
    lo, hi, bar, side = c.get('ci_low'), c.get('ci_high'), c.get('bar'), c.get('failing_side')
    if lo is None or hi is None or bar is None or side not in ('below', 'above'):
        return 'unreadable'
    lo, hi = min(lo, hi), max(lo, hi)
    if side == 'below':
        return 'informative' if hi < bar else ('inconsistent' if lo > bar else 'borderline')
    return 'informative' if lo > bar else ('inconsistent' if hi < bar else 'borderline')


def unit_class(u: dict) -> str:
    cl = [cond_class(c) for c in u.get('conditions', [])]
    if not cl:
        return 'unreadable'
    for k in ORDER[:3]:
        if k in cl:
            return k
    return 'inconsistent'


def main(argc: int, *argv: str) -> int:
    meta = json.load(open(os.path.join(HERE, 'units.json')))
    kill_ids = [u['id'] for u in meta['kill_units']]
    gate = {u['id'] for u in meta['kill_units'] if u['gate_stop']}
    ext = {u['id']: u for b in json.load(open(os.path.join(HERE, 'extraction.json'))) for u in b['units']}
    rec = {u['id']: u for u in json.load(open(os.path.join(HERE, 'recount.json')))['units']}
    missing = [i for i in kill_ids + list(PLANTED) if i not in ext]
    print('PA1, power audit of the kills. Classes by RULES.md (commit 938f499).')
    print(f'units extracted: {len(ext)}; missing: {missing or "none"}; recount units: {len(rec)}, missing: {[i for i in kill_ids if i not in rec] or "none"}')
    print('\n== Positive control (planted, classified blind)')
    ok = 0
    for i, want in PLANTED.items():
        got = unit_class(ext[i]) if i in ext else 'missing'
        ok += got == want
        print(f'  {i}: expected {want}, got {got}')
    print(f'  control: {ok} of 3 -> {"PASSES" if ok == 3 else "FAILS: redo the extraction before reading any count"}')
    rows = []
    for i in kill_ids:
        u = ext[i]
        cls = unit_class(u)
        flags = u.get('proxy_flags', [])
        rcls = unit_class(rec[i]) if i in rec else 'missing'
        for c in u.get('conditions', []) or [{}]:
            rows.append({'id': i, 'gate_stop': i in gate, 'unit_class': cls, 'recount_class': rcls,
                         'proxy_limited': bool(flags) and cls in ('informative', 'borderline'),
                         'idea': u.get('idea', ''), 'verdict': u.get('verdict', ''), 'condition': c.get('name', ''),
                         'bar': c.get('bar'), 'failing_side': c.get('failing_side', ''), 'estimate': c.get('estimate'),
                         'ci_low': c.get('ci_low'), 'ci_high': c.get('ci_high'), 'ci_level': c.get('ci_level'),
                         'condition_class': cond_class(c) if c else 'unreadable', 'bar_source': c.get('bar_source', ''),
                         'bar_fixed_before_result': c.get('bar_fixed_before_result', ''), 'interval_source': c.get('interval_source', ''),
                         'proxy_flags': ' | '.join(f"{f['flag']}: \"{f['quote']}\" ({f['source']})" for f in flags),
                         'retest': f"{u.get('retest', {}).get('text', '')} [cost: {u.get('retest', {}).get('cost', '')}; {u.get('retest', {}).get('source', '')}]",
                         'problems': u.get('problems', '')})
    with open(os.path.join(HERE, 'units.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cls = {i: unit_class(ext[i]) for i in kill_ids}
    prox = {i: bool(ext[i].get('proxy_flags')) and cls[i] in ('informative', 'borderline') for i in kill_ids}
    for label, ids in (('all kill units', kill_ids), ('without the four gate stops', [i for i in kill_ids if i not in gate])):
        n = len(ids)
        cnt = {k: sum(cls[i] == k for i in ids) for k in ORDER}
        inf = cnt['informative'] / n
        clean = sum(cls[i] == 'informative' and not prox[i] for i in ids) / n
        print(f'\n== {label} (n = {n})')
        print('  ' + ', '.join(f'{k} {v}' for k, v in cnt.items()) + f'; proxy-limited (informative or borderline with a cited flag) {sum(prox[i] for i in ids)}')
        print(f'  informative share {inf:.1%} -> {"PASS (80% or more)" if inf >= .8 else "KILL (under 80%)"}; informative and not proxy-limited {clean:.1%}')
    print('\n== Per unit (class, recount class, proxy flag)')
    for i in kill_ids:
        print(f'  {i:<15} {cls[i]:<12} recount {unit_class(rec[i]) if i in rec else "missing":<12} {"PROXY" if prox[i] else ""}')
    diff = [i for i in kill_ids if i in rec and unit_class(rec[i]) != cls[i]]
    print(f'\n== Blind recount: class differs on {len(diff)} of {len(kill_ids)}: {diff or "none"}')
    rc = {k: sum(unit_class(rec[i]) == k for i in kill_ids if i in rec) for k in ORDER}
    print('  recount counts: ' + ', '.join(f'{k} {v}' for k, v in rc.items()))
    print('\nNon-kill columns (not in the denominator): ' + '; '.join(f'{k}: {", ".join(v)}' for k, v in meta['non_kill_columns'].items()))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
