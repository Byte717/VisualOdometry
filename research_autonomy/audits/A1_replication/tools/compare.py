"""A1 compare step: printed values of the frozen list against the blind recomputations.

Usage: python -I compare.py LIST.json RECOMPUTED_DIR OUT.json
The tolerance rules are those stated in LIST.md, section "Tolerances" (frozen before any
recomputation). This program does not know which rows, if any, were planted by the
positive control.
"""
import glob
import json
import math
import os

MINUS = '\u2212'
PCT_METHODS = ('linear', 'lower', 'higher', 'nearest', 'midpoint')


def parse(s):
    """Printed string -> (value, unit of last digit). None for missing."""
    if s is None:
        return None, None
    t = str(s).strip().replace(MINUS, '-').replace(',', '').replace('%', '').strip()
    if t in ('', '-', '+'):
        return None, None
    try:
        v = float(t)
    except ValueError:
        return None, None
    dec = len(t.split('.')[1]) if '.' in t else 0
    return v, 10.0 ** (-dec)


def num(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def load_recomputed(d):
    recs = {}
    for fn in sorted(glob.glob(os.path.join(d, '*', 'recomputed.json'))):
        grp = os.path.basename(os.path.dirname(fn))
        data = json.load(open(fn))
        rows = data['items'] if isinstance(data, dict) else data
        for r in rows:
            r['_group_file'] = grp
            recs.setdefault(r['id'], []).append(r)
    return recs


def check_point(pv, u, rv, about, bound=''):
    tol = 0.55 * u
    if about:
        tol = max(tol, 0.05 * abs(pv))
    d = rv - pv
    if bound == 'le':      # the paper states 'at most / within / up to / less than' pv
        return rv <= pv + tol + 1e-12, d, tol
    if bound == 'ge':      # the paper states 'or more / over' pv
        return rv >= pv - tol - 1e-12, d, tol
    return abs(d) <= tol + 1e-12, d, tol


def check_end(pv, u, rec, end):
    rv = num(rec.get(end))
    if rv is None:
        return None
    if rec.get('exact_interval'):
        tol = 0.55 * u
        alts = rec.get(end + '_alts') or {}
        cands = [('primary', rv)] + [(k, num(v)) for k, v in alts.items() if k in PCT_METHODS and num(v) is not None]
        for name, cv in cands:
            if abs(cv - pv) <= tol + 1e-12:
                return dict(ok=True, rv=cv, d=cv - pv, tol=tol, how='exact:' + name)
        return dict(ok=False, rv=rv, d=rv - pv, tol=tol, how='exact')
    sd = num(rec.get(end + '_sd'))
    if sd is not None and sd > 0:
        tol = max(0.55 * u, 4.0 * sd)
        how = 'redraw:4sd'
    else:
        tol = None
        how = 'redraw:no-sd'
    return dict(ok=None, rv=rv, d=rv - pv, tol=tol, how=how, sd=sd)


def main(argc: int, *argv: str) -> int:
    lst = json.load(open(argv[1]))
    items = lst['items'] if isinstance(lst, dict) else lst
    recs = load_recomputed(argv[2])
    byid = {it['id']: it for it in items}
    out = []
    for it in items:
        row = dict(id=it['id'], line=it.get('line'), kind=it['kind'], group=it.get('group', ''),
                   printed=dict(point=it.get('point'), lo=it.get('lo'), hi=it.get('hi')), desc=it.get('desc', ''))
        if it['kind'] not in ('R', 'C', 'A'):
            row['cls'] = 'NOT IN SCOPE'
            out.append(row)
            continue
        cand = recs.get(it['id'], [])
        src = it['id']
        if not cand and it.get('dup_of'):
            cand = recs.get(it['dup_of'], [])
            src = it['dup_of']
        if not cand:
            row.update(cls='CANNOT RECOMPUTE', reason='no recomputation returned for this row')
            out.append(row)
            continue
        rec = cand[0]
        if src != it['id']:
            # Fallback to the repeated row: only if both rows print the same value, or exactly its
            # negative (e.g. 'raises it by 15.3%' repeating a gain of -15.3); then sign and ends are mirrored.
            a, _ = parse(it.get('point'))
            b, _ = parse(byid[src].get('point'))
            if a is not None and b is not None and a == -b and a != 0 and rec.get('status') == 'computed':
                rec = dict(rec, point=-num(rec.get('point')) if num(rec.get('point')) is not None else None,
                           lo=-num(rec['hi']) if num(rec.get('hi')) is not None else None,
                           hi=-num(rec['lo']) if num(rec.get('lo')) is not None else None,
                           lo_sd=rec.get('hi_sd'), hi_sd=rec.get('lo_sd'), lo_alts=None, hi_alts=None)
                row['mirrored'] = True
            elif a != b:
                row.update(cls='CANNOT RECOMPUTE', reason='row not recomputed itself; the row it repeats prints another value')
                out.append(row)
                continue
        if len(cand) > 1:
            row['also'] = [c['_group_file'] for c in cand[1:]]
        row['source_row'] = src
        row['group_file'] = rec['_group_file']
        row['ambiguity'] = rec.get('ambiguity', '')
        if rec.get('status') != 'computed':
            row.update(cls='CANNOT RECOMPUTE', reason=rec.get('cannot_reason') or rec.get('note') or 'not computed')
            out.append(row)
            continue
        fields, missing = {}, []
        pv, u = parse(it.get('point'))
        if pv is not None:
            rv = num(rec.get('point'))
            if rv is None:
                missing.append('point')
            else:
                ok, d, tol = check_point(pv, u, rv, it.get('about', False), it.get('bound', ''))
                fields['point'] = dict(ok=ok, printed=pv, rv=rv, d=d, tol=tol)
        for end in ('lo', 'hi'):
            ev, eu = parse(it.get(end))
            if ev is None:
                continue
            r = check_end(ev, eu, rec, end)
            if r is None:
                missing.append(end)
                continue
            r['printed'] = ev
            if r['ok'] is None:
                if r['tol'] is None:
                    lo_v, _ = parse(it.get('lo'))
                    hi_v, _ = parse(it.get('hi'))
                    width = abs(hi_v - lo_v) if (lo_v is not None and hi_v is not None) else 0.0
                    r['tol'] = max(0.55 * eu, 0.05 * width)
                    r['how'] = 'redraw:fallback-5%width'
                r['ok'] = abs(r['d']) <= r['tol'] + 1e-12
                if r.get('sd'):
                    r['z'] = r['d'] / r['sd']
            fields[end] = r
        row['fields'] = fields
        if not fields:
            row.update(cls='CANNOT RECOMPUTE', reason='recomputation returned no value for the printed fields: ' + ','.join(missing))
        elif all(f['ok'] for f in fields.values()):
            row['cls'] = 'AGREES'
            if missing:
                row['partial'] = 'not recomputed: ' + ','.join(missing)
        else:
            row['cls'] = 'DIFFERS'
            row['bad_fields'] = [k for k, f in fields.items() if not f['ok']]
            if missing:
                row['partial'] = 'not recomputed: ' + ','.join(missing)
        out.append(row)
    json.dump(out, open(argv[3], 'w'), indent=1, ensure_ascii=False)
    from collections import Counter
    c = Counter(r['cls'] for r in out)
    print(dict(c))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
