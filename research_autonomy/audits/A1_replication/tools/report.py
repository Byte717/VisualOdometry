"""A1: write results.csv and the data part of RESULT.md from COMPARE.json, LIST.json and the diagnoses.

Usage: python -I report.py   (run inside the A1_replication folder)
Writes results.csv, RESULT_tables.md (included into RESULT.md by hand-written text) and diagnoses.json.
"""
import collections
import csv
import glob
import json


def fmt(v, nd=4):
    if v is None:
        return ''
    if isinstance(v, (int, float)):
        return f'{v:.{nd}g}'
    return str(v)


def main(argc: int, *argv: str) -> int:
    L = {r['id']: r for r in json.load(open('LIST.json'))['items']}
    C = json.load(open('COMPARE_FINAL.json'))
    diag = {}
    for fn in sorted(glob.glob('diagnose/*/diagnosis.json')):
        for r in json.load(open(fn))['rows']:
            diag[r['id']] = r
    json.dump(diag, open('diagnoses.json', 'w'), indent=1, ensure_ascii=False)

    with open('results.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'line', 'section', 'kind', 'group', 'class', 'printed_point', 'printed_lo', 'printed_hi',
                    'recomputed_point', 'recomputed_lo', 'recomputed_hi', 'failed_fields', 'partial', 'repeats',
                    'cannot_reason', 'cause', 'description'])
        for r in C:
            it = L[r['id']]
            f = r.get('fields', {})
            d = diag.get(r['id'], {})
            w.writerow([r['id'], it['line'], it['section'], r['kind'], r['group'], r['cls'],
                        it['point'] or '', it['lo'] or '', it['hi'] or '',
                        fmt(f.get('point', {}).get('rv')), fmt(f.get('lo', {}).get('rv')), fmt(f.get('hi', {}).get('rv')),
                        ','.join(r.get('bad_fields', [])), r.get('partial', ''), it['dup_of'],
                        (r.get('reason') or '')[:400], d.get('cause', ''), (it['desc'] or '')[:300]])

    out = []
    cls = collections.Counter(r['cls'] for r in C)
    out.append('| Class | Rows |\n|---|---:|')
    for k in ('AGREES', 'DIFFERS', 'CANNOT RECOMPUTE', 'NOT IN SCOPE'):
        out.append(f'| {k} | {cls[k]} |')
    out.append(f'| **All** | {len(C)} |')

    out.append('\n**By kind** (R result, C count, A arithmetic)\n\n| Kind | AGREES | DIFFERS | CANNOT RECOMPUTE |\n|---|---:|---:|---:|')
    for k in 'RCA':
        c = collections.Counter(r['cls'] for r in C if r['kind'] == k)
        out.append(f'| {k} | {c["AGREES"]} | {c["DIFFERS"]} | {c["CANNOT RECOMPUTE"]} |')

    out.append('\n**By part of the paper**\n\n| Group | AGREES | DIFFERS | CANNOT RECOMPUTE |\n|---|---:|---:|---:|')
    for g in sorted({r['group'] for r in C if r['group']}):
        c = collections.Counter(r['cls'] for r in C if r['group'] == g)
        out.append(f'| {g} | {c["AGREES"]} | {c["DIFFERS"]} | {c["CANNOT RECOMPUTE"]} |')

    # headline rows: abstract, contributions, tables 1-7 and S-tables
    def is_head(r):
        it = L[r['id']]
        return it['line'] <= 45 or bool(it['table'])
    hc = collections.Counter(r['cls'] for r in C if r['kind'] in 'RCA' and is_head(r))
    out.append(f'\n**Abstract, contributions and all tables** (rows of kinds R, C, A): AGREES {hc["AGREES"]}, '
               f'DIFFERS {hc["DIFFERS"]}, CANNOT RECOMPUTE {hc["CANNOT RECOMPUTE"]}.')
    ic = collections.Counter(r['cls'] for r in C if r['kind'] in 'RCA' and L[r['id']]['lo'])
    out.append(f'\n**Rows with an interval:** AGREES {ic["AGREES"]}, DIFFERS {ic["DIFFERS"]}, CANNOT RECOMPUTE {ic["CANNOT RECOMPUTE"]}.')

    out.append('\n## Every DIFFERS row\n')
    out.append('| id | where | printed | recomputed (blind) | failed | cause | explanation |\n|---|---|---|---|---|---|---|')
    for r in C:
        if r['cls'] != 'DIFFERS':
            continue
        it = L[r['id']]
        f = r['fields']
        pr = (it['point'] or '') + (f' [{it["lo"]}, {it["hi"]}]' if it['lo'] else '')
        rc = fmt(f.get('point', {}).get('rv')) + (f' [{fmt(f["lo"]["rv"])}, {fmt(f["hi"]["rv"])}]' if 'lo' in f and 'hi' in f else '')
        d = diag.get(r['id'], {})
        where = (it['table'] + ' ' + it['row'][:30] + ' / ' + it['col'][:30]) if it['table'] else ('l.' + str(it['line']) + ' ' + it['section'][:30])
        ex = (d.get('explanation', '') + (' Source: ' + d['source_value'] + ' (' + d['source_where'] + ')' if d.get('source_value') else '')).replace('|', '/').replace('\n', ' ')
        out.append(f'| {r["id"]} | {where.replace("|", "/")} | {pr} | {rc} | {",".join(r["bad_fields"])} | {d.get("cause", "")} | {ex[:700]} |')

    out.append('\n## Every CANNOT RECOMPUTE row\n')
    out.append('| id | line | kind | printed | what is missing |\n|---|---|---|---|---|')
    for r in C:
        if r['cls'] != 'CANNOT RECOMPUTE':
            continue
        it = L[r['id']]
        out.append(f'| {r["id"]} | {it["line"]} | {r["kind"]} | {it["point"] or ""} | {(r.get("reason") or "").replace("|", "/").replace(chr(10), " ")[:300]} |')
    open('RESULT_tables.md', 'w').write('\n'.join(out) + '\n')
    print(dict(cls), dict(hc), dict(ic), len(diag))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
