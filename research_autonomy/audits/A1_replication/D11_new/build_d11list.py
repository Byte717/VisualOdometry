"""D11_new: merge the extracted new numbers of draft 11 (0c1aa34) and the classifiers' rows into LIST_D11NEW.json and
LIST_D11NEW.md (frozen list). Tolerances, blindness and the positive control are those of A1 (../LIST.md).
usage: python -I build_d11list.py CLASSIFIER_OUTPUT.json OUTDIR"""
import collections
import json
import sys

GROUPS = [  # (group, title, line ranges in draft 11)
    ('N1_front_methods', 'Abstract, introduction, related work, sections 3 and 4, conclusion', [(1, 153), (383, 402)]),
    ('N2_51_53_S1_S2', 'Sections 5.1 to 5.3 and S1, S2 (5.2 is closed: kind X)', [(154, 270), (473, 488)]),
    ('N3_54_56_S3_S5_6', 'Sections 5.4 to 5.6, 6, S3, S4, S5', [(271, 382), (489, 555)]),
    ('N4_S6_S7', 'S6 the camera of DIODE, S7 the measured depth on the photos', [(556, 605)]),
    ('N5_S8', 'S8 how the photos were cut', [(606, 690)]),
    ('N6_S9_text', 'S9 text around Table S8', [(691, 718)]),
    ('N7_tableS8_a', 'Table S8, first half of the rows', [(719, 740)]),
    ('N8_tableS8_b', 'Table S8, second half of the rows and its notes', [(741, 774)]),
]


def main(argc: int, *argv: str) -> int:
    res = json.load(open(argv[1]))['result']
    outdir = argv[2]
    ext = {x['id']: x for x in json.load(open(outdir + '/new_items.json'))}
    cls = {}
    for r in res:
        for x in (r['result'] or {}).get('items', []):
            cls[x['id']] = x
    missing = [k for k in ext if k not in cls]
    rows = []
    for k, x in cls.items():
        e = ext.get(k)
        line = x.get('line') or int(k[1:].split('.')[0])
        r = dict(id=k, line=line, section=(e or {}).get('section', ''), kind=x['kind'],
                 point=(e['point'] if e else x.get('point')), lo=(e or {}).get('lo'), hi=(e or {}).get('hi'),
                 unit=(e or {}).get('unit', ''), table=(e or {}).get('table', ''), row=(e or {}).get('row', ''),
                 col=(e or {}).get('col', ''), source='extracted' if e else 'number word (classifier)',
                 desc=x['desc'], dup_of=x['dup_of'] if x['dup_of'] in cls else '', note=x['note'],
                 context=(e or {}).get('context', ''), about=False, bound='')
        r['group'] = ''
        if r['kind'] in 'RCA':
            for g, _, rngs in GROUPS:
                if any(a <= line <= b for a, b in rngs):
                    r['group'] = g
        rows.append(r)

    def sk(r):
        a, b = r['id'][1:].split('.')
        return (int(a), 0 if b[0].isdigit() else 1, int(''.join(ch for ch in b if ch.isdigit()) or 0))
    rows.sort(key=sk)
    json.dump(dict(paper='research_autonomy/reports/PAPER_DRAFT.md at 0c1aa34', n_rows=len(rows), items=rows,
                   missing_from_classifiers=missing), open(outdir + '/LIST_D11NEW.json', 'w'), ensure_ascii=False, indent=1)
    kc = collections.Counter(r['kind'] for r in rows)
    gc = collections.Counter(r['group'] for r in rows if r['group'])
    md = ['# D11_new: frozen list of the numbers new in paper draft 11 (0c1aa34), for blind replication', '',
          'Frozen before any recomputation. The numbers are those of draft 11 (commit 0c1aa34, sha256 of the paper '
          '7ab5e7de…5261) that no frozen A1 row covers after binding (I2_twin). Tolerances, kinds, blindness and the '
          'positive control are those of A1 (`../LIST.md`), with one more kind: X = Table 2 or section 5.2, closed data '
          '(D131), not recomputed. Row ids are M<line>.<k> (draft-11 line numbers).', '',
          f'{len(rows)} rows: ' + ', '.join(f'{k} {kc[k]}' for k in 'RCAMLTX') + f'. In scope: {sum(kc[k] for k in "RCA")}. '
          f'Extracted numbers without a classifier row: {len(missing)}.', '', '| Group | Rows | What |', '|---|---:|---|']
    for g, t, _ in GROUPS:
        md.append(f'| {g} | {gc[g]} | {t} |')
    md.append('\n## Rows\n\n| id | kind | group | printed | dup of | description |\n|---|---|---|---|---|---|')
    for r in rows:
        pr = (r['point'] or '') + (f' [{r["lo"]}, {r["hi"]}]' if r['lo'] else '')
        d = (r['desc'] or r['context'][-100:]).replace('|', '/').replace('\n', ' ')
        md.append(f'| {r["id"]} | {r["kind"]} | {r["group"]} | {pr} | {r["dup_of"]} | {d[:200]} |')
    open(outdir + '/LIST_D11NEW.md', 'w').write('\n'.join(md) + '\n')
    print(len(rows), dict(kc), dict(gc), 'missing', len(missing))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
