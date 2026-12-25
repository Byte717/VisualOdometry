"""A1: merge the extracted numbers and the classifiers' rows into LIST.json and LIST.md (the frozen list).

Usage: python -I build_list.py all_items.json classified.json groups.json header.md OUTDIR
"""
import collections
import json

ABOUT = {'L97.1', 'L193.2', 'L194.2', 'L194.6', 'L197.1', 'L197.2', 'L204.1', 'L253.1', 'L323.4', 'L351.2',
         'L352.1', 'L509.1', 'L509.3', 'L524.3', 'L534.10', 'L538.1', 'L546.7', 'L566.3', 'L566.5', 'L566.11'}
BOUND_LE = {'L187.4', 'L195.11', 'L195.12', 'L354.6', 'L354.8', 'L544.8', 'L568.6', 'L590.1', 'L590.2', 'L590.5',
            'L590.8', 'L609.2', 'L609.3', 'L621.3', 'L623.1', 'L651.14', 'L651.16'}
BOUND_GE = {'L99.6', 'L169.4', 'L555.9', 'L556.9', 'L561.9', 'L562.9'}
KIND_FIX = {'L75.1': 'M', 'L113.1': 'M', 'L113.2': 'M', 'L113.3': 'M', 'L113.4': 'M', 'L113.5': 'M', 'L113.6': 'M'}
GROUP_FIX = {'L75.2': 'G14b_misc', 'L75.4': 'G11_cameras', 'L144.w1': 'G09_s8_cuts',
             'L353.w1': 'G08b_s8_whole_text', 'L353.w4': 'G08b_s8_whole_text', 'L353.w5': 'G08b_s8_whole_text',
             'L359.w1': 'G14a_records', 'L359.1': 'G14a_records', 'L359.w2': 'G14a_records', 'L359.w3': 'G14a_records',
             'L368.w1': 'G05_sec53_text', 'L368.w2': 'G05_sec53_text', 'L374.w1': 'G05_sec53_text',
             'L374.w3': 'G02_sec55_cut', 'L374.w4': 'G02_sec55_cut', 'L374.w8': 'G02_sec55_cut', 'L374.w9': 'G02_sec55_cut',
             'L374.w6': 'G08b_s8_whole_text', 'L374.w7': 'G08b_s8_whole_text',
             'L16.w3': 'G08b_s8_whole_text', 'L16.8': 'G08b_s8_whole_text', 'L16.9': 'G08b_s8_whole_text',
             'L39.w1': 'G06_sec51_table1'}


def main(argc: int, *argv: str) -> int:
    allit = {x['id']: x for x in json.load(open(argv[1]))}
    cls = json.load(open(argv[2]))
    groups = json.load(open(argv[3]))
    header = open(argv[4]).read()
    outdir = argv[5]

    def line_of(k):
        x = cls[k]
        return x.get('line') or int(k[1:].split('.')[0])

    def grp_of_line(ln):
        for g in groups:
            for a, b in g['lines']:
                if a <= ln <= b:
                    return g['g']
        return None

    def kind(k):
        return KIND_FIX.get(k, cls[k]['kind'])

    def canon(k, seen=()):
        d = cls[k]['dup_of']
        if d and d in cls and d not in seen and kind(d) in 'RCA':
            return canon(d, seen + (k,))
        return k

    rows = []
    for k, x in cls.items():
        ex = allit.get(k)
        r = dict(id=k, line=line_of(k), section=(ex or {}).get('section', ''), kind=kind(k),
                 point=(ex['point'] if ex else (x.get('point') or None)),
                 lo=(ex['lo'] if ex else (x.get('lo') or None)), hi=(ex['hi'] if ex else (x.get('hi') or None)),
                 unit=(ex or {}).get('unit', ''), table=(ex or {}).get('table', ''), row=(ex or {}).get('row', ''),
                 col=(ex or {}).get('col', ''), source='extracted' if ex else 'number word (classifier)',
                 desc=x['desc'], dup_of=x['dup_of'], note=x['note'], context=(ex or {}).get('context', ''),
                 about=k in ABOUT, bound=('le' if k in BOUND_LE else 'ge' if k in BOUND_GE else ''))
        if r['kind'] in 'RCA':
            c = canon(k)
            r['group'] = GROUP_FIX.get(k) or GROUP_FIX.get(c) or grp_of_line(line_of(c)) or grp_of_line(r['line'])
            if r['group'] is None:
                raise SystemExit('no group for ' + k)
        else:
            r['group'] = ''
        rows.append(r)

    def sk(r):
        a, b = r['id'][1:].split('.')
        return (int(a), 0 if b[0].isdigit() else 1, int(''.join(ch for ch in b if ch.isdigit()) or 0))
    rows.sort(key=sk)
    json.dump(dict(paper='research_autonomy/reports/PAPER_DRAFT.md',
                   paper_sha256='bd938390f18cdf3d774272b7f47bfa2662a8a87254d9a0eb234aba2bda18b6c3',
                   commit='3060e39', n_rows=len(rows), items=rows),
              open(outdir + '/LIST.json', 'w'), ensure_ascii=False, indent=1)

    kc = collections.Counter(r['kind'] for r in rows)
    gc = collections.Counter(r['group'] for r in rows if r['group'])
    md = [header, '\n## Counts\n',
          f'{len(rows)} rows: ' + ', '.join(f'{k} {kc[k]}' for k in 'RCAMLT') +
          f'. In scope for recomputation (R, C, A): {sum(kc[k] for k in "RCA")}. Of these, '
          f'{sum(1 for r in rows if r["kind"] in "RCA" and r["dup_of"])} repeat another row. '
          f'{sum(1 for r in rows if r["kind"] in "RCA" and r["lo"])} in-scope rows carry an interval.\n',
          '\n| Group | Rows | What |\n|---|---:|---|']
    for g in groups:
        md.append(f'| {g["g"]} | {gc[g["g"]]} | {g["title"]} |')
    md.append('\n## Rows\n\nPrinted values as in the paper. "≥"/"≤": the paper states a bound; "~": the paper says about. '
              'The description is cut at 220 characters here; LIST.json has it in full, with the classifier\'s note.\n')
    for g in [None] + [x['g'] for x in groups]:
        sel = [r for r in rows if (r['group'] == g if g else not r['group'])]
        md.append(f'\n### {g if g else "Not in scope (kinds M, L, T)"} ({len(sel)} rows)\n')
        md.append('| id | kind | printed | dup of | description |\n|---|---|---|---|---|')
        for r in sel:
            pr = (r['point'] or '') + (f' [{r["lo"]}, {r["hi"]}]' if r['lo'] else '')
            pr = ('~' if r['about'] else '') + ('≤ ' if r['bound'] == 'le' else '≥ ' if r['bound'] == 'ge' else '') + pr
            d = (r['desc'] or (r['table'] + ' ' + r['row'] + ' / ' + r['col'] if r['table'] else r['context'][-120:]))
            d = d.replace('|', '/').replace('\n', ' ')
            md.append(f'| {r["id"]} | {r["kind"]} | {pr} | {r["dup_of"]} | {d[:220]}{"…" if len(d) > 220 else ""} |')
    open(outdir + '/LIST.md', 'w').write('\n'.join(md) + '\n')
    print(len(rows), dict(kc), dict(gc))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
