"""A1-I2: bind the frozen A1 rows (LIST.json, draft 10) to the printed values of another draft.

usage: python -I rebind.py OLD_PAPER NEW_PAPER LIST.json OUT_LIST.json
Table cells map by table, row label, column header and position in the cell; prose numbers by their surrounding
text with all numbers masked (exact first, then the best fuzzy match above .80, one to one); number words by the
text around the word in the old draft. Rows that cannot be mapped get kind 'U' (not compared) and are listed;
nothing is guessed."""
import collections
import difflib
import importlib.util
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('xn', os.path.join(os.path.dirname(HERE), 'tools', 'extract_numbers.py'))
xn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(xn)

WORDS = dict(none=0, zero=0, one=1, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10, eleven=11,
             twelve=12, thirteen=13, fourteen=14, fifteen=15, sixteen=16, seventeen=17, eighteen=18, nineteen=19, twenty=20,
             once=1, twice=2)
WRE = re.compile(r'\b(' + '|'.join(WORDS) + r')\b', re.I)
DIG = re.compile(r'\d')


def extract(path):
    raw = open(path, encoding='utf-8').read().split('\n')
    lines = xn.strip_comments(raw)
    tmp = os.path.join(HERE, 'scratch', 'rebind_extract.json')
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    xn.main(3, 'x', path, tmp)
    items = json.load(open(tmp))
    k = collections.Counter()
    for x in items:
        k[x['line']] += 1
        x['id'] = 'L%d.%d' % (x['line'], k[x['line']])
    # local anchors of prose numbers: the 50 characters right before and after the number, digits masked
    spans = {}
    for i, ln in enumerate(lines):
        if ln.strip() and not ln.startswith('|'):
            spans[i + 1] = [it['span'] for it in xn.items_in(xn.masked(ln), ln)]
    for x in items:
        if x['kind_hint'] == 'prose':
            sp = spans.get(x['line'], [])
            j = int(x['id'].split('.')[1]) - 1
            if j < len(sp):
                a, b = sp[j]
                t = lines[x['line'] - 1]
                x['left'], x['right'] = mask(t[max(0, a - 50):a]), mask(t[b:b + 50])
    return lines, items


def mask(s):
    return DIG.sub('#', s or '')


def norm(s):
    return re.sub(r'\s+', ' ', (s or '').replace('*', '')).strip().lower()


def word_anchor(lines, line_no, value, rank):
    text = lines[line_no - 1]
    occ = [m for m in WRE.finditer(text) if WORDS[m.group(1).lower()] == value]
    if rank >= len(occ):
        return None
    m = occ[rank]
    return dict(left=mask(text[max(0, m.start() - 45):m.start()]), right=mask(text[m.end():m.end() + 45]))


def main(argc: int, *argv: str) -> int:
    old_paper, new_paper, list_path, out_path = argv[1:5]
    L = json.load(open(list_path))
    rows = L['items']
    old_lines, old_items = extract(old_paper)
    new_lines, new_items = extract(new_paper)
    old_by_id = {x['id']: x for x in old_items}
    new_tab = collections.defaultdict(list)
    for x in new_items:
        if x['kind_hint'] == 'table':
            new_tab[(x['table'], norm(x['row']), norm(x['col']))].append(x)
    old_tab = collections.defaultdict(list)
    for x in old_items:
        if x['kind_hint'] == 'table':
            old_tab[(x['table'], norm(x['row']), norm(x['col']))].append(x)
    mapping, used = {}, set()
    # tables
    for key, olds in old_tab.items():
        news = new_tab.get(key, [])
        if len(news) == len(olds):
            for o, n in zip(olds, news):
                mapping[o['id']] = n
                used.add(n['id'])
    # prose: exact masked context first
    new_prose = [x for x in new_items if x['kind_hint'] == 'prose']
    by_ctx = collections.defaultdict(list)
    for x in new_prose:
        by_ctx[mask(x['context'])].append(x)
    pending = []
    for o in old_items:
        if o['kind_hint'] != 'prose' or o['id'] in mapping:
            continue
        c = by_ctx.get(mask(o['context']), [])
        c = [x for x in c if x['id'] not in used]
        if len(c) == 1:
            mapping[o['id']] = c[0]
            used.add(c[0]['id'])
        else:
            pending.append(o)
    # prose: fuzzy, one to one, best first
    cands = []
    for o in pending:
        if 'left' not in o:
            continue
        scored = []
        for n in new_prose:
            if n['id'] in used or 'left' not in n:
                continue
            l = difflib.SequenceMatcher(None, o['left'], n['left'], autojunk=False)
            r = difflib.SequenceMatcher(None, o['right'], n['right'], autojunk=False)
            if l.quick_ratio() + r.quick_ratio() < 1.5:
                continue
            scored.append((l.ratio() + r.ratio(), n['id']))
        scored.sort(reverse=True)
        if scored and scored[0][0] >= 1.5 and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.1):
            cands.append((scored[0][0], o['id'], scored[0][1]))
    cands.sort(reverse=True)
    new_by_id = {x['id']: x for x in new_items}
    for r, oid, nid in cands:
        if oid in mapping or nid in used:
            continue
        mapping[oid] = new_by_id[nid]
        used.add(nid)
    # number words
    wmap = {}
    rank = collections.Counter()
    new_occ = [(i + 1, m) for i, t in enumerate(new_lines) for m in WRE.finditer(t)]
    for r in rows:
        if r.get('source') != 'number word (classifier)' or r['kind'] not in 'RCA':
            continue
        try:
            fv = float(str(r['point']).replace('\u2212', '-'))
        except (TypeError, ValueError):
            continue
        if fv != int(fv):
            continue
        v = int(fv)
        a = word_anchor(old_lines, r['line'], v, rank[(r['line'], v)])
        rank[(r['line'], v)] += 1
        if not a:
            continue
        best = []
        for ln, m in new_occ:
            t = new_lines[ln - 1]
            le, ri = mask(t[max(0, m.start() - 45):m.start()]), mask(t[m.end():m.end() + 45])
            s = difflib.SequenceMatcher(None, a['left'], le).ratio() + difflib.SequenceMatcher(None, a['right'], ri).ratio()
            best.append((s, ln, m.group(1)))
        best.sort(reverse=True)
        if best and best[0][0] >= 1.7 and (len(best) == 1 or best[0][0] - best[1][0] > 0.15):
            wmap[r['id']] = dict(line=best[0][1], word=best[0][2], value=WORDS[best[0][2].lower()])
    out, unmapped = [], []
    for r in rows:
        r = dict(r)
        if r['kind'] in 'RCA':
            if r.get('source') == 'number word (classifier)':
                w = wmap.get(r['id'])
                if w:
                    r.update(point=str(w['value']), rebind=dict(line=w['line'], word=w['word']))
                else:
                    r['kind'] = 'U'
            else:
                n = mapping.get(r['id'])
                if n:
                    r.update(point=n['point'], lo=n['lo'], hi=n['hi'], rebind=dict(new_id=n['id'], line=n['line']))
                else:
                    r['kind'] = 'U'
            if r['kind'] == 'U':
                unmapped.append(r['id'])
        out.append(r)
    json.dump(dict(L, items=out, rebound_from=new_paper, unmapped=unmapped), open(out_path, 'w'), indent=1, ensure_ascii=False)
    n_scope = sum(1 for r in rows if r['kind'] in 'RCA')
    print(f'in scope {n_scope}; mapped {n_scope - len(unmapped)}; unmapped {len(unmapped)}', unmapped[:30])
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
