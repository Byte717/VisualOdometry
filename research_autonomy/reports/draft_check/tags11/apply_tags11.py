"""Adds the rows and the comments of tags11.json (in the same folder) to NUMBERS.md and PAPER_DRAFT.md. All or nothing: at the first doubt neither file is changed.

usage: python apply_tags11.py NUMBERS.md PAPER_DRAFT.md            applies
       python apply_tags11.py NUMBERS.md PAPER_DRAFT.md --check    only says whether it would work

Stops if an "old" text is not in the draft exactly once (the draft may have changed; each such edit is listed: repair or delete it in tags11.json), if two edits overlap, if an id is already in NUMBERS.md,
if a comment of an edit names a row that does not exist, if a comment would stand inside another one or inside an ending block, or if the printed text (draft without comments) would change by a byte.
Afterwards run reports/check_numbers.py and code/endings_test.py."""
import json
import os
import re
import sys

ID = re.compile(r'^\| ([A-Z]+\d+) \|', re.M); COMMENT = re.compile(r'<!--.*?-->', re.S)


def printed(s):
    return re.sub(r'\s*<!--.*?-->', '', s, flags=re.S)


def named(s):
    """Rows that the comments of s name; "N467 to N473" counts as all seven."""
    out = set()
    for c in COMMENT.findall(s):
        out |= set(re.findall(r'\bN\d{3}\b', c))
        for a, b in re.findall(r'\bN(\d{3}) to N(\d{3})\b', c):
            out |= {f'N{i:03d}' for i in range(int(a), int(b)+1)}
    return out


def blocks(s):
    return re.findall(r'<!-- ending:(.*?) -->\n(.*?)\n<!-- end -->', s, re.S)


def merge(numbers, draft, rows, edits):
    """New texts of both files and the list of faults."""
    bad, spans = [], []
    for i, e in enumerate(edits):
        n = draft.count(e['old'])
        done = e['new'] in draft                                        # "old" is often a part of "new", so it can stand there once although the edit is already in
        if n != 1 or done:
            why = 'already applied' if done else f'"old" stands there {n} times'
            bad.append(f'edit {i} no longer fits ({why})\n      old: {e["old"]}\n      new: {e["new"]}')
        else:
            a = draft.index(e['old']); spans.append((a, a+len(e['old']), i))
    spans.sort(); bad += [f'edits {x[2]} and {y[2]} overlap' for x, y in zip(spans, spans[1:]) if x[1] > y[0]]
    ids = ID.findall(numbers); new = [ID.match(r)[1] for r in rows]
    bad += [f'row {i} is already in NUMBERS.md' for i in new if i in ids]+[f'row {i} stands twice in tags11.json' for i in sorted({i for i in new if new.count(i) > 1})]
    last = [m.start() for m in ID.finditer(numbers)]
    if not last:
        bad.append('no rows found in NUMBERS.md')
    if bad:
        return None, None, bad
    out = draft
    for a, b, i in reversed(spans):
        out = out[:a]+edits[i]['new']+out[b:]
    end = numbers.find('\n', last[-1]); head, tail = (numbers, '') if end < 0 else (numbers[:end], numbers[end+1:]); table = head+'\n'+'\n'.join(rows)+'\n'+tail
    if printed(out) != printed(draft):
        bad.append('the printed text would change')
    if any('<!--' in c[4:] for c in COMMENT.findall(out)) or out.count('<!--') != out.count('-->'):
        bad.append('a comment would stand inside another one')
    if blocks(out) != blocks(draft):
        bad.append('the text inside an ending block would change')
    bad += [f'a new comment names {i}, which is no row of NUMBERS.md' for i in sorted(set().union(*[named(e['new']) for e in edits])-set(ids)-set(new))]+[f'row {i} would be named by no comment' for i in sorted(set(new)-named(out))]
    return table, out, bad


def main(argc: int, *argv: str) -> int:
    files = [a for a in argv[1:] if not a.startswith('--')]; flags = [a for a in argv[1:] if a.startswith('--')]
    if len(files) != 2 or set(flags)-{'--check'}:
        print(__doc__); return 2
    T = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tags11.json'), encoding='utf-8')); rows, edits = T['rows'], T['comments']
    old = [open(f, encoding='utf-8', newline='').read() for f in files]; *new, bad = merge(*old, rows, edits)
    if bad:
        print(f'NOTHING CHANGED: {len(bad)} faults'); print('\n'.join('  '+b for b in bad)); return 1
    if flags:
        print(f'would work: {len(rows)} rows, {len(edits)} edits, printed text the same'); return 0
    for f, s in zip(files, new):                                        # both copies are complete before a file is replaced
        open(f+'.tags11', 'w', encoding='utf-8', newline='').write(s)
    for f in files:
        os.replace(f+'.tags11', f)
    print(f'done: {len(rows)} rows added to {files[0]}, {len(edits)} edits in {files[1]}, printed text the same'); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
