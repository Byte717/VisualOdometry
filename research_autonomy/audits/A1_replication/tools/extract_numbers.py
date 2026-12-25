"""A1: mechanical extraction of every number printed in the body of PAPER_DRAFT.md.

Comments (<!-- -->), the reference list and Appendix A are skipped. Names that
contain digits (MoGe-2, NYUv2, Table 4, section 5.5, [12], X22 ...) are masked
first. A value followed by an interval "[lo, hi]" is one item. Table cells are
items with their row label and column header. Output: JSON list of items.
"""
import json
import re

MINUS = '\u2212'
NUM = r'[' + MINUS + r'+\-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)'
INTERVAL = r'\[\s*(?P<lo>' + NUM + r')\s*,\s*(?P<hi>' + NUM + r')\s*\]'
ITEM = re.compile(
    r'(?P<pt>' + NUM + r')(?P<unit>\s*(?:%|points|pixels|px|degrees|m\b|ms\b|cm\b)?)'
    r'(?:\s*' + INTERVAL + r')?'
    r'|' + INTERVAL.replace('?P<lo>', '?P<lo2>').replace('?P<hi>', '?P<hi2>'))

MASKS = [
    r'MoGe-[23]', r'UniDepthV2(?:-L)?', r'UniK3D(?:-L)?', r'FoundationGeo-1\.1', r'Depth Pro 2', r'DINOv3',
    r'iBims-1', r'NYUv2', r'ETH3D', r'RELLIS-3D', r'Argoverse 2', r'A2D2', r'Molmo3-4B', r'Qwen3\.5-9B',
    r'SigLIP 2', r'Metric3D v2', r'Depth Anything 3', r'TartanAir V2', r'ScanNet\+\+', r'3D', r'ViT-[BLSG]',
    r'\bX\d+\b', r'\bD\d+\b', r'\bN\d+\b', r'\bK\d+\b', r'\bE28\b', r'\bS\d\b', r'Tables? S?\d+(?: and S?\d+)?',
    r'[Ss]ections? \d(?:\.\d)?(?:(?:, | and | to )(?:\d(?:\.\d)?|S\d))*',
    r'\((?:\d\.\d|S\d)(?:(?:, | and | to )(?:\d\.\d|S\d|here))*\)', r'\(\d\.\d and here\)',
    r'\[\d+(?:, \d+)*\](?!\s*%)', r'\bissue \d+', r'\bversion 2\b', r'\bFigure \d', r'eq\. \(\d+\)',
    r'\b(?:19|20)\d\d\b', r'\b\d+ December\b', r'Appendix [A-G]', r'Table F\.1',
    r'\bH\+', r'C1', r'PA1', r'TB1', r'arxiv[^ ]*', r'2:1',
]
MASK = re.compile('|'.join('(?:%s)' % m for m in MASKS))


def strip_comments(lines):
    out, inside = [], False
    for ln in lines:
        s, i = '', 0
        while i < len(ln):
            if not inside and ln.startswith('<!--', i):
                inside = True
                i += 4
            elif inside and ln.startswith('-->', i):
                inside = False
                i += 3
            else:
                s += (ln[i] if not inside else ' ')
                i += 1
        out.append(s)
    return out


def masked(s):
    return MASK.sub(lambda m: '\x00' * len(m.group(0)), s)


def items_in(text, raw):
    res = []
    for m in ITEM.finditer(text):
        g = m.groupdict()
        if g.get('lo2') is not None:
            res.append(dict(point=None, lo=raw[m.start('lo2'):m.end('lo2')], hi=raw[m.start('hi2'):m.end('hi2')],
                            unit='', span=(m.start(), m.end())))
        else:
            res.append(dict(point=raw[m.start('pt'):m.end('pt')], lo=g['lo'], hi=g['hi'],
                            unit=(g['unit'] or '').strip(), span=(m.start(), m.end())))
    return res


def section_of(lines, idx):
    for j in range(idx, -1, -1):
        if lines[j].startswith('#'):
            return lines[j].lstrip('#').strip()
    return ''


def main(argc: int, *argv: str) -> int:
    paper, out = argv[1], argv[2]
    raw_lines = open(paper, encoding='utf-8').read().split('\n')
    lines = strip_comments(raw_lines)
    items = []
    in_refs = False
    table_hdr, table_name = None, ''
    for i, ln in enumerate(lines):
        if ln.startswith('## References'):
            in_refs = True
        if ln.startswith('## Supplement'):
            in_refs = False
        if in_refs or not ln.strip():
            if not ln.strip():
                table_hdr = None
            continue
        if ln.startswith('**Table') or ln.startswith('| Line |'):
            pass
        m = re.match(r'\*\*(Table [S\d]+)\.', ln)
        if m:
            table_name = m.group(1)
        if ln.startswith('|'):
            cells = [c.strip() for c in ln.strip().strip('|').split('|')]
            if table_hdr is None:
                table_hdr = cells
                continue
            if set(''.join(cells)) <= set('-: '):
                continue
            label = cells[0]
            for ci, cell in enumerate(cells):
                for it in items_in(masked(cell), cell):
                    it.update(line=i + 1, kind_hint='table', table=table_name if table_name else 'table@%d' % (i + 1),
                              row=label, col=table_hdr[ci] if ci < len(table_hdr) else '?', context=cell)
                    del it['span']
                    items.append(it)
            continue
        table_hdr = None
        mk = masked(ln)
        for it in items_in(mk, ln):
            a, b = it.pop('span')
            it.update(line=i + 1, kind_hint='prose', table='', row='', col='',
                      context=ln[max(0, a - 160):min(len(ln), b + 80)].strip())
            items.append(it)
    for it in items:
        it['section'] = section_of(raw_lines, it['line'] - 1)
    json.dump(items, open(out, 'w'), ensure_ascii=False, indent=1)
    print(len(items), 'items;', sum(1 for x in items if x['lo'] is not None), 'with interval')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
