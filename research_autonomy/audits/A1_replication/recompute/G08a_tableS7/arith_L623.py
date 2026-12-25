"""Row L623.1 (kind A): largest |difference| between an interval end of the Table S7 'Cut (published)' column
and the matching end in Table 5, from the numbers printed in the paper (lines 277-283 and 627-640).
Also, as a side check, the same difference against our own recomputed cut-column ends (boot_out.json)."""
import json
import re

PAPER = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/reports/PAPER_DRAFT.md'
OUT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G08a_tableS7'
NUM = r'([−-]?\d*\.?\d+)'
CELL = re.compile(NUM + r'\s*\[' + NUM + r',\s*' + NUM + r'\]')


def f(s):
    return float(s.replace('−', '-'))


def cells(line):
    return [tuple(f(x) for x in m) for m in CELL.findall(line)]


def main(argc: int, *argv: str) -> int:
    lines = open(PAPER, encoding='utf-8').read().split('\n')
    t5 = {}
    for ln in range(277, 284):
        row = lines[ln - 1]
        name = row.split('|')[1].strip()
        t5[name] = row
    # Table 5 cells: col0 unknown over MoGe-2, col1 unknown over MoGe-2+c, col3 true camera over MoGe-2
    t5c = {}
    for name, row in t5.items():
        parts = [p.strip() for p in row.split('|')[2:-1]]
        t5c[name] = parts
    key = {'MoGe-2 plus one constant': 'c', 'MetricAnything': 'MA', 'UniK3D-L': 'UK', 'FoundationGeo-1.1': 'FG',
           'UniDepthV2-L': 'UD'}
    t5map = {}
    for name, parts in t5c.items():
        if name not in key:
            continue
        k = key[name]
        def p(cell):
            c = cells(cell)
            return c[0] if c else None
        t5map[('U', k, 'moge2')] = p(parts[0])
        t5map[('U', k, 'moge2c')] = p(parts[1])
        t5map[('K', k, 'moge2')] = p(parts[3])
    s7rows = [(627, 'K', 'c', 'moge2'), (628, 'K', 'MA', 'moge2'), (629, 'K', 'UK', 'moge2'), (630, 'K', 'FG', 'moge2'),
              (631, 'K', 'UD', 'moge2'), (632, 'U', 'c', 'moge2'), (633, 'U', 'MA', 'moge2'), (634, 'U', 'UK', 'moge2'),
              (635, 'U', 'FG', 'moge2'), (636, 'U', 'UD', 'moge2'), (637, 'U', 'MA', 'moge2c'),
              (638, 'U', 'UK', 'moge2c'), (639, 'U', 'FG', 'moge2c'), (640, 'U', 'UD', 'moge2c')]
    boot = json.load(open(OUT + '/boot_out.json'))['rows']
    diffs, diffs_own, pts = [], [], []
    for ln, cam, k, ref in s7rows:
        s7 = cells(lines[ln - 1])[0]
        t = t5map[(cam, k, ref)]
        d = (abs(s7[1] - t[1]), abs(s7[2] - t[2]))
        diffs.append((max(d), ln, s7, t))
        pts.append(abs(s7[0] - t[0]))
        b = boot[f'L{ln}.1']
        diffs_own.append(max(abs(b['lo'] - t[1]), abs(b['hi'] - t[2])))
        print(ln, cam, k, ref, 'S7', s7, 'T5', t, 'end diffs', [round(x, 2) for x in d])
    mx = max(diffs)
    res = {'max_end_diff_printed': round(mx[0], 6), 'at_line': mx[1], 'max_point_diff_printed': max(pts),
           'max_end_diff_own_cut_vs_T5_printed': max(diffs_own)}
    print(res)
    json.dump(res, open(OUT + '/arith_L623.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
