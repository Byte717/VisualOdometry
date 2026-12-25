"""Check every per-cell, G1, noise-floor and per-place number in ../compare.out.txt against recount_values.json,
at the precision compare.out.txt prints. Reads text only; imports nothing from code/."""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def same(printed, value):
    s = printed.strip()
    dec = len(s.split('.')[1]) if '.' in s else 0
    return ('%.*f' % (dec, value)) in (s, s.lstrip('+')) or ('%+.*f' % (dec, value)) == s


def main(argc: int, *argv: str) -> int:
    v = json.load(open(os.path.join(HERE, 'recount_values.json')))
    txt = open(os.path.join(os.path.dirname(HERE), 'compare.out.txt')).read().splitlines()
    checked = 0
    bad = []
    cell_re = re.compile(r'^\s+(\S+)\s+(\S+)\s+([UK])\s+n\s+(\d+)\s+middle \|d\| (\S+)\s+mean d (\S+)\s+largest \|d\| (\S+) \((\S+?)/(.+)\)'
                         r'\s+photos \|d\|>\.02 (\d+)\s+share \|d\|>\.002 (\S+)\s+n_truth (\S)\s+n (\S)\s+fed (\S)\s+tokens (\S)\s+-> (\S+)')
    g1_re = re.compile(r'^\s+(\S+)\s+([UK])\s+n 40 missing (\d+)\s+middle \|d\| (\S+)\s+sets (.*)$')
    nf_re = re.compile(r'^\s+(\S+)\s+([UK])\s+n 40\s+middle \|d\| (\S+)\s+largest \|d\| (\S+)\s+photos \|d\|>\.02 (\d+)')
    pl_re = re.compile(r'^\s+(\S+)\s+n\s+(\d+)\s+middle \|d\| (\S+)\s+largest (\S+)$')
    section = None
    ncell = ng1 = nnf = npl = 0
    for line in txt:
        if line.startswith('Cells, frame W'):
            section = 'cells'
        elif line.startswith('G1 '):
            section = 'g1'
        elif 'Noise floor' in line:
            section = 'noise'
        elif 'per place, HAMMER' in line:
            section = 'HAMMER'
        elif 'per place, KITTI' in line:
            section = 'KITTI'
        elif 'camera effect' in line:
            section = None
        m = cell_re.match(line) if section == 'cells' else None
        if m:
            s, mod, c = m.group(1), m.group(2), m.group(3)
            r = v['cells']['%s|%s|%s' % (s, mod, c)]
            ncell += 1
            pairs = [('n', str(r['n']) == m.group(4)), ('mid', same(m.group(5), r['mid'])), ('mean', same(m.group(6), r['mean'])),
                     ('max', same(m.group(7), r['max'])), ('argmax', m.group(9) == r['argmax']), ('over', int(m.group(10)) == r['over']),
                     ('share', same(m.group(11), r['share'])), ('ntr', (m.group(12) == '=') == r['ntr']),
                     ('n=', (m.group(13) == '=') == r['neq']), ('fed', (m.group(14) == '=') == r['fed']),
                     ('tok', (m.group(15) == '=') == r['tok']), ('status', m.group(16) == r['status'])]
            for name, okk in pairs:
                checked += 1
                if not okk:
                    bad.append((line.strip()[:60], name, r))
            continue
        m = g1_re.match(line) if section == 'g1' else None
        if m:
            ng1 += 1
            checked += 1
            if not same(m.group(4), v['g1']['%s|%s' % (m.group(1), m.group(2))]):
                bad.append(('g1', m.group(1), m.group(2), m.group(4)))
            continue
        m = nf_re.match(line) if section == 'noise' else None
        if m:
            nnf += 1
            r = v['noise']['%s|%s' % (m.group(1), m.group(2))]
            for printed, val in ((m.group(3), r[0]), (m.group(4), r[1])):
                checked += 1
                if not same(printed, val):
                    bad.append(('noise', m.group(1), m.group(2), printed, val))
            checked += 1
            if int(m.group(5)) != r[2]:
                bad.append(('noise over', m.group(1), m.group(2)))
            continue
        m = pl_re.match(line) if section in ('HAMMER', 'KITTI') else None
        if m:
            npl += 1
            r = v['place']['%s|%s' % (section, m.group(1))]
            checked += 3
            if int(m.group(2)) != r[0] or not same(m.group(3), r[1]) or not same(m.group(4), r[2]):
                bad.append(('place', section, m.group(1), m.group(2), m.group(3), m.group(4), r))
    print('parsed cells %d, G1 rows %d, noise rows %d, place rows %d; values checked %d; mismatches %d' % (
        ncell, ng1, nnf, npl, checked, len(bad)))
    for b in bad:
        print('  MISMATCH', b)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
