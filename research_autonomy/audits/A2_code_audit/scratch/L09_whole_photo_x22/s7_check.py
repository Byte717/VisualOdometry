"""L09: Table S7 of the paper against judge.out.txt, cell by cell (cut, whole: 'seven sets'; whole without DIODE: 'without DIODE'; change: 'change of the gain').
usage: python s7_check.py <RA root>"""
import re, sys
def num(s): return s.replace('−', '-').replace('[-.', '[-0.').replace(' .', ' 0.').replace('[.', '[0.').replace('-.', '-0.')
def main(argc, *argv):
    root = argv[1]; P = open(f'{root}/reports/PAPER_DRAFT.md').read(); J = open(f'{root}/experiments/X22_table5_uncut/judge.out.txt').read()
    t = P[P.index('**Table S7.'):]; t = t[:t.index('<!--')]
    rows = [r for r in t.split('\n') if r.startswith('| ') and '---' not in r][1:]
    blk = {}
    for name in ('seven sets', 'without DIODE'):
        b = J[J.index('\n' + name + ':'):]; b = b[:b.index('\n\n', 2)]
        for line in b.split('\n')[2:]:
            m = re.match(r'\s+(\S+) (\S+): (.*) \| (.*) \| (.*)', line)
            if m: blk[name, m[1], m[2]] = (m[3], m[4])
    ch = {}
    b = J[J.index('change of the gain over MoGe-2'):]; b = b[:b.index('\n\n')]
    for line in b.split('\n')[1:]:
        m = re.match(r'\s+(\S+) (\S+): (.*)', line); ch[m[1], m[2]] = m[3]
    b = J[J.index('VERDICTS'):]
    for m in re.finditer(r'2\. (\S+), no camera, over MoGe-2.*\n    change from cut to whole, over MoGe-2: (.*) points; over MoGe-2 plus the constant: (.*) points', b): ch['U+', m[1]] = m[3]
    M = {'MoGe-2 plus the constant, over MoGe-2': 'const', 'MetricAnything, over MoGe-2': 'metricanything_pointmap', 'MetricAnything, over MoGe-2 plus the constant': 'metricanything_pointmap', 'UniK3D-L': 'unik3d', 'FoundationGeo-1.1': 'foundationgeo', 'UniDepthV2-L': 'unidepth_v2'}
    cam = None; plus = False; bad = 0
    for r in rows:
        c = [x.strip() for x in r.strip('|').split('|')]; lab = c[0]
        if lab.startswith('*True camera:*'): cam = 'K'; lab = lab.split('*')[-1].strip()
        if lab.startswith('*Unknown camera:*'): cam = 'U'; plus = False; lab = lab.split('*')[-1].strip()
        if 'plus the constant' in lab and lab.startswith('MetricAnything'): plus = True
        m = M[lab]; col = (cam + '+') if plus and m != 'const' else cam
        want = (blk['seven sets', col, m][0], blk['seven sets', col, m][1], blk['without DIODE', col, m][1], ch.get((col, m)) if col != 'U+' else ch.get(('U+', m)))
        got = tuple(num(x) for x in c[1:5])
        ok = all(num(g) == num(w) for g, w in zip(got, want)); bad += not ok
        print('ok ' if ok else 'DIFF', cam, col, m, got, '' if ok else want)
    print('cells differing:', bad); return 0
if __name__ == '__main__':
    argv = sys.argv; exit(main(len(argv), *argv))
