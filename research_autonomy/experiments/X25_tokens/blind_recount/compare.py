"""Compares the two programs of X25 line by line: judge.out.txt (code/x25/judge.py) and recount.out.txt (blind_recount/recount.py, other seeds). usage: python compare.py"""
import os
import re
import sys

N = {'MetricAnything': 'metricanything_pointmap', 'UniK3D-L': 'unik3d', 'FoundationGeo-1.1': 'foundationgeo', 'UniDepthV2-L': 'unidepth_v2', 'constant': 'const'}


def main(argc: int, *argv: str) -> int:
    here = os.path.dirname(os.path.abspath(__file__)); num = r'([+-]?\d+\.\d+) \[ *([+-]?\d+\.\d+), *([+-]?\d+\.\d+)\]'; J, R = {}, {}; group = frame = None
    for l in open(f'{here}/../judge.out.txt').read().split('\n'):
        if l.startswith('=== '): group = 'scans' if 'as in Table 5' in l else 'scenes' if 'by its 6' in l else 'six' if l.startswith('=== six') else None
        if l in (' whole photos', ' cut photos'): frame = l.split()[0]
        m = re.match(rf'  (\S+)\s+(\S+): {num} \| {num} \| {num} \| (.+?) -> (.+?) \| same words with other seeds (\d+), (\d+)', l)
        if group and m and '(description)' not in l: g = m.groups(); J[group, frame, g[1], g[0]] = ([float(x) for x in g[2:11]], g[11], g[12], int(g[13]) >= 19, int(g[14]) >= 19)
    for l in open(f'{here}/recount.out.txt').read().split('\n'):
        m = re.match(r'(WHOLE|CUT) photos, (?:seven sets, DIODE by (scans|scenes)|(six) sets)', l)
        if m: frame, group = m[1].lower(), m[2] or 'six'
        m = re.match(rf'  (\S+), (\S+)\s+{num}\s+(ahead|behind|not shown)\s+(\d+)/20\s+{num}\s+(ahead|behind|not shown)\s+(\d+)/20\s+{num}', l)
        if m: g = m.groups(); R[group, frame, N[g[0]], g[1]] = ([float(x) for x in g[2:5]+g[7:10]+g[12:15]], g[5], g[10], int(g[6]) >= 19, int(g[11]) >= 19)
    print(len(J), 'verdict lines in judge.out.txt,', len(R), 'in recount.out.txt, the same ones:', set(J) == set(R)); both = sorted(set(J) & set(R)); bad = 0; point = end = 0.
    for k in both:
        a, b = J[k], R[k]; point = max(point, *(abs(a[0][i]-b[0][i]) for i in (0, 3, 6))); end = max(end, *(abs(a[0][i]-b[0][i]) for i in (1, 2, 4, 5, 7, 8))); shown = [x[0][7] > 0 or x[0][8] < 0 for x in (a, b)]
        if a[1:3] != b[1:3]: bad += 1; print('  another WORD', k, a[1:3], b[1:3])
        if a[3:] != b[3:]: print('  steady in one program only', k, a[3:], b[3:])
        if shown[0] != shown[1]: bad += 1; print('  change shown in one program only', k, a[0][6:], b[0][6:])
    print(f'largest difference of a point {point:.2f}, of an interval end {end:.2f} (points of gain; other random numbers); lines with another word or another "shown": {bad}'); return int(bad > 0 or set(J) != set(R) or len(J) != 102)


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
