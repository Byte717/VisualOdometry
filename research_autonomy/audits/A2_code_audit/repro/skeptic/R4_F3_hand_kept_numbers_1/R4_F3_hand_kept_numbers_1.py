"""Skeptic check of the locked-ETH3D disclosure count (draft 10, lines 359 and 505).
Reads only text records (paper, DECISIONS, X12 SPEC/trace, E28 draws); never opens accuracy.csv
or any per-photo file, so no locked-scene value is read here."""
import re
from pathlib import Path

RA = Path(__file__).resolve().parents[5]


def lines(p):
    return (RA / p).read_text().splitlines()


def main(argc: int, *argv: str) -> int:
    paper = lines('reports/PAPER_DRAFT.md')
    print('== paper draft header:', paper[1][:40])
    for n in (359, 505):
        t = paper[n - 1]
        for pat in (r'seen more than once, in one case with all 81 of them',
                    r'In one check of baselines[^.]*\.', r'had scored nine photos[^.]*\.',
                    r'Twice we saw[^.]*\.', r'all three still break our rule'):
            m = re.search(pat, t)
            if m:
                print(f'L{n}: "{m.group(0)}"')
    s4 = paper[504]
    print('S4 mentions Metric3D / .117 / our archive over 454:',
          'Metric3D' in s4, '.117' in s4, 'archive' in s4)
    dec = lines('DECISIONS.md')
    for i, t in enumerate(dec, 1):
        if t.startswith('- 2026-12-23 D104 (21:27'):
            m = re.search(r'Seen: [^)]*\)[^)]*\)', t)
            print(f'DECISIONS:{i} D104: "{m.group(0)}"')
        if ' D182 ' in t:
            print(f'DECISIONS:{i} D182: "{t[t.index("**"):t.index("**", t.index("**") + 2) + 2]}"')
    spec = lines('experiments/X12_reasoned_ideas/SPEC.md')
    print('X12 SPEC:197:', spec[196][:170])
    tr = lines('experiments/X12_reasoned_ideas/E28_trace.md')
    print('E28_trace:61:', tr[60])
    e2 = lines('experiments/X12_reasoned_ideas/E28_second_draw.md')
    print('E28_second_draw:49 (paper case "search of old records"):', e2[48][:200])
    # cases with all 81 locked photos: five-model panel (N288, 454) + Metric3D archive (454)
    cases = {'five-model published panel (N288, 454 photos)': 81,
             'Metric3D archive .117 (D104, 454 photos, 13 scenes)': 81,
             'Table 6 last row / edges agent (D111)': 9,
             'search of old records (E28_second_draw)': 9}
    print('cases:', len(cases), ' with all 81:', sum(v == 81 for v in cases.values()))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
