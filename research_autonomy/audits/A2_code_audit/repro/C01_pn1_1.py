"""C01_pn1 candidate 1: the paper cites 'PN part 2' (code/paper_numbers.py) for MoGe-2's RELLIS-3D error .234 -> .479
(PAPER_DRAFT.md:293 and :461). Check (a) whether any PN/PN2/PN3/ND/ND2 output prints .234 or .479 and whether a NUMBERS row holds them,
(b) recompute the two values with the ORIGINAL table() of paper_numbers.py (the same photo table part 2 uses for its gains),
(c) show part 2's point gains over MoGe-2 on the Gate 1 sets come out of that same table.
Read-only; no RNG needed (point values only)."""
import os
import re
import sys
import numpy as np

RA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, f'{RA}/code')
    import paper_numbers as pn
    print('(a) which stored outputs print .234 or .479 (as a value token)')
    outs = ['code/paper_numbers.out.txt', 'code/paper_numbers_2.out.txt', 'code/paper_numbers_3.out.txt',
            'code/x12/e28_without_diode.out.txt', 'code/x12/e28_without_diode_2.out.txt']
    tok = re.compile(r'(?<![\d.])0?\.(234|479)(?!\d)')
    for o in outs:
        hits = [i+1 for i, l in enumerate(open(f'{RA}/{o}')) if tok.search(l)]
        print(f'  {o}: {len(hits)} lines {hits[:10]}')
    rows = [l.split('|')[1].strip() for l in open(f'{RA}/reports/NUMBERS.md') if l.startswith('| N') and tok.search(l.split('|')[3] if l.count('|') > 3 else '')]
    print(f'  reports/NUMBERS.md rows whose Value holds .234 or .479: {rows}')
    part2 = open(f'{RA}/code/paper_numbers.out.txt').read().split('\n2. ')[1].split('\n3. ')[0]
    print(f'  PN part 2 has {len(part2.splitlines())} lines; mentions of "moge2 error"/"own error": {bool(re.search("own error|error of moge", part2, re.I))}')
    for o in ('experiments/X6_claim1/CLAIM2_RULING.md', 'experiments/X18_information_ladder/RESULT.md', 'experiments/X6_claim1/LINES_RESULT.md'):
        hits = [i+1 for i, l in enumerate(open(f'{RA}/{o}')) if '.234' in l and '.479' in l]
        print(f'  {o}: lines with both .234 and .479: {hits}')

    print('\n(b) MoGe-2 mean |e| on the Gate 1 sets, ORIGINAL paper_numbers.table() (as in part 2: names, seven=False)')
    names = [pn.M2, pn.MA, pn.UD, pn.UK, pn.FG, 'ensemble']; col = {m: i for i, m in enumerate(names)}
    T = {a: {s: v for s, v in pn.table(None, a, names, False).items() if v} for a in 'UK'}
    for a in 'UK':
        for s, G in T[a].items():
            pl = np.mean([np.abs(p[:, col[pn.M2]]).mean() for p in G]); ph = np.abs(np.concatenate([p[:, col[pn.M2]] for p in G])).mean()
            print(f'  {a} {s}: {sum(len(p) for p in G)} photos, {len(G)} places | places equal {pn.t(pl, 3)} | photos equal {pn.t(ph, 3)}')
    T1 = {a: {s: v for s, v in pn.table(None, a, [pn.M2], False).items() if v} for a in 'UK'}
    for a in 'UK':
        G = T1[a]['RELLIS-3D']; print(f'  moge2 alone (no intersection), {a} RELLIS-3D: places equal {pn.t(np.mean([np.abs(p[:, 0]).mean() for p in G]), 3)}')

    print('\n(c) part 2 point gains over MoGe-2 from the same table (ORIGINAL gain(), point value only; printed: UniK3D K 23.7, UniDepthV2 K 37.5, without RELLIS-3D -17.2 / -2.4)')
    g = np.random.default_rng(0)
    for m in (pn.UK, pn.UD):
        print(f'  {m}: K {pn.gain(T["K"], col[m], col[pn.M2], g, n=10)[0]:.1f}; K without RELLIS-3D {pn.gain(T["K"], col[m], col[pn.M2], g, sets=["ZEDD", "FIORD"], n=10)[0]:.1f}')
    print('\nverdict input: the values .234 / .479 are reproduced from the stored records with the original code; no PN/PN2/PN3/ND/ND2 output and no NUMBERS row prints them,'
          '\nso "PN part 2" is not their source; their printed source is CLAIM2_RULING.md table 1 (and X18 RESULT.md:84).')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
