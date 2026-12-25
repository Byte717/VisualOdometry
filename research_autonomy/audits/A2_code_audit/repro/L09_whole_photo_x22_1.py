"""A2 / L09_whole_photo_x22, candidate 1: two values behind the one label ".0407".
X22 (code/x22/judge.py, after.py) and X17 (code/x17/judge.py) add the rounded .0407; e28 (code/x12/e28_without_diode.py) and
X16 (code/x16/same_photos.py, beside_constant.py, via D.CONST) add the stored fit of results/r4_C1/verdict.json, .04074357.
(a) every producer with its ORIGINAL constant -> its stored output must come back (whole text compared);
(b) every producer with the OTHER value (X22/X17 -> .040744; e28/X16 -> .0407), same seeds and draws;
then every row of reports/NUMBERS.md quoted from these outputs: does its quoted text still stand, and is the row cited in the paper.
Read-only: imports the original modules, patches only the module constant in memory, writes nothing.
usage: python L09_whole_photo_x22_1.py"""
import contextlib
import importlib.util
import io
import json
import os
import re
import sys

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'


def run(f, *args):
    b = io.StringIO(); here = os.getcwd()
    with contextlib.redirect_stdout(b):
        f(len(args), *args)
    os.chdir(here); return b.getvalue()


def main(argc: int, *argv: str) -> int:
    for p in ('code/x22', 'code/x12', 'code/x16'): sys.path.insert(0, f'{RA}/{p}')
    import e28_without_diode as D
    import judge as J22  # code/x22/judge.py (first on the path)
    import after as A22
    import same_photos as SP
    import beside_constant as BC
    assert J22.__file__.endswith('code/x22/judge.py') and A22.J is J22 and SP.D is D and BC.P.D is D
    s = importlib.util.spec_from_file_location('x17_judge', f'{RA}/code/x17/judge.py'); J17 = importlib.util.module_from_spec(s); s.loader.exec_module(J17)
    FIT = json.load(open(f'{RA}/results/r4_C1/verdict.json'))['shift']; R = .0407
    print(f'constants in the code as loaded: x22/judge {J22.CONST}, x17/judge {J17.CONST}, e28 (and X16 through it) {D.CONST}; verdict.json shift {FIT!r}')
    x22, x17 = f'{RA}/results/x22', f'{RA}/results/x17/records.jsonl'
    jobs = [  # name, stored output, how many stored lines the run must give back, setter, original, other, runner
        ('x22 judge', 'experiments/X22_table5_uncut/judge.out.txt', None, lambda v: setattr(J22, 'CONST', v), R, FIT, lambda: run(J22.main, 'judge.py', x22, x17)),
        ('x22 after', 'experiments/X22_table5_uncut/after.out.txt', None, lambda v: setattr(J22, 'CONST', v), R, FIT, lambda: run(A22.main, 'after.py', x22)),
        ('x17 judge', 'experiments/X17_feeding_steps/judge.out.txt', None, lambda v: setattr(J17, 'CONST', v), R, FIT, lambda: run(J17.main, 'judge.py', x17)),
        ('e28', 'code/x12/e28_without_diode.out.txt', None, lambda v: setattr(D, 'CONST', v), FIT, R, lambda: run(D.main, 'e28_without_diode.py')),
        ('x16 same_photos', 'experiments/X16_benchmark_cutouts/same_photos.out.txt', 71, lambda v: setattr(D, 'CONST', v), FIT, R, lambda: run(SP.main, 'same_photos.py')),  # stored file has an extra part made with results/mb (no constant in it)
        ('x16 beside_constant', 'experiments/X16_benchmark_cutouts/beside_constant.out.txt', None, lambda v: setattr(D, 'CONST', v), FIT, R, lambda: run(BC.main, 'beside_constant.py')),
    ]
    paper = open(f'{RA}/reports/PAPER_DRAFT.md').read(); cited = set()
    for c in re.findall(r'<!--(.*?)-->', paper, re.S):
        for a, b in re.findall(r'N(\d+)(?: to N(\d+))?', c): cited |= set(range(int(a), int(b or a)+1))
    rows = [r for r in (l.split(' | ') for l in open(f'{RA}/reports/NUMBERS.md') if re.match(r'\| N\d+ ', l))]
    total = {}
    for name, stored, nlines, put, orig, other, go in jobs:
        put(orig); a = go(); put(other); b = go(); put(orig)
        want = open(f'{RA}/{stored}').read(); w = want if nlines is None else ''.join(want.splitlines(True)[:nlines])
        print(f'\n==== {name}: constant {orig:.6f} (original) -> {other:.6f}\n(a) original run gives the stored {stored} back: {a == w}' + ('' if nlines is None else f' (first {nlines} lines)'))
        assert a == w, f'{name}: the original run does not give the stored output back'
        al, bl = a.splitlines(), b.splitlines(); assert len(al) == len(bl); ch = [(x, y) for x, y in zip(al, bl) if x != y]
        print(f'(b) lines that change: {len(ch)} of {len(al)}')
        for r in rows:
            f = r[3].strip().strip('`'); k = r[4].strip()
            if f != stored or not k.startswith('`text "'): continue
            key = k[7:k.rindex('"')].replace('\\|', '|'); n = int(r[0].strip('| N'))
            key = ' '.join(key.split()); na, nb = ' '.join(a.split()), ' '.join(b.split())  # a key may run over a line end
            if key not in na and nlines is not None and key in ' '.join(want.split()): continue  # quoted from the part made with results/mb, no constant there
            assert key in na, (r[0], key)
            if key in nb: continue
            g = lambda x: ' '.join(x.split()); hit = [(x, y) for x, y in ch if g(x) and (g(x) in key or key in g(x))]  # the changed lines that the quoted text covers
            hit = hit or [(x, y) for x, y in ch if any(len(q) > 10 and q in g(x) for q in key.split(' | '))]
            total[n] = (name, n in cited, r[2].strip())
            print(f'   N{n} ({"cited in the paper" if n in cited else "NOT cited in the paper"}), printed {r[2].strip()}' + ''.join(f'\n      original: {x.strip()}\n      other   : {y.strip()}' for x, y in hit))
    print('\nSUMMARY: NUMBERS rows whose quoted text no longer stands with the other value of the constant')
    for n, (name, c, v) in sorted(total.items()): print(f'   N{n} [{name}] {"cited" if c else "not cited"}: printed {v}')
    print(f'   {len(total)} rows, {sum(c for _, c, *_ in total.values())} cited in the paper')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
