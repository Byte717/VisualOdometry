"""C04_pn3_truth candidate 2: Table 2, Wanderland row, 'Single photos run from .015 too far to .16 too near'
(code/paper_numbers_3.py:52-54, list `one`, printed 'single photos, all notes'). The Table 2 caption says ranges run over
two measures: the middle value of a photo and the pull on a model that scatters by 10%. `one` holds the 10%-scatter
values ('push') of size.md (.086), review_numbers.md (.089, -.015) and ways.md (.131), but of stable.md only the
perfect-model column of photo 1 (.13, .16, taken from review_numbers.md's summary). stable.md section 5 gives for the
same photo, with 10% scatter, -.14 to -.17.
(a) run the ORIGINAL faults() and read the printed range; take `one` from the original source;
(b) add stable.md's 10%-scatter readings (the measure the caption names) and recompute."""
import ast
import contextlib
import inspect
import io
import os
import re
import sys

RA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
norm = lambda s: ' '.join(s.split())


def main(argc: int, *argv: str) -> int:
    sys.path.insert(0, f'{RA}/code')
    import paper_numbers_3 as pn3
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        pn3.faults()
    line = [l for l in buf.getvalue().splitlines() if 'single photos, all notes' in l][0]
    printed = re.search(r'single photos, all notes: from (\.\d+) too far to (\.\d+) too near', line).groups()
    print(f'(a) ORIGINAL faults(): single photos, all notes: from {printed[0]} too far to {printed[1]} too near')
    print(f'    same line in the stored code/paper_numbers_3.out.txt: {line in open(f"{RA}/code/paper_numbers_3.out.txt").read()}')
    one = ast.literal_eval(re.search(r'one = (\[[^\]]*\])', inspect.getsource(pn3.faults)).group(1))
    print(f'    `one` from the original source: {one}')
    print(f'    min {min(one)}, max {max(one)} -> printed {pn3.t(-min(one), 3)} too far, {pn3.t(max(one), 3)} too near')
    paper = norm(open(f'{RA}/reports/PAPER_DRAFT.md').read())
    print(f"    PAPER_DRAFT.md: 'Single photos run from .015 too far to .16 too near': {'Single photos run from .015 too far to .16 too near' in paper}")
    print(f"    caption: 'Ranges run over our separate readings and over two measures: the middle value of a photo, and the pull on a model that scatters by 10% inside a photo': "
          f"{'Ranges run over our separate readings and over two measures: the middle value of a photo, and the pull on a model that scatters by 10% inside a photo' in paper}")

    st = norm(open(f'{RA}/experiments/X6_claim1/after_misfit/stable.md').read())
    rows = ['| Foot 1 | -.13 to -.16 | -.14 to -.17 | by a second, simpler reading -.06 to -.52: sign sure, size not |',
            '| Foot 2 / Foot 3 | -.02 to -.03 / -.03 to -.07 | -.02 / -.01 to -.06 | second reading -.01 to -.03 / -.02 to -.03 |']
    print('\n(b) stable.md section 5, "Where the fault really was (judge\'s values), all cells, signed" (columns: perfect model | 10% scatter):')
    for r in rows:
        print(f'    {r}  [in stable.md: {r in st}]')
    print("    review_numbers.md, the source the script checks for stable: '.13 to .16 (`stable`)' - only the perfect-model column")
    push = [.14, .17, .02, .01, .06]          # stable's 10%-scatter readings, too near (signs as in the table: all negative = too near)
    fixed = one+push
    print(f'    with stable\'s 10%-scatter readings added: from {pn3.t(-min(fixed), 3)} too far to {pn3.t(max(fixed), 3)} too near  -> paper would read ".17 too near"')
    print(f'    (for information) stable left out entirely: from {pn3.t(-min([x for x in one if x not in (.13, .16)]), 3)} too far to {pn3.t(max([x for x in one if x not in (.13, .16)]), 3)} too near')
    print(f'    (for information) also counting stable\'s second reading, which its note calls "sign sure, size not": to {pn3.t(max(fixed+[.52]), 3)} too near')
    print('\nVerdict: under the rule the caption states (both measures, all notes) the near end is .17, not .16. The far end .015 is unchanged.')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
