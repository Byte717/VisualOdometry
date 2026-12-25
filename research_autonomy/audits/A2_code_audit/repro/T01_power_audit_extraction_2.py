"""T01 #2: the four gate stops (R4.B1-B3, K44) are counted as kills although no frozen selection step picks them.
RULES.md steps 1-3 select by kill/fail words; their ledger rows, RESULT titles and D64 say 'stopped' / 'STOP'.
Original: all 43 units. Fixed: the registered procedure, without units.json's gate_stop units."""
import json
import os
import re

from _t01_common import RA, load, tally, line

WORDS = re.compile(r'kill|KILL|killed|KILLED|fail|FAIL|fails|FAILS|failed|rejected|missed')


def main(argc: int, *argv: str) -> int:
    ext, ids, gate = load()
    base = {i: ext[i] for i in ids}
    print('ORIGINAL (with the gate stops):\n  ' + tally(base))
    print('Evidence (RULES step 1 word list applied to the ledger statuses; step 2 to the RESULT titles):')
    led = {json.loads(r)['id']: json.loads(r) for r in open(os.path.join(RA, 'EXPERIMENT_LEDGER.jsonl')) if r.strip()}
    for k in ('R4.B1', 'R4.B2', 'R4.B3', 'X5.K44'):
        st = led[k]['status']
        print(f'    ledger {k}: status {st!r} -> kill word: {bool(WORDS.search(st))}')
    for p in ('experiments/R4_final/B_sources/RESULT.md', 'experiments/X5/K44/RESULT.md'):
        txt = open(os.path.join(RA, p)).read()
        head = '\n'.join(txt.split('\n')[:3])
        print(f'    {p}: first lines have a kill word: {bool(WORDS.search(head))}; anywhere in file: {bool(WORDS.search(txt))}')
    line('research_autonomy/DECISIONS.md', 75, None, 150)
    line('reasonedIdeas/other_directions_checks/power_audit/RESULT.md', 98)
    print(f'  gate_stop units: {sorted(gate)} -> classes {[ (i, __import__("classify").unit_class(ext[i])) for i in sorted(gate)]}')
    fixed = {i: ext[i] for i in ids if i not in gate}
    print('FIXED (registered selection, steps 1-3):\n  ' + tally(fixed))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
