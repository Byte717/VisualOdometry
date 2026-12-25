"""T01 #3: R2.D is classed informative against a bar of 0 that no pre-registered rule sets (RULES.md:37).
The extraction itself says 'No numeric bar was pre-registered' (bar_fixed_before_result 'unknown'); the blind recount left it empty.
The same extraction gives R3.ws3's unregistered added score no bar. Original: bar 0. Fixed: bar None, as RULES:37 and cond_class give."""
import copy

from _t01_common import load, tally, line, cond_class, unit_class


def main(argc: int, *argv: str) -> int:
    ext, ids, gate = load()
    base = {i: ext[i] for i in ids}
    print('ORIGINAL (R2.D bar 0 from the ledger question):\n  ' + tally(base))
    print('Evidence:')
    line('reasonedIdeas/other_directions_checks/power_audit/RULES.md', 37)
    c = base['R2.D']['conditions'][0]
    print(f"    extraction R2.D: bar {c['bar']!r}, bar_fixed_before_result {c['bar_fixed_before_result']!r}, bar_source {c['bar_source']!r}")
    print(f"    extraction R2.D problems: {base['R2.D']['problems'][:60]!r}")
    for k in ('R3.ws3',):
        for cc in base[k]['conditions']:
            if str(cc.get('bar_fixed_before_result')) != 'yes':
                print(f"    same extraction, {k}: {cc['name'][:70]!r} bar {cc['bar']!r} -> {cond_class(cc)}")
    line('research_autonomy/experiments/R2/PROTOCOL.md', 60, None, 200)
    line('research_autonomy/context/driver/R2_directive.md', 63, None, 260)
    fixed = copy.deepcopy(base)
    fixed['R2.D']['conditions'][0]['bar'] = None
    print(f"  R2.D class: original {unit_class(base['R2.D'])}, without an unregistered bar {unit_class(fixed['R2.D'])} (blind recount: unreadable)")
    print('FIXED (no pre-registered bar -> unreadable):\n  ' + tally(fixed))
    out = {i: base[i] for i in ids if i != 'R2.D'}
    print('ALSO (R2.D left out as a control with no kill rule):\n  ' + tally(out))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
