"""EFFICIENCY-1 self-test: the mark logic and the ratio on made-up data (no real errors read).
usage: python selftest.py <repo root>"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eff1  # noqa: E402

FAILS = []


def check(name, ok):
    print(('ok   ' if ok else 'FAIL ') + name)
    if not ok:
        FAILS.append(name)


def main(argc: int, *argv: str) -> int:
    e28 = eff1.setup(argv[1]); S = e28.SEVEN
    rng = np.random.default_rng(1)
    ds = np.repeat(S, 60); block = np.array([f'{s}{i % 12}' for s in S for i in range(60)])
    em = rng.normal(0, .12, len(ds))
    r = eff1.ratio(e28, em, em, ds, block, S)
    check('ratio: same errors give R = 1 with zero width', abs(r[0]-1) < 1e-12 and abs(r[1]-1) < 1e-12 and abs(r[2]-1) < 1e-12)
    r = eff1.ratio(e28, 1.10*em, em, ds, block, S)
    check('ratio: errors 10% larger give R = 1.10 exactly', abs(r[0]-1.10) < 1e-9)
    few = {m: em + rng.normal(0, .01, len(ds)) for m in eff1.MEMBERS}; most = {m: em.copy() for m in eff1.MEMBERS}
    off = eff1.offset_members({m: v + .05 for m, v in few.items()}, most, ds, block)
    check('offsets: a constant +.05 on every member is removed by the cross-fitted offset', all(abs(np.mean(off[m] - few[m])) < .002 for m in eff1.MEMBERS))
    ok = dict(L=(1.0, .99, 1.02), W=(1.0, .99, 1.02))
    check('mark PASS', eff1.mark(ok, ok, (5, 1, 9), True, True, True) == 'PASS')
    check('mark KILL by the gain', eff1.mark(ok, ok, (5, -1, 9), True, True, True) == 'KILL')
    bad = dict(L=(1.06, 1.04, 1.08), W=(1.0, .99, 1.02))
    check('mark KILL by R with offset', eff1.mark(bad, bad, (5, 1, 9), True, True, True) == 'KILL')
    mid = dict(L=(1.03, 1.01, 1.05), W=(1.0, .99, 1.02))
    check('mark NOT SHOWN', eff1.mark(mid, mid, (5, 1, 9), True, True, True) == 'NOT SHOWN')
    wide = dict(L=(1.0, .96, 1.04), W=(1.0, .99, 1.02))
    check('mark UNREADABLE (wide)', eff1.mark(wide, wide, (5, 1, 9), True, True, True).startswith('UNREADABLE'))
    check('mark gate P1', eff1.mark(ok, ok, (5, 1, 9), False, True, True).startswith('NO MARK'))
    check('mark power P2', eff1.mark(ok, ok, (5, 1, 9), True, False, True).startswith('UNREADABLE AT'))
    print('ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS))
    return 0 if not FAILS else 1


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
