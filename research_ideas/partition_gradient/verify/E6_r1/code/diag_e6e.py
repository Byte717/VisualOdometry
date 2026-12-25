"""Reviewer diagnostic (not a reproduction) for E6e on planted.

E6e changed two things at once versus E6b for the planted experts4x4 arm: restarts AND the val-picked lr
(0.01 -> 0.03). And the restart rule was designed after E6b's test numbers on the same final seeds 0-9.
Arms (recipes fixed to the lead's val picks, nothing tuned here, nothing picked on test):
  A  experts4x4, lr 0.03, NO restarts, seeds 0-9      (isolates the lr change)
  B  experts4x4, lr 0.01, WITH restarts, seeds 0-9    (isolates the restarts)
  C  single16 lr 0.01 and experts4x4 lr 0.03 with restarts, FRESH seeds 10-19 (E6e's recipe on unseen seeds)
"""
import json
import os

import numpy as np

import common as C
import e6_lead as NB   # E6b code (no restarts)
import e6e_restart as RE  # E6e code (restarts)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'diag_e6e.jsonl')


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    f = open(OUT, 'a', buffering=1)
    task = 'planted'
    for s in range(10):
        D = C.TASKS[task](s)
        reg, _ = NB.regions(D, s)
        va, te, _ = NB.arm_b('experts4x4', D, 0.03, s, reg)
        f.write(json.dumps(dict(arm='A_4x4_lr0.03_norestart', seed=s, val=va, test=te)) + '\n')
        RE.RESTARTS.clear()
        va, te, _ = RE.arm_b('experts4x4', D, 0.01, s, reg)
        f.write(json.dumps(dict(arm='B_4x4_lr0.01_restart', seed=s, val=va, test=te, restarts=list(RE.RESTARTS))) + '\n')
        print('A/B seed', s, flush=True)
    for s in range(10, 20):
        D = C.TASKS[task](s)
        reg, agree = NB.regions(D, s)
        RE.RESTARTS.clear()
        va, te, _ = RE.arm_b('single16', D, 0.01, s, reg)
        f.write(json.dumps(dict(arm='C_single16_lr0.01_restart', seed=s, val=va, test=te, restarts=list(RE.RESTARTS))) + '\n')
        RE.RESTARTS.clear()
        va, te, _ = RE.arm_b('experts4x4', D, 0.03, s, reg)
        f.write(json.dumps(dict(arm='C_4x4_lr0.03_restart', seed=s, val=va, test=te, restarts=list(RE.RESTARTS), agree=agree)) + '\n')
        print('C seed', s, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
