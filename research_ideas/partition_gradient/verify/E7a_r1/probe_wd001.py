"""Reviewer E7a_r1 probe: weight decay 1e-3 on weights only (biases not decayed), seeds 0-9, all tasks, with my
reimplementation (rerun.py). Completes the weights-only decay sweep of probe_wdweights.jsonl so HA1 can be recomputed
with the alternative reading of 'coupled L2'. Writes results/probe_wdweights_001.jsonl.

Usage: probe_wd001.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rerun import C, Writer, my_configs, my_measure, my_train  # noqa: E402


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    w = Writer('probe_wdweights_001')
    for t in ('digits10', 'planted', 'global'):
        cfg = dict(my_configs(t)['wd0.001'])
        for s in range(10):
            D = C.TASKS[t](s)
            m, W0, Sh, Sg = my_train(D, cfg['width'], cfg['lr'], cfg['steps'], s, 1e-3, wd_weights_only=True)
            for r in my_measure(t, 'wd0.001_weightsonly', cfg, s, D, m, W0, Sh, Sg, diag=False):
                r['wd_weights_only'] = True
                w.write(**r)
            print(t, s, flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
