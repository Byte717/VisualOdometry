"""One-off record keeping for review round 1, issue B1 (see RESULT_T2.md, "Repair after review round 1").

v0 built sc-plain-flop with the formula depth 5 + (T - 1)(j - i + 1 + p) also for i = 1. The SPEC says
"for i = 1 the closest depth"; t2_lib.depth_flop_closest now gives the MAC-closest depth. A row is
affected when it is a plain-flop run (or plain-flop recipe pick) of a configuration with i = 1 whose
recorded depth differs from the MAC-closest depth. In the T2 records that is mlp64 planted (mlp_12_T4:
17 -> 13 layers) and mlp32 digits10 (lin_13_T2: 9 -> 11 layers); mlp64 digits10 (lin_13_T2) keeps 9
layers because d_in = w = 64 there. The built-in check file is superseded whole and rerun, because its
matching rows record the plain-flop control of every configuration.

Like t2_supersede_v1.py: every file with an affected row is moved unchanged to
results/superseded/<name>_r1_flopdepth.jsonl, and only the unaffected rows are written back to
results/, as the exact original lines. Nothing is deleted. The missing runs are then rerun by
`bash t2_pipeline.sh repair1` (resume logic). Usage: python t2_supersede_r1.py
"""
import glob
import json
import os
import shutil

import t2_lib as L2
import tcommon as TC
from tcommon import C, RESULTS

SUP = os.path.join(RESULTS, 'superseded')
_DEPTH = {}


def task_data(task):
    if task.startswith('randlabel'):
        return TC.task_randlabel(0, N=int(task.split('_N')[1]))
    return C.TASKS[task](0)


def closest(arch, task, cfg_key):
    k = (arch, task, cfg_key)
    if k not in _DEPTH:
        cfg = next(c for c in L2.loop_configs() if L2.cfg_key(c) == cfg_key)
        _DEPTH[k] = L2.depth_flop_closest(task_data(task), L2.ARCH_W[arch], cfg)
    return _DEPTH[k]


def formula(cfg_key):
    return L2.depth_flop(next(c for c in L2.loop_configs() if L2.cfg_key(c) == cfg_key))


def affected(group, r):
    if group == 't2_check':
        return True
    if r.get('arm') != 'plain-flop' or not r.get('cfg'):
        return False
    if int(r['cfg'].split('_')[1][0]) != 1:      # i >= 2: the formula depth is MAC-exact, unchanged
        return False
    if group == 't2_picks':                      # pick rows carry no depth: the old one was the formula
        return closest(r['arch'], r['task'], r['cfg']) != formula(r['cfg'])
    return r['depth'] != closest(r['arch'], r['task'], r['cfg'])


def main(argc: int, *argv: str) -> int:
    C.setup(1)
    os.makedirs(SUP, exist_ok=True)
    tot_moved = tot_kept = tot_sup = 0
    for p in sorted(glob.glob(os.path.join(RESULTS, 't2_*.jsonl'))):
        base = os.path.basename(p)[:-6]
        group = base.rsplit('_s', 1)[0] if base.rsplit('_s', 1)[-1].isdigit() else base
        with open(p) as f:
            lines = [l for l in f if l.strip()]
        bad = [l for l in lines if affected(group, json.loads(l))]
        if not bad:
            continue
        dst = os.path.join(SUP, f'{base}_r1_flopdepth.jsonl')
        if os.path.exists(dst):
            print('already superseded, skipped:', dst)
            continue
        keep = [l for l in lines if not affected(group, json.loads(l))]
        shutil.move(p, dst)
        if keep:
            with open(p, 'w') as f:
                f.writelines(keep)
        tot_moved += len(lines)
        tot_kept += len(keep)
        tot_sup += len(bad)
        print(f'{base}: {len(lines)} rows -> superseded/{os.path.basename(dst)}; '
              f'{len(keep)} unaffected rows carried back, {len(bad)} rows superseded')
    print('MAC-closest depths used:', {f'{a} {t} {c}': d for (a, t, c), d in sorted(_DEPTH.items())})
    print(f'total: {tot_moved} rows moved, {tot_kept} carried back, {tot_sup} superseded')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
