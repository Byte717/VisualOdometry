"""One-off record keeping after the v1 tie-break defect (see RESULT_T2.md, section 7).

v1 of t2_lib.pick_recipe / pick_stage1 compared means rounded to 1e-9, so float32 noise (~2e-8) broke
exact ties against the documented rule (fewer steps / fewer MACs, then lower lr / config order). With
the corrected rule four picks change: mlp64 digits2 base recipe (0.1/2000 -> 0.03/2000), mlp64 digits2
plain-same stage-2 recipe, mlp64 digits10 plain-param stage-2 recipe (0.03/4000 -> 0.03/2000), and the
mlp32 digits2 stage-1 configuration (mlp_15_T4 -> rep_25_T2).

This script moves every JSONL file that holds rows depending on those picks to results/superseded/
(unchanged, full content) and writes back to results/ only the rows that do not depend on them, as the
exact original lines. Nothing is deleted. Runs that are missing afterwards are rerun by t2_run.py's
resume logic under the corrected rule. Usage: python t2_supersede_v1.py
"""
import glob
import json
import os
import shutil

from tcommon import RESULTS

SUP = os.path.join(RESULTS, 'superseded')


def affected(group, r):
    t, a = r.get('task'), r.get('arm')
    if group in ('t2_stage1_mlp64', 't2_stage2_mlp64', 't2_fresh_mlp64', 't2_frontier_mlp64',
                 't2_stage2_mlp32', 't2_final_mlp32'):
        return t == 'digits2'
    if group == 't2_final_mlp64':
        return t == 'digits2' or (t == 'digits10' and a == 'plain-param')
    if group == 't2_picks':
        return True
    raise ValueError(group)


def main(argc: int, *argv: str) -> int:
    os.makedirs(SUP, exist_ok=True)
    groups = ['t2_stage1_mlp64', 't2_stage2_mlp64', 't2_final_mlp64', 't2_fresh_mlp64', 't2_frontier_mlp64',
              't2_stage2_mlp32', 't2_final_mlp32', 't2_picks']
    for g in groups:
        paths = sorted(glob.glob(os.path.join(RESULTS, f'{g}_s*.jsonl'))) or \
            sorted(glob.glob(os.path.join(RESULTS, f'{g}.jsonl')))
        for p in paths:
            base = os.path.basename(p)[:-6]
            dst = os.path.join(SUP, f'{base}_v1_tiebug.jsonl')
            if os.path.exists(dst):
                print('already superseded, skipped:', dst)
                continue
            with open(p) as f:
                lines = [l for l in f if l.strip()]
            keep = [l for l in lines if not affected(g, json.loads(l))]
            shutil.move(p, dst)
            if keep:
                with open(p, 'w') as f:
                    f.writelines(keep)
            print(f'{base}: {len(lines)} rows -> superseded/{os.path.basename(dst)}; '
                  f'{len(keep)} unaffected rows carried back, {len(lines) - len(keep)} rows superseded')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
