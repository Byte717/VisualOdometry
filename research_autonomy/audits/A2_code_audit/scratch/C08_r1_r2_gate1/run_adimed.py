"""Run R2/a_dimed.py (read-only) on the unpacked DIMED errors, with r10_dimed.load patched (unpacked files hold metric_scale only; rel fields -> nan).
usage: python run_adimed.py <out.json> [merge_dp]"""
import json, sys
from pathlib import Path
import numpy as np
RA = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(RA/'experiments/R1'), str(RA/'experiments/R2')]
import r10_dimed as d
def load(root, run):
    out = {}
    for ds in d.SETS:
        for line in open(Path(root)/'results/main'/run/f'{ds}.jsonl'):
            r = json.loads(line)
            if ds == 'ETH3D' and d.locked(r['filename'].split('/')[0]): continue
            s = r['metric_scale']
            if s and s > 0 and np.isfinite(s): out[(ds, r['filename'])] = (-np.log(s), np.nan, np.nan)
    return out
d.load = load
import a_dimed as a
if len(sys.argv) > 2 and sys.argv[2] == 'merge_dp':
    a.FAM['depthpro'] = a.FAM['depthpro'] + a.FAM.pop('depthpro2')
if len(sys.argv) > 2 and sys.argv[2] == 'lines':
    # paper line table: MoGe line (moge*, MA), Uni line (unidepth*, unik3d*), FG own, Depth Pro line (depth_pro, depthpro2*)
    a.FAM['unidepth'] = a.FAM['unidepth'] + a.FAM.pop('unik3d'); a.FAM['depthpro'] = a.FAM['depthpro'] + a.FAM.pop('depthpro2')
a.main(3, 'a_dimed.py', '/private/tmp/claude-501/s/696709316433/scratchpad/dimed', sys.argv[1])
