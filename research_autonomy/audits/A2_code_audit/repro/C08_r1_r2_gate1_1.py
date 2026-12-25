"""C08_r1_r2_gate1 candidate 1: common-origin label test (PAPER_DRAFT.md S1, line 455; N025, N189).
The paper says the two a_dimed variants differ from the line table only in that 'UniDepthV2, UniK3D and FoundationGeo are three
families of their own' (variant 1) or that FoundationGeo is then counted with MoGe (variant 2). The line table (section 3.3, Table 3
caption, LINES_SPEC) puts Depth Pro and Depth Pro 2 in one line. experiments/R2/a_dimed.py FAM splits them into 'depthpro' and
'depthpro2', which the paper does not say.
(a) runs the original a_dimed.main (seed 0, same draws) and prints the two printed values;
(b) runs it again with only the two Depth Pro families merged (Uni split and FoundationGeo handling unchanged; run order unchanged,
    so the same pairs and the same random draws are used).
r10_dimed.load is replaced by a reader of the unpacked npz (metric_scale only; the rel fields are not used by a_dimed).
usage: py.sh C08_r1_r2_gate1_1.py <folder holding results/main> <scratch dir for json>"""
import json
import sys
from pathlib import Path

import numpy as np

RA = Path('/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy')
sys.path[:0] = [str(RA/'experiments/R1'), str(RA/'experiments/R2')]
import r10_dimed as d  # noqa: E402


def load(root, run):
    out = {}
    for ds in d.SETS:
        for line in open(Path(root)/'results/main'/run/f'{ds}.jsonl'):
            r = json.loads(line)
            if ds == 'ETH3D' and d.locked(r['filename'].split('/')[0]):
                continue
            s = r['metric_scale']
            if s and s > 0 and np.isfinite(s):
                out[(ds, r['filename'])] = (-np.log(s), np.nan, np.nan)
    return out


d.load = load
import a_dimed as a  # noqa: E402


def f1(x):
    return f'{x:.1f}'.replace('-0.', '-.').replace('0.', '.') if abs(x) < 1 else f'{x:.1f}'


def show(r, tag):
    for t, label in (('fg_separate', 'Uni split, FoundationGeo apart (N025)'), ('fg_in_moge', 'Uni split, FoundationGeo in MoGe (N189)')):
        L = r['lineage_'+t]; p, lo, hi = L['coef_pct_per_sd']['same lineage, with rho']
        print(f'  {tag} {label}: same pairs {L["same_pairs"]} of {L["pairs"]}; with rho {f1(p)} [{f1(lo)}, {f1(hi)}]  (raw {p:.4f} [{lo:.4f}, {hi:.4f}])')


def main(argc: int, *argv: str) -> int:
    root, tmp = argv[1], Path(argv[2]); tmp.mkdir(parents=True, exist_ok=True)
    names0 = [x for v in a.FAM.values() for x in v]
    print('(a) original FAM:', {k: v for k, v in a.FAM.items()})
    a.main(3, 'a_dimed.py', root, str(tmp/'orig.json'))
    r0 = json.load(open(tmp/'orig.json')); stored = json.load(open(RA/'experiments/R2/a_dimed.json'))
    same = all(r0['lineage_'+t] == stored['lineage_'+t] for t in ('fg_separate', 'fg_in_moge'))
    print('  lineage blocks equal to stored experiments/R2/a_dimed.json:', same)
    show(r0, 'original')
    print('  printed in PAPER_DRAFT.md line 455: -1.1 [-3.6, .8] and -2.3 [-4.5, -.3]')
    a.FAM['depthpro'] = a.FAM['depthpro'] + a.FAM.pop('depthpro2')
    assert [x for v in a.FAM.values() for x in v] == names0, 'run order changed'
    print('(b) Depth Pro and Depth Pro 2 merged (as in the line table), nothing else changed:', {k: v for k, v in a.FAM.items()})
    a.main(3, 'a_dimed.py', root, str(tmp/'merge_dp.json'))
    show(json.load(open(tmp/'merge_dp.json')), 'fixed   ')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
