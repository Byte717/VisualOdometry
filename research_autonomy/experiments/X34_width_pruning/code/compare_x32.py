"""X34 description (RULES.md section 6): X34's best no-retraining arm against X32's best arm at equal size, on the same 200 photos.
Run only after X34's RESULT.md holds its own verdict. Description only, never verdict.
usage: python compare_x32.py <X34 records.jsonl> <X32 records.jsonl> [<out json>]"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x32_analyze_copy as AN  # noqa: E402

M = 'K_absrel'


def main(argc: int, *argv: str) -> int:
    R4, _ = AN.load(argv[1]); R2, _ = AN.load(argv[2])
    R4, drop4, ids = AN.complete(R4); R2, drop2, ids2 = AN.complete(R2)
    assert ids == ids2, 'the two runs do not share the 200 held-out photos'
    full_diff = max(abs(R4['full'][i][M]-R2['full'][i][M]) for i in ids)
    mean = lambda R, a: float(np.mean([R[a][i][M] for i in ids]))
    a4 = min([a for a in R4 if a.startswith('W-') and not a.endswith('+KD')], key=lambda a: mean(R4, a))
    a2 = min([a for a in R2 if a != 'full'], key=lambda a: mean(R2, a))
    bt = AN.Boot([R4['full'][i]['place'] for i in ids])
    x4 = np.array([R4[a4][i][M] for i in ids]); x2 = np.array([R2[a2][i][M] for i in ids])
    f4 = np.array([R4['full'][i][M] for i in ids])
    out = dict(protocol='AbsRel, true camera given (K); KITTI held-out 200 photos / 21 drives; raw metric depth; drive-clustered 95% interval',
               full_max_abs_diff_between_runs=full_diff, dropped=dict(X34=drop4, X32=drop2),
               X34_best=dict(arm=a4, absrel=float(x4.mean()), over_full=float(x4.mean()/f4.mean())),
               X32_best=dict(arm=a2, absrel=float(x2.mean()), over_full=float(x2.mean()/f4.mean())),
               X34_minus_X32=dict(diff=float(x4.mean()-x2.mean()), ci=AN.ci(bt.means(x4)-bt.means(x2))),
               X34_over_X32=dict(ratio=float(x4.mean()/x2.mean()), ci=AN.ci(bt.means(x4)/bt.means(x2))),
               X34_means={a: mean(R4, a) for a in R4}, X32_means={a: mean(R2, a) for a in R2})
    print(json.dumps(out, indent=1))
    if argc > 3:
        json.dump(out, open(argv[3], 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
