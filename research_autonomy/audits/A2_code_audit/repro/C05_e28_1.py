"""C05_e28 candidate 1: the narrow-lens check without DIODE (N400 .076; Table 6 'No: 0 of 5 models, also without DIODE').
e28_without_diode.py line 149 recomputes the crop effect as the mean over sets of per-set PHOTO means (result_repaired.json,
'sets_n_full_mask_crop', rounded to 3 decimals), while the stored crop_effect of experiments/R4_final/A_lens/analyse.py is
stats() with boot.weights(False): photos equal in a place, places equal in a set, sets equal (counting P).
(a) original logic: line 149 on result_repaired.json -> stored / seven sets / six sets.
(b) corrected: the per-photo lens rows that analyse.py read (lens_merge.py output; not in git, found in the scratchpad of the
    session that ran it). First check that analyse.boot on all seven sets reproduces result_repaired.json exactly, then drop the
    DIODE rows and apply analyse.boot (2,000 scene draws, seed 0) and the same pass rule (analyse.run line 54) to every model.
usage: py.sh C05_e28_1.py <folder with the five merged <model>.jsonl>"""
import json
import sys

import numpy as np

RA = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0, f'{RA}/experiments/R4_final/A_lens')
import analyse as AN  # noqa: E402

SEVEN = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']; SIX = [s for s in SEVEN if s != 'DIODE']


def passes(q): return bool(q['crop_effect'][0] >= .1 and q['crop_effect'][1] > 0 and q['beyond'][1] > 0 and q['lens_slope'][0] >= .1 and q['lens_slope'][1] > 0)


def main(argc: int, *argv: str) -> int:
    d = argv[1]; L = json.load(open(f'{RA}/experiments/R4_final/A_lens/result_repaired.json'))
    print('(a) original logic (e28_without_diode.py line 149): mean over sets of per-set photo means of crop - full')
    for m in AN.MOGE+AN.RAY:
        v = L[m]; x = {s: q[3]-q[1] for s, q in v['sets_n_full_mask_crop'].items()}
        print(f'  {m:24s} stored {v["crop_effect"][0]:.3f} | seven sets {np.mean([x[s] for s in SEVEN]):.3f} | six sets {np.mean([x[s] for s in SIX]):.3f}')
    print('  e28_without_diode.out.txt: moge2 stored 0.075 | 0.077 | 0.076 (N400 = .076, the largest of the five)')
    print('(b) analyse.py on the per-photo rows')
    n7 = n6 = 0
    for m in AN.MOGE+AN.RAY:
        T, bad = AN.table(f'{d}/{m}.jsonl'); q7 = AN.boot(T); same = all(np.allclose(q7[k], L[m][k], rtol=0, atol=1e-12) for k in q7) and len(T) == L[m]['images']
        T6 = [t for t in T if t[0] != 'DIODE']; q6 = AN.boot(T6); p7, p6 = passes(q7), passes(q6); n7 += p7; n6 += p6
        x6 = {s: np.mean([t[4]-t[2] for t in T6 if t[0] == s]) for s in SIX}
        print(f'  {m:24s} rows {len(T)} (unusable {bad}); seven sets reproduce result_repaired.json exactly: {same}; pass {p7}')
        print(f'      without DIODE ({len(T6)} photos): crop_effect {q6["crop_effect"][0]:.4f} [{q6["crop_effect"][1]:.4f}, {q6["crop_effect"][2]:.4f}] (counting P)'
              f' | e28 way, unrounded set photo means {np.mean(list(x6.values())):.4f}; beyond {q6["beyond"][0]:.3f} [{q6["beyond"][1]:.3f}, {q6["beyond"][2]:.3f}];'
              f' lens_slope {q6["lens_slope"][0]:+.3f} [{q6["lens_slope"][1]:+.3f}, {q6["lens_slope"][2]:+.3f}]; pass {p6}')
    print(f'models passing: seven sets {n7} of 5 (stored {L["models_passing"]}); without DIODE {n6} of 5')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
