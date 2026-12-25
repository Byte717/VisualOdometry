# CONFIRMED, target T00_edge_register

## 1. S6 "Stays" sentence does not hold for the X16 same-photo counts without DIODE (S8, Table S6, N545, N550)

- Paper: PAPER_DRAFT.md:540 (S6): "*Stays:* the sign and the verdict of all else that we counted again". The internal list at :664 of things not counted without DIODE does not name S8.
- Code: code/x16/same_photos.py:41 and :48-50 count Table S6 and N550 "without DIODE" too. The output is experiments/X16_benchmark_cutouts/same_photos.out.txt, and the paper never mentions it.
- Repro: repro/T00_edge_register_1.py -> .out.txt. It uses the original logic: 191 keys, W from default_rng([20261224, i]), 10,000 draws and D.CONST. It reproduces every printed four-set cell of N545, N546, N550, N551 and N561, then shows the without-DIODE values. The protocol in every line is cut = MoGe loader and uncut = old whole-photo runs, places equal, sets equal.
  - Verdict flip. Camera unknown, cut photos, constant .0407 over MoGe-2: printed 9.3 [4.5, 13.7] shown; without DIODE 6.6 [-0.4, 12.8], not shown. In the many-draw limit (1.01M draws) it is [-0.48, 12.89]; 0 of 101 seeds exclude 0. So S8:607 "With unknown camera the constant helps in both ways" is not shown in the cut way without DIODE.
  - Verdict flip. Camera unknown, uncut photos, average of MetricAnything, FoundationGeo-1.1 and UniDepthV2-L over MetricAnything (N550): printed 10.0 [-1.1, 19.7], open; without DIODE 21.3 [9.0, 31.7], shown. Pooled [9.13, 31.83]; 101 of 101 seeds show it.
  - Sign flips of printed Table S6 points (camera unknown): MetricAnything uncut 3.8 -> -1.4; UniDepthV2-L cut -4.0 -> 9.8.
- Not a seed edge, and no frozen rule or registered bar is involved: no mark was set for X16 (docstring "no marks (D144)"). "Shown" means the 95% interval excludes 0, the paper's own usage.
- Fix: list these items in S6 under "Not shown without DIODE" and "Also changed", or limit "counted again" to the E28 recount and name S8 under "Not counted again".
- Context, computed here only and never counted by the repo (beside_constant.py counts N561 only for four sets and without KITTI): without DIODE, FoundationGeo-1.1 cut beats MoGe-2 plus the constant, 23.8 [5.2, 39.2] (101 of 101 seeds). MetricAnything cut does so at the edge, 14.9 [0.6, 27.3] (pooled [0.18, 27.47], 76 of 101 seeds). That bears on S8:607 "Nor is one shown to beat MoGe-2 plus the constant with unknown camera".
