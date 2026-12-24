# K50: how much of the average's error does a head with another trunk and unlisted sources repeat?
2026-12-23, scored once at 14:12 EST with `code/x8_floor.py` (commit 716b246, sha1 d809a8de...). Exposed dev half, 330 photos, 198 places, ten sets, no camera given, raw scale. A description, never support for claim 1.

**Verdict: NUMBER ONLY.** Head 4 (SigLIP 2, trained only on PanoInfinigen and MetricScenes without MegaDepth places) repeats **.63 [.25, .97]** of the average's error inside sets.
- Mark 1 (lower end at least .50) fails: .25.
- Mark 2 (upper end at most .625) fails: .97.

| Head | Sources | Share, all sets | Share without HAMMER and ZEDD |
|---|---|---:|---:|
| DINOv2 | A, listed by two or more members | .46 [.15, .78] | .53 [.28, 1.04] |
| SigLIP 2 | A | .34 [.10, .67] | .44 [.19, .92] |
| DINOv2 | B, listed by no member | .97 [.67, 1.23] | 1.00 [.58, 1.36] |
| **SigLIP 2 (head 4)** | **B** | **.63 [.25, .97]** | **.99 [.43, 1.31]** |

DINOv2 on A minus head 4: -.17 [-.57, .24]. Spread of head 4 inside sets: .305, 1.87 times the average's (.163).

**What it says**
- A head that shares neither the trunk nor the listed sources with the four models still repeats part of their error: the interval lies above 0.
- It does not say how much. Half, or almost all, are both possible.
- No sign that the listed sources cause the sharing: the heads on B repeat more than those on A, not less. That is a look at the table, not a test; the one paired difference has an interval across 0.

**What it does not say**
- Not that the photo itself causes the error. Errors of the ruler count too (.06 alone gives about .17), and the slope of a head may differ between sets.
- Nothing about a strong model, about set averages, or about the effect of being listed: A and B differ in kind, and both sources of B went through a MoGe-2 filter.
- The interval is somewhat too narrow (it held the true share in 78 to 90% of made-up worlds).

**Checks.** The fit ran on a GPU with exit 0, the script files were unchanged, place counts were as ruled. Every head learned: stop error .16 to .29, a constant .79 to .99. Counted a second time with separate code (`results/x8/K50/recount.py`): all eight shares equal to four digits; own draws give [.24, .92] for head 4.

**Sentence for the paper, if used:** "Exposed photos, a description: a small head with another trunk (SigLIP 2) and only sources that no member lists repeats 0.63 [0.25, 0.97] of the average's error inside sets."

GPU time: 7 minutes. Files: `results/x8/K50/`.
