# X34b brief (from the team lead, 2026-12-25; verbatim)

"Team lead: X34 is accepted (a427779): KILL on the registered distilled read. The no-training description is the most important number of the deep dive: W-F at −24.8% is 0.98× full [0.87, 1.10] and beats ViT-B by .054. It's post hoc description on one set, so it has to be confirmed before anyone leans on it. Approved, in this order:

**(a) The recipe diagnostic, now** (~3 GPU min): the distillation loss of full and W-F in fp32 against bf16 at step 0, plus whatever isolates the AdamW-on-everything suspect. Send the finding in ≤ 4 lines; X35 and X32b depend on it.

**(b)+(c) X34b, a confirmatory test of no-training W-F off KITTI.** New RULES committed first, one reviewer, a blind recount of the verdict:
- **Frozen mask:** W-F exactly as built in X34 from the 64 KITTI calibration photos. No recalibration, no training, and the same mean compensation.
- **Sets:** the paper's other exposed sets (NYUv2, ETH3D, iBims-1, DIODE, DDAD, HAMMER), photos as in X22, whole photos, K and U. The full model's rows can come from X22's records if bit-comparable; otherwise rerun.
- **Pre-registered mark:** "little loss" if the pooled W-F/full AbsRel ratio is ≤ 1.05 with an upper end ≤ 1.10 (sets equal, place-level redraws), and no single set above 1.20. KILL if the pooled ratio's lower end is above 1.10. Print per set, with ViT-B beside it.
- **(c) as a description arm:** CORP's own code (the owner said "Yes, if permissive"; Apache 2.0) at the same −24.8%, calibrated on the same 64 photos. Pin its commit and record the licence line.
- Also print a W-F variant calibrated on a mixed indoor+outdoor dev pool, as description only.
- **Caps:** ≤ 1.0 GPU h; perl scrub; commit by path.

No reply needed until (a)'s finding and X34b's freeze hash."

(a) was done under X34 (`X34_width_pruning/RESULT.md` §6, commit 84aaea3).
