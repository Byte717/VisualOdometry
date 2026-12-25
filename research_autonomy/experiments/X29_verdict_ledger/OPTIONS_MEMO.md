# Options for the title and frame of the paper (for the owner; one page)

2026-12-25, X29. It answers OWNER_DECISIONS row 4 with numbers from X29's ledger and X29b's recount. All numbers are on benchmark photos used before [E]. "Cut" means the photos as the benchmark loader turns and crops them with the true camera; "whole" means the photos as stored. The paper is draft 10.

## What the numbers say
- **The ledger's mark is MIDDLE: keep the title, lead the abstract with the three controls** (one constant, the true camera, the feeding). Under the brief's original wording it is formally "no mark", because three rows sit on the edge (one model, UniK3D-L, at −.0); the rule alone still gives MIDDLE. Under the paper's edge rule (D163) the mark is MIDDLE. The rule gives MIDDLE under all 20 other seeds too.
- **Benchmark choice moves the abstract more than the feeding does.** Of the abstract's 8 checked statements:
  - Leaving out one benchmark changes 6. HAMMER alone changes 5, KITTI 3.
  - Changing the feeding (cut against whole photos) changes 1: "uncropped, 1 of 3 rerun leads is clear", and that statement is itself on the edge. Counted as single comparisons, the feeding changes 3 (UniK3D-L and FoundationGeo-1.1 without the camera, FoundationGeo-1.1 with it).
- **Stable on every check:** the constant's gain without the camera (7.9% [5.2, 10.7]; whole 7.8%) and its harm with the true camera on cut photos (−15.3% [−19.6, −11.7]).
- **With the seven benchmarks as the sample** (X29b), none of the leads over MoGe-2 holds (0 of 5). Two set-level findings survive:
  - the constant's harm with the true camera on cut photos, −17.0% [−28.6, −6.4], which hurts on all seven sets;
  - the shared place part of the two model lines, .54 [.29, .79] (camera unknown, cut; A3-S1, d92ad8f).

  Everything else reads "on these seven sets". The test can see real gaps: it separates 10 of 13 larger-against-smaller model sizes.
- **HAMMER's ruler is unresolved: step 2 is pending.** X28's step 0 cannot say. The two truths agree on table pixels, so the empty-table gap belongs to the models, not the truth. A truth error confined to the two worst scenes would be at most about .09. Five abstract statements change without HAMMER (above). Until step 2 they are fragile but not known to be artefacts.

## Three options (no recommendation beyond the mark)
| | Title | Abstract leads with | Numbers it rests on | What changes in the text |
|---|---|---|---|---|
| **A. Keep the frame (the mark: MIDDLE)** | unchanged: "How Much of a Size Gain in Metric Depth Is One Constant? …" | The three controls: the constant, the true camera, the feeding | Constant +7.9 (stable on every check), harm −15.3 cut; the feeding moves the harm to −6.7 on whole photos, which hangs on HAMMER | The ledger (LEDGER.md) replaces the ~46 scattered "hangs on" notes with one table; "on these seven sets" is added to the leads |
| **B. Keep the title, frame by sets** | unchanged | What survives with the benchmarks as the sample: the constant's harm with the true camera (all seven sets) and the shared place part (.54) | X29b; leads over MoGe-2 kept only as "on these seven sets" (0 of 5 hold) | Counts such as "5 of 18", "two", "none" move from the abstract to section 5.5 |
| **C. Reframe as protocol fragility** | for example "What Decides a Metric-Depth Benchmark Verdict: One Constant, the True Camera, the Crop, and Seven Sets" | Verdicts move with single sets, and with the crop on KITTI | Set drops change 6 of 8 abstract statements; the feeding changes 1 claim or 3 comparisons | Large rewrite. The ledger's REFRAME condition is not met (the feeding changes fewer than 2 abstract claims), and the brief listed "a general protocol-sensitivity paper" as out of scope |

## The Depth Pro 2 line (the licence question)
The 14 runs not re-run on whole photos include both Depth Pro 2 models. Suppose the largest Depth Pro 2 did not move when re-fed on whole photos. Then it would be ahead of whole-photo MoGe-2 with the true camera, 14.4% [2.0, 25.2], because MoGe-2 itself is worse with the camera on whole photos (.092 → .098). A uniform move of only +.005 farther would remove that lead. So its re-run could turn the abstract's "none with the true camera" into "one". Only a run on whole photos settles that, and it needs Apple's licence, which is your decision.

*Sources:* `LEDGER.md`, `RESULT.md` (X29, 5ed57b7), `../X29b_sets_as_unit/RESULT.md` (3c624f0), A3-S1 RESULT (d92ad8f), X28 (team lead's summary, step 2 pending). Addendum to follow when X28's step 2 is in.

## Addendum (2026-12-25, after X28's step 2 and A3-CV1)
- **HAMMER's ruler (X28, d338cfb): formal mark CANNOT SAY.** Description [E]: HAMMER's scored truth is the makers' rendering, frame for frame (C4). It agrees with the robot's poses within 3% and with the L515 depth sensor within 1.4%. The offset sits in the models, mostly on empty-table photos.
- **So "HAMMER's ruler" moves from "unresolved" to "checked as far as the frozen marks allow; no truth error found".** The five abstract statements that change without HAMMER are fragile because of the models, not because of a known truth error.
- **For option B's scope (A3-CV1, 8d7f22a; NARROW, [E], post hoc; its D163 edge check is pending):** among X15's eight baselines, a baseline's own constant absorbs a shown lead only over MoGe-2 (1 of 4; the other five baselines lose none of 25). That supports "over MoGe-2" as the title's scope.
