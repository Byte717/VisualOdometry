# Review of STAGE1_REPORT.md and STAGE1_MISS.md
2026-12-24, independent. Own code on stored rows; made-up images, CPU.

**Verdict: the numbers hold up to small roundings, but five statements mislead.**

1. **"On the real network ... no kind of group kept up with ordinary training."** Not measured. The 84 runs used the made-up four-part network, coupled and random groups only. *Cure:* say so.
2. **"Jitters ... progress is about zero."** Half the cause. Added over the save points, ordinary training's loss *rises* in 5 of 5 seeds, by .025 on average at 32 steps and .046 at 128; jitter alone has no fixed sign. The 8,192 loss images were trained on before the save point and left out after it: the net partly forgets them. Made-up images, 128 steps from step 200, 7 seeds: loss rises .021 with them left out, falls .087 with them kept in; from later points the effect is smaller. The SPEC asks for this: a fault of the rule. I found none in the code: going on from a save point repeats the ordinary run exactly.
   ".295 to .240" compares raw with averaged weights; two thirds comes in the first 8 steps: mostly smoothing.
3. **"Do coupled groups disturb each other less?"** omits the planned measure that needs no division by ordinary training. All changes simply added, exact step, 8 steps: togetherness -2.5 (coupled) against -6.9 (random; 1 = no disturbance), 5 of 5 seeds; same direction at 32 and 128. *Cure:* "Before the leader step clearly yes; after it little is left." Still a hint.
4. **"Nowhere clearly better."** The table is right, but includes step 5,000, where old groups were used. Without it, cheaper step, 8 steps: +15% (+2 to +29). Unsaid: plus means coupled is better. Random groups' drops (.100, .146, .155) nearly equal those of merely averaging ordinary weights (.094, .144, .157): the table may mostly show smoothing.
   **Layer groups are missing:** in the cheaper step they beat random by 11 to 26%, limits above 0 in all five usable cells, but cost 37% more work per round.
5. **"Up to 18%."** Four seeds, limits 3.5 to 31%. Random groups never reached that target and count with the full budget. Measuring was charged at the plain size; at the 4-times size now needed, 18% and 16% become about 14% and 12% (calculated). "Lost 4%" is chance (-31 to +18%).

**Outlook.** Hours: supported (mine: 5 to 9.5). "Unclear instead of fails" is supported, also for speed. The forecast is fair; its best reason is missing: at the lower target the best coupled setting needed 4.2 times ordinary training's work.

**STAGE1_MISS.md:** five table edges are .001 too high (within the budget: .872, .883, .877, .886, .877). "Most curves still rise" fails for random groups, V1 H 128 (3 of 4 fall).

**A layman stumbles over:** "exact step", "cheaper step", "coupling from moves", "(.75 to .82; the limit is .80)".

**Not checked:** the made-up runs quoted in STAGE1_MISS.md, the 87 planted faults, job records.
