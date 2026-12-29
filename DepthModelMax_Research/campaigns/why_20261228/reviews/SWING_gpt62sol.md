# Checkpoint 8 — what to run next

**Swing.** The main suspect is unstable image-wide metric size in the final weights. Ours moves +0.054 log size on ARKit with almost unchanged shape; the raw swing persists with K given (+0.016 vs +0.025 guessed), so focal is only part of it. `candidates.py:_log_z` adds log(fx/W) to the field.
The copy's native readout solves focal and shift from points and a mask (`moge_s.py`); the fitted readout changes that solve on the same weights and nearly removes its raw swing. This implicates the readout, but neither result establishes that late weights are jittering.
**Cheap check (30 min).** On dev only, swap same-photo focal predictions between our seeds with each field fixed; for the copy, compare native/given/fitted on fixed weights and swap `metric_scale` with points and shift fixed. Check which swap transfers the signed log-size error.
If available, score steps 6000/7000/8000 (save copies during the queued runs if reachable). Bias that is steady within each tail but differs between seeds argues against endpoint jitter. `train.py` overwrites `last.pt`, so the old final files alone cannot answer that.

**One change: average late weights.** In `train.py`'s existing checkpoint block, retain states at completed steps 6000, 6200, …, 8000. Score the FP32 arithmetic mean of those 11 parameter states with step-8000 buffers; the control is step 8000 from the very same run. No optimizer or inference changes.
Use both blur recipes, fresh DINOv2-S, the all-photo training manifest, 8k steps, batch 8 (6+2), micro 2 and the existing schedule. For new runs, pair `soften` draws too: give all its draws a private CPU generator seeded with `(seed << 40) + step * batch + microbatch_offset`; `data.Stream` only pairs the base draws.
For both models, require ≥30% lower across-seed SD of native guessed-camera dev raw and of mean signed log-size error (compute the latter SD within each split, then average the two).
Mean raw may rise by at most 0.002 and mean shape by at most 2% on either split; apply those mean guards to the copy's fitted readout too. Use averaging for both only if both pass.
Budget 600 min for three pairs, including last/average scores and both copy readouts. Extend to five pairs (+400 min) only if all mean guards pass and all SDs fall but some fall short of 30%; then apply the same gate. Report the seed values as well as the room/scene intervals.

**Ranking.** Rank shape candidates by equal-weight ARKit/Hypersim dev scale-fitted AbsRel, with guessed-camera raw and signed size alongside. Keep the registered shape-gain bar (8% on both, raw no worse). Rank camera/size changes on paired guessed-camera raw with shape and size-stability guards.
One seed screens; use at least three matched seeds to rank a finalist, five if close. Report each split/seed and a paired room/scene interval; external sets never choose. Keep Stage 6 exactly as written: lower copy readout per seed, seed-average per photo, then room/scene bootstrap; upper end <0 to beat, <+0.011 with each seed <+0.011 to match.

**Confirmation.** If the result is “level, not proven,” hold it sealed: there is no positive claim to veto, and it cannot rescue a failed dev result (seed 1 is already +0.0246). Record the deferral before unblinding as an amendment to the literal Stage 6 schedule for the owner's sign-off.
If dev earns a positive verdict, write it first, then score the frozen comparison once as registered, with no retuning or second candidate on confirmation.

**24-hour queue (GPU minutes from 14:00; one job at a time).**
1. **0–50:** finish ours seed 2. **50–170:** finish copy seed 2 plus fitted rescore; write the registered dev verdict.
2. **170–200:** frozen-checkpoint dev diagnosis.
3. **200–800:** new last-vs-average experiment, seeds 0, 1, 2 in order; for each, ours 70 min then copy 130 min, scoring included.
4. **800–1200:** only if the averaging extension gate triggers, run seeds 3 and 4 in the same order and budgets; otherwise go straight to step 5.
5. **1200–1410** (or **800–1010** without extension): one shape challenger on ours, seeds 0, 1, 2, 70 min each. Flat regions accounted for most of the earlier shape gap, so test the coarsest patches: in `variants_moge.shape_terms` set `weights[name] = 2.0 if name == 'patch_4' else 1.0`. Use the same-seed recipe under the selected last/average policy as control.
6. **1410–1440** (or **1010–1440**): reserve/idle. If dev unexpectedly earns confirmation, spend 30 min of this reserve immediately after the verdict and shift steps 2–5 by 30 min.
Keep the 47-run study intact and explicitly disable its automatic resume before the current queue empties. Its old data and 8-block control are stale; any revisit should be a targeted port to the current recipe.

**Carry into full scale**
- Use the larger room pool: it reduced ARKit close-range oversizing. Keep the 5× MoGe shape terms: the ~10% shape gain is much larger than repeat noise.
- Keep matched blur augmentation: it reduced sensitivity to unseen blur and improved NYU diagnostically. Reliable focal inference across cameras is still unsupported.
- The compact model (22.9M/89 GFLOP vs 35.1M/351) is worth scaling. Raw equivalence or superiority, small single-seed raw gains, and a case for reviving the old study are unsupported.
