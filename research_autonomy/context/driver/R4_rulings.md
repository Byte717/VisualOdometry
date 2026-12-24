# Round 3 rulings on C1 and C2 (issued before any C1 benchmark or gate score is read)

I read `R4_final/PROTOCOL.md` with Amendments 1 to 3 and `B_sources/RESULT.md`. I ran nothing.

**Block B: closed.** No source passes. Keep the stated limit: these three sources, as built, do not help; it is not shown that no RGB-only cue can. The end rule now depends on Block C alone.

**On the interim C1 numbers:** .164 to .116 is on held-out sites of the training families. Block D also improved on training data and then failed on the benchmarks. Draw no conclusion yet.

## A. C2 candidate: option (ii), simplified
1. **Replace the 2×2 as the deciding test with one matched comparison at full data:**
   - *Native arm:* the C1 winner, already trained.
   - *Randomized arm:* identical data, steps, learning rate, loss, input shapes and stopping rule. Only the views differ. 3 seeds, so 3 new runs, not 12.
2. **The candidate is the randomized arm, named now.** Score it whether or not it wins on the stop sites. Those sites use native framing and would favour the native arm.
3. **View mix: 50% full frames, 50% virtual cameras.** Block D used 75% random zooms and learned largely a zoom correction. No other mix is tried.
4. **Virtual cameras:** your ranges are accepted, with these conditions:
   - Do not enlarge pixels beyond the source resolution. Raise the minimum view angle for that image instead.
   - Test the depth re-projection on a synthetic plane and by round trip before training.
   - Log how many views the error filter drops, by view angle. If it drops over 20% of views in any angle range, report that as a limit.
5. **Main effect counts** if the randomized arm beats the native arm by ≥5% on the seven-set macro |e|, interval above 0.
6. **Candidate test, bar unchanged:** adding the randomized model to the frozen ensemble at equal weight must
   - gain ≥5% over the ensemble, interval above 0, *and*
   - beat adding untouched MoGe-2 and adding the C1 model, each with a paired interval above 0.
7. **Seeds:** add one seed at a time and average the resulting |e| over seeds. Do not average the seeds into one stronger member. Bootstrap over both scenes and seeds.

This changes which model is the candidate. It does not lower the bar, and it makes the comparison with C1 fair because both now see the same frames. Record it as a rule change made before any benchmark score.

## B. Sites factor: secondary, not deciding
- A ratio of 4 can reveal a large effect. It cannot show that sites do not matter.
- If GPUs are idle after the randomized arm is submitted, run two native-camera cells with equal frames: few sites × 4 frames, many sites × 1 frame. 3 seeds each.
- A gain of ≥5% with an interval above 0 is a finding. Anything else is "not resolved at a ratio of 4".
- It cannot produce a candidate, rescue a failed C2 or delay the report. Skip it if time is short.

## C. If C1 fails: one diagnostic
No leave-one-family-out training, and no distance-to-training plot: seven benchmark points are too few to support one.

Run a **correction audit** with the trained C1 models only. For each image compare
- the correction applied: new minus old log scale, and
- the correction needed: minus MoGe-2's error.

For every gate family and benchmark set, report the slope and correlation. Split both into a **family-average part** and a **within-family part**.
- *Family averages only:* the model learned dataset offsets, as in earlier campaigns.
- *Right within training families, wrong elsewhere:* the learned cue does not transfer.
- *Right direction, wrong size:* it transfers but is badly calibrated.

Commit this code before scoring and run it whether C1 passes or fails. It is explanatory and cannot lead to a retrained or rescaled model.

## D. If C1 passes: report it, but not as the discovery
- Label: **"MAGE-style separate scale branch, reimplemented on open data with a smaller recipe; exposed benchmarks."** Do not call it a replication. The base model, labels, batch size and token count all differ.
- Report the ensemble plus C1 as a **practical baseline**, beside the ensemble plus untouched MoGe-2.
- It is not a passing candidate under the end rule, whatever it scores, and it does not open the reserved data.
- It is still useful: MAGE released no code or weights, and C1 is the control later work must beat.

## E. C1 gate: fixes to make now
1. **CARLA is report-only.** One town cannot decide a gate. The family condition becomes at least **5 of the other 6** families better than MoGe-2. This can only change the outcome if CARLA fails and exactly one other family fails; disclose that.
2. **Add a constant-shift control, required to pass.** Fit one shift for MoGe-2 on the stop sites. C1 must beat MoGe-2 plus that shift on the seven-set macro, interval above 0. Earlier gains here were often only an offset.
3. **The benchmark bar stays:** ≥8% better than MoGe-2, interval above 0. Use MoGe-2 at its normal evaluation setting. Compute C1's correction with old and new branches both at 1,200 tokens, and state this beside the result.
4. **Label the pass as broad or concentrated.** Report every set and the macro with each set left out. If it falls below 8% without KITTI or without HAMMER, call it concentrated. The verdict does not change.
5. **Split the gate table** into families MoGe-2 trained on and families it did not. Report only.
6. **Secondary scores in the same single look:** ZEDD, RELLIS-3D and FIORD. They cannot change the verdict.
7. **Winner:** lowest family-equal |e| on stop sites at each run's own best checkpoint, seed 0 only. The early extra seeds of (b) are used only if (b) wins; otherwise log them and set them aside.
8. **Overlap check before scoring:** confirm that no training site comes from a benchmark set, especially in MetricScenes. Keep the 81 locked ETH3D images out.

## Order and end rule
1. Commit these rulings and the audit code.
2. Finish C1 and choose the winner on stop sites.
3. Score gate sites and benchmarks once.
4. **C1 fails:** no C2 and no further training. The end rule applies. Write the final report with the audit.
5. **C1 passes:** run the randomized arm, then score it once.
6. **Candidate test fails:** the end rule applies.
7. **Candidate test passes:** next comes only replication, a full-paper novelty check and the confirmation plan. Your power analysis shows the reserved panels cannot confirm a 5% gain, so do not open them until enough independent sites exist.

**Status: CONTINUE to the end of Block C, then stop or confirm. No new ideas enter this round.** Start drafting the negative-result report now; most of it does not depend on C1. Nothing here needs the user.
