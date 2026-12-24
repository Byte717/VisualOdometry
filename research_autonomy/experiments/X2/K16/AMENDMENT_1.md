**AMENDMENT 1 to K16 (X2.8, X2.9), 2026-12-23. Written before any code or score. The text below is unchanged; where the two differ, this box rules. One change makes a PASS easier and is marked (E); mark 4 is made stricter in return.**

- **When.** Not built now. `experiments/X5/K44/SPEC.md` closes X2.8 and X2.9 if X5.2 fails. X5.2 passes: build K16 as below. X5.2 fails: K16 is closed without a score, together with both ideas. X5.2 not run or unclear: K16 stays on hold.
- **Arms.** A tokens only. B tokens and lengths as plain numbers. C the loop. C0 = C with lengths off. D (unit-typed) and D0 (D with lengths off) run only if X2.9 has left the parked list in `X5_ideas.md`, section 6. Without them K16 says nothing about X2.9.
- **A′ to D′ are dropped.** C′ and D′ are forced to use wrong lengths and end worse than A even when lengths carry nothing, so that mark can hardly fail.
- **Inputs: one MoGe-2 run per photo**, training and dev alike, with the settings of `moge` in `x1_trunk.py` (source frame, same crop, no camera given, 2,400 tokens). It gives the 8 × 8 patch tokens (last layer after its norm), the depth map, MoGe-2's own mask and its own focal. m0 = median ln metric depth over that mask.
- **Lengths of a cell.** a = median ln depth of its pixels inside the mask, minus m0. b = a + ln(cell width / own focal), both in pixels. A cell with fewer than 20% of its pixels in the mask is "unknown": value 0 and a flag.
- **Target.** T = m0 − e, with e = median ln(predicted / true depth) from the same run. S = exp(T), for the map divided by its own typical depth. New error = prediction − T.
- **Never an input:** true depth, the pattern of pixels that have true depth, the true focal, `K`, the index fields `fov` and `e`, the file `cells.npz` (measured metres). A fold never loads T of its left-out family. All predictions are on disk before any dev truth is opened.
- **Same knowledge for all (E).** Every arm, A included, also gets m0, ln(own focal / photo width), ln aspect ratio and the "unknown" flags. Reason: the loop starts from MoGe-2's own S by the lead's decision (box in `X3_ideas.md`), so the other arms must know it too.
- **Networks.** K3's head on the 64 cells, no mean token; parameter counts within 10% of A's.
  - A and B: answer = m0 + head output.
  - C: guess g starts at m0 + normal noise (sd .5) in training and at exactly m0 in scoring. The head sees a + g and b + g. New g = m0 + head output. Four steps with shared weights, every step trained on T, the last step is the answer. C0: a and b are 0 in training and scoring.
  - D: from its token, focal and aspect ratio each cell gives a weight to each of its two lengths and a softmax over 256 shared constants, which start evenly in ln from .01 to 300 m. M = weighted median of (ln constant − length), interpolated. Answer = α·m0 + (1 − α)·M, with α from the same features, starting at .5. m0 is not a candidate inside the median, because the arm then hardly learns. D0: lengths are 0.
- **Training photos.** C1 role `train`, full views, C1 filter: 16,455 photos, 2,280 sites (not 2,295). Stop sites: 1,129 photos, 165 sites. A site is the `scene` name; MetricScenes is one family, PanoInfinigen is one family. Stop if the counts differ.
- **Equal tuning.** K3's sampling and recipe for every arm: absolute error, AdamW, weight decay .05, batch 256, dropout .1, cosine, but 2,000 steps. Learning rate 1e-4, 3e-4 or 1e-3, chosen per arm and fold with seed 0. Step chosen per seed, every 100 steps. Both choices use only the stop sites of that fold's training families. No arm is changed after the pilot.
- **Scores.** (1) Each of the seven families left out in turn and scored on its `train` photos. (2) All seven in training, scored on the 330 dev photos (198 sites, ten families). |e| per seed, then the mean over seeds. Photos equal within a site, sites within a family, families equal. **Ten seeds for every arm, controls too.** Gain = 1 − ratio of |e|.
- **Intervals.** 2,000 draws. Each draw takes new sites within each family (the same for all arms) and new seeds for each arm.
- **PASS for C needs all four:**
  1. at least 5% lower |e| than A in both scores, both intervals above 0;
  2. at least 3% lower |e| than B in both scores;
  3. at least 3% lower |e| than C0 in both scores;
  4. dev |e| no higher than MoGe-2 plus one constant. The constant is the mean of −e over the training photos, families equal. This replaces "no more than 10% above MoGe-2's". Reason: in K5 such a constant alone lowered dev |e| by 8.8%.
- D passes by the same four marks, with D0 in mark 3. C0 or D0 is trained only if its arm meets marks 1, 2 and 4.
- **B.** If neither C nor D passes and B meets marks 1 and 4, the plain version takes the place of the X2.8 prototype: one prototype, not two. Logged as a further look.
- **KILL for C or D:** gain over A below 2% in both scores, and the upper end of the interval of the average of the two gains below 5%. The idea is closed.
- **Not resolved:** everything else. No prototype, the idea is parked, no second try.
- **Not read.** (a) As in the text: A above 1.5 × MoGe-2's |e| in both scores. (b) Check with a made-up target before scoring, on real tokens and lengths: label = first principal component of the training tokens, scaled to sd 1 and cut at ±2; made-up ln cell width in metres = −.6 + .5 × label; target = median over known cells of (that − b); m0 is replaced by target + noise of sd .17. One fold with all families, seed 0. An arm whose error on the stop sites is above 1.25 × the best arm's is badly trained and is not read. If A or B fails this check, K16 stops.
- **True-shape arm** (`X4_ideas.md`): report only, after the verdict is filed, and only if nothing passed. It is B with a and b taken from measured depth divided by the photo's own median measured depth, on score 1, in its own file.
- **Report only.** The gain of every family. Score 1 without CARLA (6 sites). Score 2 without FIORD (2 sites) and HAMMER (4 sites).
- **What it can say.** It covers heads on frozen tokens with cell depth and width. It does not test X2.8's height above the ground. A left-out family is new to the head, not always to MoGe-2, which trained on ARKitScenes, Argoverse 2, Hypersim and an earlier TartanAir.
- **Power, small made-up worlds, five seeds.** With no effect: C met mark 1 in 0 of 24 worlds, and KILL was reached in about half; the rest is "not resolved". A true gain of 5% will often end as "not resolved". The full rule with ten seeds was not simulated.
- **Cost.** About 2.5 GPU hours, 3.5 if C0 is needed; D and D0 add about 1. Time one fold first. If the total would pass 5 GPU hours, stop and ask the lead.

## Added by the lead, 2026-12-23 (before any code or score)
- **The easing marked (E) is accepted.** Every arm is told MoGe-2's own answer, because the loop starts from it. Mark 4 is stricter in return.
- **True-shape arm:** as in the box above, nothing else. (A first version of this note, commit 19f1981, described it differently; that was the lead's error and is withdrawn.)
- **Target if X5.2 passes:** decided by the lead in writing before any K16 code, own focal (as in the box) or lens-free (as in X5.2). Not open after that.
- **Status: on hold** until X5.2 has a result; then the lead decides in writing whether K16 is built. **An X5.2 failure no longer closes it** (`experiments/X5/K44/AMENDMENT_1.md`, 12:45 EST); this replaces the "When" line in the box.

Judge's GPU estimate: About 2.5, or 3.5 if the lengths-off control C0 has to be trained. D and D0 would add about 1. This is an estimate: about 20 s per head of 3,000 steps from K3's pilot notes, scaled to 2,000 steps; about 0.5 h for the MoGe-2 run at 10 photos a second; the extra time for the loop is my guess. Nothing is spent while the test is on hold. h. Judge's note: **Verdict:** sound after repair, but do not build it now. The lead's K44 specification closes X2.8 and X2.9 if X5.2 fails, and the driver now lists X2.8 as "after X5.2" (1% chance) and X2.9 as parked.

**The attacker missed three things in the repo:**
- The lead had already fixed the loop's start: MoGe-2's own S, plus noise in training only. That is the real reason to tell every arm MoGe-2's answer.
- K5 has been scored. A linear readout of frozen MoGe-2 features raised the error on left-out families at every strength. One constant alone gave 8.8% on the dev half. So an arm could beat a harmful arm A by doing less harm. The lengths-off control and the new mark 4 guard against that.
- C1 failed exactly on the comparison with one constant.

**What I checked**
- **Counts on ilab1:** 16,455 training photos on 2,280 sites, 165 stop sites, 330 dev photos on 198 sites. All agree with the attacker.
- **Attacker's tables:** they match the saved outputs, apart from the selective "6 of 18" for tuning.
- **My own simulation:** small trained networks in made-up worlds where the tokens hold MoGe-2's answer, 16 to 48 worlds per question. No statistic on real errors or depth was computed. I did read the existing K3 pilot log, which covers stop sites only.

**Weak points**
- My worlds are small: 8 cells and about 1,270 training photos. The directions are solid, the exact rates are not.
- D was simulated on the dev score only, never on left-out families.
- In my worlds the lengths gave B no gain over A even when size information was present, because the tokens already held the shape. A KILL for that reason would be a correct answer to this question.
- I have no power figure for a true gain under the final rule.

**For the lead**
- The easing marked (E) needs your yes.
- If X5.2 passes, decide before building whether K16 should use X5.2's lens-free target. The box keeps MoGe-2's own focal throughout.
- `ACTIVE_JOBS.md` asks for simulations to run on the cluster, not on the Mac. I saw that late, ran mine on the Mac, and have stopped them.

Scripts and outputs are in /private/tmp/claude-501/s/926784174036/scratchpad/k16judge. No repo file was changed.
