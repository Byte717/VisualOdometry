# Other research directions: five ranked, with one decisive test each

2026-12-24. This is a read-only review of the archive, answering the owner's question: "are there any other research directions that we should have/could have taken". It is shaped by the team lead's request: at most five, each with (a) to (e).

Nothing was run on a model, GPU or the cluster for this review, and nothing was downloaded or searched online. One recount on stored files was run on CPU, `reasonedIdeas/other_directions_checks/kitti_gap_recount.py`. No other repository file was changed.

**How it was made.**
1. I wrote down my own guesses before any agent ran.
2. 12 agents read the archive into topic maps.
3. 8 agents proposed directions from different angles. After merging, 43 directions remained (37 D-numbered, plus 6 from a critic, C-numbered).
4. Each direction was then checked by two agents. One searched the archive for whether it had been done. The other judged whether it was sound.
5. 18 survived those checks. I then re-checked the numbers this page relies on against the archive files myself.

The long version, with all 43 directions, the dropped table and the online questions, is `reasonedIdeas/OTHER_DIRECTIONS_2026-12-24_long.md`. It was written by agents and is unreviewed. The scratch scripts and outputs it cites, and my priors, are copied to `reasonedIdeas/other_directions_checks/scratch_unreviewed/`.

**Words.**
- **e** = ln(predicted depth / true depth), the median over a photo. Above 0 means too far.
- **c_place** = the share of the place-to-place size error that the two model lines have in common (paper section 3.4).
- **S** = the truth scatter between places that would, alone, produce all of c_place (reports/NUMBERS.md N435).
- **Protocol.** Unless stated otherwise, numbers are on exposed sets, as published or stored runs. They are labelled camera unknown or true camera, and given as mean |e| or as gain in %.

## Short answer

Yes, there are missed directions, but none is a large missed gain in accuracy. The most useful ones check the yardstick before the model:
- whether the truth could produce the error the models share;
- whether the true camera's harm comes from the models or from our own protocol.

Both can start on CPU from stored files. Two of the five need people (the owner, or a few readers), and two need a scope decision that only the owner can make.

## The five, ranked

### 1. How much of the shared place error could wrong truth explain? (D18; the first step of the lead's (i))

> **Run on 2026-12-24 with the owner's yes: KILLED by its own mark.** On DDAD and NYUv2, every stored camera-unknown run that did not train on the set scatters at least as much as S. The question goes to direction 5. Nothing in the paper changes. See `other_directions_checks/truth_bound/RESULT.md`.

**(a) Question.** On DDAD, NYUv2 and KITTI, can stored runs rule out that truth error alone makes up the place part the two lines share?

**(b) Why it is not settled.** The paper bounds truth scatter only by the steadier of the two camera-unknown lines. That gives limits for iBims-1, KITTI and FIORD only. On DDAD and NYUv2 the paper says a scatter of .034 and .053 "would give all of it", and "How large the scatter really is on these sets we do not know" (reports/PAPER_DRAFT.md section 5.3).

The same argument works for any run whose own error is unrelated to the truth's error. That argument: with e = g − t and g unrelated to t, var(t) ≤ var(e).

A scratch look at the 44 stored runs found the steadiest place-level spreads (`other_directions_checks/scratch_unreviewed/quick/ceiling_out.txt`, unreviewed):
- KITTI: .019 to .020, against S = .046;
- DDAD: .025 (UniK3D with the true camera, after removing the runs trained on DDAD), against S = .034;
- NYUv2: .040 to .045, against S = .053.

If those hold, truth error alone could give at most about .13 of KITTI's .69, .27 of DDAD's .49 and .51 of NYUv2's .77.

The weak point is that the tightest values come from true-camera runs. Their camera numbers come from the same calibration chain as the truth. On DDAD, the camera-unknown runs come out near or above S once the DDAD-trained runs are removed. So DDAD may stay open.

This was a weak bound, not a weak proxy.

**(c) Cheapest decisive test.** Write down three things before computing:
- Which runs may be used: exclude runs trained on the set (code/train_overlap.md; experiments/X6_claim1/depthvlm/RECOUNT.md).
- How the run is chosen: the smallest place-level spread among eligible camera-unknown runs, as the headline. True-camera runs are reported second.
- Which photo and place files are used: Table 4's own (experiments/X6_claim1/odds_exposed_errors.json.gz).

Then bootstrap over places.
- **Pass:** on a set, the upper 95% end of the bound is below S. Then print "truth alone can give at most X of c_place" for that set.
- **Kill:** the bound is S or more on both DDAD and NYUv2 with camera-unknown runs. Then this adds nothing, and the question goes to direction 5, which has two kinds of truth.
- **Positive control:** add a planted offset per place, with spread S, to the stored truth of one set (that is, to every run's error on that place). The procedure must then report a bound of S or more. A planted offset of 0 must leave the bound unchanged.

**(d) Cost.** CPU minutes on this Mac, plus 1 to 2 agent hours with an independent recount. Exposed sets only. The Gate 1 sets need the cluster, which is optional.

**(e) Owner's yes.** Yes. It runs no model, but D141 allows "No new tests ... unless a reader finds a fault in a claim".

### 2. Does the true camera's harm come from the models or from our ruler? (the lead's (ii), with D36 and D02)

**(a) Question.** Giving the true camera makes results worse on RELLIS-3D (−166%) and HAMMER (−31%) (experiments/X10/K53/RESULT.md). It also turns the constant from a help into a harm of 15.3%. Is that a property of the models, such as a bias at close range or with narrow lenses? Or does it come from the ruler: a camera file, a protocol step or a depth convention?

**(b) Why it is not settled.** Each number was used inside its own protocol, and nobody asked this as its own question. I checked these facts in the archive:
- **The harm is a per-set offset.** In results/x10/K53/score.txt, once each set's own average is removed, the true camera beats no camera by 16.1% [9.5, 22.6] (mean |e| .0915 against .1091), where it had lost by 2.6% [−14.5, 7.3]. On RELLIS-3D the error falls from .3519 to .0830. Removing the set average uses the truth, so this is a diagnostic only. It says that the camera helps everything except one offset per set.
- **Two of our own pipelines disagree on KITTI.** I recounted this with `reasonedIdeas/other_directions_checks/kitti_gap_recount.py`, pairing by drive over 28 drives:

  | MoGe-2 ViT-L, mean e on KITTI | E020 | DIMED records | Gap |
  |---|---|---|---|
  | Camera unknown | −.097 | −.198 | +.101 |
  | True camera | −.080 | .000 | −.079 |

  Each gap is about twice the constant, and the two have opposite signs. In E020's protocol, MoGe-2 with the true camera is too near on KITTI, where adding the constant would help. In the paper's protocol it is unbiased.
- **The true principal point leaks into "camera unknown" runs.** Gate 1 photos went through MoGe's evaluation loader, which "recentres the optical axis", even in camera-unknown runs. The same file says recentring "needs the true principal point" (experiments/R2/PROTOCOL.md, Amendment 1). The paper never mentions recentring or the principal point (0 matches in reports/PAPER_DRAFT.md).
- **HAMMER is not only a file problem.** All 23 true-camera runs on HAMMER are too far, at least +.104 and +.267 on average. The camera-unknown runs are too far too: +.130 on average, 76% of runs (scratch, `other_directions_checks/scratch_unreviewed/quick/offsets_out.txt`). X15 had already found DIODE's camera file wrong (887 against about 1,321 px; DECISIONS D139). HAMMER's file was never checked.

**(c) Cheapest decisive test.**
- **Step 0 (CPU, reading only).**
  - Read HAMMER's focal and image size in the benchmark copy and in the loader, and check that both belong to the same sensor and resolution.
  - List every step of the MoGe evaluation loader that uses the true camera in camera-unknown mode.
- **Step 1, the decisive arm (cluster).** Run MoGe-2 ViT-L on E020's 40 KITTI frames. Start from the native frame and add one step at a time:
  1. recentre;
  2. crop;
  3. resize to the benchmark size;
  4. turn the output mask on.

  Run each step with and without the camera. Score each both ways: ln of medians and median of ln.
  - **Pass:** one step, or the scoring rule, explains .04 or more of either gap. Then the true camera's harm is at least partly the ruler: the paper must state the protocol, and the claims that depend on the camera must be read again.
  - **Kill:** no step explains .04. Then report an interaction, add the protocol caveat and stop.
  - **Positive control:** give the camera with the focal multiplied by 1.10. Since depth follows the focal with an elasticity of .74 to .87, ln depth must move by about +.07 to +.08. If it does not, the ladder cannot see a known change.

**(d) Cost.** Step 0 takes minutes. Step 1 takes about 0.1 GPU hour and 2 to 3 agent hours. It uses KITTI and HAMMER, both exposed. No download: the frames are on the cluster.

**(e) Owner's yes.** None for step 0. Step 1 needs it: it is a model run on the cluster. The KITTI gap and the undisclosed recentring may be "a fault in a claim" in the sense of D141. The lead and the owner decide that.

### 3. What does each extra piece of information buy? (D06 and D10; the lead's (v) is its top rung)

**(a) Question.** Go up a ladder on the same photos and measure what each rung buys:
1. photo only;
2. plus the constant;
3. plus the pooled own lens;
4. plus the true lens;
5. plus the true lens and n labelled photos from other places;
6. plus a metric source (IMU, known baseline).

Which rung is worth asking the owner for? Direction 2 found that the true lens's harm is one offset per set, and a few labelled photos estimate exactly such an offset.

**(b) Why it is not settled.** The scope question was never put to the owner with numbers: "the owner is told, but no decision is asked for" (DECISIONS D77). The owner offered 50 to 200 of their own photos for the focal count (E01, context/driver/OWNER_2026-12-23f.md, Stage D), and nobody took up the offer. X12 then closed E01 with "no sample photos for E01".

The rungs exist only in pieces, on different photos:
- constant: 7.9%;
- pooled lens: 7.0% [2.3, 11.5];
- same-camera labels: four-model average 1.4%, MoGe-2 6.5%.

Missing are n = 1, 3 and 10, and the rung "true lens + n labelled".

A scratch hint cuts both ways. Five labelled photos from other places changed MoGe-2's camera-unknown error by anything from +57% (KITTI) to −14% (DDAD, ETH3D). With the true lens, they made 6 of 7 sets worse. The offset may differ from place to place, and only the test settles that.

The lead's (v) is the top rung. A metric source fixes the scale by construction, so the only research question left is how few metric readings are needed, and that is the same ladder.

**(c) Cheapest decisive test.** Run it on CPU, on the stored DIMED file (seven exposed sets). Fix the place blocks and a shrinkage rule first. Then score rung 5 with n = 1, 3, 5 and 10, leaving one set out at a time.
- **Pass:** "true lens + 5 labelled" beats "camera unknown + constant" by 10% or more, with the interval above 0.
- **Kill:** under 5%, or the interval includes 0.
- **Positive control:** plant an offset of .10 in one set's stored errors. The 5-shot rung must remove at least 80% of it.

Then write one page for the owner: the measured gains and harms, ending in one yes/no question. May labels per deployment, the focal stored in the file, or a metric sensor enter the goal?

**(d) Cost.** About 1 CPU hour and 2 agent hours, plus about 30 minutes of the owner's time. No download. Exposed sets only. Repeating it on the Gate 1 sets needs the cluster.

**(e) Owner's yes.** Yes for the CPU test (D141). The answer to the scope question is the owner's alone: using labels or a sensor at use is a change of scope (AGENTS.md section 6).

### 4. People as an independent fifth reader (D04)

**(a) Question.** Is the place error the models share information that the photo lacks, or misreadings that the photo could resolve? People share no encoder and no training data with the models.

**(b) Why it is not settled.** The archive has no human distance reader; both a checker's search and mine found none. The VLM readers spread 3.34 times as much as the ensemble, too much to bound anything (experiments/R4_final/B_sources/RESULT.md).

K46 was closed on paper, rightly, with this ruling: a reader's error is only an upper bound, and "Two such bounds that agree prove nothing" (experiments/X6_claim1/K46/RULING.md). A human reader adds something only if the person-model error product falls clearly below the two-line product.

**(c) Cheapest decisive test.** The owner runs a pilot: 40 NYUv2 and iBims-1 photos, one marked point each, a guess in metres.
- **Gate:** the projected standard error of the person-model product at full size is at most one third of the two-line product. On NYUv2 that product is .067², about .0045.
- **Full run:**
  - **Pass:** the upper 95% end of the person-model product is below the two-line product. Then the models share misreadings that the photo could resolve.
  - **Kill:** the pilot fails the gate, or the product is not below.
- **Positive control:** a synthetic reader, made from the truth plus independent noise of the pilot's size, run through the same estimator, must come out below the two-line product.

**(d) Cost.** The pilot takes 30 minutes of the owner's time. The full run takes 3 to 5 people for 45 minutes each, plus about 1 agent hour and 1 CPU hour. It needs a copy of about 120 exposed photos (a few MB) from the cluster.

**(e) Owner's yes.** Yes: people's time, a copy from the cluster, and the university's rules for human participants before anything is published.

### 5. A fresh close-range set the owner captures, measured two ways (D24 and D17; the lead's (i) on new data)

**(a) Question.** On photos that no model has seen, measured by two independent witnesses, how much of the shared place error is left? This set would be both the lead's two-truth set and the only clean fresh test left after D131.

**(b) Why it is not settled.** The team chose public laser sets (DECISIONS D41, D46), and the fresh test then died on the makers' misregistration (D112, D117, D131). No open laser set covers 0.1 to 3 m in 70 or more places (DATASET_CANDIDATES.md line 12). An owner capture was proposed early (literature/topic_reviews_raw.md line 187) and never costed.

A cheaper two-truth candidate may already be on the cluster: the ARKitScenes visits used in Gate 2. They pair laser-scan depth with the iPad's own depth. I have not checked whether the cluster copy holds both. The iPad depth is blended with the photo by a network, so it is not a fully independent witness.

**(c) Cheapest decisive test.** A bias pilot:
1. Shoot 3 places from a tripod at about 0.3, 1 and 3 m.
2. Measure 9 marked dots with a hand laser and with a tape.
3. Log the lens field of each shot.

- **Pass:** in a distance band, the laser-against-tape difference and the difference from moving the laser's reference point both stay under .01 in ln. Then go on to 70 or more places.
- **Kill:** either difference is above .02. Then drop that band.
- **Positive control:** move the reference point by a known 1 cm. The comparison must show about .033 at 0.3 m.

Power is low. Gate 1's 70 sites could not settle 8.1% [−8.2, 21.1], so 70 places settle only large effects.

**(d) Cost.** About 10 to 12 hours of the owner's time (a guess) and the purchase of a hand laser. The pilot uses no GPU. Model runs come later, each with its own yes. Wanderland and MAN TruckScenes are not touched.

**(e) Owner's yes.** Yes: time, the purchase, privacy (read camera fields only), and a separate yes for any model run.

## Where I differ from the lead's ranking

- **(i) Same question, cheaper first step.** Stored runs give a bound in CPU minutes (direction 1). A two-truth set is needed only where that bound stays open, probably DDAD (direction 5).
- **(ii) Agreed; ranked second.** The archive sharpens it. The harm is one offset per set, and our own two pipelines disagree on KITTI by .08 to .10. So the first test is a protocol ladder, not a study of training data. The decisive arm is not CPU-only: it needs 0.1 GPU hour on the cluster.
- **(iii) Demoted.** The archive closed this curve on paper for lack of power:
  - K43 was dropped at 13% power (DECISIONS D44).
  - A 5% gain needs about 4,950 new places, and the open real sets hold 260 to 400 (DECISIONS D82; experiments/X3/K24/DESIGN_DRAFT.md line 222).
  - The owner's D83 left K24's arms untrained.

  As an explanation only, it costs about 8.9 GPU hours and cannot say why C1 failed. Only an owner or multi-phone capture could feed a real curve over sources, and even 15 phones would not make it readable (long version, D17).
- **(iv) Dropped.** The +49.47 [+46.86, +51.92] is input injection against plain replacement, on pointer chasing with more hops than in training (research_ideas/backward_threading/RESULT_T4cd.md). It does not carry over to depth, for four reasons:
  1. Two passes beyond the hop count cost 56.6 to 71.7 points, and no loop settles to a fixed point. A refinement loop for depth needs the opposite, since a photo has no hop count.
  2. On the harder T4d task the loop leads by about one point, and the protocol does not determine that result.
  3. The error this archive studies is a scale per photo plus a place part shared across models: missing information, not missing compute. A perfect scale per image cuts AbsRel from .1186 to .0417 (200 exposed images; reports/PROGRESS_REPORT.md line 131).
  4. Input injection in looped networks is probably published (an ONLINE question below).

  Reopen it only for a depth model with an iterative decoder, aimed at shape rather than scale.
- **(v) Folded into direction 3** as its top rung. Agreed: the scope is the owner's to decide.

## Should have, in hindsight (short)

1. **Step 0 for every test set:** check the camera file and whether the laser lies on the photo, before planning. DIODE's file was found wrong late (X15), and the makers' misregistration only in the dry run (D131).
2. **Parity between our own pipelines.** R2 logged a .061 move on TUM as a side note (experiments/R2/A_RESULT.md line 27) and never separated its cause. The KITTI gap of direction 2 is the same problem.
3. **The scope question, with numbers,** when the owner offered photos (E01) and the lens cut error by 18 to 49% on 8 of 10 sets (context/driver/X7_ideas.md line 226). This is direction 3.
4. **A positive control for each cheap proxy.** K3 and K22 ended "not read", because their control spread (.246; .349 and .328) was above the .20 limit. Still cheap: a table of what each kill could have detected (D23, about 1 CPU hour). Mark a kill "informative" if the upper end of its interval is below its bar.
5. **For X11, accuracy at equal compute, not only compute to a target.** Under SPEC 9.6, coupled against random could only come out UNCLEAR, because no group run reached the target (D26). It takes seconds of CPU on the stored rows. The local copies sit in a temporary folder, `/private/tmp/claude-501/s/926784174036/scratchpad/x11res/stage2/`, which a cleanup can clear; the originals are on iLab.

Checked and rated weak, though they were on my own list: a matched test of the owner's compatibility representation (D27), and answering R1's view question from C1's records (D22). The reasons are in the long version.

## Could still, lower priority (one line each; details in the long version)

- **Paper hygiene, CPU only (each needs a yes under D141):**
  - C01: recount the "in every count" claims across all coded analysis choices at once.
  - D19: check the place units at 2 and 4 times the block size.
  - D21: a truth card per set.
  - C05: a seeded test packet of drawings for the outside reader, when one is named (D142).
- **Lens rulers with no model:**
  - D08: focal from square tile lattices. Step 0 is free on stored focal errors.
  - D07: distance from the period of lane dashes. This is the only survivor rated new; the prize is narrow.
- **Training supply:**
  - D13: teach focal reading on many cameras. A bound on paper comes first.
  - D15: finish K11's street panoramas. They were stopped, not failed; the ceiling is small.

## My own guesses, written before the agents ran, and how they did

| Guess | Outcome |
|---|---|
| Calibrated ambiguity | Done in R3: coverage holds, no width saving. Closed. |
| A human baseline | Open. Direction 4. |
| A focal-dependent bias | Open and sharpened. Direction 2. |
| VO with a metric source | Scope. Top rung of direction 3. |
| Selective prediction | Partly done (keep-70% gained 6.8% against a 15% bar). Closed. |
| Weak proxies | Open as the power audit (should-have 4). |
| A learning curve over places | Closed for power. See (iii) above. |

## ONLINE questions for the separate chat (only those the five need)

- Which KITTI depth (raw or annotated) and which crop and recentring does DIMED (2611.20518) use? Does MoGe's loader use the true principal point when the camera is "unknown"?
- What intrinsics did HAMMER's makers publish for each sensor and image size, and are there errata?
- Was DA3-metric trained on DDAD, or on other data from the same rig?
- Are there published comparisons of people and networks estimating absolute distance from one photo, in log error, with per-photo correlation?
- How accurate are consumer laser distance meters at 0.1 to 3 m, and where is their reference point?
- Does the ARKitScenes release pair laser-scan depth with the iPad's own depth for the same frames? Is the iPad depth blended with the image by a network?
- Is input injection in looped or recurrent networks (against overthinking, for extrapolation) already published?
