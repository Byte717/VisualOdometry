# X13: attack on the four small-model plans
2026-12-23. Reading and small sums only. Nothing trained, run on a GPU, downloaded or accepted. Size error = |ln(predicted / true depth)|, raw metres, no camera given, no alignment, seven exposed sets, places equal, then sets equal, unless said otherwise. All these sets are exposed: they describe, they prove nothing.

## Verdict
| Plan | Keep? | Main reason |
|---|---|---|
| strong (ViT-B, all weights) | **Yes, only after repair** | The only one that is a small, fast model with a chance to be useful. Its teacher labels probably cost three times what it says |
| size only (ViT-S + size net) | No, but keep its first test | Teacher labels counted four times too cheap; its pass mark skips the comparison on which C1 failed |
| cheap (frozen MetricAnything + head) | No | Not a small model; repeats K3, K5 and K22; its stop number does not reach its own end mark |
| selective (weights from agreement) | No, as its author says | Published and own tests point against it; keep the random-teacher arm |

No plan is ready for the owner as it stands. "No training" must be on the same page as an option: MetricAnything alone (.112, one network) and the mean of MetricAnything and UniK3D (.100, two networks; picked after seeing these sets).

## 1. Costs, redone
**The one measured teacher speed.** K22 made 5,032 predictions = 1,258 photos x 4 models in .47 GPU hours (`experiments/X2/K22/AMENDMENT_1.md` line 33, `NOTES.md` line 92). That is .336 s for one photo and ONE model, so **1.34 s a photo for all four** (one A4500; includes loading and two restarts, so a long job may be somewhat faster).

| Plan | It assumes, per photo for four teachers | First test, stated -> redone | All, stated -> redone |
|---|---:|---:|---:|
| cheap | 1.28 s | 1.37 -> 1.4 | 5.75 -> about 6 |
| selective | 1.2 s | 13.6 -> 14.1 | 55.1 -> 58 |
| **size only** | **.336 s (wrong by 4)** | 4.2 -> **13** | 18.5 -> **44** (own hard stop: 27) |
| **strong** | **.44 s (assumed)** | 6.0 -> **9.5** | 100 -> **about 138** |

- **Size only:** it reads "5,032 photos in .47 h"; they are 5,032 predictions of 1,258 photos. Labels: 31,279 x 1.344 s = 11.7 h (not 2.9) and 60,000 x 1.344 s = 22.4 h (not 5.6), 25.6 h more in all.
- **Strong:** labels 14,000 x 1.344 s = 5.2 h (not 1.7) and 137,000 x 1.344 s = 51.1 h (not 16.7), 37.9 h more in all. Its .11 s a model comes from a MoGe-2 job, not from these four models. With training, controls and reserve unchanged (81.5 h), 18.5 h are left for labels: **about 50,000 photos, not 147,000.**
- **This changes its stop rule.** The exponent 1.81 belongs to 147,000 photos. For 50,000 it is log4(50/12) = 1.03. Its own "go" example (.85, then .72) then gives .72 x .847^1.03 = .61: stop.
- The other sums are right as arithmetic. All training speeds (20, 25 and 100 photos/s) are guesses; 100 photos/s also needs a disk and processors that decode that fast on a shared node.
- **Missing in all four:** time and memory of the ensemble and of each model on one GPU. The owner asked for these measured numbers IN the plan (`OWNER_2026-12-23d.md`, point 5). All four make them step 0 of the run. This is the first thing to ask for: about half a GPU hour.

## 2. Which would fail, and why
**Strong.** (a) The main risk: C1 trained a ViT-L encoder on 16,455 photos and beat "MoGe-2 plus one constant" by only 3.8% [-1.3, 8.4]. The student must do better from a worse start: from .158 to .130 is a cut of 18%. (b) The projection is shaky. R(147k) goes with R(12k)^2.81 / R(3k)^1.81; if each R is off by 3% (one seed each), the projection is off by 10%, so .60 may be .54 or .66. (c) The two judging sources are off-road driving (about 9 recording days, not 145 places) and one chest camera in Moscow. At least four of the seven sets are indoor or tabletop in whole or part (NYUv2, iBims-1, DIODE, HAMMER). A pass says nothing about them. (d) "Useful" can be reached by a model that is worse than MetricAnything; the speed must then be what the owner wants.

**Size only.** (a) Closest to what already failed: C1 followed the needed correction with slope .48 at home and .11 elsewhere. A share of .30 on left-out KINDS of photos is far more than that suggests. I would put the first test at 15 in 100, not 35, and the whole plan near 5 in 100. (b) The final mark (.141, and better than small models plus a constant) leaves out MoGe-2 ViT-L plus a constant (.134). That comparison failed C1. (c) Arm C sees its 28,423 photos about 10 times, arm A its 91,279 photos 3 times. Repeats are what made C1 learn places, so "teachers beat labels" could come from that alone. (d) The lens and shape stay those of ViT-S, so it does not copy the point map.

**Cheap.** (a) I agree with its own 5 in 100. K5: heads on frozen features gained in none of the left-out families. K22 was not read because the control heads spread by .349 and .328 (limit .20); 2,445 photos do not cure that, and the plan sets no limit on the spread between seeds. (b) **Its stop number is too low by its own rule.** It counts 5.2 times the photos, but 4,890 of them show the same places again. Places grow from 2,445 to 6,941 (2.84 times, counting every drive as a place). The unexplained half then shrinks to .50 / 1.685 = .30, so .70 is explained, not the .78 it needs. The stop number would have to be .63. (c) A success is still a ViT-L: as large and slow as MetricAnything, about 6% better.

**Selective.** (a) Its test asks for 3% with the interval above 0. The nearest interval we have (weights from spread: -1.9% [-4.3, .7]) is 2.5% wide on each side. A true gain of exactly 3% would pass only one time in two, because the measured gain must itself reach 3%. (b) Five arms are compared on the dev half and the best goes on: the winner's number will look too good. (c) Two thirds of the small test are synthetic rooms with one lens; its forecast of .118 comes from published models trained on far more photos. The mark "better than ViT-B plus a constant" is the one likely to stop it.

## 3. What only repeats known work
- Copying several depth models into one is published, and MetricAnything is itself such a student (`allowed_and_known.md`). None of the four is a new method. The worth is speed.
- Agreement weights and a random teacher per step: 2502.19204, table 4 (from our notes; I did not open it). Weights from the spread: our round 3.
- Heads on frozen features: K3, K5, K22. Size branch beside frozen geometry: C1, block D.
- The driver dropped the consensus student after Gate 2 (D10, no rescue). A plan that claims better accuracy than the teachers would reopen it. All four claim less, and must keep to that.

## 4. Hidden leaks between training and test photos
1. **The teachers have seen some training places.** All four list Argoverse 2 and at least three list ARKitScenes (`experiments/R2/PANEL.md`); `code/c1_score.py` marks Hypersim and TartanAir as known to MoGe-2. There the answers are better, and the correction to copy is another one, than on new photos. Hits every plan that uses C1's photos, most of all the average over left-out families in "cheap". Repair: judge the copy on PanoInfinigen, MetricScenes, OctoSense, ORAD-3D and EgoWalk, and report known families apart.
2. **Web photos can show test places.** Open Images comes with photographer and title, no place. A split by photographer does not part two people at the same landmark. MetricScenes (C1's stop and gate places) holds landmark photos, York Minster among them; the fresh candidate SpatialArena has famous buildings too (`DATASET_CANDIDATES.md`, lines 411 and 783). Searching near-copies of BENCHMARK photos (selective) misses this. New York (closed by D30) has the same problem. Repair: drop photos with place names in the title, search by image features against stop and gate places, and list what stays unknown. Fresh photos must not be opened for this, so for them only names can be checked. The owner must accept that rest.
3. **C1's own split leaks.** Without shared posters and streets its gain on ARKitScenes falls from 8.2% to 1.9% (`experiments/R4_final/C1/RESULT.md`, Amendment 6). Strong uses that split as it is; cheap does not mention it; size only handles it.
4. **Same generator, two names.** Infinigen2 and PanoInfinigen must be one group. Strong and selective split by room only.
5. **Drives are not places.** OctoSense has about 204 areas more than 1 km apart, not 351 (fewer without the 20 excluded drives); ORAD-3D about 9 days, not 145. Cheap and size only count drives, so their intervals would be too narrow.
6. **Cheap, main run:** 4,890 = 2 x 2,445, so the stop places are trained on and also choose the step. This breaks its rule of one role per place.
7. **The yardstick is used up.** The teachers were picked on the seven sets, the two-model mean was found there, and the judge half has 193 logged looks (`R3_explore/RESULTS.md`). "Scored once" does not make it fresh.

## 5. What I would show the owner
One plan, the strong one, repaired:
1. Measure time and memory of all models on one GPU first (.5 GPU hours); then write the hours.
2. First test without any download, taken from "size only": leave whole kinds of photos out, one photo per place. About 7,000 photos x 1.344 s = 2.6 h of labels. Train the ViT-B student, two seeds. Stop number: share of the correction copied on left-out kinds, with leaks 1, 3, 4 and 5 repaired. Only a pass justifies asking for web photos.
3. Main run for about 50,000 photos, not 147,000, unless step 1 shows faster teachers. Its 50,000 steps x 32 would then show each photo 32 times, not 11, so the steps must be cut too (C1 learned its places by repeats). Projection exponent to match.
4. Controls: a student copying MetricAnything only, and a random teacher per step. Always beside them, untrained: MetricAnything, the two-model mean, MoGe-2 ViT-L plus a constant.
5. Odds I would write (judgement): first test passes 30 in 100; useful small model 20 in 100 (the plan says 35); replaces the ensemble 3 in 100 (the plan says 8).

**Order.** The owner wanted this plan after the main test is registered. That test is halted, so the page can be shown, but no GPU hour before the owner's yes.

**Not checked:** the authors' new sums over stored predictions, the papers, whether K22 stored each teacher's lens (cheap needs it), and which of the seven exposed sets the teachers list as training data. The last one should be looked up before any plan is shown.
