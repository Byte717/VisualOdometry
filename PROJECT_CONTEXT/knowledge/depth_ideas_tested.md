# Depth method ideas: what was generated, tested, killed, stopped (as of 2026-12-24 ~17:00 EST)

Scope: R3 explore (51 ideas), R3 directive blocks A-C, exploration track X1-X10 (K1-K53), X11 multilevel (owner's idea), X12 reasoned-ideas review, X13 small-model plan, `reasonedIdeas/REASONED_IDEAS.md` (9 analysis rounds).
Abbrev: `RA/` = `research_autonomy/`; `RI` = `reasonedIdeas/REASONED_IDEAS.md`; D# = `RA/DECISIONS.md`.
Conventions (unless stated): |e| = mean |ln(median pred / median true depth)| per photo, raw (no alignment), **U** = unknown intrinsics (true camera NOT given), **K** = known intrinsics (true camera given); gains = % cut in |e| vs the frozen four-model ensemble; [a, b] = 95% site/scene bootstrap CI. **Every number below is on EXPOSED data (screening only) unless marked otherwise.** No idea in this file has a fresh-data result.
Tags: [ESTABLISHED] measured + reviewed/rerun by 2nd agent · [MEASURED] single pass · [HYPOTHESIS] · [OPEN] · [STOPPED-not-negative] · [KILLED].

## 1. Bottom line
Roughly 200+ method ideas (R3 51; X1-X10 ~76; RI 83 deduplicated entries E01-E83; X12 16 new) produced **no better single-image metric-depth method on any data** [ESTABLISHED, `RA/experiments/R3_explore/RESULTS.md`, `RA/context/driver/X10_fresh_ideas.md`, `RA/experiments/X12_reasoned_ideas/SUMMARY.md`]. The error that matters is one global scale number per photo (~65% of raw AbsRel, RI §1.1), it is largely shared across models, and the largest reducible part is the **focal (lens) guess** (58% of MoGe-2's squared size error, `X12/ideas_raw_attack.md` H2). Focal cannot be recovered from the models' own outputs; only new metric information moves it, and true focal itself is uneven (hurts the 4-model ensemble on RELLIS-3D, HAMMER). Retrained methods: R2.D separate scale backbone -40.1% (overfit); the best, C1 scale branch, beat MoGe-2 by 11.1% but only 3.8% [-1.3, 8.4] over MoGe-2 + one constant -> FAIL, and it memorised training places. The owner's multilevel training (X11) **FAILS** on speed (6.2x ordinary compute to 1 pt below target; coupled vs random UNCLEAR). **Many kills were by weak proxies** (frozen-feature small heads, 1,024 px frames, ensemble-predicted shape, pilot supply) so those ideas are untested, not refuted; ~6 lines were STOPPED-not-negative by the owner's narrowing (D92). Status now: method search closed except by owner yes; main fresh-data test stopped, NOT TESTED (D131); X12 advised closed (D115); X13 a draft (D105, D131).

## 2. Timeline
| Date / time (EST) | Id | Event | Source |
|---|---|---|---|
| 12-22 | R1.0 | Cross-model structure: MoGe-2 .146 -> equal-5 average .097 (DIMED 4,325 photos, 7 sets, U, raw) | ledger R1.0 |
| 12-22 | R2.A | Frozen 4-model ensemble .101 vs MetricAnything .115, gain 12.3% [5.4, 18.1] (DIMED exposed, U) | ledger R2.A |
| 12-23 | R2.G1 | Gate 1 PASS: ensemble beats MetricAnything 16.5% [5.2, 27.6] on ZEDD/RELLIS-3D/FIORD (fresh then, exposed now; U, raw; 338 img / 70 sites) | `RA/experiments/R2/GATE1_RESULT.md` |
| 12-23 | R2.D | Separate scale backbone on real metric data: FAIL (overfits) -40.1% [-58.1, -22.6] (7 exposed panels, 3 seeds) | ledger R2.D |
| 12-23 | R3 | 51 ideas (33 from 10 agents + 18 driver); 33 tested: 26 killed, 5 inconclusive, 1 invalid, 1 survived (ceiling) then dropped | `RA/experiments/R3_explore/README.md`, `RESULTS.md` |
| 12-23 | R3 directive | Stop recombination, consensus student, RGB-only focal correction; run Blocks A-C with pre-committed end rule | `RA/context/driver/R3_directive.md` |
| 12-23 | R4.A, B1-B3, C1 | Narrow-lens claim killed (0/5 models); all 3 new RGB-only scale sources stopped at Stage 1; C1 FAIL | `RA/experiments/R4_final/{A_lens,B_sources,C1}/RESULT.md` |
| 12-23 | X1-X9 | Driver batches, ~70 ideas, kill tests K1-K52 (K53 is X10); judges amend most tests before code | `RA/context/driver/X*_ideas.md` |
| 12-23 13:54 | D63 | 700-step prototype length adopted (S0: 2.93% worse vs 3% limit); **no idea prototype was ever trained under it** | D34, D63 |
| 12-23 13:58 | D64 | K25 KILL; K44 STOP -> X5.2 never trained; K16/X2.8/X2.9 closed untested | D64, D74 |
| 12-23 14:20-14:39 | D74-D77 | Driver advises ending method search; X10 fresh proposers + judge: queue "empty" for goal as written | D74, D76, D77 |
| 12-23 15:02 | D83 | **Owner priorities**: main fresh test first; finish K2/K11/K13/K18/K22/K53/K1b only; no explain-only tests; K24 arms not trained; K22 double-KILL ends method search | `RA/context/driver/OWNER_2026-12-23d.md` |
| 12-23 15:14-15:37 | D86-D90 | K1b, K53, K22 (NOT READ), K2 (PASS, X1.4 not started), K24 part 0 (not resolved) read once | D86-D90 |
| 12-23 15:56 | D92 | **Owner narrows search to ONE idea: multilevel training**; K11, K18, X1.4, X1.9/K49, K24 arms STOPPED-not-negative | `RA/context/driver/OWNER_2026-12-23e.md`, `RA/experiments/STOPPED_2026-12-23.md` |
| 12-23 17:45 | owner | X11 plan approved, <=40 GPU h + 31 MB Fashion-MNIST | `OWNER_2026-12-23e.md` |
| 12-23 18:50 | D98 | Owner opens X12 (Stages A-C, CPU only, no download/model run; Stage D needs yes) | `OWNER_2026-12-23f.md` |
| 12-23 21:33 | D105 | X13 small-model page drafted; advice: step 1 timing only, no training | D105 |
| 12-23 22:38-22:58 | D113, D115 | X12 Stage A accepted; summary: advice **close X12** | D113, D115 |
| 12-24 00:22 | D119 | E28 DIODE-dependency register NOT PASSED 3x, abandoned (search aid only) | D119 |
| 12-24 00:56-09:03 | D122-D126 | X11 Stage 1 done (1b "not resolved"); report corrected; owner "Yes" to 84-run reserve | D122, D125, D126 |
| 12-24 10:28 | D128 | **X11 closed: FAILS**; advice stop; Design A (0.5 GPU h) only with owner yes | D128 |
| 12-24 13:31 | D131 | Owner stops main test: claim 1 on fresh data **NOT TESTED**; X13 stays draft | D131 |
| 12-24 13:33 | D132 | No online search in research chat; ideas dated before any lookup | D132 |
| 12-24 16:39-16:44 | D139, D140 | X15: DIODE lens ~1321 px (not 886.81); paper's 10.0% K gain "on the edge", not claimed | D139, D140 |

## 3. Established / measured results (the facts every new idea must respect)
| # | Result | Number (protocol) | Status | Source |
|---|---|---|---|---|
| 1 | Global per-photo scale dominates raw error | geo5 raw AbsRel .1186 -> .0417 with oracle scalar (~65%); spatial field <=.006 (AbsRel, U, raw, MoGe-2 ViT-L, V5 200-img geo5 cohort; .1216 -> .0418 on 191 after locked-scene fix). "65%" is not an additive share: oracle scalar is fitted on scored pixels and parts combine sub-additively (X12 `ideas_raw_attack.md` H3) | [MEASURED] (archive) | RI §1.1 |
| 2 | Focal is the larger part of size error | MoGe-2 camera part .112, size part .095, total .146; 58% of squared error from focal/shift solve (DIMED 4,325, 7 sets, raw; total = U error, size part = error with true K, camera part = U-K split) | [MEASURED] | `RA/experiments/X12_reasoned_ideas/ideas_raw_attack.md` H2; `RA/experiments/R1/r10c_camera_size.json` |
| 3 | Recombining/reweighting existing predictions is exhausted | upper bounds fitted on scored data 1-4% (judge half, U) | [ESTABLISHED] (2nd-agent rerun) | `R3_explore/RESULTS.md` |
| 4 | True focal is the one large lever, but uneven | K cuts ensemble mean abs e by about 17-25% (R3 judge half); MoGe-2 .146 -> .094/.095 with K (DIMED 7 sets, R1.0c); but 4-model ensemble on 10 sets -2.6% [-14.5, 7.3] (K53 arm K, 330 dev photos) because RELLIS-3D -166%, HAMMER -31% | [MEASURED] | `R3_explore/RESULTS.md`; `RA/experiments/X10/K53/RESULT.md` |
| 5 | Focal cannot be read from models' own depth | camera-2 -14.9% [-18.9, -10.9]; test-time-1 focal err .049 vs limit .04; physics-2 -2.5% [-3.6, -1.5]; normal-head -12.3% [-19.6, -5.4] (judge half, U) | [ESTABLISHED] | `R3_explore/RESULTS.md`, `normal-head/CHECK.md` |
| 6 | One constant is a strong baseline | MoGe-2 + .0407 (fitted on C1 stop sites) -> 7.9% [5.4, 10.8] (DIMED, 7 sets, U, raw); 2 of 18 published runs better (MetricAnything, largest Depth Pro 2), 3 not separable, 13 worse; constant from other six sets 4.2% [.8, 8.7], hangs on single sets (D139) | [MEASURED] (description; K42 may not support/close ideas or be cited about C1) | `RA/experiments/X4/K42/RESULT.md` |
| 7 | Retrained scale branch (C1, MAGE-style, open data) | +11.1% [7.3, 14.9] vs MoGe-2; +3.8% [-1.3, 8.4] vs MoGe-2+constant -> FAIL gate (7 sets, U, raw, 3 seeds); ensemble+C1 +3.2% [0.7, 5.8] (reported only) | [ESTABLISHED] (registered) | `RA/experiments/R4_final/C1/RESULT.md`; ledger R4.C1 |
| 8 | C1 memorised places/photos | K23 A R .405 [.363, .458]; never-drawn photo +42.4% [30.5, 56.2] (K24 p0); correction slope .48 home vs .11 away | [MEASURED] | `RA/experiments/X3/K23/RESULT.md`, `X3/K24/RESULT_part0.md`, `RA/context/driver/X5_ideas.md` §2.4 |
| 9 | Seeds of one recipe are near-identical | output avg of 3 C1 seeds 1.3% [.9, 1.8] (K23 B: 673 stop photos, 147 held-out sites of 5 training families, U); weight avg .4% [-.1, 1.0] (K25: 330 dev photos, U) | [MEASURED] | K23 B; `RA/experiments/X3/K25/RESULT.md` |
| 10 | Models barely use object size | pasted object gets 3-10% of deserved scale weight (5 models); own photo 17-74% (38 objects); PASS at minimum margin | [MEASURED] | `RA/experiments/X1/K2/RESULT.md` |
| 11 | Error is shared, not averaged away | share common to all four .38 [.25, .46] dev; .56 [.27, .65] Gate 1 | [MEASURED] | `X4_ideas.md` §6 |
| 12 | Disagreement does not rank photo errors | rank corr .03 / -.07; photo-level .10 vs set-level .90 [.57, 1.0] | [MEASURED] | `X5_ideas.md` §4.1; `X12/ideas_raw_doubt.md` |
| 13 | Test-time views cannot fix size | views share ~99% of size error; ceiling .7% (one-agent calc, X12 raw file); measured +.7% [-.7, 2.1]; 8 pipeline looks -23.5% [-29.7, -17.9] (190 judge imgs, U) | [ESTABLISHED] sweep kills; 99%/ceiling [MEASURED] calc only | `X12/ideas_raw_test_time.md`; `R3_explore/gpu-sweep/RESULT.md` |
| 14 | Zoom response differs by set -> no global slope fix | lens guess follows 1.5x zoom: NYU 112%, KITTI 67%, ETH3D 85%, DIODE-in 62% (MoGe-2 ViT-L, E020 191 photos, U); true K only takes zoom error .103 -> .064 | [MEASURED] | `X12/RESULTS.md` §1 |
| 15 | Pooled lens per camera helps (multi-photo, outside goal) | 7.0% [2.3, 11.5]; control .1% (330 photos, 198 places, 15 cameras, U) | [MEASURED] explanation only | `X10/K53/RESULT.md` |
| 16 | Predicted shape ruins physical rulers | blur scale sd .252 [.149, .328] with ensemble shape (U) vs .088 with laser shape (K7: 23 ZEDD dev scenes, true aperture+focal given to the blur fit); stop-sign sd r .136 [.09, .18] (K13: MoGe-2 with true focal, AV2 training drives MoGe-2 trained on; cause = MoGe-2 scale at sign vs photo differs .128) | [MEASURED] (K13 lead-recounted) | `X1/K7/RESULT.md`; `X2/K13/RESULT.md` |
| 17 | Frozen-feature small heads cannot read size at new places | control spread .246 (K3), .349/.328 (K22), even MoGe-2 features .283 (limit .20) | [MEASURED] | `X1/K3/RESULT.md`, `X2/K22/RESULT.md` |
| 18 | Data supply caps place-scaling | open eye-level sets ~260-400 new places -> .5-.7% at K24 pass line; 5% needs ~4,950 | [HYPOTHESIS] (derived) | `X3/K24/DESIGN_DRAFT.md` |
| 19 | DIODE lens | ~1321 px (all 607 usable of 675 pairs within 5%; 1336 w x 1321 h), none fit 886.81; axis vs ray still open | [ESTABLISHED] (lead recount) | `RA/experiments/X15_benchmark_check/RESULT.md`; D139 |
| 20 | Known-camera avg-of-five vs MoGe-2 | 10.0% [0.8, 17.4] (R1.0c, DIMED 7 sets, K, raw; U gain 33.0% [27.2, 38.9]); w/o DIODE 5.9% [-5.8, 14.7]; not shown w/o ETH3D, iBims-1, DDAD or DIODE; with 1% width error lower end .13-.73 pooled, -.05 to .96 single seeds -> "on the edge", not claimed | [MEASURED] | `X12/SUMMARY.md` addendum; D140 |
| 21 | X11 multilevel | 0/46 coupled, 0/50 random, 0/50 layer runs held target; compute to 1 pt below: ordinary 470, local SGD 511, layer 1,455, random 2,869, coupled 2,901 (Fashion-MNIST MLP, dev images, 4 seeds) | [ESTABLISHED] (2nd program recheck) | `RA/experiments/X11_multilevel/RESULT.md`, `recheck/COMPARE.md` |

## 4. Negative / killed results (one line each; cause: IDEA = evidence against idea; PROXY = weak test; DATA = supply/labels; SCHED = owner/scheduling; DESIGN = test flaw)
R3 (judge half, U, vs ensemble; all [KILLED] and rerun by 2nd agent, `R3_explore/RESULTS.md`):
- subtract smaller sibling (shared-bias-1, error-model-1) .75% [.2, 1.2] bar 5% — IDEA (recombination exhausted).
- other-fields-3 three lineages .7% [-.4, 1.7] — IDEA. error-model-2 de-shrink .6% [-3.0, 3.6]; contrarian-1 Tweedie -1.1% [-6.4, 3.2]; driver-16 extremize -2.7% [-8.7, 1.5] — IDEA.
- weak-supervision-3 near-range curve: ARKit +30% but six unseen sets -5.8% [-20.8, 5.1] — IDEA (no common sign).
- camera-2 -14.9%; driver-11 -0.1% [-7.8, 5.0]; camera-3 1.7% [1.1, 2.3] bar 3%; driver-5 full beats partial by 1.4% [0.3, 2.5] — IDEA (focal not in own outputs).
- camera-1 test A same-camera focal avg (oracle) 4.8% [-0.6, 9.6] bar 5% — IDEA, borderline; test B (dolly pair) never run.
- error-model-4 truth-free weights -1.9% [-4.3, 0.7]; error-model-3 intervals width 8% worse — IDEA.
- physics-1 shape-only scale -8.1% [-14.9, -1.8]; physics-2 right angles -2.5% — IDEA.
- other-fields-4 size levelling -0.1% [-2.0, 1.7] — **PROXY** (hand descriptors, not DINOv2; ideas_catalog map, `levelling/`).
- driver-15 AbsRel-optimal shift .5% [-1.9, 3.4] — IDEA.
- architecture-2 normal head -12.3% — IDEA (even laser normals fail to predict focal error).
- GPU sweep: shared-bias-3 -23.5%, driver-9 -8.7% [-18.6, .1], driver-10 +.7% [-.7, 2.1], driver-12 -18.0%, error-model-5, test-time-3 — IDEA (views share ~99% of error).
- architecture-3 axial stretch: test INVALID (wrong data for rule) — DESIGN.
- distillation-2 (teachers see true focal): survived as ceiling 10.3% [6.8, 13.7], **dropped by driver** for weak novelty and narrow-lens harm — SCHED/judgement, not evidence.
R4 / R3-directive: narrow-lens claim 0/5 models (709 imgs, 7 sets, K; effect ln .018-.075 vs bar .1) — IDEA. B1 drawn-in person/door ruler (corr .629), B2 Molmo3-4B comparisons (spread 3.34), B3 real objects (spread 1.82, corr .79, coverage .32) stopped at Stage 1 — IDEA for B1/B3 (repeat ensemble error); B2 partly PROXY (VLM noise) [ESTABLISHED, `B_sources/RESULT.md`]. C1 FAIL — IDEA+DATA (memorisation, too few places).
X track (`RA/EXPERIMENT_LEDGER.jsonl`):
- K4 patch memory: spread 2.02 / 2.03x ensemble (limit 1.5) [KILLED] — PROXY (frozen features).
- K5 throw-away offsets: BETWEEN, no gain 7/7 families — PROXY (ridge on frozen MoGe-2 features).
- K6 native-res detail: .9% [-.9, 3.2] bar 5% [KILLED] — PROXY (stored frames <=1,024 px, 224 px DINOv2 windows).
- K7 lens blur: sd .252 vs .20 [KILLED "not proof"] — PROXY (ensemble shape; laser shape .088).
- K13 stop signs (MoGe-2, true focal K, AV2 training drives, 71 signs): sd r .136 [.09, .18] > .12 [KILLED; above .12 in 70% of redraws, pass .08 missed either way] — IDEA+PROXY (one small object; MoGe-2 scale at sign vs photo differs .128).
- K25 seed weight averaging A .4%, halfway-to-MoGe-2 M -5.3% [KILLED] — IDEA.
- K1b X1.7 internal standard r .250 [.077, .395] < .30 [KILLED]; travel a_A .004 [-.535, .943] not shown — IDEA (X1.7), DATA/PROXY (travel: light/shadow not matched).
- K1 patch swaps: NOT VALID, 0/80 pilot tiles — DATA (surfaces continuous), not a kill.
- K44 gate for X5.2: STOP, b_lens .40 [-.16, .73] (90% CI; 673 C1 stop photos) — PROXY (gate underpowered; interval includes learning).
- K40 borrowed Depth Pro 2 focal (257 dev photos, half weight): 4.3% [-1.8, 10.2] not shown — DESIGN+IDEA (HAMMER made PASS impossible: even true focal 14.7% [8.3, 22.7] but HAMMER 14.3% worse; yet borrowed focal itself also misses marks 1-3: ETH3D -27.0%, iBims-1 -14.5%).
- X11 multilevel: FAILS speed; coupled vs random UNCLEAR — IDEA for this one-level form; untried forms remain (§5).
- X12 E12 five zoom slope fixes: all TRIPPED, SHOWN (zoom err 2-19% worse) — IDEA (only 3.5%/0.5% of made-up worlds give all-five-SHOWN).
- Killed on paper (no data): X1.8, X1.17, X2.14-X2.17, X3.16-X3.20, X5.1, X5.4, X5.5; X10 flash shadow, lens blur again, scan judge, small lens reader (buyers' photos: no licence, DATA) (D76); RI R9 66 eliminations (e.g. image-only K net + rewarp: break-even sigma_x ~.06 vs GeoCalib .13-.15) — mixed, reasoning only.

## 5. Ideas killed by a weak proxy rather than by evidence against the idea (fair-retest candidates)
| Idea | Test / verdict | Weak proxy | Evidence it was the proxy | Fair retest (cost) |
|---|---|---|---|---|
| X1.9 other trunk (SigLIP 2, V-JEPA 2) | K3, K22 NOT READ | small heads on frozen features | DINOv2 control .246/.349/.328 > .20; MoGe-2-feature heads .283; "fixing it would need a trained model" | K49 is itself frozen-trunk + K3 head (stage 2, 1 GPU h; same proxy type); trunk first trained at stage 3a (stages 0-3a 8.5 GPU h, full path 170.5) (D54, `X8_ideas.md` §2.4); K50 trunk share .63 [.25, .97] number only; driver odds 2 in 100 |
| X1.10 patch memory | K4 KILL | frozen features | authors: kill speaks only for frozen features | only after a trained-trunk read works |
| X1.11 throw-away offsets | K5 BETWEEN | ridge on frozen MoGe-2 features | features switched off at every penalty | train-time offsets in a real fine-tune (no spec) |
| X1.14 full-res detail | K6 KILL | frames capped 1,024 px; 224 px DINOv2 windows; train/dev differ at finest scale (.15-.33 vs .02-.07 ref. power) | spec itself: real question needs >=3,000 px originals | new test on originals with measured depth (data not found) |
| X1.15 lens blur | K7 KILL "not proof" | ensemble-predicted relative shape | same edges with laser shape: sd .088; focus distance fit 3.11 vs 3.08 m | better shape or joint shape+blur fit; known focus distance; phones |
| X2.4 regulated-size objects | K13 KILL | MoGe-2 map (true focal) at a small object | scale at sign vs whole photo differs .128 | only as many-object vote (links X1.4) |
| X5.2 lens-free target; X2.8 metre loop; X2.9 unit-typed net | K44 STOP; K16 closed untested | gate interval [-.16, .73] (90%) | gate neither yes nor no | X5.2 prototype 3.7 GPU h |
| X4.3 borrowed focal | K40 not shown | mark "no set >5% worse" fails even for true focal | HAMMER -14.3% with true focal; but borrowed focal fails marks 1-3 on its own (ETH3D -27.0%), so a re-mark would not rescue it | weak candidate: re-mark excluding sets where true K hurts (post hoc risk) |
| C1 scale branch / X3.1 many places | C1 FAIL; K24 arms never trained | 2,295 places, scale-branch only | memorisation R .405; supply 260-400 places | K24 arms 8.9 GPU h (owner said no, D83) |
| R3 other-fields-4 levelling | KILLED | hand descriptors, not DINOv2 | ideas_catalog map | DINOv2 descriptors (CPU-cheap) |
| R3 architecture-1 relief head | inconclusive | offline ceiling only, head never trained | true-focal ceiling 19.9% [7.9, 30.3] over MoGe-2 | train head (no cost found) |
| R3 distillation-1 / weak-supervision-1 | inconclusive | simulated focus-distance labels | sd .0796 vs .08 limit | real EXIF focus-distance tags (owner sample) |
| R3 distillation-2 privileged focal | survived, dropped | novelty judgement | 10.3% [6.8, 13.7] at half focal error | K19 focal predictor on EXIF photos, 25% cut bar, 3 GPU h, 20 GB |
| Block B Stage 1 rule (B2 VLM) | STOPPED | rule spread <=1.5x, corr <=.30 | K18 amendment: an ideal vernier could fail it | per-cue rules |
| X11 multilevel | FAILS | one level only; no forget-me-not term; fixed batch 512; Fashion-MNIST MLP | leader step keeps 10-30% of moves (best coupled ~30% early, 5% late); positive control found groups (97.3-99.7%) but saved -3.7% [-31, +18] best-vs-best | Design A real levels 0.5 GPU h (cap 1); forget-me-not never designed |
| 700-step prototype rule | n/a | — | **not found**: no idea was killed by a 700-step prototype; only S0 control ran | — |
Missing positive control: K6 (no case showing detail can carry size at 1,024 px), K3/K22 (control existed and failed), R3 tests mostly none; K7 and X11 had one (that is how the proxy failure is known).

## 6. Mechanisms learned (why scale error exists)
| Mechanism | Evidence | Implication |
|---|---|---|
| Size error = one per-photo scalar, mostly lens | §3 #1, #2 | target the focal/shift solve or add metric info; shape work does not move raw |
| Models' supplied focal only shifts z (MoGe-2, MetricAnything, FoundationGeo; NOT UniDepthV2/UniK3D) | `R3_explore/shift-crossing/RESULT.md`; right-angle, normal-head follow given focal | geometric self-calibration from own output is circular |
| Shared bias across unlike models | .38-.56 common share; cross-model log-scale rho .68-.72 unlike pair (ViT-L/FoundationGeo), .84 HAMMER-only median (RI §2.11 correction l.583); .48 over 7 DIMED sets (R1, X12 H4) | averaging floor ~rho*sigma^2; need a source with different errors |
| Lens guess under-follows zoom, differently per dataset (pull-to-prior N3 UNDECIDED for MoGe-2, X12) | zoom follow 67-112%; family crop beta NYU 1.12, KITTI .65 (RI §5.1, DERIVED from E020) | no global de-shrink; per-family slopes don't transfer |
| Models barely use object size | K2 3-10% (own photo 17-74%, weak); pasted objects too near (signed -.211), step error .195 (K1b) | region-vote head (X1.4) is the untested architecture answer |
| Retraining on few places memorises | K23, K24 p0 (narrowed to video vs photo, not resolved), slope .48 vs .11 | hypothesis: more places, not more photos per place (K23 cannot separate them; K24 arms never trained); supply-bound |
| Much of C1's gain is one constant | C1 RESULT: constant +.0407 alone 7.6%, ~2/3 of C1's 11.1%; C1 only +3.8% over it; K5 left-out constant Argoverse 2 +26.0% vs Hypersim -30.1% (families equal +.5%). K42 (7.9%) is description only: its own text forbids citing it about C1 or for "one constant = a method" | report vs MoGe-2 + constant (lesson of C1 gate, R4 Amendment 4) |
| Physical cues are gated by the predicted map (shape for K7; local-vs-photo scale for K13) | K7, K13 | better relative shape is a prerequisite for rulers; never targeted |
| True K is not universally good | RELLIS-3D -166%, HAMMER -31% for the 4-model ensemble (K53); in DIMED K helps all 8 models on average, MoGe-2 on all 7 sets incl. HAMMER, worse in 5/56 model-set pairs (X12 `lit_E01.md`); Booster 12.9% worse is retrained R158, not MoGe-2 (X12 LITERATURE corr. 1) | per-family gating; narrow-lens explanation killed (R4.A); HAMMER partly empty-table failures (DIMED); RELLIS-3D unexplained |
| Benchmark labels can be wrong | DIODE lens 887 vs 1321; Middlebury far rooms likely 2.835x unit fault; MetricScenes scale varies .2 ln within folder | audit labels before believing method gains |
| Group-parallel training: moves don't add | X11 leader factors .05-.30 | needs coupling-aware joint step (forget-me-not) or real coarse levels |

## 7. Open questions, ranked
| Rank | Question | Settles it | Cost | Status |
|---|---|---|---|---|
| 1 | Is new metric info available at deployment: P(K) (EXIF focal present and right)? | owner sample 50-200 target photos, count tags/crops | 0 GPU; owner action | [OPEN] (RI §9.4 decision 1; owner offered 50-200 photos as X12 Stage D, needs yes; X12 summary advised not asking, D115) |
| 2 | Can a focal predictor trained on EXIF photos cut ensemble focal error >=25% on unseen cameras? | K19 (X2.12) / R3 next gate | 3 GPU h, 20 GB | never run; [STOPPED-not-negative] by D92 narrowing; X4 put K40 first ("if 92M photos do not help, our 40,000 will not"), K40 not shown, driver odds 1%; D63: K40 does not close X2.12; Commons source not queried (D60) |
| 3 | Does a non-DINO trunk share less error? | X8 stage 3a trained trunk (K49 before it is frozen-trunk, same proxy) | 8.5 GPU h to 3a; 170.5 full | [STOPPED-not-negative] (STOPPED list); "not measured" (K22) |
| 4 | Does a region-vote scale head use object size (X1.4)? | 2-run prototype +/- swap loss | 8 GPU h prototype, 24 full | [STOPPED-not-negative] allowed by K2 |
| 5 | Does blur/defocus give scale with better shape? | K7 rerun with improved shape or known focus distance | CPU + data | [KILLED] by K7 spec ("failure ends it"); X10 "lens blur again" closed on paper (D76); retest only as a proxy argument + owner reopen |
| 6 | Real levels (Design A) for owner's multilevel idea; forget-me-not leaders | kill test: e < .11 at 20% and 50% of training = dead | 0.5 GPU h (cap 1) | [OPEN], needs owner yes (D128); owner asked to keep this direction open (D92 point 6); LATER: run it "only if the owner wants the direction kept alive"; odds 1 in 6 to save 10% |
| 7 | Does 1/depth loss fatten near-side rims (X12 Kept 2; boundary goal has no other candidate) | cheap stop + 3 trainings | .2 GPU h; 3-5 GPU h | [HYPOTHESIS]; real-photo hint MoGe-2 minus UniK3D +.074 px [.005, .138]; FoundationGeo +.054 [-.048, .153]; MoGe-2 opposite sign on ETH3D, NYU; MetricAnything (log loss) leans too |
| 8 | GPS panoramas (K11) and tile/brick pitch (K18) as size labels | resume `x2_pano.py` (md5 b84c6bcd); finish K18 self-test + review + 1 score | CPU/cluster hours | [STOPPED-not-negative] |
| 9 | Places vs photos for scale training (K24) | arms S/L/A | 8.9 GPU h | [STOPPED-not-negative]; owner said no to arms (D83); p0 not resolved (D90) |
| 10 | Is speed worth a small student (X13)? | step 1 timing of all models on one GPU | 0.5 GPU h | [OPEN] draft; full plan 67.4 GPU h, "useful" odds 12/100 |
| 11 | DIODE axis vs ray; Middlebury far-room units (E29) | flat-wall check (2.77 GB) / maker answer | download + owner yes | [OPEN] |
| 12 | MAGE ruler labels (E53) | score released weights (T0 ~1 GPU h); T1 11-22, T2 >700 GPU h | — | [OPEN] parked, no weights |
| 13 | Any of the above on fresh data | registered fresh cohort with group IDs | large | [OPEN]; claim 1 NOT TESTED (D131) |

## 8. Owner decisions vs agent recommendations
| Who | Decision / recommendation | Source |
|---|---|---|
| OWNER | Single-RGB-photo metric depth goal | `OWNER_2026-12-23f.md` l.7 |
| AGENT (default, not an owner ruling) | Same-camera pooling: driver+lead advised NOT asking owner to widen goal (D77 replaces D76.3); multi-frame/session scope "no by default" pending owner (RI §9.4 decision 5); EXIF focal (E01) pending owner sample | D76, D77; RI §9.4 |
| OWNER | Main fresh test first; no explain-only tests; K24 arms not trained; K22 double-KILL ends search | D83 |
| OWNER | Search narrowed to multilevel training only; end others "you judge not useful" as "stopped, not finished", never call them negative (which ones: lead's choice); keep multilevel direction open | D92; `STOPPED_2026-12-23.md` |
| OWNER | X11: <=40 GPU h approved; 84-run reserve "Yes"; not on depth models before small test passes + approval | `OWNER_2026-12-23e.md`, D126 |
| OWNER | X12 Stages A-C only (CPU, no download); Stage D needs yes | D98 |
| OWNER | Main test stopped: NOT TESTED; X13 draft until owner asks | D131 |
| OWNER | No online search in research chat; dated ideas before lookup | D132 |
| OWNER | Storage housekeeping: archives, all .pt/.npz deleted -> no weights in repo | RI Housekeeping |
| AGENT (lead), held for owner | Licence-gated data (Objectron, DROID, ABO, Zillow, Holopix50k) wait for owner yes; Wikimedia Commons not queried (robots file) | D20, D24, D60 |
| AGENT (lead/driver) | End the accuracy-method search (D74, D88); X10 queue "empty" | D74, D88; `X10_fresh_ideas.md` |
| AGENT | Close X12 (D115); stop X11, no layer-group tests (D128); X13 step 1 only (D105) | D105, D115, D128 |
| AGENT | Drop distillation-2 despite surviving; X1.4 not started after K2 PASS (D89) | `R3_explore/RESULTS.md` addendum; D89 |
Standing rules: every number labelled U/K, raw/aligned, token count, scene-resampled intervals, <3 scenes described only (E59, owner-ordered, `OWNER_2026-12-23f.md` l.52), common/native (AGENTS.md); compare vs MoGe-2 + one constant (practice from C1 gate condition 3, R4 Amendment 4; not a ruled standing rule, and not derivable from K42, which forbids use to change marks); work in own folder, delete only own files (D105); nothing on GPU without owner-approved, reviewed plan (memory "Owner priorities"; D92).

## 9. Key files
- `RA/EXPERIMENT_LEDGER.jsonl`: 41 rows (R1-R4, X); note R3.explore row is stale (26/19), use RESULTS.md (33/26).
- `RA/DECISIONS.md`: D1-D140, owner vs lead decisions with times.
- `RA/experiments/R3_explore/RESULTS.md`, `README.md`, `<idea>/RESULT.md|CHECK.md`: R3 51 ideas.
- `RA/context/driver/R3_directive.md`, `R3_ideas_driver.md`, `X1_ideas.md`..`X10_fresh_ideas.md`: idea batches with kill-test specs.
- `RA/experiments/R4_final/{A_lens,B_sources,C1}/RESULT.md`, `PROTOCOL.md`: Blocks A-C.
- `RA/experiments/X{1..10}/K*/RESULT.md`, `AMENDMENT_*.md`: kill tests.
- `RA/experiments/STOPPED_2026-12-23.md`: STOPPED-not-negative list + resume commands.
- `RA/experiments/X11_multilevel/RESULT.md`, `LATER.md`, `SPEC.md` (§15 untried), `STAGE1_REPORT.md`, `later_levels.md`.
- `RA/experiments/X12_reasoned_ideas/SUMMARY.md`, `RESULTS.md`, `LITERATURE.md`, `IDEAS.md`, `ideas_raw_*.md`.
- `RA/experiments/X13_small_model/PLAN_DRAFT.md`, `attack.md`, `design_*.md`.
- `RA/experiments/X15_benchmark_check/RESULT.md`: DIODE lens 1321.
- `reasonedIdeas/REASONED_IDEAS.md`: 2,752 lines, analysis only; §9 shortlist (17 survivors, 66 eliminated; top 5 E01, E12+E13, E28, E53, E29).
- `RA/FAILED_HYPOTHESES.md`: inherited failures (zoom-consistency loss, dense consensus SUN -33.2%, PMCN .157 vs .118, etc.).

## 10. Pitfalls for a newcomer
- All idea numbers are on exposed sets (reused halves; ~1 in 20 nulls pass by luck, `R3_explore/README.md`): good for rejecting, weak for supporting.
- STOPPED != KILLED (owner rule, D92); NOT READ != KILL (K22: write "not measured").
- RI gains are mostly DERIVED/SPEC (check each label; MEASURED ones are archive numbers, e.g. true K geo5 -16%); rounds out of order (R7 before R6); §0.1 says "four rounds" (stale).
- DIODE: runs before the cohort used 886.81, later ones 1321; check which before comparing (`X12/E28_trace.md`). Dependency register failed (D119).
- UniDepthV2 padding bug hit ~5.8% of sizes; use the shared depth guard (D79, D93).
- `R3_explore/lib.py` pack lookup biases Argoverse +.014-.016 (`relief/CHECK.md`).
- Middlebury far rooms quarantined; Metric3D ETH3D numbers out of rankings (D113); MetricAnything trained on DDAD and synthetic KITTI (inflates there).
- C1 loader drops photos with |e| >= 1 (K26 withdrawn).
- Owner marks (1% / .02) stop right fixes in 90-100% of made-up sets: read effect sizes, not trips alone (`X12/MADE_UP_TESTS.md`).
- No weights in repo; download ledger reportedly 7.17 GB left of 30 GB on V6 ledger (RI §9.4, unreconciled).
- Agents deleting others' scratch (D105 slip); work in a new folder.

Verified by checker 2026-12-24: 55 claims checked, 30 fixed (plus 11 omissions added: K42 limits, 65% non-additivity, R1.0c protocol, K50, owner keep-X11-open, D139 single-set caveats, .48 DIMED rho, others).
