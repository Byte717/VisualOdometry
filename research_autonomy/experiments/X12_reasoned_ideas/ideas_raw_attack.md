# Attack on the reasoning of the owner's ideas file (raw, 2026-12-23)

**Answer: ten holes, one idea.** The idea is a possible finding, not a better depth model. I found no accuracy idea worth a test from this angle.

- I read the excerpts (`ideas_file_excerpts.md`), not the whole file. No model was run and no data was downloaded.
- All stored records are exposed photos: good for rejecting, weak for supporting.
- "Measured here" = our records. "Reported" = in a paper. "Computed" = my arithmetic on such numbers. "Guess" = mine.
- U = lens unknown, K = true lens given. Size error = |ln(predicted / true depth)|.

## Holes, strongest first

**H1. "A zoom should not move the prediction" (section 0.1, Problem 2) is wrong for a good estimator.**
A crop shows less, so the best answer changes. How much is fixed by an identity: mean(change squared) = squared error on the crop minus squared error on the full photo. It holds exactly when the change is unrelated to the full-photo error, which is true for an ideal estimator.
Computed from the averages printed in E020 `summary.txt` (191 exposed photos). I assumed normally shaped errors and read no per-photo record.

| Lens | Zoom | Models | Moved / required: lowest, median, highest |
|---|---|---:|---|
| K | 1.25 | 6 | .72, .92, 1.42 |
| K | 1.5 | 6 | .86, .95, 1.16 |
| K | 2 | 6 | .92, .95, 1.17 |
| U | 1.25 | 5 | .63, .72, .90 |
| U | 1.5 | 5 | .70, .82, .91 |
| U | 2 | 5 | .75, .83, .90 |

- MoGe-2 ViT-L, K, zoom 1.5: error .095 to .119. Required change .072, measured .063.
- So with the true lens, models move about as much as the lost context demands. Without it they move too little, not too much. The ".063 floor" is not shown to be a fault.
- The E020 audit already calls this part "context-dependent". It does not say how much of it is necessary.
- **This touches Stage A.** `SPEC.md` section 2 says "Zoom error ... Ideal 0". A fix can lower that number by ignoring context. The fair number is the size error on the crop itself, before and after the fix. The rules are frozen, so this is for the lead: a described-only line, added in writing before the run.
- Alive ideas affected: E12 and E18. E19 to E21, E41, E60, E74 and E75 are already out; this is one more reason.

**H2. "The scale number is often wrong" blames the smaller part.** Measured here (`experiments/R1/r10c_camera_size.json`, 4,325 photos, 7 sets): in MoGe-2 the camera part of the size error is .112, the size part .095, together .146. In squares, 58% comes from the focal and shift solve and 42% from the size head (computed). Averaging only the camera part over five models gives .113, only the size part .125, both .097.

**H3. "65% of the error" is not a share of a whole.** Raw .1186, best scalar .0417 (the file's numbers). But a perfect shape with the wrong scale would remove almost nothing: in E020, MoGe-2 ViT-L has a size error of .127 at an AbsRel of .1295. The small error hides behind the large one, so the parts do not add up to 100%. The scalar is also fitted on the scored pixels.

**H4. "The photo holds no more size information" is contradicted.** Measured here (R1.0): averaging five unlike models on the same photo cuts .146 to .097. The average sees only the photo, so that part of the error is not ambiguity. The file expected 1 to 4% from cheap ensembles. That fits its pair of relatives (MoGe-2 and MetricAnything), not unlike models: 16.5% [5.2, 27.6] over MetricAnything on data that was fresh then. The correlation of .84 was measured on HAMMER; over seven sets we get .48.

**H5. Edge ideas were killed with a yardstick that cannot see edges.** The file names three goals: raw AbsRel, zoom, edges. Then it drops E37 and E38 largely because raw AbsRel does not move (E37 also had a null test, E006, and a bad sign from Depth Pro). Few pixels lie on edges, and the scale error covers them. For the edge goal, that reason does not count.

**H6. The rule "P(K) < 0.5 means stop" contradicts the file's own formula.** It writes gain = (5 to 10%) x P(K), then says the gain is 0 below 0.5. At P(K) = .4 the formula gives 2 to 4%. That equals its own weighted value for E53 (about 3%), without the GPU cost.

**H7. "Gated per family" cannot be used on one photo.** A photo does not say which family it is from. The gate was found by looking at the truth. The true lens hurts our four-model average on RELLIS-3D (-166%) and HAMMER (-31%), and nothing in the file says how to see that in advance.

**H8. "The shape is nearly right" fails for cues that need depth differences.** Measured here (K7, 23 scenes, one camera): lens blur gives the scale with a spread of .088 on laser shape, but .252 [.149, .328] on the ensemble's shape. A good average over all pixels hides this.

**H9. The main exhibit for range compression is probably a unit fault** (`LITERATURE.md`, E29: factor 2.835, likely, not proven). Also, a slope below 1 of prediction on truth proves nothing: every good estimator shows it. The test must regress truth on prediction.

**H10. The panel's votes carry little evidence.** With three voters, 3-0 and 2-1 are the only possible majorities. Only 11 of the 66 one-line kill reasons cite a number marked MEASURED (counted by script; longer sections may hold more). E27 was dropped because it "removes variance, not the per-family bias". K53 later measured 7.0% [2.3, 11.5] from exactly that. K53 needs other photos of the same camera, so E27 is still not a single-photo method.

**Already caught by others:** the three-beta test (N3) would reject even a perfect Bayes estimator if the test cameras are spread differently from the training cameras. `REVIEW_spec.md` B2 and `SPEC.md` 2.7 say so. My own made-up check agrees: with .7 of the training spread, a perfect estimator reads .63, .97 and .80.

## The idea

### 1. The allowed change: how far may a depth model change its mind when the photo is cropped?

**Claim.** With the true lens given, the zoom inconsistency of today's models is about as large as lost context makes necessary, so "zero change" is the wrong target for tests and for training.

**Why.** H1 has the identity and the numbers. A model that always answers "3 m" gets a perfect zoom score, so the score rewards ignorance. The useful number is the **necessary share** N = (squared error on the crop minus squared error on the full photo) / mean(change squared). N near 1: all change is justified. N well below 1: the model jumps without reason, and a zoom loss has something to fix. N above 1: it moves too little.

**A version without true depth.** Take nested crops (2x inside 1.5x inside 1.25x inside the full photo). Give each crop the model's own lens guess times the zoom. For an ideal estimator the successive steps are uncorrelated. Positive correlation means it reacts too slowly, negative means it jumps. This works on any photos, so it does not need the fresh laser data we lack.

**Nearest published work.**
- "Zoom Breaks Metric Depth", [2612.32398](https://arxiv.org/abs/2612.32398) (HTML read through the fetch tool): counts every change as failure. It never says that a crop holds less. With the true lens, UniDepthV2-L still goes from an AbsRel of .087 to .159 at 2x (the .087 is the fetch tool's reading; I did not check the table myself).
- "Belief Movement, Uncertainty Reduction, and Rational Updating", [QJE 136(2), 2021](https://ideas.repec.org/a/oup/qjecon/v136y2021i2p933-985..html) (summary only): the same identity, for people's beliefs.
- [2406.00793](https://arxiv.org/abs/2406.00793) (abstract): tests language models with it. [2605.11846](https://arxiv.org/abs/2605.11846) (abstract): uses it as a training loss for self-supervised learning.
- What is different: applied to depth, to crops, and as a test of finished models. I did not find that in six searches. The principle itself is not new.

**Nearest idea thrown out here.** The zoom-consistency loss (E012 to E014: no gain, or 2 to 12% worse), the zoom verifier E25, and "pick the most stable zoom" (driver-9). They try to shrink the change or to gain accuracy from it. This asks how much change is right and promises no accuracy.

**Cheapest kill test (not run).** The per-photo values `delta_med`, `e_full_win`, `e_zoom` in E020 `records_*.jsonl`; K, zoom 1.5, six models, intervals from redrawing places. Fix the marks first. These are also the inputs of E12, so run it after E12 or with the lead's yes.
- **KILL:** the upper end of N is below 1 for MoGe-2 ViT-L, or for 3 of the 6 models. Then unjustified jumping is shown.
- **PASS:** the lower end of N is above .5 for MoGe-2 ViT-L and the median N of the six models lies between .7 and 1.4.
- **Between:** not shown.
- How sharp it is: on made-up data (191 photos, 100 places) N is known to about +-.5. It can catch strong jumping. It cannot prove that N is 1.
- I have seen the averages, so a pass here only checks the arithmetic. New evidence needs the version without true depth.

**Cost.** Kill test: CPU seconds plus a short script and a recount by a second agent, well under 1 hour, 0 GPU hours. Version without true depth: about .7 GPU hours for 500 photos, 4 views and 5 models (at the 4 predictions a second assumed in X10). That needs the owner's yes.

**Odds (guess).** 50% that it passes on E020. 20% that it is useful as a section of a paper. 5% that it carries a short paper alone. 0% that it gives a better model.

**Best case.** A short paper: "zoom-consistency scores reward ignorance", with the correct number to report instead. It would also close the zoom branch for almost no cost.

**Weak points.**
- The crop is sharper than the shrunk full photo, so it is not strictly less information. K6 found that extra sharp pixels bring .9%, so this should be small.
- Squares are ruled by a few very wrong photos. The averages may look better than the real per-photo numbers.
- A reviewer may call it obvious once stated.

## Looked at and dropped

1. **Train through the focal and shift solve** (from H2). MoGe's global loss first removes scale and z-shift with the true points (`affine_invariant_global_loss`), so it barely sees a lens error that goes fully into the metres at use. Dropped: models that train their own camera output are not clearly better. The camera part is .061 for UniDepthV2 and .066 for UniK3D, but they follow only about half to two thirds of a lens change. That makes roughly .11 and .10, against .14 for MoGe-2 (computed, rough; Argoverse left out for MoGe-2). Even a cut of the camera part from .112 to .090 leaves about .13, behind MetricAnything (.115). It also needs GPU training.
2. **One-way zoom teaching** (only the crop learns from the full photo). The code already has it (`research_reset/models/losses.py`, mode `asym`). Labelled crops teach the same thing directly.
3. **Use the leftover movement without the lens as a correction.** In U the models move too little, so pushing further should help. The zoom sweep already covers most of it: driver-9 gives +.3% [-10.8, 9.4] over a constant shift.
4. **Better local shape to open the blur cue** (from H8). It needs aperture data and a test set with enough places. X10's judge already closed it.

## Checks and limits
- Small sums: three short scripts, one on the E020 averages and two on made-up numbers. No second agent has recounted them.
- H2, H4, H7 and H8 quote stored results; I did not recompute those from raw records.
- Two of my web searches contained the names of paper authors. Nothing private was sent.
