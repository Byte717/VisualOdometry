# Review of SPEC.md (X12 Stage A), by an independent reviewer

Written 2026-12-23. I read the owner's text, SPEC.md, the excerpts, the code that wrote the records (`E020_camera_consistency.py`, `foundation_adapters.py`, `moge_adapter.py`, MoGe's focal and shift solver, `s12/evaluate.py`, `s10/score.py`), and checked field names, counts and hashes in the records. **I computed no beta, slope, error or share from real records.** Every rate below marked "made-up" comes from random data I invented with the same numbers of images and scenes per family (60 to 200 sets each, 300 to 400 draws per interval). The rates depend on the noise I chose, so read them as sizes, not as exact numbers.

**Verdict: not ready. Six blocking points, all fixed by changing text.** The core formulas are right.

## Checked and right

- The sha256 values of the four E020 files, the two S12 files, `accuracy.csv` and `cohort_v1.json`. 191 images, same ids and order in the four models, nothing missing, same pixel counts under U and K, images and scenes per family, true focals, crop focal within 0.001 of ln k (allowed 0.005), no reserved scene. Booster: 24 scenes, one image each, 10 + 14. SPECTRA: 17 images in 2 blocks, one without a reference. TUM and DSEC: 3 groups, 9 images each.
- Signs of eta, of e~ and Delta~, and y~ = x giving back K. `delta_med` = `e_zoom` - `e_full_win` in every row. A larger focal gives a larger shift, so a larger depth.
- g = 1 + s(1/beta - 1) undoes the share s. D_h > 0 means more than 1% worse.
- The identity beta1 + beta2 - 2 beta3 = -b^2/V, T = R/V - m(1-m), and the formulas for tau and mu. On made-up Bayes data (tau 0.4, mu 0.3) they return 0.398 and 0.305.
- The interval rule. On made-up normal data the five-family mean is covered in 95.4% of the sets, and a false "above 0 in some family at 99%" comes in 2.2%.
- E76: G = O + P; a pure offset gives P = P* = 0; the offset c uses no true depth.
- E28 arithmetic: 0.3988; 42.4 x 32.4 degrees; 1.227 and 1.111 in the corner; the Metric3D focal rule in both adapters.
- No true depth and no scale from it enters a fix. DIODE indoor and outdoor leave together. No leak between held-out families found.

I did not check: the bias numbers of Metric3D and MoGe-2 on DIODE in section 5, FoundationGeo's own solver (its source is no longer on the disk), and the state of each place in 4.1.

## Blocking

### B1. Section 2.6 replaces the owner's kill rule, and its own pass mark can hardly be reached

The owner wrote: kill all slope fixes if accuracy without zoom gets more than 1% worse on any held-out family, or if the zoom error falls by less than 0.02. The spec kills only when an interval proves it, and calls everything else "UNCLEAR". A fix that trips the owner's marks would then not be killed.

Made-up data shows the second problem. I built sets in which the guess is pure shrinkage and the fix is right by construction:

| Made-up world | ALIVE | KILLED | UNCLEAR | Owner's point marks trip for all five fixes |
|---|---:|---:|---:|---:|
| Fix right, response 0.82, little noise | 0% | 3% | 97% | 99% |
| Fix right, response 0.70, little noise | 4% | 0% | 96% | 89% |
| Fix right, response 0.60, little noise | 16% | 2% | 82% | 84% |
| Response 0.82, ordinary noise | 0% | 60% | 40% | 100% |

So chance trips the owner's marks even for a good fix. This must be said before the run. The marks stay the owner's; the wording must carry the weakness. "No straight-line correction passes" is also too wide: five were tried.

**Replace all of 2.6 from "The owner's marks are 1% and 0.02" down to the end of the outcome table by:**

> The owner's marks decide what we do. The intervals decide how strongly we may say it.
> - **TRIPPED** (one fix): H_h > +1% in at least one held-out family, or Z < 0.02. Point estimates, size error, raw, U, whole photo. The AbsRel estimate is printed beside it and trips nothing.
> - **HARM SHOWN**: in at least one family the 99% interval of D_h lies above 0, and the AbsRel estimate, where usable, is also more than 1% worse there. **TOO SMALL SHOWN**: the 95% interval of Z lies below 0.02. A tripped fix with one of these is **TRIPPED, SHOWN**; otherwise **TRIPPED, NOT SHOWN**.
> - A fix that is not tripped **PASSES THE MARKS**. It is "clear of chance" if the 95% interval of Z lies above 0.02 and the 95% interval of the mean D_h lies at or below 0; otherwise "not clear of chance".
> - Fix B is also run with the DIODE focal at 886.81 px (see 2.2 for the slopes). If it trips under one focal and not under the other, it counts as TRIPPED, NOT SHOWN, and we add "hangs on the DIODE focal (E28)".
> - With 3 scenes the 99% factor is 9.92, so DIODE can hardly show harm alone. That is not evidence of no harm.
> - Fix A(0.25) cannot reach 0.02 for ViT-L by arithmetic (at most about 0.25 x 0.17 x 0.405 = 0.017, times a slope near 1). Its trip is not evidence.
> - The 1% mark is about 0.001 in log. The straight line between two solves can be off by 0.002 to 0.01 for one photo (made-up scenes). So a trip or a pass close to 1% is not readable as a fact about the model.
>
> **Four models are not four proofs (question c).** [keep the paragraph as it is]
>
> | Outcome for MoGe-2 ViT-L | Fixed sentence | Closes / opens |
> |---|---|---|
> | All five tripped, all five SHOWN | "On stored, exposed records none of the five tested straight-line corrections of the focal guess passes the owner's marks for MoGe-2 ViT-L, and each failure is larger than chance; calculated, not run." | Closes these slope fixes, focal de-shrinkage (E45) and E18 for our base. The rank-1 edit of the size head is not tested by this; it has lost its gate and stays unopened |
> | All five tripped, at least one NOT SHOWN | "By the owner's marks, slope fixes are stopped for MoGe-2 ViT-L. For <names> the failure is within chance. On made-up data where such a fix is right by construction the marks stop all five in <share from 2.8 (v)> of the sets, so this is a stop, not a proof that slope fixes cannot work." | Stops work on slope fixes, E45 and E18. Listed as "stopped", not as a negative result. Only the owner reopens it |
> | At least one passes | "Fix <name> passes the owner's marks on stored, exposed records, best of five tries, calculated and not run; it is <clear / not clear> of chance." | Opens one question to the owner: a real run of this fix. Nothing else |
>
> If another model has a passing fix and ViT-L has none, add: "For <model> one fix passed; that model is not our base." If Fix B passes, add the control's H per family: "The part the control shares is not due to the slope."

**Add to 2.8:**

> (v) The whole script, marks included, runs on 200 made-up sets with the table's images and scenes, in which guess = mu + 0.82 (x - mu) + scatter, mu = ln 1.25, scatter 0.05 per photo and 0.02 per view, response scatter 0.04, K size error sd 0.10, K crop change sd 0.078, slope 0.9 +- 0.08, half of each photo-level variance shared by the scene. The share of sets in which all five fixes trip is printed and goes into the sentence. No mark changes because of it.

### B2. N3: "AGREE" cannot be reached, the run without DIODE misleads, UNCLEAR has no sentence, and DISAGREE closes too much

- Made-up data where the guess is Bayes shrinkage and the prior is exactly this mix of cameras: AGREE in 1% of the sets, because the interval of T is about +-0.08 wide and the mark is +-0.05.
- T = m(1-m)(tau^2/V - 1). DIODE gives most of the spread V. Without DIODE V shrinks, so T moves although the model did not change: in the same perfect sets the run without DIODE said DISAGREE in 99%. The rule "different verdicts: hangs on the DIODE focal" would then blame the focal for something else.
- UNCLEAR, the most likely outcome, has no fixed sentence.
- The spec proves that a disagreement rejects only "shrinkage towards this mix". It then closes "the use of beta as a Bayes weight". That does not follow: with another prior the slope still is the Bayes weight (made-up: true weight 0.80, the three estimates read 0.32, 1.05, 0.80).

**Replace the three bullets under "How much disagreement counts", and the sentences and closing lines after them (except the "above 1" sentence, see B3), by:**

> - **DISAGREE**: the 95% interval of T lies wholly outside [-0.05, 0.05], or that of B wholly above 0.05. Otherwise **NO DISAGREEMENT SHOWN**. "AGREE" is not offered: with these scene counts the interval of T is wider than the mark (about +-0.08 on made-up data), so agreement cannot be shown.
> - Two runs vote: DIODE at 1321 and DIODE at 886.81. If only one says DISAGREE, the verdict is "UNCLEAR, hangs on the DIODE focal (E28)".
> - The run without DIODE is described only and has no vote. Leaving out the camera that gives most of the spread V changes T even if the model stays the same.
> - The intervals hold for these four cameras only. Four cameras are too few for a word about cameras in general.
>
> Sentences. DISAGREE: "On these four cameras the three estimates disagree by more than their joint sampling error; <model>'s guess is not Bayes shrinkage towards this mix of cameras. Another prior (tau, mu) would still fit." NO DISAGREEMENT SHOWN: "For <model> no disagreement beyond sampling error was shown (T = .. [..], B = .. [..]); this is not proof of shrinkage." UNCLEAR: "The answer changes with the DIODE focal, which E28 has to settle; N3 decides nothing."
> DISAGREE closes two things: "the model's prior is this mix of cameras", and the use of beta1 and beta2 as a Bayes weight. It does not close shrinkage towards another prior. This is narrower than the owner's sentence ("then the explanation is wrong"); the results say so and give the reason. N3 never changes the marks of 2.6.

### B3. "Shrinkage can never give a zoom response above 1" is false as written

It holds only if the noise is the same in every view. A crop shows less, so its noise can grow, and the guess is then pulled harder towards the prior. Example: x0 = ln 0.916, mu = ln 2, tau = 0.4, noise 0.10 at 1x and 0.20 at 1.5x. The weights are 0.94 and 0.80, and the response at 1.5x is 1.07. The ideas file derived 1.12 for NYU, so this sentence is likely to be used.

**Replace "A test for any prior ..." and the "Above 1" sentence by:**

> **A test for any prior, with one condition.** Gaussian shrinkage with the same noise in every view cannot give a zoom response above 1. If the noise grows as the crop gets smaller, it can. If the 99% interval of beta_h (2.3) lies above 1 in a family, only the first form is wrong there.
> Above 1: "In <family> the guess follows a zoom by more than 100%. Gaussian shrinkage with the same noise at every zoom cannot do this; shrinkage whose noise changes with the zoom could." For NYU and KITTI add: "Their crops were enlarged, so blur is a second possible cause." It closes the use of one fixed beta as a Bayes weight in that family.

### B4. The stand-in slope replaces good slopes by worse ones, and the 886.81 run can use the wrong focal in the slopes

- The two solves have almost no noise. On made-up scenes with the solver's real stopping rule, a slope from a gap of 0.01 is right to 0.002 (95% of cases). Slopes differ between photos by about 0.04 and between families from 0.66 to 0.99 (measured, V5). So the limit of 0.05 throws away the better number. From the recorded means and spreads of the guess (V5) I estimate that about half of the NYU, KITTI and ETH3D photos would get the stand-in. On made-up data this moved H by about 6 points in the ETH3D-like family, six times the mark. It flipped the 1% mark in up to 4% of the sets per family.
- "x lower by 0.3988 in both DIODE families" can be read as also lowering x inside eta. The K depth was solved at 1321, so that gives nonsense: in a made-up example the slope goes from 0.90 to -0.76.
- "The median valid slope" does not say which images, which zoom, or which weights.

**Replace the sentence "If the denominator is below 0.05 ... Report how often." by:**

> If the denominator is below 0.005 in size, or the slope is outside [0, 2], use a stand-in: the plain median of the valid slopes of the same model and the same kind over all images of the training families pooled (every image counts once; in a draw a copy counts again). The kinds are eta_i0, eta^w_ik and eta_ik at k = 1.5, three separate medians. Report how often, per family. All slopes always use the focal at which K was really solved (for DIODE the stored 1321), also in the run with DIODE at 886.81; that run changes x only in Fix B, in the control and in N3.

### B5. The weights of the pooled fits are not defined

Rule 4 averages images within scenes first. For a variance (N3) or a line fit (Fix B) this can mean "use scene means" or "use images with weights". The two give a different Var(y), so different beta2, T and g. Two programmers will not meet the 0.001 of rule 9.

**Add at the start of 2.4 (it also holds for 2.7):**

> **Weights.** Image i of scene s in family h has w_i = W_h / (S_h n_s): S_h scenes in the family, n_s images in the scene, W_h = 1, but 1/2 each for DIODE indoor and outdoor. The w_i are divided by their sum over the images used. In a draw a scene drawn m times has weight m. Every weighted mean, Var and Cov is the w-weighted sum over **images**, never over scene means; Fix B sums over images and their four views, w_i/4 each. Var is the plain weighted mean of the squared distance, with no small-sample factor. The readings Z, H and D use rule 4 with five equal families.

### B6. E76 can call a real per-image gain "one offset"

If the photos err mostly to one side, a constant reproduces much of any improvement. Made-up data, 24 scenes, mean error 0.15, sd 0.10, **every** error cut by half, no constant involved: the spec says MOSTLY ONE OFFSET in 31 to 33% of the sets and MOSTLY PER IMAGE in 0%. In most of these sets P* was shown above 0 at the same time, but mark 2 never looks at it. The table then says "one constant" for a gain that is per image.

**Replace marks 2 to 4 of 3.3 by:**

> 2. **MOSTLY ONE OFFSET**: the interval of O - P lies above 0 and that of P\* does not.
> 3. **BOTH**: the intervals of O - P and of P\* both lie above 0.
> 4. **MOSTLY PER IMAGE**: the interval of O - P lies below 0 and that of P\* above 0.
> 5. Otherwise **UNCLEAR**.
> In every case G, O, P and P\* are printed with their intervals.

**Replace the row ONE OFFSET, and add the row BOTH:**

> | ONE OFFSET | "On Booster one constant, R158's own mean move on the other scenes, reproduces more than half of its size gain; a smaller spread of the errors was not shown (P\* = .. [..]), which does not mean there is none." | A plan that rests on R158 must beat MoGe-2 plus one constant first. It says nothing about the same constant on other sets |
> | BOTH | "On Booster one constant reproduces more than half of R158's size gain, but its errors also spread less than any one constant can explain." | The same duty to beat one constant; R158 may not be called a pure offset |

## Minor

1. **2.8 (iii)** checks normal data only. With strongly skewed made-up scene values the 95% interval of the five-family mean covers 91.6%. Say so in the results.
2. **2.3**, "all numbers for DIODE + ETH3D only": say "beta and the zoom error only, no new fit". With two cameras a leave-one-out fit has no clear meaning.
3. **2.6**: add "Size errors on DIODE hang on axis or ray (E28, mark D); harm seen only there is conditional." Z is not affected, the true depth cancels.
4. **3.2**: P\* and a0, a1 are fitted with true depth of other test scenes. Label them "diagnosis with true depth", as for the upper limit.
5. **3.3**: NO GAIN SHOWN is likely. On made-up data with a gain in 10 scenes and none in 14 it came out in 81% of the sets. Tell the owner before the run that E76 may end without an answer.
6. **4.3 and 4.4** have no fixed sentence for two of the questions. Add: "The run took the stored DIODE depth as <axis / ray / not stated>: <status>." and "The gap 0.117 against 0.357 is <status>; the cause is <..> / no cause found, and Metric3D's ETH3D numbers stay out of every ranking."
7. **4.4**, the search: add "Read tables and reports only. Do not open per-image files that hold rows of the reserved ETH3D scenes, nor any file on the locked sets or on the main test's data."
8. **2.7**, one more line, described only: with fixed noise any prior predicts beta3 (across cameras) = beta (under zoom). Printing both is free and does not need the prior to be this mix.
9. **2.5**: report how often y~ lies outside the stretch between guess and true focal. There the straight line is weakest (made-up rooms: up to 0.04 off at a gap of 0.5).
10. **Rule 10**: `AGENTS.md` asks for the `main(argc, *argv)` form in new main files and for the code's hash next to each run. Add both.

## Answers to the review

Written 2026-12-23 by the agent that revised SPEC.md. No beta, slope, error or share was computed on the real records. The numbers below marked "made-up" come from my own scripts, written without the reviewer's code; they depend on the noise chosen. **All six blocking points and minor points 1 to 10 are carried out.** I reject none. Where I went further than the text given, or changed it, the reason is here.

- **B1.** Taken over. My made-up sets give nearly the same rates: all five fixes trip in 99 / 90 / 90% of the sets (response 0.82 / 0.70 / 0.60, fix right by construction, 1,000 sets each); all five are wrongly "SHOWN" in about 3% (60 sets each). Changes to the text given:
  - Test (v) runs in two worlds (0.82 and 0.70), not one. In the 0.82 world the zoom error under U is 0.086 and only 0.024 can be gained, against 0.105 and 0.042 recorded for ViT-L; one world alone would be too hard on the mark of 0.02. The 0.70 world has 0.116. The recorded value lies between them.
  - "Fix A(0.25) cannot reach 0.02" became "can hardly reach": the arithmetic uses the average response and is no strict limit for the mean of |Delta|.
  - Fix B is SHOWN only if shown under both DIODE focals; the text left that case open.
  - The owner wrote "accuracy", not "size error". So if a fix passes but its AbsRel estimate is more than 1% worse somewhere, the sentence must say so.
  - "Close to 1%" now has a number: 3 points. In made-up rooms the straight line lies above the true curve between the two solves in every case (mean 0.0007 / 0.0028 / 0.0060 in the middle of a gap of 0.1 / 0.2 / 0.3). The error always has the same sign, so averaging does not remove it.
- **B2.** Taken over. My made-up sets agree: half-width of T's interval 0.08 to 0.09, AGREE 0%, the run without DIODE says DISAGREE in 99 to 100%. One thing the review does not say: on perfect shrinkage data with DIODE at 1321, the second vote (886.81) says DISAGREE in 97 to 100%. So "UNCLEAR, hangs on the DIODE focal" is to be expected for a model that does shrink towards this mix, and NO DISAGREEMENT SHOWN will hardly ever be the joint verdict. The rule is still right, because a false DISAGREE needs both votes (0 to 1% for the first). I added that the run with the right focal stands once E28 settles it.
- **B3.** Taken over. The example is right: 1.072.
- **B4.** Taken over. With MoGe's solver and its stopping rule, a slope from a gap of 0.005 is right to 0.001 in 95% of my made-up rooms, so the limit of 0.005 is safe. FoundationGeo's solver cannot be checked; there the count of stand-ins is the only sign. I did not repeat the estimate that half of the photos would have got the stand-in, nor the 6 points.
- **B5.** Taken over. As point estimates now decide the marks and contain no chance, rule 9 asks for 1e-6 between the two programs instead of 0.001 or 0.2 points; 0.2 points is too loose beside a mark of 1%.
- **B6.** Taken over. Made-up, every error halved, mean 0.15: the old marks gave ONE OFFSET in 26%, the new ones give 0% and BOTH in 26%; the other 74% are UNCLEAR. In a separate run, P* was above 0 in all 40 UNCLEAR sets out of 60, so the old UNCLEAR sentence ("cannot say how") would have hidden a clear fact. It now reports O - P and P*. One weakness stays: if only 10 of 24 errors are halved (plus noise 0.03), ONE OFFSET still comes out in 36%. Its sentence claims only what the constant reproduces, and 3.4 prints this rate.
- **Minor 9.** Done. My rooms bend more than the reviewer's: 0.5 outside the stretch the line is off by up to 0.15 (95% of cases; median 0.09), not 0.04. Both numbers are in 2.2.
- **Minor 11.** Metric3D's DIODE bias was read again in `accuracy.csv` (common input, known camera): +0.0036 indoor, -0.0076 outdoor, as the spec says. MoGe-2's -0.006 is only in the excerpts; its source was not looked for. FoundationGeo's own solver stays unchecked. The state of each place in 4.1 is what E28 itself has to find out.
- **Not from the review.** The DIMED per-image files may hold rows of the reserved ETH3D scenes (the R1 protocol says such scenes "are dropped before any statistic", so the files seem to hold them), so row "DIMED" of 4.1 is now traced from code, protocols and reports only.

## Second look

By an independent reviewer, 2026-12-23. Nothing was computed on the real records; the rates are from my own scripts on made-up data. **Verdict: ready to commit once lines 1 to 3 below are put in; they change wording only and need no new review. B1 to B6 are cured.**
- **B1** cured. All five trip in 99% (0.82) and 88.5% (0.70) of 200 sets each, all SHOWN in 4% and 2%. The second DIODE focal does not change these shares. **B4, B5** cured: slopes, stand-ins and weights now have one reading; I could program them from the text alone.
- **B2** cured. Perfect shrinkage: UNCLEAR in 100 of 100 sets, T about +-0.09. **B3** cured (example gives 1.072).
- **B6** cured. All errors halved: ONE OFFSET 0%, BOTH 23%, UNCLEAR 77%. Pure offset: ONE OFFSET 98%. The six sha256 values of E020 and S12 still match.

New faults, small, in order of weight:
1. **2.7, DISAGREE sentence.** "Another prior (tau, mu) would still fit" is false if beta3 is not between 0 and 1. In my made-up sets beta3 was above 1 in 99 to 100% of the runs at 886.81. Write after the sentence: "This last sentence is used only for a run with beta3 between 0 and 1, and names its focal. Otherwise: 'With DIODE at <focal> no Gaussian prior with fixed noise fits (beta3 = ..).'" The same condition goes to "It does not close shrinkage towards another prior".
2. **2.6, straight line.** A fix marked "within the error of the straight line" could still be SHOWN and close the idea (0.5% of sets at 0.70). Add: "A trip that hangs on this is NOT SHOWN." In row 2 write "within chance, within the error of the straight line, or hangs on the DIODE focal (say which)".
3. **3.3, ONE OFFSET.** If the whole interval of P\* lies below 0 (2% of sets in one made-up world), write instead: "its errors spread more than those of the untouched model after each gets its best constant".
4. 2.8 (v): say that e^K and Delta^K have mean 0. 2.7, "any prior": say "any Gaussian prior". Row 3 of 2.6: name every fix that passes.
Before the run the lead still has to tell the owner the points at the end of section 5.
