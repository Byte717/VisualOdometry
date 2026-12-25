# X12 Stage A: the rules, written before any result

Written 2026-12-23, repository at 33398ed; revised the same day after `REVIEW_spec.md`. Covers E12 (with N3), E76, E28 (free tracing), E59. Order: review by another agent, commit, then each test runs once. While writing and revising, I looked at code, field names, counts and older reports; no beta, slope, error or share was computed on the real records. A rate marked *made-up* comes from invented data and depends on the noise chosen for it.
All data here is **exposed**: it can reject an idea, it can only weakly support one. Paths are relative to the repository root.
Every sentence of the results says which it is: *measured here*, *reported in a paper*, *estimated*. "Unclear", "not measured" and "stopped" are not negative results.

## 1. Rules for all numbers (E59, adopted)

1. Raw and aligned (rescaled with the true depth, a diagnosis only) are never in one column; nor are camera unknown (U) and camera known (K).
2. The input size is stated with every number. E020: short side 384 px, FP32 on a Mac; 1,800 tokens of 14 px (MoGe-2 ViT-B, ViT-L, MetricAnything), 1,378 tokens of 16 px (FoundationGeo, same area). S12: short side 384 px, 1,728 or 3,600 tokens.
3. **Size error** of an image = |e|, e = ln(median predicted / median true depth) in E020, or median of ln(predicted / true) in S12. e > 0: predicted too far. Natural logs; 0.02 is about 2%. In medians that our scripts take, an even count gives the mean of the two middle values.
4. Averages: images within a scene, then scenes within a family, then families with equal weight. If two families are combined, the kind of mean (arithmetic or geometric) is named.
5. **Intervals.** The scene is the unit; a scene keeps all its images. One rule for every number Q (family value, mean over families, T, B, beta): for each family h with S_h scenes, redraw its scenes with replacement 10,000 times, the other families unchanged, seed 20261223, the same draws for all models and variants, and **repeat every fit and every fallback in every draw**. v_h = variance of Q over these draws; u_h = v_h S_h/(S_h-1). Interval = Q +- t x sqrt(sum u_h), with degrees of freedom (sum u_h)^2 / sum( u_h^2/(S_h-1) ). If only one family matters this is t with S-1 degrees of freedom. Reason: plain percentiles are far too narrow with 3 scenes. Two-sided 95% unless stated. The plain percentile interval (all families redrawn together, 10,000 draws) is printed beside it and decides nothing.
6. Fewer than 3 scenes: described only, no interval, no part in a verdict.
7. Failures are counted and named, never dropped silently; clamped or missing pixels count as failures. S12: print `coverage` and `common_coverage`. The E020 records store no count of true-depth pixels, so coverage there is "not stored".
8. For each E020 model report the triple: size error U and K; beta; zoom error at 1.5x under U and K.
9. The scripts check the sha256 below and stop on a mismatch. They pass the tests on made-up data (2.8, 3.4) before they read a real value. A second agent recomputes every deciding number with its own code: point estimates have no chance in them and decide marks, so they must agree within 1e-6 (log units or shares); interval ends within 5% of the interval's width. If a verdict flips inside that 5%, the weaker one is taken (NOT SHOWN, NO DISAGREEMENT SHOWN, UNCLEAR). A bug found after the run is written down with both numbers. No mark changes after the run.
10. Outputs: `code/e12.py`, `code/e76.py`, `e12.json`, `e76.json`, `E28_TRACE.csv`, `E28_DEPENDENT.csv`, `RESULTS.md`, all in this folder. New scripts use the `main(argc, *argv)` form of `AGENTS.md` and are committed before they run. Each json stores the git commit, the sha256 of the script, the digest of `depthModelMax/v5/config.py::code_identity()` and the numpy version.

## 2. E12: zoom behaviour and slope fixes

**Question.** Can one straight-line correction of the model's focal guess, learned on other families, make the depth steadier under zoom without making it worse on the unzoomed photo?

### 2.1 Input
`research_reset/experiments/E020_camera_consistency/` (written by `E020_camera_consistency.py`, summed up by `E020_analysis.py`):

| File | sha256 |
|---|---|
| records_moge2_vitl.jsonl | 6eecede44d4750888bcfec10e1e7b4d2bf9690f7bcdbda9ab77f5cace1404635 |
| records_moge2_vitb.jsonl | d293e1206a25d4bce127c0863a20778dd12dfc511ddc72eca3a7ce0427f72c84 |
| records_metricanything.jsonl | 4b3fb09dbb3cdb6c1778ed6a99a6fa944b6b0efb3ede18dd86a103d334a34725 |
| records_foundationgeo.jsonl | 3e7a04ef25c313d3c609ab8c04628935dabef95453ce4e53752a361bff132077 |

Left out: UniDepthV2 (as the owner says) and DA3 (no focal guess of its own; its U fields are empty). All rows are used: 191 images per model, the same ids in all four, no missing value, same pixel count under U and K. An image is a failure if `delta_med` is missing at any zoom (fewer than 50 shared pixels) or `full_U` or `full_K` is null: **none today**. The reserved ETH3D scenes were removed before E020 ran; the script asserts that delivery_area, pipes and terrace are absent.

| Family (`domain`) | Images | Scenes (`scene`) | What a scene is | True focal F, unzoomed |
|---|---:|---:|---|---|
| nyu | 40 | 40 | block of 8 neighbouring ids: a stand-in, two blocks may show one room | 1.334 |
| kitti | 40 | 28 | one drive | 1.104 to 1.112 |
| eth3d | 31 | 10 | one site | 0.913 to 0.919 |
| diode_indoor | 40 | **3** | one official scene, all its scans together | 2.065 (disputed, E28) |
| diode_outdoor | 40 | **3** | same | 2.065 (disputed, E28) |

### 2.2 Symbols and signs (from the code)
- **Focal** is stored relative to half the image diagonal, no unit: F = 2 fx / sqrt(w^2 + h^2), fx, w, h in pixels of the picture fed. A centre crop by k multiplies F by k, up to rounding.
- For image i and view j (0 = whole photo; 1.25, 1.5, 2 = crops): **true** x_ij = ln F_ij, from `full_K_focal` (j = 0) and `z<k>.K.focal_zoom`. **Guess** y_ij = ln of `full_U_focal` and `z<k>.U.focal_zoom`. Check: x_ik - x_i0 = `z<k>.K.focal_ratio_log`, within 0.005 of ln k.
- Whole photo: e^c_i0 = `full_<c>.log_scale`, c = U or K. On the crop's pixels: w^c_ik = `z<k>.<c>.e_full_win` (whole photo's prediction), e^c_ik = `z<k>.<c>.e_zoom` (crop's prediction).
- **Zoom error** = |Delta|, Delta^c_ik = e^c_ik - w^c_ik = `delta_med`. The true depth cancels. Ideal 0. The mark uses k = 1.5.
- **How the focal moves the depth.** In all four models depth = S x (z + t). S (one number, or a field in FoundationGeo) does not use the focal. t solves min over t of sum | f xy/(z+t) - uv |^2. A larger f gives a larger t, so a larger depth. It is a shift, not a pure factor, so the slope of ln(depth) on ln f is near 1 but not 1. (DA3 multiplies by f/300, Metric3D by f/1000: slope exactly 1.) For FoundationGeo this is read from our adapter; the source of its own solver is no longer on this disk.
- U and K are two points of the same curve: U is the solve at f = guess, K at f = true. So the **slope** is eta_i0 = (e^K_i0 - e^U_i0)/(x_i0 - y_i0); on the crop's pixels eta^w_ik = (w^K_ik - w^U_ik)/(x_i0 - y_i0); for the crop eta_ik = (e^K_ik - e^U_ik)/(x_ik - y_ik).
- **Stand-in slopes.** If the denominator is below 0.005 in size, or the slope is outside [0, 2], use a stand-in: the plain median of the valid slopes of the same model and the same kind over all images of the training families pooled (every image counts once; in a draw a copy counts again). The kinds are eta_i0, eta^w_ik and eta_ik at k = 1.5, three separate medians. Report how often, per family. Reason for 0.005: the two solves have almost no noise (made-up rooms, MoGe's solver and stopping rule: a slope from a gap of 0.005 is right to 0.001 in 95% of cases), so an image's own slope is better than a borrowed one. For FoundationGeo the count of stand-ins is the only check.
- **All slopes always use the focal at which K was really solved** (for DIODE the stored 1321), also in the run with DIODE at 886.81; that run changes x only in Fix B, in the control and in N3.
- **After a fix** that turns y into y~: e~_i0 = e^U_i0 + eta_i0 (y~_i0 - y_i0) and Delta~_ik = Delta^U_ik + eta_ik (y~_ik - y_ik) - eta^w_ik (y~_i0 - y_i0).
- This is a **calculation from two stored points, not a model run**. The true depth cancels in every slope; the true focal serves only as the second point.
- **Error of the straight line.** The true curve bends. In made-up rooms the line lies above it between the two points, in the middle by about 0.001, 0.003 and 0.006 for a gap of 0.1, 0.2 and 0.3. The sign is always the same, so averaging does not remove it. Outside the two points it is worse: at a distance of 0.5, up to 0.04 in the review's rooms and up to 0.15 (95% of cases) in a second check.

### 2.3 Beta
Per image: b_i = slope of y_ij on x_ij over the four views (least squares with its own intercept). beta_h = family average. 1 = follows the zoom fully, 0 = not at all. Also reported: k = 1.5 alone, `U.focal_ratio_log / K.focal_ratio_log`; and, for DIODE + ETH3D only (111 images that needed no enlarging), beta and the zoom error only, no new fit, because NYU and KITTI crops were enlarged, which mixes blur with zoom.

### 2.4 The fixes
**Weights (also for 2.7).** Image i of scene s in family h has w_i = W_h / (S_h n_s): S_h scenes in the family, n_s images in the scene, W_h = 1, but 1/2 each for DIODE indoor and outdoor. The w_i are divided by their sum over the images used. In a draw a scene drawn m times has weight m. Every weighted mean, Var and Cov is the w-weighted sum over **images**, never over scene means; Fix B and the control sum over images and their four views, w_i/4 each. Var is the plain weighted mean of the squared distance, with no small-sample factor. The readings Z, H and D (2.5) use rule 4 with five equal families.

Each family is held out in turn. DIODE indoor and outdoor share one camera: when one is held out, **both** leave the training, and in training each counts half.
- **Fix A(s)**, s = 0.25, 0.5, 0.75, 1: y~ = c + g (y - c), g = 1 + s (1/beta_tr - 1). beta_tr = weighted mean of the training families' beta; c = weighted mean of their y_i0. It undoes the share s of the under-response and leaves a typical guess alone. It uses no true focal of an unzoomed photo.
- **Fix B**: y~ = a + g y, with a and g minimising the weighted mean of (a + g y_ij - x_ij)^2 over all four views of the training images. The best line for the focal itself. It uses the DIODE focal.
- **Control**: g = 1, a = weighted mean of (x_ij - y_ij) over the four views. An offset only. It is not one of the five fixes and gets no verdict. A gain it shares with B is not due to the slope.

Why five fixes: "kill all slope fixes" is a claim about every strength. A weak fix does less harm, so testing full strength alone would kill too easily. Five are still not all lines, so every sentence says "the five tested".

### 2.5 What is read, on held-out families only
- Fall of the zoom error: Z = mean over the five families of [ |Delta^U_i,1.5| - |Delta~_i,1.5| ].
- **Accuracy without zoom** = size error, raw, U, whole photo. Harm H_h = 100 (mean|e~_i0| / mean|e^U_i0| - 1) in %. For the interval use D_h = mean( |e~_i0| - 1.01 |e^U_i0| ): D_h > 0 means more than 1% worse.
- AbsRel cannot be recomputed without pixels. **Estimate**: AbsRel~_i = `full_U.abs_rel` x q(e~_i0)/q(e^U_i0), q(e) = sqrt( o^2 + (exp(e) - 1)^2 ), o = `full_U.absrel_opt`. First check it: use e^K in place of e~ and compare with the stored `full_K.abs_rel`. If the family means differ by more than 1%, the estimate is "not usable" in that family and size error speaks alone.
- **Outside the stretch.** Per fix and family, for the whole photo and the crop at 1.5x: how often y~ lies outside the stretch between the guess and the true focal at which K was solved. The straight line is weakest there (2.2).

### 2.6 Marks (question a)
The owner's marks (1% and 0.02) decide what we do. The intervals decide how strongly we may say it.
- **TRIPPED** (one fix): H_h > +1% in at least one held-out family, or Z < 0.02. Point estimates, size error, raw, U, whole photo. The AbsRel estimate is printed beside it and trips nothing.
- **HARM SHOWN**: in at least one family the **99%** interval of D_h lies above 0 (99% because five families are looked at), and the AbsRel estimate, where usable, is also more than 1% worse there. **TOO SMALL SHOWN**: the 95% interval of Z lies below 0.02. A tripped fix with one of these is **TRIPPED, SHOWN**; otherwise **TRIPPED, NOT SHOWN**.
- A fix that is not tripped **PASSES THE MARKS**. It is "clear of chance" if the 95% interval of Z lies above 0.02 and the 95% interval of the mean D_h lies at or below 0; otherwise "not clear of chance". If its usable AbsRel estimate is more than 1% worse in some family, the sentence says so.
- Fix B is also run with the DIODE focal at 886.81 px (x lower by 0.3988 in both DIODE families; for the slopes see 2.2). It passes only if it passes under both focals, and is SHOWN only if shown under both. If it trips under one focal and not under the other, it counts as TRIPPED, NOT SHOWN, and we add "hangs on the DIODE focal (E28)".
- With 3 scenes the 99% factor is 9.92, so DIODE can hardly show harm alone. That is not evidence of no harm.
- Size errors on DIODE hang on axis or ray (E28, mark D); harm seen only there is conditional, and the sentence says so. Z is not affected, the true depth cancels.
- Fix A(0.25) can hardly reach 0.02 for ViT-L, by arithmetic from section 5 (about 0.25 x 0.17 x 0.405 = 0.017, times a slope near 1). Its trip is not evidence.
- The 1% mark is about 0.001 in log, no larger than the error of the straight line (2.2). If moving one H_h by 3 points (0.003 in log, the line's error at a gap of 0.2) would turn a trip into a pass or a pass into a trip, we add "within the error of the straight line". It is then not readable as a fact about the model. SHOWN speaks of sampling chance only, not of this error. A trip that hangs on this is NOT SHOWN.

**Four models are not four proofs (question c).** They saw the same 191 photos. MetricAnything is a fine-tuned MoGe-2 ViT-L, ViT-B is its small sister, FoundationGeo uses the same kind of solver. **MoGe-2 ViT-L, our base model, decides.** The others are reported one by one, with the same draws, and never counted as votes.

| Outcome for MoGe-2 ViT-L | Fixed sentence | Closes / opens |
|---|---|---|
| All five tripped, all five SHOWN | "On stored, exposed records none of the five tested straight-line corrections of the focal guess passes the owner's marks for MoGe-2 ViT-L, and each failure is larger than chance; calculated, not run." | Closes these slope fixes, focal de-shrinkage (E45, already eliminated in the file) and E18 for our base. The rank-1 edit of the size head is not tested by this; it has lost its gate and stays unopened |
| All five tripped, at least one NOT SHOWN | "By the owner's marks, slope fixes are stopped for MoGe-2 ViT-L. For <names> the failure is within chance, within the error of the straight line, or hangs on the DIODE focal (say which). On made-up data where such a fix is right by construction the marks stop all five in <the two shares from 2.8 (v)> of the sets, so this is a stop, not a proof that slope fixes cannot work." | Stops work on slope fixes, E45 and E18; the rank-1 edit stays unopened. Listed as "stopped", not as a negative result. Only the owner reopens it |
| At least one passes | "Fix <name> passes the owner's marks on stored, exposed records, best of five tries, calculated and not run; it is <clear / not clear> of chance." | Opens one question to the owner: a real run of this fix. Nothing else |

If another model has a passing fix and ViT-L has none, add: "For <model> one fix passed; that model is not our base." If Fix B passes, add the control's Z and its H per family: "The part the control shares is not due to the slope."

### 2.7 N3: the three estimates of beta (question b)
**Population.** The file says: the k = 1 records, over images. Within a family the true focal is constant (largest spread 0.7%), so the variance below is almost zero there and N3 is **undefined within a family**. All variation lies between **four cameras** (NYU, KITTI, ETH3D, DIODE). So N3 is computed once per model over all unzoomed images; the four cameras weigh the same, DIODE indoor and outdoor half each. Zooms are left out: we chose that spread, so it is not a population the model could have learned as its prior.

With weighted means, V = Var(x), b = mean(y - x), m = beta3 = Cov(x,y)/V, R = Var(y) - m^2 V (scatter around the line):
beta1 = 1 - mean((y-x)^2)/V;  beta2 = Var(y)/V;  beta3 = m.
**Always true: beta1 + beta2 - 2 beta3 = -b^2/V.** So three estimates hold only two facts: **T = beta2 - beta3 = R/V - m(1-m)** and **B = b^2/V**.

**What a Gaussian Bayes guess predicts.** True x ~ N(mu, tau^2), evidence = x + noise N(0, sigma^2), guess = mu + beta (evidence - mu), beta = tau^2/(tau^2 + sigma^2). If the prior equals the population tested, then beta1 = beta2 = beta3 = beta, so T = 0 and B = 0.
**What the data cannot show.** With an unknown prior, any m between 0 and 1 is fitted exactly by tau^2 = R/(m(1-m)) and mu = mean(x) + b/(1-m). So a disagreement rejects "shrinkage towards **this mix of cameras**", not Bayes shrinkage as such. The file and the owner's text say "then the Bayes explanation is wrong"; the arithmetic supports only this narrower sentence. Report the implied tau and mu (mu also as a horizontal angle at 4:3: 2 atan(0.8 / exp(mu))). The file's second check (the training range of crops, r_min) is not run: r_min is neither in the records nor in the excerpts.
**A test for any prior, with one condition.** Gaussian shrinkage with the same noise in every view cannot give a zoom response above 1. If the noise grows as the crop gets smaller, it can: with x_i0 = ln 0.916, mu = ln 2, tau = 0.4 and noise 0.10 at 1x but 0.20 at 1.5x the response is 1.07. If the 99% interval of beta_h (2.3) lies above 1 in a family, only the first form is wrong there.
**Described only:** beta3 (across cameras) is printed beside the zoom beta (2.3, weighted mean over the families). With fixed noise any Gaussian prior, not only this mix, predicts that they are equal.

**How much disagreement counts.** 0.05. Reason: 0.05 in beta moves the focal at 1.5x by 0.05 x ln 1.5 = 0.020, the owner's own zoom mark. Joint sampling error: T and B are computed in the same scene draws (never three separate intervals compared by eye).
- **DISAGREE**: the 95% interval of T lies wholly outside [-0.05, 0.05], or that of B wholly above 0.05. Otherwise **NO DISAGREEMENT SHOWN**. "AGREE" is not offered: with these scene counts the interval of T is wider than the mark (about +-0.08 on made-up data), so agreement cannot be shown.
- Two runs vote: DIODE at 1321 and DIODE at 886.81. If only one says DISAGREE, the verdict is **UNCLEAR, hangs on the DIODE focal (E28)**. This is to be expected: on made-up data that is perfect shrinkage with DIODE at 1321, the run at 886.81 says DISAGREE in 97 to 100% of the sets. If the right focal is SETTLED, now or later (4.3), the verdict of the run with that focal stands; nothing is computed again.
- The run without DIODE, which the file asks for, is described only and has no vote. Leaving out the camera that gives most of the spread V changes T even if the model stays the same (made-up perfect shrinkage: DISAGREE in 99%).
- The intervals hold for these four cameras only. Four cameras are too few for a word about cameras in general.

Sentences, per model:
- DISAGREE: "On these four cameras the three estimates disagree by more than their joint sampling error; <model>'s guess is not Bayes shrinkage towards this mix of cameras. Another prior (tau, mu) would still fit." This last sentence is used only for a run with beta3 between 0 and 1, and names its focal. Otherwise: "With DIODE at <focal> no Gaussian prior with fixed noise fits (beta3 = ..)."
- NO DISAGREEMENT SHOWN: "For <model> no disagreement beyond sampling error was shown (T = .. [..], B = .. [..]); this is not proof of shrinkage."
- UNCLEAR: "The answer changes with the DIODE focal, which E28 has to settle; N3 decides nothing."
- Above 1, whatever the verdict: "In <family> the guess follows a zoom by more than 100%. Gaussian shrinkage with the same noise at every zoom cannot do this; shrinkage whose noise changes with the zoom could." For NYU and KITTI add: "Their crops were enlarged, so blur is a second possible cause."

DISAGREE closes two things: "the model's prior is this mix of cameras", and the use of beta1 and beta2 as a Bayes weight. It does not close shrinkage towards another prior, if beta3 lies between 0 and 1. This is narrower than the owner's sentence ("then the explanation is wrong"); the results say so and give the reason above. "Above 1" closes only the use of one fixed beta as a Bayes weight in that family. N3 never changes the marks of 2.6.

### 2.8 Tests before the real run (made-up data)
(i) y~ = x gives back e^K and Delta^K to 1e-9 where the image's own slopes are used. (ii) Data with a known beta: A(1) finds it. (iii) Interval routine alone: made-up scene values with true mean 0, for 40, 28, 10, 3 and 3 scenes, 2,000 sets with 500 draws each: "above 0 in at least one family at 99%" may happen in at most 5% of the sets. If more, stop and report; do not tune. This tests normal data only. With strongly skewed made-up scene values the 95% interval of the five-family mean covered 91.6% (review); the results say so. (iv) The identity of 2.7 holds to 1e-9.

(v) **How often the owner's marks stop a right fix.** The whole script, marks included, runs on 200 made-up sets (seed 20261223, 300 draws per interval) in each of two worlds, r = 0.82 and r = 0.70. Images, scenes and true focals per family are those of 2.1 (every scene gets one image, the rest fall at random; the middle of the range for KITTI and ETH3D). There is no AbsRel in these sets, so its estimate counts as "not usable". With x_ij = x_i0 + ln k_j:
y_ij = mu + r (x_i0 - mu) + r_i ln k_j + p_i + q_ij, mu = ln 1.25; e^K and Delta^K have mean 0; e^U and Delta^U follow from them and one slope eta_i for photo and crop (2.2).
Spreads (sd): r_i 0.04 around r; p_i 0.05; q_ij 0.02; e^K 0.10; Delta^K 0.078; eta_i 0.08 around 0.9. For all but q_ij, half of the variance is shared by the scene.
Two shares are printed per world: sets in which all five fixes trip (goes into the sentence of 2.6), and sets in which all five are TRIPPED, SHOWN (a right fix wrongly closed; goes into the results). Why two worlds: ViT-L's measured zoom error under U (0.105, section 5) lies between theirs (made-up: about 0.09 and 0.12). No mark changes because of this test.

## 3. E76: is R158's gain one offset or a real per-image gain?

**Question.** When MoGe-2 ViT-L was retrained on 158 scene groups (run R158), did its size errors shrink because everything moved by one constant, or because single photos were corrected?

### 3.1 Input
`research_reset/architecture_v1/s12/results/per_image.csv`, sha256 86d6a34fcfb7eb4ab3cb3cda355429b26c20e584bf886159949aa17f6ed2bc54. Rows: `label` = measured, `support` = paired, `tokens` = 1728, `regime` = U, `status` = ok, `arm` = initial (untouched) or R158. 1,728 tokens and U is the setting in which R158 was chosen.
- **Booster**: 24 scenes (`group`), one image each: 10 in role confirm, 14 in final. **This family decides, both roles together.** The older report shows a gain in confirm and none in final; taking confirm alone would pick the winner.
- **SPECTRA**: 17 images in **2** route blocks: described only. One more image has no measured depth (`missing_reference`): excluded and named.
- Described only: the roles apart, 3,600 tokens, regime K, and TUM and DSEC (3 groups, 9 images each) in `s12/analysis/results/exposed_per_image.csv` (a76be5bcd197293f500cd74d17e3ca6cbe76ad0281aa9f9f7d985e02073f72a1).

### 3.2 Formulas (log depth; exact, since a constant factor on depth adds a constant to e)
e0_g, e1_g = `median_log_scale` of untouched and R158 in scene g; positive = too far. The move is d_g = e1_g - e0_g.
- **R158's own offset**: c_g = mean of d over the **other** scenes of the family. The true depth cancels in d (nearly: medians), so the offset is not tuned to the answer; leaving out scene g keeps it from borrowing g's own move. In a draw all copies of g are left out.
- Whole gain **G** = mean|e0| - mean|e1|. Offset part **O** = mean|e0| - mean|e0 + c|. Per-image part **P** = mean|e0 + c| - mean|e1|. G = O + P exactly. Share = O/G, printed only if G is shown above 0.
- **Fair comparison of spread.** Give both models their best constant, fitted the same way with truth from the other scenes: a0_g = -median of e0, a1_g = -median of e1. **P\*** = mean|e0 + a0| - mean|e1 + a1|. Above 0: R158 has less error than one constant can explain. P\*, a0 and a1 are a **diagnosis with true depth** and are printed under that name.
- **Upper limit**: mean|e0| - mean|e0 + a|, a = -median of e0 over **all** test scenes. Fitted on the test images, so it flatters the offset; printed only under the name "upper limit".
- **One offset for all families**: the same with c = the equal-weight mean of the two family means of d, scene g left out. Described only: the second family has 2 blocks. The per-family offset decides because it is the kinder one to the offset idea.
- **Aligned AbsRel** apart: a constant cannot change it, so its change is shape, not size. Report the mean change with its interval.

### 3.3 Marks (question d)
Threshold **one half**, for a reason: O and P add up to the whole gain, and "it was mostly an offset" means more than half. One half needs no ratio of noisy numbers: it asks whether O - P is above or below 0.
1. If the 95% interval of G is not above 0: **NO GAIN SHOWN, UNCLEAR**. There is nothing to divide.
2. **MOSTLY ONE OFFSET**: the interval of O - P lies above 0 and that of P\* does not.
3. **BOTH**: the intervals of O - P and of P\* both lie above 0.
4. **MOSTLY PER IMAGE**: the interval of O - P lies below 0 and that of P\* above 0.
5. Otherwise **UNCLEAR**.

In every case G, O, P and P\* are printed with their intervals. Why P\* is needed in mark 2: if the photos err mostly to one side, a constant reproduces much of any improvement, also of a real per-image one.

| Outcome | Fixed sentence | Closes / opens |
|---|---|---|
| NO GAIN SHOWN | "On Booster's 24 scenes R158 has no proven gain in size error, so there is nothing to divide." | E76 cannot be settled from these records. R158 may not be cited as proof of per-image learning, nor against it |
| ONE OFFSET | "On Booster one constant, R158's own mean move on the other scenes, reproduces more than half of its size gain; a smaller spread of the errors was not shown (P\* = .. [..]), which does not mean there is none." If the whole interval of P\* lies below 0, the end reads instead: "its errors spread more than those of the untouched model after each gets its best constant." | A plan that rests on R158 must beat MoGe-2 plus one constant first. It says nothing about the same constant on other sets |
| BOTH | "On Booster one constant reproduces more than half of R158's size gain, but its errors also spread less than any one constant can explain." | The same duty to beat one constant; R158 may not be called a pure offset |
| PER IMAGE | "Most of R158's size gain on Booster is per image, and its errors spread less than one constant can explain." | Supports broader training data, weakly: one family, one seed, exposed. It opens no run by itself |
| UNCLEAR | "R158 gained on Booster, but the records cannot say whether one constant or per-image change gives the larger part (O - P = .. [..]). Errors that spread less than any one constant can explain were <shown / not shown> (P\* = .. [..])." | Nothing |

### 3.4 Tests before the real run
Pure offset (e1 = e0 + constant): P = 0, P\* = 0. Pure per-image gain (e1 = e0/2, e0 symmetric around 0): O near 0. G = O + P to 1e-12.
Then the marks of 3.3 run on 100 made-up sets of 24 scenes (untouched errors: mean 0.15, sd 0.10; 300 draws) in three worlds, and the share of each verdict is printed in the results: (a) every error halved; (b) a constant -0.075 plus noise of sd 0.03; (c) only 10 of the 24 errors halved, plus the same noise. MOSTLY ONE OFFSET may come out in at most 5% of (a); if more, stop and report, do not tune. In a check while revising (200 draws): (a) UNCLEAR 74%, BOTH 26%; (b) ONE OFFSET 94%; (c) UNCLEAR 40%, ONE OFFSET 36%, NO GAIN 23%, BOTH 1%. So ONE OFFSET can also come from a gain in a few photos; its sentence says only what the constant reproduces.

## 4. E28: DIODE and Metric3D, tracing only

No depth is opened, no score computed, no data or weights fetched. Reading a public web page or paper is allowed; cloning or downloading a set is not. ETH3D per-image rows of the reserved scenes are not opened.

**Questions.** (1) Which DIODE focal did each piece of code really use? (2) Is the stored DIODE depth taken as distance along the axis or along the ray? (3) Why 0.117 against 0.357 for Metric3D on ETH3D? (4) Which past numbers hang on this?

### 4.1 Places to trace (one row each in `E28_TRACE.csv`)
| Place | Seen while writing, still to be traced |
|---|---|
| Official DIODE devkit and paper (web) | Our code quotes fx 886.81, fy 927.06 as the devkit's. Arithmetic: exactly 60 x 45 degrees at 1024 x 768 |
| `depthModelMax/v2/camera.py:45`, `v2/data/dataset.py:67-70` | 886.81 / 927.06; the second keeps fx only |
| `depthModelMax/v2/data/diode.py` | reads `*_depth.npy` as it is; no ray-to-axis step. Contrast: `v2/data/hypersim.py` converts |
| `v3/data.py`, `v3/evaluate.py`, `v4/datasets.py`, `v4/estimators.py`, `v5/followup_data.py` | which camera reaches the model in training and in scoring |
| `v5/data.py:306`, `:427-466`, `:502` | "official DIODE reprojection depth"; `_archive_camera` for outside sets; the v2 camera for the old caches |
| Metric3D: `v4/estimators.py:227-290`, `v5/adapters.py:118-157` | depth = output x fx x resize / 1000. Uses fx only, so ln(depth) moves by exactly ln(fx used / fx right) |
| Cohort: `DepthModelMax_Research/campaigns/v5_macos_20261216/src/cohort.py`, `manifests/cohort_v1.json` (sha256 f39bee81...) | 1321.38 / 1321.74 in all 80 DIODE rows, from `meta.json` of the MoGe authors' evaluation archive. Arithmetic: 42.4 x 32.4 degrees |
| `research_reset/data/interface.py:241` | says planar depth is "verified"; find the check, or record that there is none |
| E020, `research_pmcn/data.py`, S7 to S9 | which of them take the camera from the cohort |
| `research_autonomy`: DIMED benchmark, public per-image results (R1, R3_explore, X4/K40, X10/K53) | the DIODE focal and depth type of that benchmark; from code, protocols and reports only, the per-image files are not opened (4.4) |

Columns: path and line, commit, fx, fy, image size, axis / ray / no statement, code that really ran (which run, which record shows it), status. The raw Lambda records and `archives/` are not on this disk: if a link needs them, write "record not here".

**Axis or ray.** Ray length / axis depth = sqrt(1 + ((u-cx)/fx)^2 + ((v-cy)/fy)^2): 1 at the centre, at most 1.227 in the corner at 886.81 / 927.06, and 1.111 at 1321. Say for each place what the code assumes and what the official source states. The free part cannot prove what the numbers in the files are; only a measurement on the depth maps can (Stage D).

### 4.2 Metric3D on ETH3D
Archive (`DepthModelMax_Research/benchmarks/consolidated/accuracy.csv`, sha256 90d06fd4...): 0.1172 (common input, K) and 0.1152 (native input, K), 454 images, 13 scenes, range 0.1 to 100 m, raw. The file gives 0.357 for the paper (v2, Table III), found by one reader and not by another. Open the paper; write table, page, and per line: model size and weights; number and choice of images; focal used; largest depth; image size and undistortion; raw or aligned; how images are averaged. A difference **explains** the gap only if the text or exact arithmetic links it to a factor of about 3. A list of differences is not an explanation.

### 4.3 What counts (question e)
- **SETTLED** (what a run used): the code line that ran **and** a stored record or number of that run agree. **LIKELY**: one of the two. **NOT SETTLED**: neither, or they contradict.
- **Which focal is right**, and axis or ray: SETTLED only if the official source states it **and** an independent stored check on the images or depths agrees. Official source alone: LIKELY. Which model looks less biased under which focal is a hint, never a proof: each model may be the biased one.
- 0.117 against 0.357: SETTLED if the paper's table was read in full text and one difference explains the gap; LIKELY if the text names a cause without numbers; otherwise NOT SETTLED, and Metric3D's ETH3D numbers stay out of every ranking.

### 4.4 The list of dependent numbers (`E28_DEPENDENT.csv`)
Search the tracked files folder by folder (a search of the whole tree took over 2 minutes) for DIODE, geo5, "composite", "five-domain", "191 images", and Metric3D with ETH3D. Skip X6 and X11 fully. Read tables and reports only. Do not open per-image files that hold rows of the reserved ETH3D scenes, nor any file on the locked sets or on the main test's data. One row per number at its **source** table, plus the count of files that repeat it: value, file and line, protocol (U/K, raw/aligned, common/native), what it depends on, and the conclusion that uses it. Dependence:
- **F**, the focal: every K score, focal error, focal fit, U-to-K gain. A U score does not depend on F.
- **D**, axis or ray: every DIODE score, U or K, and every training on DIODE depth.
- **C**: a mean that contains an F or D number; give DIODE's weight in it. **M**: Metric3D on ETH3D.

A second agent redraws 20 rows at random and searches two folders afresh; more than one wrong or missing row: the list is redone. No old number is edited; corrections are new notes.

**Sentences.** "The run used fx = <..>: <status>." "The right DIODE focal is <status>." "The run took the stored DIODE depth as <axis / ray / not stated>: <status>." For the gap one of two: "The gap 0.117 against 0.357 is <SETTLED / LIKELY>; the cause is <..>." or "The gap 0.117 against 0.357 is NOT SETTLED, no cause was found, and Metric3D's ETH3D numbers stay out of every ranking." If the right focal or axis/ray stays NOT SETTLED or LIKELY: "Every number marked F, D or C is conditional; the test that would settle it needs DIODE validation data (2.77 GB) and the owner's yes." E28 can close a doubt; it cannot improve a model.

## 5. Known before (so these tests are not blind)
- E13, one look: at 1.5x with known camera dS is +0.405 for DA3 and -0.118 for MoGe-2 ViT-L (`summary.txt`). In DA3's adapter S = f/300, so +0.405 = ln 1.5 by construction. Settled.
- Measured, E020, 1.5x, all 191 images equal: the guess follows 0.335 of 0.405 (ViT-L), 0.327 (ViT-B), 0.361 (MetricAnything), 0.290 (FoundationGeo). Zoom error U to K: 0.105 to 0.063; 0.126 to 0.070; 0.107 to 0.075; 0.149 to 0.083. So even the true focal takes off only 0.042, 0.056, 0.032 and 0.066: the mark of 0.02 is about half of what is possible for ViT-L.
- Derived in the ideas file (model not named in the excerpts), beta at 1.5x: NYU 1.12, KITTI 0.65, ETH3D 0.84, DIODE indoor 0.66, outdoor 0.91. It also expects 0 to 5% harm at k = 1 (estimated).
- Measured, V5 campaign, ViT-L, 200 images: slope of guess on truth across cameras 0.833 (this is almost beta3); guess low by 0.19 (DIODE indoor) and 0.11 (outdoor) in log; slope of depth on focal 0.66 to 0.99 by family. Family means and spreads of the guess are in `focal_shrinkage.json`, so N3 for ViT-L could nearly be read off.
- Measured: a one-number coupling of the size to the guess's own change moved ViT-L's zoom error only 0.105 to 0.103 (`p3_coupling_check.txt`); a different fix from ours. Round 3 killed four ways of stretching the ensemble's depth (`R3_explore/deshrink`).
- Measured, S12, 1,728 tokens, U, raw AbsRel, untouched to R158: Booster confirm 0.1299 to 0.1011, change -0.0288 [-0.0528, -0.0098]; Booster final +0.0007 [-0.0154, +0.0189]; SPECTRA 0.301 to 0.282 (2 blocks). Aligned AbsRel on Booster: no proven change. So "NO GAIN SHOWN" is a real possibility.
- Metric3D (archive, K, common) has bias +0.004 and -0.008 on DIODE in and out; MoGe-2 ViT-L has -0.006 on DIODE indoor with 1321. They pull towards different focals. (Metric3D's two numbers were read again in `accuracy.csv` while revising. MoGe-2's -0.006 is taken from the excerpts, not checked.)
- The slope-fix marks (1%, 0.02) are the owner's and the file's. The 99% level, the 0.05, the one half, the five fixes, the stand-in rule for slopes and the 3 points around the 1% mark are mine or the reviewer's, chosen before any result.
- **To tell the owner before the run**, because made-up data shows it already:
  - E12: the two marks stop all five fixes in about 99% (response 0.82) and 90% (response 0.70) of sets in which the fix is right. A stop is the likely outcome whether slope fixes work or not; the size of H and Z is the real information.
  - N3: "UNCLEAR, hangs on the DIODE focal" is a likely outcome.
  - E76: NO GAIN SHOWN came out in 81% of made-up sets with a gain in 10 scenes and none in 14 (review). E76 may end without an answer.
  - E28: the free part can prove which focal a run used, but hardly which focal is right (4.3).
