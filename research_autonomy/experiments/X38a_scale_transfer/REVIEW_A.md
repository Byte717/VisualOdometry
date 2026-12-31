# X38a pre-registration review A (statistics and evaluation integrity)

Reviewer: fresh agent, 2026-12-28. Read: RULES.md (draft, all), RUN_ORDER.md, REVIEW_PLAN_v1 §3–5, DEV_TIER.md, C1 RESULT.md, PROJECT_CONTEXT/RULES.md §2, and `code/nextgen/x38a/readout.py` and `x38a_common.k_own`. Nothing was run. RULES.md was not edited.

## Verdict: freeze after the listed changes (F1–F6 required; F7–F10 recommended)

**What is sound:**
- One verdict arm (c) and one conjunctive PASS.
- A fixed last-step EMA checkpoint, no best seed, and 3 seeds.
- k_own is fitted on training photos only. The code uses the whole-photo c\* with sampler weights, so no dev data enters it.
- The exclusion check, and the early arm-a validity gate that reads no ranked row.
- An lr fix judged on home sites only.
- D1 cuts that come before any fit and never touch a, b or c.
- A bf16 audit on C1 train-site photos only.
- PASS, KILL, UNCLEAR and INVALID are mutually exclusive and complete. `readout.py` line 262 parses correctly as PASS, else (slope ≤ .15 ? KILL or "not powered" : UNCLEAR).

The problems are what the marks mean, how robust their intervals are, and a few doors left open.

## Ranked findings

### F1. The marks do not answer "does consensus transfer better than GT-only C1?" (§7 marks, §9, §1). Required.
**Why it matters:**
- The .35 and .15 thresholds are anchored on C1's .11. That value was measured on the seven exposed benchmarks, with MoGe-2 L as the base and a ViT-L tower at its best stop step.
- On the part of X38a's ranked tier that C1 never trained on (ZEDD, RELLIS-3D, FIORD), C1's GT branch already gave **.284 [.090, .406]** (DEV_TIER §5).
- So a GT-only tower could reach .35 here too. A PASS of c alone would then be credited to consensus and diversity when it belongs to the new recipe (ViT-S, crops, base B, fixed step).
- The in-experiment reference is **arm a's ranked slope**. The c−a difference is already computed, but it is only reported.

**Proposed wording.** Add to §7 after the marks:
> "Comparative claim (the one confirmatory secondary contrast): 'consensus on diverse photos transfers better than GT-only' is stated only if the paired ranked slope difference c − a (same place redraws, seeds redrawn) has a 95% interval above 0. Arm a's ranked slope is printed next to every mark. If a's ranked slope is also ≥ .35, a PASS is attributed to the recipe, not to the label or to diversity."

In §9 KILL, replace "transfers about as badly as C1's ground truth did" with:
> "transfers no better than .15 on unseen families (arm a's ranked slope printed alongside; C1's .11 was measured on other sets and another base and is context only)."

### F2. KILL can fire while the tower is measurably useful (§7 marks, §9 KILL). Required.
**Why it matters:**
- The slope is a within-family slope: each family is centred, so between-family transfer earns no credit.
- A tower can therefore show slope ≤ .15 and still beat B + k_own(c) by ≥ 5% with its interval above 0, for example by learning indoor-versus-outdoor scale.
- §9 would then order "stop scale distillation from per-photo targets" against the evidence.

**Proposed wording.** Replace the KILL line with:
> "KILL: slope ≤ .15 **and** the gain over B + k_own(c) is not 'ahead' (95% interval not above 0), and only if the positive control says the kill is powered. Slope ≤ .15 with the gain 'ahead' is UNCLEAR (between-family transfer only); the c1_audit family-average part is printed."

### F3. Slope definition and interval are not precise or robust enough to carry a mark (§7 transfer slope, §6 seed rule). Required.
**Why it matters:**
- **"Families equal" is not what the code does.** It computes slope = Σ_f Cov_f(n, a) / Σ_f Var_f(n). Each family is therefore weighted by its spread of needed corrections, and one family can carry the mark.
- **Some families have very few places:** FIORD 4, RELLIS-3D 5 drives, CARLA 8 towns, ORAD-3D about 9 days. Place redraws with that few places give intervals that are too narrow (X29c swap null: 17.2% errors against a nominal 5%; DEV_TIER's nested-simulation note).
- **The slope interval leaves out seed noise.** The gain interval understates seed noise by √(2/3), and that is not corrected.
- **InSpaceType's place unit is a proxy.**

**Proposed wording.**

In §7, replace the slope definition bullets with:
> "slope = Σ_f Cov_f(n, a) / Σ_f Var_f(n), n = −e_B (natural log, W, U), a = seed-mean c, moments place-equal within family and photo-equal within place, no intercept (family fixed effects); each family's weight share Var_f(n)/Σ Var is printed. Interval: 2,000 place redraws within families with seeds redrawn with places."

Add to PASS:
> "and the slope's 95% lower bound > .15; and the mark is unchanged when any one ranked family is removed (slope ≥ .25 and gain still 'ahead'; DEV_TIER rule 6 `hangs_on`) and under InSpaceType `--regroup=h2`; the gain's lower half-width is multiplied by √(3/2) before the 'above 0' test."

### F4. The positive control's noise level is assumed, not calibrated (§7 positive control). Required.
**Why it matters:**
- σ_rel = 1 is a guess.
- At σ_rel = 1, a β = .35 tower makes size error worse inside each family: residual variance is ((1−β)² + 1)·Var(n) = 1.42·Var(n). That is why P(gain PASS) = .015 there.
- So the power to PASS is unknown.
- The planted noise also leaves truth noise in n out (sparse lidar, FIORD's per-scene SfM scale, ZED stereo). That noise lowers the slope, which makes a false KILL more likely.

**Proposed wording.** Add:
> "Before the freeze, σ_rel is calibrated on C1's stored away records (Gate-1 three: place-equal residual SD of a about its fitted slope ÷ SD of n) and written here as σ_cal; the grid is σ_rel ∈ {.5, 1, σ_cal, 2}. 'Sees .35' and 'kill powered' are evaluated at max(1, σ_cal). power.json also prints P(PASS | β = .35) at σ_cal; if it is < .5, §9 states that this design can only KILL or leave UNCLEAR. power.json is computed from B-only records (a B-only dev pass or Y3's moge2_vitb control) before step 4.1 writes any arm output."

### F5. Forking paths left open (§12.7, §9 UNCLEAR, §0.3 of RUN_ORDER, §8 D1). Required.
**Proposed wording:**
- **§12.7:** "Crop share: decided: p_full = .5, 2 crops, zoom 1.2–2 (frozen)." A rule set with an open recipe parameter is not frozen.
- **§9 UNCLEAR:** "An extension is scored on the same ranked tier, so its mark is post hoc [P] and cannot convert UNCLEAR into PASS; only a new pre-registration on a tier no X38a output has touched can."
- **§3/§7:** "The ranked tier is the frozen prep_dev.py manifest, sha256 <…> journalled before step 3.1; no family, place or photo is added, removed or resampled after any X38a model output exists; a family missing at that time is absent from the tier and the power is computed without it."
- **§8 D1:** "Below 48 views/s, the only allowed fallback is 2 seeds (0, 1) for a, b and c, recorded as an amendment before any fit; INVALID then reads 'seeds 0 and 1'."
- **§7:** "Only arm c can carry PASS or KILL; b, d, c48 or the probe meeting the PASS conditions is reported, never promoted."

### F6. The secondary readings ask for resolution the tier does not have (§9 secondary). Required.
**Why it matters:**
- "b ≈ a (within ±3%)" and "c > b / c ≤ b" are point comparisons.
- The arm-versus-arm MDE80 is about 12–15% (DEV_TIER §4).

**Proposed wording:**
> "b and a are called equivalent only if the 95% interval of the b-over-a gain lies within ±M, M = the printed arm-vs-arm MDE80; c over b is 'ahead', 'behind' or 'not shown' (DEV_TIER rule 5). 'Not shown' is never read as 'diversity does not help'."

### F7. Recount rule is incomplete (§7 recount). Recommended.
Replace it with:
> "If judge and readout disagree on any mark condition (PASS, KILL or INVALID): point values must agree to 1e-6; interval bounds within .005 (Monte Carlo); a bound within .005 of a threshold, or any larger disagreement, makes the mark UNCLEAR."

### F8. Web deduplication skips four ranked families (§3 web photos). Recommended.
The deduplication list covers moge_eval, Gate 1, ZEDD, RELLIS-3D and FIORD. It leaves out Infinigen, CARLA, ORAD-3D and InSpaceType. The risk is low, because those sets postdate most Open Images photos, but the check is cheap.

Add:
> "Web photos are also pHash-deduplicated against every ranked-tier dev photo (CPU); matches are dropped and counted before targets are built."

### F9. The baseline constant needs to be stated (§5 controls). Recommended.
The baseline is fair and uses training data only. The rule text should still say exactly what the code does.

Add:
> "k_own(arm) uses whole-photo c\* only (no crops), sampler weights, training rows only; B + k_own(a) (truth constant) and B + the dev-oracle constant (diagnostic only, labelled) are printed next to B + k_own(c)."

### F10. Wording inconsistency (§3). Recommended.
§3 says stop photos are "never for any choice", but the §6 validity check uses gate and stop sites.

Change to:
> "never for any choice except the §6 home validity check."
