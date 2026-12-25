# X18-S1 review (one fresh agent), 2026-12-25, before the run

Saved word for word. Answers: RULES.md section 11.

---

**Review of X18-S1 before its run: three MAJOR problems, seven MINOR, no BLOCKER**

The code does what RULES §1-§8 say on every quantity the verdict rests on. The MAJOR problems are design flaws that could make the verdict misleading. Selftest exit 0 (about 3 s); Arm W came out at +5.3%, +8.0% and +9.0% against the 10% bound. I wrote nothing in the repo.

**MAJOR**

1. **C3 does not test power for the KILL it gates** (RULES §6 C3; `x18s1.py` l.236-242).
   - The plant shifts the reading and e together, so the Z1 score stays fixed and only R5* grows.
   - So C3 fires unless Z1's own error is large. It fails exactly when the reading is harmful, as forecast for AV2, which is when a KILL is strongest. It would then wrongly label that KILL "not decisive".
   - KILL needs the upper end below 5, so low power cannot make it fire wrongly. The real risk is that intervals are too narrow, and C3 never checks that.
   - Only one plant size is used (.10, about as large as R4 itself); X18 used .04 to .10.
   - Fix: keep C3 as description over a grid of plant sizes. Gate "decisive" on the KILL holding with each family left out, or on a coverage check of a plant at the 5% boundary.

2. **PASS has no negative control that can fail.**
   - C2 (σ .50) gives a gain of about −300%.
   - R5* is the in-sample best constant (the lower weighted median minimises the weighted mean |e − c|). So no reading without frame-specific information can beat it in expectation, and C2 cannot fail.
   - The only rival that can pass (i) carries place-level information: the other-frame placebo, which is description only. If it matches Z1, "one reading per frame" overstates the result; one reading per place would do.
   - Fix: print D(K+Z1 − placebo) with the verdict, and use the per-frame wording only if its upper end is < 0.

3. **The "between" gloss is not implied by the marks** (RULES §5).
   - "Not PASS and not KILL" includes cases like +2 [−3, +7], and Z1 at KILL level while B1's interval is wide. Neither "beats the camera".
   - PASS can also hold while AV2 is harmed (2 of 3 families).
   - Fix: "beats the camera" only when the lower end of K+Z1's gain over R4 is > 0, otherwise "inconclusive". Print each family's sign next to PASS.

**MINOR**

4. **Integrity checks are thin.**
   - Only the hash of `sha_dst.txt` itself is checked, not the 2,009 files it lists.
   - No asserts for 800/799/373 frames, 20/20/10 places, or 5+5 ETH3D scenes.
   - Nobody checks that `x18_ladder.py` is committed.
   - Suggest also cross-checking each frame's e against R3's saved moge2 e_med.

5. **Arm W's "bounds" are not bounds.**
   - For p < .1 the fitted Q is ≤ q10 ≤ e, so the fitted score is always ≥ the collapsed one. `np.maximum` (l.332) therefore always returns the fitted value. Collapsed is a true lower bound; fitted is not an upper bound.
   - k* for k < 9 rests on tails C5 never tests, and heavy tails would make it too small.
   - The chord-slope bias grows with k (+5 → +9% in the selftest; a Laplace-like peak gives about +39%).
   - For k ≥ 9 failing C5, l.330 prints the pair instead of leaving that k out.
   - Fix: for k < 9, take k* from Arm P's exact draws.

6. **B1's fallback.** No-return frames score exactly R4, so B1's gain shrinks by the no-return share, toward KILL. The share is likely tiny at .03·w (about 11·w/h samples expected in the disc). Also print B1's gain on frames with a return.

7. **Pooling.**
   - ETH3D's 10 places carry 1/3 of the weight, and relief and relief_2 look like one place (R3 rangefinder CHECK). A percentile bootstrap with 10 clusters gives intervals that are too narrow.
   - ARKit and AV2 are MoGe-2 training data, so a PASS can rest on them alone.
   - Print ETH3D alone and each family left out next to the verdict.

8. **A blind recount from RULES alone could differ.**
   - (a) Samples count as valid only if both K and U are valid; RULES says "the model value".
   - (b) Seed layouts differ from RULES: code uses `[SEED, key, subkey, σ-index, cam, family, row]`; C3 uses `[SEED, 3, family, plant]` against RULES' `[…, 3, plant]`; C4 uses its own δ draw (`[SEED, 3, 99, i]`) and only the first 60 frames.
   - (c) "frame" means the 0-based row of index.jsonl.
   - (d) Pooled gain is a ratio of family-averaged scores, not the mean of family gains.
   - (e) Percentiles are over redraws 1-2000, numpy linear.
   - (f) Z64's vertical edges use fx, not fy.
   - (g) The σ of each description arm is not in RULES.
   - (h) C1 skips the "≥ 10 in 2 of 3" part.
   - Fix: one paragraph in RULES.

9. **C1 checks nothing.** The oracle is written directly as `abs(e−e)` and never runs the reading code. A better oracle is k = n through `k_scores`, which equals e exactly. The selftest also never runs the PASS/KILL/verdict logic.

10. **"Any per-camera calibration" overstates R5*.** R5* is one offset per family (camera model, K given). A per-unit offset (AV2 vehicles, individual iPads) would sit between R5* and R7. Reword.

**Checked OK:**
- **Readings:** B1, Z1, Z1-echo, Z64, G576, and k (distinct, nested); noise sign; focus steps; the stereo σ formula; fallbacks.
- **Rungs:** R2, R4, R5*, R7.
- **Bootstrap and marks:** the `[SEED, 12, family]` multinomial, rows paired across arms, families equal; the PASS/KILL formulas; the gating of the verdict (C1/C4 → no verdict, C2 → PASS, C3 → KILL).
- **Arm W:** the quantile function, Beta order statistic and Gauss-Legendre integration.
- **X22 records:** q is in the order (.1, .25, .75, .9) with the same sign as e (`code/x22/run.py` l.72).
- **C6:** the values match `out_whole.txt` l.118 and use X18's own rung functions.
- **Copies of R3 code:** the `lib.sample` and `lib.halves` copies match R3's `lib.py`.
- **Data fields:** K is in pixels of hw; the ETH3D family labels match.