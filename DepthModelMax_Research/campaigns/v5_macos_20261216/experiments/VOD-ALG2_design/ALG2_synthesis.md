# ALG-2 synthesis: closed-form compression of the MoGe-2 ViT-L trunk below the 221M cap

VO-Depth Mac campaign. Design round ALG-2, synthesis lead, 2026-12-25. Unregistered design document.

**Inputs.** Five derivation/verification pairs:
- `HYB_derive.md` / `HYB_verify.md`
- `SEQ_derive.md` / `SEQ_verify.md`
- `SMALL_derive.md` / `SMALL_verify.md`
- `SENS_derive.md` / `SENS_verify.md`
- `NOVEL_derive.md` / `NOVEL_verify.md`

There are also three new CPU checks, run for this synthesis (§0.3).

**What was not done.** No repository file was edited. No git, no MPS, no downloads. No dev_select frame and no GT were
read by any new computation.

**Labels.**
- **[M]** MEASURED, with source.
- **[D]** DERIVED: arithmetic or closed-form computation on measured inputs.
- **[P]** PREDICTED.
- **[M-s]** means measured here, on train-role frames or statistics only, GT-free and diagnostic.

**Units.** lp = 100·ln(AbsRel ratio). Unless stated otherwise:
- U raw AbsRel, pooled paired, vs the unpruned MoGe-2 ViT-L teacher L;
- dev_select, 104 frames / 26 groups;
- frozen teacher neck and heads, zero-shot;
- exposed families only (diagnostic).

---------------------------------------------------------------------------------------------------------------------

## 0. What the synthesis starts from

### 0.1 State of the campaign that changes the plan [M, CURRENT_STATE.md, VOD-PREREG Amendment 21]

**Healing results.** VOD-E017 finished, and tap-fidelity healing degraded both arms:
- T-ps+wf: u0 +6.18 → u250 +22.96.
- W-ridge: u0 +13.79 → u250 +19.32.

**What this means.** The best trunk today is the closed-form zero-shot T-ps+wf: 220,908,544 trunk params, +6.18
[0.49, 11.44] vs L, −7.52 vs ViT-B. Zero-shot construction quality is therefore directly the deliverable, not only a
healing initialisation.

**Experiment IDs.** VOD-E022 is already registered (Amendment 21: low learning rate, then output-level healing). The next
free ID is **VOD-E023**, and the next amendment is **22**. The task's "E022+" is mapped to E023+.

**Errata to the task brief.** Both verifiers found these independently [M]:
- F9 pairs are 0-based: (1,2)…(17,18) tie blocks B1..B18, and B0 and B19..B23 stay untied (`tying.f9_pairs`). They are
  not "1-based".
- E018 bounds are one-sided 95% (5th/95th percentile), not one-sided 90%.

### 0.2 Claims dropped, corrected or downgraded after verification

**HYB**

| Claim | Status | Action |
|---|---|---|
| Dominance "for any downstream sensitivity" | WRONG | Corrected to: dominance for any per-application or per-channel (diagonal) sensitivity. Not for an arbitrary PSD sensitivity; the Loewner order fails in 204–263 of 1024 directions. |
| "HYB-opt ≤ W-ridge by construction" | WRONG | Dropped. W-ridge is not a feasible point of the menu. |
| "Scale luck" explanation of T-ps+wf's raw lead | Contradicted | Dropped. T-ps+wf's better scale is a smaller scale-shift *energy*, which is structural (verify §I). |
| Robustness wording | WRONG | Corrected: the substance is stronger. The best option beats wf at Q ×10 (ratio 0.17). |
| "0.22 s teacher forward" | WRONG | Corrected to 0.459 s for ViT-L (that figure was the ViT-B bench). |
| lp ∝ currency, and all magnitude intervals | UNSUPPORTED | Replaced by the common link of §1.0. |

**SEQ**

| Claim | Status | Action |
|---|---|---|
| O2 (`W C_tc C_cc^-1`) for W | Worse on the proxy | Dropped. |
| O2 inside the tie (+157 to +198 ln) | Catastrophic | Dropped. |
| "Over-fitting signature" | WRONG | O2 generalises locally and is still worse. So O2 is the wrong objective, not a poorly estimated one. |
| "Gains need late blocks (A > 1)" | WRONG for O3 | Corrected: O3's gains are largest at the earliest taps. |
| W-SEQ-O3 headline −1.7 lp | Downgraded | Becomes −1.0 (−0.5 to −1.7): rel4-centred, with E016's 0.49 transfer. |
| Tail refit −0.64 | Downgraded | Becomes −0.34: scene overlap inflated it; new-group value. |
| Gamma conditioning | New risk | O3 fc2 rows grow 10–100× where γ2 is tiny. A zero-byte γ rescale is required before heal or export. |

**SMALL**

| Claim | Status | Action |
|---|---|---|
| "Drops cut compute, not memory" | WRONG | Dropped. |
| Hybrid H200 / H221 | Extrapolations | Bands widened: H200 4.1–19.8. "H200 beats ViT-B" and "H221 beats T-ps+wf" were not robust and are dropped. |
| E017 tap numbers "on train frames" | Mislabelled | They were on dev_select probe frames. |
| The hybrid's width set {B0, B19..B23} | Superseded by measurement | Becomes {B0} (+ optionally B19–B21); see §0.3(c). |

**SENS**

| Claim | Status | Action |
|---|---|---|
| "T-ps+wf loses shape" | WRONG for raw U | Corrected: the swap removes 82% of T-ps+wf's raw lp and 86.5% of W-ridge's. *Both* arms lose mostly through the scale channel. |
| SENS-A spec | Double-counts ls2²; group-disjoint split infeasible | Fix as in SENS_verify §9. |
| SENS-B (P_w + GN water-filling) | UNSUPPORTED | Dropped. The pilot κ is not sign-reliable; the pre-check was circular; the premise contradicts the swap data. |
| SENS-C point −5 | Optimistic | Becomes −3.3, from a train-estimated constant. The variance part is unsupported. |
| "One CLS outweighs patches 4–120×" | Upper bound only | Corrected to 2.4–115×, incoherent errors only. Coherent patch error is 1.3–4.2× CLS at states 18–22. |

**NOVEL**

| Claim | Status | Action |
|---|---|---|
| Loop result (Φ −32.9% / −34.2% held-out) | CONFIRMED by three independent checks | Kept. |
| −6 lp point prediction | UNSUPPORTED (a prior) | Replaced by the §1.0 link. |
| Attention-sharing compute | Corrected | 22% per borrower, not 8%. |
| Exchange criterion "exact" | Corrected | Approximate. |
| Refit monotone | Not guaranteed | Needs a warm start. |
| Shared-basis rejection | Narrowed | Applies to the tested construction only. |

### 0.3 New CPU checks run for this synthesis (scripts and outputs under `alg2/synth/`)

**(a) Out-of-sample HYB pair B13–B14** [D, `synth/hyb/run_1314_front.txt`]
- Method: HYB's own scripts, copied unmodified apart from adding the pair to the wf table; DINOv2-L in48 fit, ho48
  held-out.
- This pair was never used by HYB. Its wf ranks are fc1 201 and fc2 131.
- Best composed option at ≤ wf bytes: κ 3072, fc1 PS r250, fc2 untied (ridge). It costs 11,493,376 vs the wf
  11,798,528, and its MLP error is 1.460 vs 3.040.
- That is **−52.0%**, against HYB's −56 to −66% on the three original pairs. The best fully tied option is −35.9%; the
  best full-width option is +3.8%.
- The same structural rule appears in all four pairs: share fc1, keep fc2 private, prune width. It is also consistent
  with NOVEL's measured cross-depth correlations: fc1 0.283 and fc2 0.024 at distance 1 [M, `out/s5a_bank_gram.json`].
- My stated expectation before the run was a ratio of 0.34–0.44. The result, 0.48, is slightly weaker. Extrapolation to
  the unmeasured pairs should therefore be read as an optimistic edge.

**(b) Joint exact MCKP over tie, composition and loops at many trunk sizes** [D, `synth/joint_mckp*.py/.json`,
`synth/iso_budget.json`, `synth/tb0r_map.json`]

Inputs:
- The E020 objective Φ = Σρ: DINOv2-L in48, PS ε 1e-4, weights 1.
- `alloc.solve_mckp`, exact at 1024-parameter granularity.

Items:
- PS attention items.
- PS fc1/fc2 items, or a composed-MLP group per pair. A group's options are HYB frontier points. Their ρ is
  ρ_MLP,wf(p)·e/e_wf: an approximate unit conversion, because the fc1 part comes from the K-FAC transfer. Their
  Λ-cost is the group cost − 8,398,848.
- NOVEL's loop(1-6) curves (fixed-W_s, so upper bounds).

Modes:
- 'meas': composition only on the measured pairs, 5-6, 11-12, 13-14 and 17-18.
- 'extr': pairs 7-8, 9-10 and 15-16 also get the normalised frontier of a donor pair. This is PREDICTED.

Checks: the E020 optimum (0.59468 at 29,786,112) and its rank map are reproduced exactly.

**(c) Late-block knock-in on the scale path** [M-s, `synth/late_knockin.json`, `synth/late_knockin_b.json`]

Setup:
- MoGe-2 ViT-L trunk, CPU fp32.
- 24 train fidelity frames from 18 groups (the frames of SENS v7).
- The registered W-ridge keep masks and ridge arrays (VOD-E018_wridge_plan), applied to single blocks or block sets.

Readouts:
- Δlog s = log s(variant) − log s(teacher), in lp. This is teacher-relative and GT-free.
- Post-norm CLS cosine.
- Patch tap-4 LN rel error.

Build check: S6 (B18–B23 pruned) reproduces SENS v7's H2 exactly (rms 7.637, bias +5.07).

| pruned blocks (0-based), W-ridge keeps | params removed | Δlog s bias / rms (lp) | CLS cos | patch tap-4 rel |
|---|---|---|---|---|
| B0 only (keep 512) | 7,343,616 | +0.14 / **0.49** | 0.99995 | 1.0e-4 |
| B18 / B19 / B20 / B21 (each alone) | 3.08 / 3.23 / 3.92 / 4.14 M | 0.46 / 0.05 / −0.04 / −0.23 bias; rms 1.20 / 1.19 / 0.94 / 1.13 | ≥ 0.994 | – |
| B22 only (keep 1648) | 5,015,952 | +0.76 / 2.80 | 0.977 | 0.0044 |
| **B23 only (keep 1026)** | 6,290,430 | **+3.91 / 5.78** | 0.949 | 0.0034 |
| B19–B21 (S3) | 11,292,039 | −0.45 / 2.01 | 0.987 | 0.0053 |
| B0 + B19–B21 | 18,635,655 | −0.32 / 2.10 | 0.987 | 0.0054 |
| B18–B21 (S4) | 14,367,588 | −0.33 / 2.38 | 0.984 | 0.0066 |
| B19–B23 (S5) / B18–B23 (S6) | 22.60 / 25.67 M | +4.70 / 7.05; +5.07 / 7.64 | 0.914 / 0.910 | – |

Reference: full W-ridge on the same frames has rms 8.12 and bias +5.28 [M, SENS v7]. On dev it is 6.09 / +3.54
(registered rows) [D].

**Reading.**
- W-ridge's scale-head error is concentrated in the last two blocks, mostly B23.
- B0 can be cut to 512 almost for free on the scale path. It is also tiny on the stream: injection 2.1e-4 of ‖h‖²
  [M, SEQ `drift_static.csv`].
- B19–B21 together cost about as much scale error as B22 alone, for 2.25× the bytes.

This replaces SMALL's hybrid width set and sharpens SENS-A (§1, rows 1, 3 and 4).

---------------------------------------------------------------------------------------------------------------------

## 1. Ranked algorithms

### 1.0 One link for every Φ-based prediction (stated once; all such predictions are [P])

**The link.**

    lp(Φ) = 6.18 · (Φ / 0.5947)^e,     e ∈ {0.59, 1.18, 1.88}, central 1.18

**The anchor.** T-ps+wf: Φ_in = 0.5947 [M, E020], lp +6.18 [M, E018].

**The exponents.**
- 1.18 is the measured meanC→ps step [D, SMALL; NOVEL κ ≈ 31–36 lp per unit ln Φ is the same family].
- 1.88 is the three-row geometric link.
- 0.59 is 1.18 × 0.5. The 0.5 is a transfer discount: E016's measured proxy→U transfer was 0.49 [D, SEQ verify], and
  NOVEL halved for the same reason.
- The ps→ps+wf step exponent of 3.21 is *excluded*, because the wf anchor's Λ is an in-sample optimum (SMALL verify).
  Including it would make every prediction more optimistic.
- The link respects lp → 0 as Φ → 0.

**"Within +7 lp of L"** therefore means Φ ≤ 0.661 (central), or 0.635–0.734 across e.

**What the ranges below do NOT include.**
1. The anchor's own CI (±5.5 lp).
2. The DINOv2-L → MoGe-2 statistics transfer. It worked for the E020 rank map but is untested for layouts.
3. **The untested assumption that Φ ranks structurally different constructions.** No cross-structure calibration point
   exists yet (NOVEL verify). This is the single largest risk, and E024 is built to test it.

### 1.1 Summary table

Bytes are trunk parameters. The non-trunk is 27,154,319 and the cap is 248,176,158 total (−25.0% vs MoGe-2 L at
330,901,544). "Smallest ≤ +7" is the trunk at which the central link gives +7 lp, with the link range in brackets.

| rank | algorithm | build + Mac cost | U lp vs L @ ≤ 221M [P] | smallest trunk ≤ +7 lp [P] | key uncertainty |
|---|---|---|---|---|---|
| 1 | **B0 width (keep 512, ridge) on the tied trunk**; bytes reinvested in water-filled LoRA (TB0r) or kept (TB0) | ~2 builder-h; ~25 MPS-min | TB0r +4.7 [3.9, 5.5] at 220,907,008; TB0 +6.5 [6.2, 7.2] at 213,564,928 | ≈211M [208–212] | dev transfer of a train knock-in (rms 0.49 lp) |
| 2 | **HYB: composed pair MLP** (shared PS fc1 on OBS-kept rows, private ridge/Schur fc2, width κ) on pairs 5-6..17-18, with B0 | ~6 h; ~2 h (9-pair frontiers on CPU + rows) | +2.3 [1.3, 3.8] (extr) to +3.0 [1.9, 4.3] (meas-only) | **182.0M [177.7–183.8]** (extr) to 193.5M (meas) | Φ across structure (untested); fc1 K-FAC transfer; pair extrapolation (B13–14 came out slightly weaker) |
| 3 | **W-L2: W-ridge with B22–B23 protected** (OBS-global over B0..B21, same 40,680 units) | ~1 h; ~20 min | +5.6 [4, 9] at 221,015,320 (vs W-ridge −8 [−10, −5]) | ≈212M (wide) | train→dev scale transfer; shape cost of re-placing 5,518 units |
| 4 | **Untied-tail width B19–B21** at W-ridge keeps (byte source for < 200M plans) | +0.5 h on top of #1; ~10 min | not a 221M algorithm | adds −11.29M for ≈ +1.5 to +2.5 lp | additivity with T error; dev transfer |
| 5 | **NOVEL loops (1–6)**, per-iteration LoRA, PS-initialised BCD | ~8 h; ~1.5 h | alone +3.9 [2.9, 4.9]; on top of #1+#2 +2.1 [1.1, 3.6] | alone 206.8M; with #1+#2 **175.5M [171.0–177.2]** | blocks 1–2 error doubles; MoGe first tap (after B5) inside the loop; +7 pp compute; layout transfer |
| 6 | **W-SEQ-O3** sequential residual-absorbing fc2 refit (0 bytes) on the W arm | ~3 h; ~20 min | W arm −1.0 [−1.7, −0.5] | – | proxy→U transfer; γ conditioning |
| 7 | Zero-byte T fixes: tail O3 refit B19–B23 + sequential bias absorption | ~1 h (shares #6); ~15 min | −0.2 to −0.35 | – | touches B19–B23, the CLS path (risk not measured) |
| 8 | NOVEL column-sparse difference add-on | ~4 h | −0.3 [−0.5, −0.2] (Φ −4.3%) | – | unresolvable on dev_select |
| 9 | SENS-C 80-number scale-head fix (folded into scale_head[0], 0 params) | ~3 h; ~30 min | W-ridge −3.3 (train-constant diagnostic); T 0 to −2 | – | **defer:** the E021 head re-fit subsumes it |

**Dropped:**
- SENS-B;
- every O2 sequential variant;
- depth drops (dominated);
- full cross-layer banks and shared LoRA bases (narrowly: a residual-aware basis is untried);
- attention/KV sharing as a bytes idea (≤ 2.1M per borrower);
- SMALL's width on B22–B23;
- HYB-opt's "≤ W-ridge" claim.

**Ranking rule.** Expected lead-row gain at ≤ 221M (lp) or bytes at equal predicted quality, per builder-hour plus Mac
minutes.
- #1 is the cheapest per lp and per byte.
- #2 is the largest single gain.
- #3 adds nothing to the lead row, but it is the cheapest decisive test of the scale-path mechanism behind #1, #4 and the
  hybrid. It is also the compute-saving route (owner criterion 2).
- #5 has the smallest marginal gain per cost once #1 and #2 are in.

### 1.2 Entries

#### #1. B0 width on the tied trunk (TB0, TB0r)

**Accounting [D].**
- One MLP unit is 2,049 params, and 3,584 units are removed: −7,343,616.
- TB0 = 220,908,544 − 7,343,616 = **213,564,928** trunk. Total 240,719,247, which is −27.25% vs MoGe-2 L.
- TB0r re-solves the water-fill at Λ = 29,786,112 + 7,343,616 = 37,129,728. It uses 37,128,192, giving trunk
  **220,907,008** and Φ_in 0.4484 (−28.2 ln) [D, `synth/tb0r_map.json`].
- The extra bytes go to every pair, mostly the late ones:
  - fc2 ranks rise 101→148 (pair 17-18) and 131→177 (pair 13-14);
  - proj is untied in pairs 11-12 and 17-18.

**Procedure (closed form, train statistics only).**
1. Block 0's input is the patch embedding, identical in teacher and student, so the static statistics are exact. There
   is no sequential issue.
2. Reuse the registered W-ridge plan's block-0 keep mask (512, OBS path) and ridge arrays (A = W_P C_PK (C_KK + λI)⁻¹,
   with ε from E018's group-disjoint fit/val split). Or recompute them identically on the same 48 statistics frames.
3. Splice the pruned block 0 into the tied build.
4. For TB0r, re-run `alloc waterfill` with E020 settings at the new budget.

**Evidence.**
- [M-s] On the scale path: Δlog s rms 0.49 lp, CLS cos 0.99995, tap-4 rel 1e-4.
- [M, SEQ] Injection at block 1: 2.1e-4 of ‖h‖², with A ≈ 1 (additive) in blocks 1–7.
- [D] OBS relative distortion: 0.0029–0.0091 (SMALL / SMALL verify).

**Prediction.**
- TB0 vs T0: +0.3 [+0.1, +0.5] paired. That is about +0.1 from scale (rms² scaling with a 0.75 train→dev factor) plus a
  small shape term.
- TB0r vs T0: −1.5 [−2.2, −0.6] paired, from the §1.0 link plus the B0 term.

**Uncertainty.**
- The knock-in uses 24 train frames from 18 groups.
- First-block error has the longest propagation path, although measured amplification is about 1 there.
- P(H23b UB < 0) ≈ 0.4: a same-structure change, with half-width about ±2 lp [P].

#### #2. HYB composed pair MLP (with B0)

**Accounting [D].** HYB §2, CONFIRMED by an independent formula.

    N_pair = 2(8d + 3H'h + κ) + Σ_x [untie_x ? 2·o_x·i_x : o_x·i_x + (r_a + r_b)(o_x + i_x)]

- The MLP group's Λ-cost is cost_fc1(κ, r1) + cost_fc2(κ, r2) − 8,398,848, where:
  - cost_fc1 = κd + 2κ + 2r1(κ + d);
  - cost_fc2 = d·κ + 2d + 2r2(d + κ) when tied, or 2(dκ + d) when untied.
- Joint-MCKP rows (exact trunk; extr; with B0):
  - **220,908,032**: Φ 0.2308.
  - 193,998,336: Φ 0.4899.
  - 187,999,744: Φ 0.5712.
  - 181,998,080: Φ 0.6617.
- Meas-only, with B0: 220,907,008 gives Φ 0.2902.
- The per-pair picks at 220.9M are, in every pair, (κ 2048–3584, fc1 PS r101–250 or untied, **fc2 untied**).

**Procedure (closed form; HYB §3, Theorem 1 CONFIRMED).** Per pair (a, b):
1. Exact I3 alignment.
2. Joint OBS on the fc2 input. Both applications are updated in lockstep; each step removes
   argmin_j Σ_u ‖V_u[:,j]‖² / Hinv_u[j,j], giving the keep set K.
3. Ridge/Schur targets Ŵ_u = W2_u[:,K] + W2_u[:,P] Σ^u_PK (Σ^u_KK + λI)⁻¹, ε by the held-out split.
4. fc2 untied takes Ŵ_u directly. If tied, use the PSc tie of (Ŵ_a, Ŵ_b) in metrics Σ^u_KK with a bias refit.
5. fc1: PS of the rows K, uncentred, ridge 1e-4, with private biases b1_u[K].
6. The per-pair option (κ, r1, r2/untie) is chosen by the joint exact MCKP together with the attention items, at the
   trunk budget.

The ridge-then-PS order is jointly optimal for fixed K: a Pythagoras split, verified to 4 digits and against L-BFGS.

**Evidence [D].**
- Pair-MLP error at ≤ wf bytes falls 52–66% in all 4 measured pairs (5-6, 11-12, 17-18, and the out-of-sample 13-14).
- Joint Φ at 220.9M (no B0):
  - −38% with composition on the 4 measured pairs only;
  - −51% extrapolated to pairs 5–18.
- Iso-Φ (0.5947) trunk: 204.5M (meas) / 193.8M (extr), or 197.1M / **186.4M** with B0.

**Prediction.**
- @221M (with B0): **+2.3 [1.3, 3.8]** (extr) to +3.0 [1.9, 4.3] (meas). That is paired −3.9 / −3.2 vs T0, and about
  −2.4 vs TB0r.
- Smallest trunk ≤ +7 lp: **182.0M** (extr, central; [177.7, 183.8]) to 193.5M (meas-only). At 182.0M the total is
  209.2M, which is −36.8% vs MoGe-2 L.

**Uncertainty.**
- Cross-structure Φ, see §1.0(3).
- The fc1 output-unit transfer is a Gaussian/K-FAC approximation, weakest in B17–18 (mean-square correlation 0.37 /
  0.67).
- HYB's "wf" error is a PSc-like reconstruction, not the deployed uncentred-ps build. Ratios are internally consistent.
- In→ho inflation is 1.15–1.6×, and ho48 shares 21/28 groups with in48.
- P(H24a UB < 0) ≈ 0.5, with a cross-structure paired half-width of about ±4–6 lp [P].

**Compute.** κ 2048–3584 in 14 applications cuts MLP MACs there by about 12–50%. The composed route therefore saves
compute, where pure tying adds LoRA MACs [D, approximate; exact MAC count is a builder deliverable].

#### #3. W-L2 (width arm, scale path protected)

**Accounting [D].**
- Same 40,680 pruned units: 221,015,320 trunk, total 248,169,639 (margin 6,519).
- Blocks 22–23 stay at 4096. The 5,518 units W-ridge removed there are re-placed by OBS-global over B0..B21
  (min keep 512).

**Procedure.** As E018 W-ridge (OBS saliency, global merge by relative increment, ridge fc2 compensation, ε by the
held-out split), with the eligible blocks restricted to 0..21.

**Evidence.**
- [M-s] B22 and B23 alone account for rms 2.80 and 5.78 (bias +3.91) of W-ridge's 8.12 train scale error.
- [M, SENS v7] Blocks 0–17 pruned gives rms 1.99. B18–21 gives 2.38 [M-s].
- The prediction chain [D/P]:
  1. Train rms ≈ 3.1–3.6, so dev ≈ 2.3–2.7 (train→dev ratio 0.75 from W-ridge).
  2. Raw − swap ≈ 5.05·(rms/3.40)^1.47 = 2.8–3.6. The 1.47 exponent is fitted on the T-ps+wf and W-ridge registered rows.
  3. Swap ≈ 1.86 × (D ratio ≈ 1.26)^1.13 ≈ 2.4.
- So raw ≈ **+5.6 [4, 9]**, paired vs W-ridge −8 [−10, −5].
- P(H23c UB < 0) ≈ 0.8.

**Why it ranks here.** It decides whether "protect B22–B23" is a real-metric rule (used by #1, #4 and the hybrid). If it
holds, the W route reaches about the T-ps+wf level while cutting about 33% of MLP MACs.

**Not done here.** The SENS GN currency (VJP statistics). Register it only if W-L2 succeeds and more is needed.

#### #4. Untied-tail width B19–B21

**Accounting.** The W-ridge keeps are 2519 / 2183 / 2075: −11,292,039 [D].

**Evidence.** [M-s] Δlog s rms 2.01, bias −0.45, tap-4 0.0053.

**Prediction [P].** Added to a T trunk: about +1.5 to +2.5 lp. The scale part combines with T's dev rms 3.40 as
√(3.40² + 1.5²) → about +1.8, plus a shape term under +1.
- Marginal ≈ 0.13–0.22 lp/M. That is cheaper than PS-LoRA removal below about 205M (≥ 1 lp/M [D from Φ slopes]) and
  dearer than HYB's margin (≈ 0.05–0.1 lp/M) or B0's (≈ 0.02).

**Use.** Only in the size ladder below about 185M.

#### #5. Loops(1–6)

**Accounting [D, CONFIRMED].**
- Trunk F + n_s·S + Λ, with F = 77,876,224, S = 12,582,912, n_s = 7.
- Λ = 54,951,936 at 220,908,544. The loop's LoRA is 15,372,288, and 12,193,792 bytes are freed for pairs 7–18.

**Procedure.** NOVEL §2.1:
1. One W_s per matrix type for blocks 1–6.
2. Per-iteration LoRA Δ_u = trunc_r((W_u − W_s)S_u)S_u⁻¹.
3. W_s = [Σ(W_u − Δ_u)C'_u][ΣC'_u]⁻¹.
4. BCD: PS-split initialisation at the central pair, a first Jacobi sweep, 12 sweeps, refit at the plan ranks
   (warm-started; the verifier's fix).
5. The exact MCKP is joint with the pairs.

**Evidence [D].**
- Φ −32.9% in-sample / −34.2% held-out @221M.
- Iso-Φ at 209.6M alone (an upper bound: the fixed-W_s curves).
- 202.2M with B0; **179.96M** with HYB (extr) and B0.

**Prediction.**
- Alone @221M: +3.9 [2.9, 4.9].
- On top of #1+#2: +2.1 [1.1, 3.6], i.e. only −0.2 vs #1+#2.
- Smallest ≤ +7: 175.5M central with #1+#2 (total 202.7M, −38.8%).

**Uncertainty (beyond §1.0).**
- Blocks 1–2 local error roughly doubles (×13 the uniform-r101 level). These blocks have the longest propagation path.
- Error upstream of MoGe-2's first tap (after 0-based B5) rises 23–29%.
- About +7 pp trunk MACs.

#### #6 and #7. SEQ zero-byte refits

**W-SEQ-O3 (#6) procedure.** Block-streamed. Teacher and compressed paths advance together. Per block, the fc2 rows are
refit by ridge regression from the compressed-path kept hidden units a^c_K onto the target
W a^t + b + γ2⁻¹(y1^t − y1^c), with a static-solution prior and ε from the 35/13 split. Then apply the exact γ-rescale
reparametrisation (γ_c → γ_c·s_c; fc2 row c and b_c divided by s_c).

**W-SEQ-O3 (#6) evidence and prediction.**
- [M, SEQ / verified] Proxy rel_mean −13.04 [−14.06, −12.06] ln. It is robust to scene overlap and improves 48/48
  frames.
- Prediction −1.0 [−1.7, −0.5] on the W arm. It applies equally to W-L2.

**T fixes (#7).** −0.34 (tail, new-group value) and 0 to −0.2 (bias). Their effect on the B19–B23 CLS path is
unmeasured. Defer.

---------------------------------------------------------------------------------------------------------------------

## 2. What combines, and the combined prediction

**Composable without conflict.**
- **#1 (B0) composes with everything.** It is an untied block outside every tie, layout and loop.
- **#2 (HYB) composes with #5 (loops) by construction.** Loops act on blocks 1–6, where tie error is tiny; composition
  acts on the MLPs of pairs 7–18. They share one exact MCKP. The joint DP picks fc2 untied in every composed pair, as it
  does without loops.
- **#6 (SEQ-O3)** applies to any width-pruned block reached by drifted inputs. It does not apply to B0, which sees no
  drift. It could apply to HYB's private fc2 under tie drift; that is untested and the drift is 3–4× W's.
- **#3 (W-L2)** is a W-arm row. Its rule (never width-prune B22–B23) constrains #4 and any hybrid.

**Do not combine.**
- SEQ-O2 with anything.
- Width on B22–B23 with anything.
- SENS-B (dropped).

**Combined predictions [P; Φ values D].**

| plan | trunk | total vs MoGe-2 L | Φ_in | U lp vs L | paired vs T0 |
|---|---|---|---|---|---|
| C221 = HYB(extr) + B0, attention wf, B19–B23 exact | 220,908,032 | −25.0% | 0.2308 | +2.3 [1.3, 3.8] | −3.9 [−4.8, −2.3] |
| C221-meas (composition only where measured) + B0 | 220,907,008 | −25.0% | 0.2902 | +3.0 [1.9, 4.3] | −3.2 |
| C-iso = HYB(extr) + B0 at Φ ≤ 0.661 | ≈182.0M | −36.8% | 0.66 | ≈ +7 by construction | – |
| C-small = loops(1–6) + HYB(7–18) + B0 at Φ ≤ 0.661 | ≈175.5M | −38.8% | 0.66 | ≈ +7 by construction | – |
| C-small + B19–21 width | ≈164M | ≈ −42% | – | ≈ +9 (outside +7) | – |

**Honest summary.**
- At the cap, the algebra says the closed-form trunk can move from +6.2 to about +2–3 lp: the parity zone. The real
  metric might not follow, because of the unvalidated cross-structure link.
- At equal predicted quality, the same machinery says about 182M trunk (−37% total) with composition, or about 176M with
  loops added. Both are extrapolations of a currency never calibrated across structures.

---------------------------------------------------------------------------------------------------------------------

## 3. Registrable plan (amendment-ready text)

### Amendment 22 (draft; to be timestamped at registration): VOD-E023…E026, closed-form trunk improvements and size ladder (ALG-2). Registered before any of their data or code.

**Context.** Closed-form zero-shot trunks are the current deliverable. VOD-E017's tap-fidelity healing degraded both
arms (Amendment 21).

ALG-2 found these at train level (GT-free, train frames only; diagnostic):
- (i) Block 0 can be width-pruned to 512 at almost no scale-path cost (Δlog s rms 0.49 lp).
- (ii) W-ridge's scale-head error comes mostly from blocks 22–23 (rms 2.80 / 5.78 lp).
- (iii) In tied pairs, sharing fc1 while keeping fc2 private and pruning width lowers the pair-MLP error by 52–66% at
  ≤ the water-filled bytes (4 pairs).

All builds use train-role frames only: the E014 plan's 48 statistics frames, E018's fit/val split, and the E020
DINOv2-L in48/ho48 statistics. No GT and no dev_select frame enters any statistic, construction, allocation or gate.

**Shared rules for E023–E026.**
- **R1 (reads).** Every row is a zero-shot harness read on dev_select (frozen MoGe-2 neck and heads; U registered; K,
  Kc, δ1 and oracle descriptive). Rows are paired against in-run vitl/vitb controls of the same code identity. Pooled
  paired family-mean log ratio, 26-group bootstrap 10k, one-sided 95% (5th/95th percentile). Valid-frame counts are
  reported (104/104 expected).
- **R2 (no ranking on dev beyond registered hypotheses).**
  - A row is adopted only through the Use lines below.
  - When two rows qualify, the pre-specified primary is adopted, never the better point estimate.
  - Φ, tap fidelity, the P1d probe and the knock-in Δlog s are construction-time train quantities. None is read on
    dev_select. None ranks rows.
- **R3 (gates).** Each gate is evaluated on train frames before the experiment's first dev read.
  - Gates are cross-fitted: statistics from the stats frames, scoring on the fid frames or ho48. Group overlap is
    recorded.
  - A failed gate removes the row and is recorded. It never modifies the row.
- **R4 (identity).** Exact trunk counts are asserted at build (unique parameter storage = spec formula). code_identity is
  recorded, and the code is snapshotted before the first read.
- **R5 (claims).** dev_select has been read for E014–E022. Any parity or generalisation claim needs the confirmation
  cohort, read once for the single adopted candidate after E025.

**VOD-E023: free bytes and scale-path protection** (first; cheapest)

Rows:

| row | trunk | construction |
|---|---|---|
| T0 | 220,908,544 | T-ps+wf as E018 (F9 r101 i3split whitened, PS ε 1e-4, map VOD-E020_wf_ps), re-run under the new code identity |
| TB0 (primary for H23a) | 213,564,928 | T0 with block 0's MLP width-pruned to keep 512 by its OBS path, plus ridge/Schur fc2 compensation. ε from the E018 fit/val split. The E018 W-ridge block-0 arrays, or bit-identical recomputation. |
| TB0r (primary for H23b) | 220,907,008 (Λ 37,128,192) | TB0 with the rank map from `alloc waterfill --budget 37129728`, metric ps, ε 1e-4, E020 DINOv2-L in48 statistics, weights 1. Predicted Φ_in 0.4484. |
| WL2 | 221,015,320 | W-ridge (OBS-global + ridge, as E018) with eligible blocks 0..21 and blocks 22–23 kept at 4096; 40,680 units pruned, min keep 512 |
| controls | – | vitl, vitb, W-ridge (E018 plan re-evaluated) |

Gates (train):
- G23a: TB0's Δlog s rms vs T0 on the 24 train fid frames ≤ 1.0 lp.
- G23c: WL2's Δlog s rms vs the teacher on the same frames ≤ 4.0 lp (W-ridge: 8.12).

Hypotheses (U raw, paired, log-points):
- **H23a (non-inferiority).** lp(TB0) − lp(T0) ≤ +2.0 at the UB. Pred +0.3 [+0.1, +0.5].
  - Supported if UB ≤ +2.0. Refuted if LB > +2.0. Otherwise inconclusive.
- **H23b.** lp(TB0r) − lp(T0) < 0, UB < 0. Pred −1.5 [−2.2, −0.6]; P(pass) ≈ 0.4.
- **H23c.** lp(WL2) − lp(W-ridge) < 0, UB < 0. Pred −8 [−10, −5]; P ≈ 0.8.
- **H23d (descriptive).**
  - lp(WL2) − lp(T0);
  - Δlog s mean/sd/rms on dev (GT-free, teacher-relative);
  - oracle U, K, Kc;
  - trunk MACs per token.

Use:
- **H23a supported:** block 0 at keep 512 (ridge) is a standing component of every later tied candidate.
- **H23a refuted:** block 0 stays at full width. Record that the relative OBS currency mis-prices the first block.
- **H23a inconclusive:** block 0 stays at full width for E024. Its 7.34M may be re-tested only inside E024's HYB-iso row
  arithmetic, as a descriptive note.
- **H23b supported (and H23a not refuted):** TB0r replaces T0 as the zero-shot lead. It is the init for any
  output-level healing run registered after E022b, and the control for E024.
- **H23c supported:** blocks 22–23 are excluded from width pruning in every later W or hybrid row. WL2 replaces W-ridge
  as the width arm.
- **H23c refuted (LB > 0):** the train-level scale mechanism does not reach the dev metric. Record it, and remove the
  "protect the scale path" rule from the design.

**VOD-E024: composed pair MLP (HYB) at the cap and at iso-Φ** (after E023)

Construction, fixed before any E024 dev read:
- **Options.** For each F9 pair (5,6)…(17,18), a frontier of composed MLP options is computed on DINOv2-L E020 in48
  (fit) / ho48 (error):
  - κ ∈ {4096, 3584, 3072, 2560, 2048, 1536};
  - fc1 PS rank r1 ∈ {0, 10, 15, 25, 50, 75, 101, 150, 206, 250, 300, ≤ r*} ∪ untie;
  - fc2 PSc rank ∈ {0, 15, 50, 101, 150, 200, 300} on ridge targets (ε 0.1) ∪ untie;
  - joint OBS keep sets.

  Pairs (1,2) and (3,4) keep the standard fc1/fc2 items.
- **Allocation.** One exact MCKP over the attention items (E020 spectra) and the MLP groups, objective Φ. The B0 bytes
  are included as Use E023 decides.
- **Build.** Keep sets, ridge targets and PS fits recomputed on the MoGe-2 trunk statistics (E014 plan's 48 train
  frames; ε by the E018 fit/val split). That is allocation on DINOv2-L, construction on MoGe, as E020→E018.

Rows:

| row | trunk | construction |
|---|---|---|
| HYB221 (primary) | ≤ 220,908,544 (predicted 220,908,032 with B0) | the MCKP at the cap |
| HYBiso | predicted 183,000,000 with B0 (Φ 0.661 at 182.04M), 190,000,000 without | the smallest trunk on a 1,000,000 grid with MCKP Φ_in ≤ 0.661, fixed by the train DP |
| controls | – | E023's adopted T row (TB0r, else T0), T0 if different, vitl, vitb |

Gate G24 (train, non-circular):
- Block-local held-out check: cached MoGe block inputs of 8 train fid frames, actual GELU and fc2.
- The built composed MLP's output error is ≤ 0.70 × the wf construction's for ≥ 5 of the 7 composed pairs.

Hypotheses:
- **H24a.** lp(HYB221) − lp(control) < 0, UB < 0.
  - Pred −2.4 vs TB0r [−4.2, −0.4] or −3.9 vs T0 [−4.8, −2.3]; P ≈ 0.5.
- **H24b (iso non-inferiority).** lp(HYBiso) − lp(T0) ≤ +4.88 (= ln 1.05) at the UB. Pred point +0.8 [−2, +5].
  - Power is low: P(pass) ≈ 0.35–0.45. Inconclusive is the modal outcome and is reported as such.
- **H24c (descriptive).**
  - Φ_in and Φ_ho of every row on DINOv2-L and on MoGe statistics. These are the first calibration points of Φ across a
    structural change.
  - Oracle; Δlog s; K/Kc; MACs.

Use:
- **H24a supported:** HYB221 is the lead zero-shot trunk and the healing/GPU S0 init. The §1.0 link is refitted with
  the new point (descriptive).
- **H24b supported:** the GPU size target moves to HYBiso's trunk.
- **H24b inconclusive with point ≤ +2:** register one confirmation-cohort read of HYBiso, not a dev re-read.
- **H24a refuted (LB > 0), or point ≥ 0 with G24 passed:** Φ is retired as a cross-structure design currency. E025 is
  not run. The iso-budget predictions of §1 are void.

**VOD-E025: loops on blocks 1–6** (only if H24a or H24b is supported)

Rows:
- **L6** (primary): loop(1–6) BCD (PS initialisation at the central pair, Jacobi first sweep, 12 sweeps, warm-started
  refit at the plan ranks) + pairs 7–18 as adopted in E024 + B0 per E023. Joint MCKP at ≤ 220,908,544.
- **L6iso:** the smallest 1M-grid trunk with Φ_in ≤ 0.661. Predicted 176,000,000 (Φ 0.661 at 175.51M).
- **Controls:** E024's adopted row, vitl, vitb.

Gate G25: Φ_ho on MoGe statistics ≤ 0.85 × E024 adopted row's Φ_ho, *and* blocks 1–2 held-out local error ≤ 3× their
F9 values.

Hypotheses:
- **H25a.** lp(L6) − lp(E024 row) < 0, UB < 0. Pred −0.2 [−1.5, +1.5]; P ≈ 0.15. This is low prior and is registered
  as such.
- **H25b.** lp(L6iso) − lp(T0) ≤ +4.88 at the UB.

Use:
- H25b supported → L6iso is the size-ladder candidate for the GPU plan.
- Otherwise loops stay a local-objective result only.

**VOD-E026 (optional, low priority): W-SEQ-O3 on the adopted width arm**

- Run only if the W arm stays in the GPU plan.
- Zero bytes. γ-rescaled before build.
- **H26.** lp(W+SEQ3) − lp(W) < 0, UB < 0. Pred −1.0 [−1.7, −0.5].
- Use: it becomes the width-arm init if supported.

**Order and cost** (one MPS job at a time; after E021 R1 and E022a/b; Mac M5, 34 GB):
- **E023:** ≈ 25–40 MPS-min. B0 needs no new statistics if it reuses the E018 arrays. WL2 needs a plan of about 6–8
  min. Then 4 rows + 3 controls at about 1.5–3.5 min each.
- **E024:** ≈ 2 h wall. DINOv2-L frontiers for 7 pairs at about 7 min each on 2 CPU threads (B13–14 took 3.1 min
  measured). MoGe fc2-input moments for B1..B18, about 2.4 GB fp32 in scratch (ledger; delete after the build). 2 rows
  + controls.
- **E025:** ≈ 1.5 h.
- Storage stays far below the 30 GB cap (scratch is now about 13 GB).

---------------------------------------------------------------------------------------------------------------------

## 4. Builder briefs (main agent; nothing here edits code)

### `harness.py`

**For E023:**
- `eval --tied … --tied-width-plan <plan dir> --tied-width-blocks 0`
  - Splice `compressed_blocks` output for the listed blocks into the tied build.
  - Assert trunk = `expected_tied_vitl(spec)` − Σ_k (4096 − keep_k)·2049.
  - Record the block-0 comp digest.
- `plan --blocks 0-21`: pass-through to widthprune's existing `--blocks` eligibility.
- `analyze --h23` with verdicts for the H23a non-inferiority margin (+2.0) and H23b/H23c (UB < 0). Follow the
  `hypotheses_h18` pattern.

**For E024:** `--tied-mlp-plan composed.json`, with per pair: κ, keep indices digest, r1, fc2 mode, ε. Add `analyze
--h24`.

**For E025:** `--tied-layout L6` (loop groups) and `analyze --h25`.

**All rows:** write `phi_in` / `phi_ho` and MACs per token into harness_row.json.

### `tying.py`

**E024:**
- A `ComposedMLP` application. Its parts:
  - shared pruned fc1 rows (κ×d);
  - per-application fc1 bias (κ);
  - optional fc1 LoRA (2r split, `application_ranks`);
  - fc2 either private per application (d×κ + d) or shared + LoRA, with a private refit bias.
- `TieSpec.mlp_plan` per pair.
- `spec_trunk_params` gets the N_pair formula of §1.2 #2, checked against unique-storage counting.
- Reuse `ps_tie` for the fc1 rows (uncentred, ε 1e-4) and the psc path for tied fc2 on Σ_KK metrics.

**E025:**
- `TieSpec.groups` (K ≥ 2 consecutive blocks) with one `SharedWeights` per group and per-iteration LoRA and rank map.
- `loop_tie` BCD (from `alg2/s3_loops.py`). The warm-started refit must use the previous W_s.
- Chain I3 alignment (`compute_alignment` applied block-to-previous-aligned-block).

### `widthprune.py`

- `obs_path_joint(Ws, covs, n_steps, damp)`: lockstep OBS for one aligned pair. Port of `alg2/hyb_pair.joint_obs`.
- `ridge_targets_pair(...)`: reuses `ridge_solve` per application.
- E026: `seq_refit` (block-streamed O3, static prior, ε on the 35/13 split) plus `gamma_rescale` (exact).

### `alloc.py`

- `composed_mlp_options(stats, pair, grids) → [(cost, ρ, choice)]`, porting `hyb_pair` and `hyb_pair_q`.
- Group items with negative-cost shifting inside `waterfill_solve`, as in `alg2/synth/joint_mckp.py`. The Λ-cost is the
  group cost − 8,398,848.
- `--iso-phi <target>`: the smallest budget on a grid with Φ ≤ target.
- Loop-group items with per-iteration curves.

### Tests

Extend `tests/test_tying.py`, `test_widthprune.py`, `test_alloc.py` and `test_harness.py`:

1. **Exact counts:**
   - TB0 213,564,928;
   - TB0r 220,907,008;
   - WL2 221,015,320;
   - HYB rows equal to spec and ≤ cap;
   - L6 equal to F + 7S + Λ.
2. **Function preservation:**
   - κ = 4096 with both matrices untied is exactly the teacher application;
   - B0 at keep 4096 is exact;
   - a loop with K = 2 is the PS pair;
   - γ-rescale leaves outputs unchanged.
3. **Closed forms:**
   - the Theorem-1 Pythagoras identity, and the closed form equal to the numeric optimum on a random instance;
   - interlacing (row pruning never raises the PS tail);
   - BCD monotone, with the K = 2 PS fixed point (first sweep Jacobi);
   - MCKP with shifted negative costs equal to brute force on a toy.
4. **Teacher null:** compression off gives bit-identical outputs for every new builder.
5. **Firewall:** the statistics and gate frames are role train. dev_select ids are never opened by build or gate code.
6. **Reproduction:** the E020 map at Λ 29,786,112, and E018's T-ps+wf and W-ridge rows, bit-identical under the new
   code.

---------------------------------------------------------------------------------------------------------------------

## 5. What would falsify the line

| ID | Observation | What it would falsify |
|---|---|---|
| F1 | H23a refuted (TB0 − T0 LB > +2 lp) | "The first block is free": relative OBS/drift currencies mis-price early blocks for the real metric. |
| F2 | H23c point ≥ 0 | The scale-path mechanism measured on train (B22–B23 carry the CLS/scale damage) does not govern dev raw AbsRel. The "protect the scale path" rule is dropped. |
| F3 | G24 fails (held-out block-local ratio > 0.70 in ≥ 3 pairs) | The composed-MLP closed form (K-FAC fc1 transfer, OBS keep sets) as a construction. |
| F4 | H24a with point ≥ 0 after G24 passes | **Φ as a cross-structure design currency.** Every iso-budget number in §1–§2 is void. Structural search by local objectives stops; output-level objectives (E022b-type) take over. |
| F5 | H24b with LB > +4.88 | The bytes-at-iso predictions. The smallest supported size stays about 211–221M. |
| F6 | E023 and E024 both fail to beat T0 (all UB ≥ 0, no iso pass) | The closed-form line has plateaued at T-ps+wf (+6.18 lp at 220.9M). Parity then needs training (E022b output-level healing or GPU distillation), not better closed forms. |

---------------------------------------------------------------------------------------------------------------------

## 6. For the owner, in plain language

Our best compressed model today (27% smaller trunk, 25% smaller overall) makes depth errors about 6% larger than the
original MoGe-2 ViT-L. That is still a little better than the smaller ViT-B. Training it further on the Mac made it worse,
so the formula-built version is what we have.

This round found three things.
1. The very first layer's feed-forward part can be cut to an eighth of its size almost for free. That frees 7.3 million
   parameters.
2. The width-pruned model's main problem is that it damages the last two layers, which feed the model's sense of
   absolute scale. Leaving those two layers alone should fix most of that.
3. In each pair of neighbouring layers that we merge, the input half of the feed-forward block can be shared, but the
   output half should stay separate and be made narrower instead. On our measurements this halves the error of those
   blocks at no extra size. We checked it on a fourth layer pair it had never seen, and it held.

On paper, combining these would bring the 25%-smaller model to within about 2–3% of the original's error. Or it could
make the model about 37% smaller at today's accuracy. Those are predictions from a yardstick we have not yet checked
across different model shapes.

So the plan is three cheap tests:
- the free first-layer cut and the scale-layer protection first (under an hour of machine time);
- then the shared-input, separate-output layers;
- then, only if those work, the more complex "reuse the first six layers" idea.

Every result is compared against the current best on the same images. No ground truth or test images are used to build
anything. Any claim of parity waits for the separate confirmation set.

---------------------------------------------------------------------------------------------------------------------

## Appendix: files (all under `/private/tmp/claude-502/s/825626827942/scratchpad/alg2/`)

**Synthesis checks (new):**

| File | What it holds |
|---|---|
| `synth/iso_budget.py`, `.json` | Φ*(trunk) for F9 / loop(1-4)R / loop(1-6)R |
| `synth/joint_mckp.py`, `.json` | Joint MCKP with composed groups; coarse grid, no B0 |
| `synth/joint_mckp2.py`, `joint_mckp2_b0_0.json`, `joint_mckp2_b0_7343616.json` | Fine grid, without / with B0 |
| `synth/tb0r_map.py`, `.json` | TB0r rank map; E020 reproduction check true |
| `synth/hyb/` | HYB scripts copied; pair 13-14 fc2 / fc1 / frontier outputs; peak RSS 2.77 GB |
| `synth/late_knockin.py`, `.json`, `.log` | Per-block knock-in; peak RSS 2.35 GB |
| `synth/late_knockin_b.py`, `.json`, `.log` | Block sets and B0 + tail; tap-4 error; peak RSS 2.93 GB |

**Line documents:** `*_derive.md` and `*_verify.md`, with their scripts in `alg2/`, `verify/`, `seq/`, `seqv/`,
`small/`, `small_verify/`, `sensv/` and `nverify/`.
