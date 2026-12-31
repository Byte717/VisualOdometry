# Checkpoint 3 decision

**Keep the 22.9M Detail12 and test its metric-size prior.** The pooled scene head appears to pull close
ARKit views toward typical room distances: `moge5` is +.273 log-size below 1 m vs +.145 for the native
copy on the same photos, but −.012 on farther ARKit and −.041 on Hypersim. The 5× shape terms barely
moved the close-up bias (+.281 → +.273). Larger rendered rooms and ambiguous crop zoom can reinforce
that prior. In `analysis/detail12_moge5__long.csv`, 72/91 close views have |log focal error| <.10,
and all 91 are below .20; even removing the focal error leaves >+.15 mean log-size bias.

1. **Frozen focal check (≈4 min, no training).** On old seed-0 `detail12_moge5` dev, use the same
   RGB forward and predicted field for both arms. In the scorer only, replace predicted `fx` with
   labelled `fx` in `exp(clamp(field + log(fx/W), −9, 9))`; control is the unchanged unknown-camera
   prediction. Measure signed size and raw AbsRel on the same <1 m ARKit images and check the other
   strata. Make camera the priority and skip #2 only if the swap removes ≥.064 log bias toward zero
   **and** ≥.018 raw on close-ups (half the native-copy gaps). This is a diagnostic score only.
2. **Near-weight pilot (≈20 min total).** Fork old `detail12_moge5` seed 0 into two 1k-step runs
   with fresh AdamW (fixed LRs 1e-6 encoder / 2e-5 rest), same step-8000-onward batches, 6:2 mix and zoom.
   In treatment only, multiply each real image's metric and calibrated terms before the image mean
   by `3/(1+2p)` below 1 m and `1/(1+2p)` otherwise; `p` is the close fraction of the ARKit train pool.
   Use unaugmented valid-depth medians (0.1–20 m); control weights are all 1. Keep all other terms.
   Buy a fresh 8k near-weight run only if close bias moves ≥.06 toward zero, close raw drops ≥.02
   with scene-paired 95% upper bound <0, mean dev raw falls, farther ARKit and Hypersim raw each
   worsen ≤2% relative, and there are no new failures. All predictions use RGB only.

## Single-GPU queue after `detail12_all`

- Run #1 then #2 as gated above. Use **all** for fresh runs only if `detail12_all` improves mean dev
  raw over old `detail12` and neither split worsens >2% relative; otherwise use the existing old-pool controls.
- On all: move `moge_s_all` (118 min, seed 0) → `reference_fit_all` (2 min, same weights) ahead of
  `detail12_moge5_all` (60 min, seed 0). On old: skip these three; their old seed-0 results exist.
  Then add `detail12_moge5_near` (≈60 min, seed 0) on the chosen pool only if #2 passes.
- Drop `detail12_moge5_split` now: it changes the loss decomposition without testing close-up
  weighting. Remove unconditional `detail12_all16k`. Old `moge5` earns the matched-pool screen,
  but its raw CI vs the best-readout copy (−.007 to +.022) does not establish a match.
- Rank by mean unknown-camera raw on the two dev splits; report each split's raw/shape/size and
  scene-paired 95% intervals. Use the copy's lower-raw dev readout on the same pool and step budget.
  Repeat the leading recipe and its direct control (plain for MoGe terms, unweighted for near) at seed 1;
  repeat the copy at seed 1 for parity. Buy one fresh 16k seed-0 pilot if 8k matches on screen, replicates ≥5% mean raw gain
  with both splits better, or gains ≥8% shape on both with mean raw no worse.
- If 16k gains ≥5% raw with both splits better vs its 8k arm or screens as a match vs the 8k copy,
  run the 16k copy at seed 0; run both seed-1 arms only if this equal-budget screen passes.
  Fund full scale only with seed-0/1 support and dev's paired raw upper bound <0 (beat) or <+.011 (match).
  Freeze the comparison; the 40 ARKit rooms and 20 Hypersim scenes can only veto the dev verdict.

**Least sure:** whether the scale prior mainly reflects too little close-up supervision or genuinely ambiguous RGB cues.
