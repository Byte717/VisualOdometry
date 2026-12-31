# NEXT — scene size

Run the size-only AbsRel swap first. Test a spatial readout for gains beyond the lean. `s` is the valid-pixel median log depth ratio.

## Cause, ranked
1. **Learned size prior on ambiguous views.** Old ARKit close-ups (<1 m) leaned +.27 in log size vs −.01 farther out;
   adding rooms cut the plain model's ARKit lean from +.069 to +.015. Check train vs dev signed size by true depth bin
   and source. Current ARKit means are +.035/+.089/+.060; per-photo signed errors correlate .85 with the copy's.
   Symmetric log loss doesn't favor a positive sign; AbsRel amplifies it: +r costs exp(r) times −r.
2. **Seed-dependent scale and focal trade-off.** Guessed-depth loss sees `a+log(fhat_x/W)` (a is scene mean); ×5
   shape and log edges see neither. Init, photo and blur draws can move the two offsets against weaker true-K and camera terms.
   Raw seeds 0–2 are .198/.223/.205 guessed, .187/.203/.196 with true K, and .189/.200/.194 after dev-only mean-lean
   removal. Shape barely moves. Compare last/EMA and 6k/7k/8k probes on new controls: jitter vs persistent seed offsets.
3. **Residual camera shortcut and label tails.** Portrait recrops taught blur→long focal; blur training cut the measured
   size response to +.004. Rescore `s_K` and `b=log(fhat_x/ftrue_x)` (CSV size is absolute); `s_U=s_K+b` before clipping.
   Seed deltas in `s_K` implicate the field, deltas in `b` the camera. The washer costs 5.23/5.22 in s0/s1: keep it scored.

## Fixes, best first
1. **Size-only AbsRel.** In `variants_moge.py`, register a `Detail12Moge5Blur` subclass with `relative=True`. In `parts`,
   `a=mean_HW(field)`, `u=detach(logZ_U)+(a-detach(a))` (broadcast); add masked per-photo mean `A(u)-robust(u-log(z))`,
   where `A(u)=|exp(clamp(u,-9,9))/z-1|`. Overestimates get larger size gradients; direct focal/shape/true-K gradients stay.
   Zero weights, ~70 GPU min per 8k seed with EMA/scoring. Control: unchanged blur seeds 0–2. Pass at ≥5% lower macro raw
   with both sets better, mean `|s|` no worse, and ≤2% degradation in shape on either set or raw on ARKit ≥1 m.
   **Offer to copy:** `moge_s.py:MoGeS.loss`: for multiplier `m`, use `u=log(m)+detach(logZ_fit_at_m=1)` from
   `variants_loss.py:ReferenceFit._readout` before striding. Replace the scale term by `.1*(mean_valid A(u)+.5*old log-MSE)`
   per photo; leave point losses alone. Zero weights, ~145 min/seed with EMA/both readouts. Same gate vs copy seeds 0–2.
2. **Spatial size readout.** In `candidates.py:DetailDepth.forward`, opt in on a new blur variant: adaptive-average-pool
   `maps[:, -384:]` to 2×2, flatten, then `LayerNorm(1536) → Linear(1536,64) → SiLU → Linear(64,1)`. Add to `field` after
   `_canonical` (broadcast over pixels); zero the last layer and fork RNG for init. Layout cues can distinguish near views
   that look alike under global pooling. Loss stays the same. +101,505 weights (~23.04M total), ~70 min/seed; same control.
   Pass if macro mean `|s|` and mean `|s−median(s)|` (center per set/seed) both fall ≥5%, size improves on each seed,
   and neither set's raw or shape worsens >2%. Architecture-specific; keep the copy's own size features.
3. **EMA readout.** Use existing `train.py:average_in` / `--ema-run`, decay `min(.999,(1+t)/(10+t))`, on both models.
   Suppresses late scale jitter; +0 inference weights, one shadow in training, ~5–10 min ours / ~10–20 copy included above.
   Control: last weights from the same run. Adopt for both only if each model's mean raw and size are no higher, shape ≤2% worse.

Rank candidates on last weights. Match photos/crops/zoom; blur draws are paired within architecture.
Report seed deltas and 95% intervals on raw, shape and size, resampling paired rooms/scenes jointly across seeds.
Claim gains with three paired seeds and the target interval below zero. Keep the registered copy verdict/readout rule;
report both fixed readouts too. Dev only selects; NYU/iBims/DIODE are diagnostic and confirmation stays sealed.

## GPU queue (Dec 29 15:45 → Dec 30 15:45)
- By 17:15: finish in-flight copy seed 2 (~16:55), its fits and the original verdict; use the rescore for signed diagnostics.
- 17:15–20:45: #1 ours seeds 0–2. 20:45–00:15: #2 ours seeds 0–2. All new runs keep `--ema-run`.
- 00:15–07:30: copy #1 seeds 0–2 if #1 passes; otherwise advance the remaining queue.
- 07:30–11:00: if both pass, run combined #1+#2 on seeds 0–2; require both gates and lower raw than #2, lower centered size than #1.
- By 15:45: baseline EMA controls ours 3, copy 3, ours 4 (~285 min); move ours 4 back if runs overrun. Drop today's
  unconditional 16k pair and keep the old recurrent study paused. Use unused slots for rescores and queue slippage.

**Wouldn't help:** Dropping focal multiplication again: `detail12_metric` still moved size +.064 under blur and failed the shape gate.
