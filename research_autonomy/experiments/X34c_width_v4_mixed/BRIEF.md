# X34c brief (from the team lead, 2026-12-25; verbatim)

**Standby (after X34b's result, 013103c):**

"X34b is accepted as KILL (013103c) … **Standby, not a go:** if X32b shows that recipe v3 does no harm (zero-init residuals plus norms, K+U loss, the 50-step gate), I may ask you for **X34c**: W-F plus recipe v3 on a mixed calibration pool, judged on X34b's six-set held-out with X34b's mark, ViT-B beside it. Don't draft it yet. Stop for now, no pings. No reply needed."

**Go (after the X32b addendum, 509f189):**

"Team lead: **go for X34c.** The F-diagnosis (X32b addendum, freeze f51c811, result 509f189) picked **v4: train only the small tensors** (norms, biases, LayerScales) at 3e-5. On the full model it does no harm (probe .000021 after 50 steps).
- **X34c:** W-F (X34's frozen mask with mean compensation) plus v4, trained on a MIXED calibration pool (indoor and outdoor dev photos, disjoint from X34b's held-out places). Same step count as the shared recipe; the loss on both K and U heads, as in v3/v4.
- **Gates:** the F control (the full model under v4 must stay ≤ 1e-3 on the probe) and each arm's own 50-step do-no-harm gate.
- **Mark:** X34b's exactly (six-set held-out, mean of per-set AbsRel_K ratios, ≤ 1.05 with upper end ≤ 1.10, no set above 1.20), with ViT-B and untrained W-F beside it.
- **Caps:** ≤ 1.0 GPU h, rules first, one reviewer, blind recount of the mark, perl scrub plus the stricter git grep.

Send the freeze hash. No other reply needed."
