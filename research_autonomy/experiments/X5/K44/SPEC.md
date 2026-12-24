# K44 and X5.2: take the lens error out of the training target
Written by the lead 2026-12-23 12:17 EST from the driver's message, before any number of K44 was computed. **`AMENDMENT_1.md` rules over this text.** The line "Fail closes ..." below is deleted. Idea 59 of the track.

**Claim to test.** C1's target e was made with MoGe-2 guessing the focal (`train_c1.py targets`: `infer()` without `fov_x`; checked by the lead). So the target mixes lens error and size error, and C1's branch may have learned to repair the lens. Known already, exposed photos, after the fact: with the TRUE focal, C1's correction makes |size error| worse on ZEDD (.254 to .291), RELLIS-3D (.479 to .488) and FIORD (.063 to .084).

**K44, gate, CPU.** Dev half of the seven sets. e_K = median ln(depth / truth) of MoGe-2 with the true focal (stored arm, regime K). a = C1's saved correction, e_new - e_old, mean over seeds, from `results/r4_C1/runs/*/panel`. Compare macro |e_K + a| with macro |e_K|.
- **GO:** macro |e_K + a| is not lower than |e_K|.
- **STOP:** it is at least 3% lower; then C1 learned size and the reason is wrong.
- **Between:** go, and say so.
- Report only: MoGe-2's mean error with the true focal per set; the same comparison after taking each set's mean out of a.

**X5.2, prototype, against S0.** Same photos, views, view list and JPEGs; only e is recomputed with `fov_x` = the view's true field of view; the drop rule is not applied again. Early stopping on stop sites against the same true-focal targets. Everything else as S0 (configuration (b), length by D34, seeds 0 and 1).
- **Scoring,** dev half, no true focal used by any model: MoGe-2's map solved with the ensemble's focal, times the new S.
- **Pass:** mark P2s against the best of six: MoGe-2, C1 and S0, each with its own focal and with the ensemble's focal.
- **Fail closes** every GPU idea that retrains on the same seven families: X1.11, X3.3, X3.12, X3.13, X2.8, X2.9.
- Report only: all models with the true focal; the fifth-member gain, plain and with set averages made equal to the ensemble's.
