# GPU sweep: six ideas, one table (written 2026-12-23, before any judge-half score)
Data: `code/sweep.py`, 400 exposed images, five models, up to 24 presentations per image. Kill rules are in `../README.md` and with each idea. Below is only what those rules leave open. Tuning uses the dev half. The judge half is scored once per idea.

- **Error of a changed prediction:** e_new = e_base + dl, where dl is the median log ratio to the base prediction on shared pixels. Truth enters only through e_base.
- **Ensemble:** mean over the four members of e and dl. This replaces the median of the averaged map by the average of medians.
- **Families for decisions:** ETH3D (indoor and outdoor), ARKit, Argoverse. Averages over families use lib.compare.
- **shared-bias-3:** spread = sd of dl over the 8 pipeline variants, median over images. Average = mean dl over the 8. Decided on the ensemble; single models reported.
- **error-model-5:** d = dl(tok2400) - dl(tok600), error at tok2400. "Scene-averaged correlation" is read as the correlation between scene means, scene bootstrap. k is fitted on the other families' dev scenes. Survives only if MoGe-2 and MetricAnything, the two named models, both pass.
- **test-time-3:** V = ln slope(keep_top) - ln slope(keep_bottom), H likewise left and right, true focal given, e with true focal. b and the means are fitted on the other family's dev scenes. Survives only if MoGe-2 and UniDepthV2, the two named models, both pass.
- **driver-9:** a central zoom does not change true depth, so the scale should not move. Take the neighbouring pair among 1, 1.25, 1.5, 2 with the smallest change in dl and use its mean dl. Control: plain mean over the four zooms. Nothing is fitted. Decided on the ensemble.
- **driver-10:** mean dl over base, four 5% cuts and the flip. Nothing is fitted. Decided on the ensemble.
- **driver-12:** instability u = sd of dl over all no-focal variants. Weights 1/(u^2 + t^2), t chosen on dev. The rank correlation is taken between u and |e| over images inside a family, averaged over members and families.
