# E033 — Diagnose failed likelihood and regional-scale transfers

Replay the verified E020 and E030 MPS checkpoints on the CPU. Do not fit weights or use natural-image, confirmation or final inputs.

1. E020: use the same 24 scenes, rays and true mixture weights in each evaluation panel. For both trained probabilistic arms, evaluate joint and independent products **on the same fitted centres and weights**. Record the predicted cross-object covariance if a latent choice is shared, the two rendered worlds' conditional covariance, and the rate of learned object-pair centre gaps with opposite signs. Compare to the label-defined oracle using the same Laplace width, measured in nats per ray. The oracle locates correctly representable structure and is never used as a prediction.
2. E030: use the frozen `corner_gauge` panel. Simulate a +.10 shift in the blue marker channel. This corresponds to +.1328125 in log gauge in the image generator. Report average log-depth response divided by this true intervention near and far from the marker, together with absolute shape drift after subtracting the mean log response. Replay all three arms and seeds on the same RGB pairs. No input depth map or loss is used.

The first marker check required every marker pixel to exceed green `.88`; Gaussian noise moved at least one below that threshold and the replay stopped. Locate the exact 3×4 marker by taking the brightest mean green across the renderer's four fixed corner windows, requiring the window mean above `.88` and no clipping. This corrects pixel enrollment without dropping or substituting scenes. Retain the v1 E020 output and verify that the successful rerun reproduces it.

Use these results to distinguish wrong learned coherence from a likelihood implementation defect, and a missing response to distant metric evidence from failures of the numerical graph solver. Both replays are causal or likelihood diagnostics on procedural images, not transfer screens.
