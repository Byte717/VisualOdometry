# X31: what the two reviews found and what changed (before the freeze)
Two fresh reviewers (lens "method" and lens "code"), each followed by an adversarial verifier. The workflow ran 2026-12-25, 00:15-00:42 EST. The reviewers worked on made-up data only, with no iLab and no benchmark data. The review was launched before the team lead's new token rule (one reviewer by default). Verdicts are the verifiers'.

| # | Finding | Verifier | Change |
|---|---|---|---|
| M-F1 | Range turned into axis depth with the makers' lens reads MISCODED (side −1.09, tilt −.88, pooled about −1.08), not the −1.27 / −1.03 I had written; the mark would name the wrong mechanism | confirmed (simulated on X15's 607 pairs: −1.096 / −.885) | Numbers corrected. Mechanism rule by kind (RULES §3), declared as an addition to the spec. The makers'-lens plant added to the gate (§5); exact cases must show no signature |
| M-F2, C-F2 | The gate plus the real run exceeds .5 CPU h; only the plane rows had a guard | confirmed (C), unclear on unit costs (M) | Timed on iLab with photos only (§0). Budget raised to ≤ 1.0 CPU h on the lead's yes. Guard: stop before the real truth if the gate alone uses > 15 min; plane rows only under 45 min |
| M-F3, C-F1 | Config keys such as segmentation or normal would crash the made-up runs | confirmed (reproduced locally) | Only depth_unit, drop_max_depth and has_sharp_boundary are passed. The cluster's DIODE entry is recorded in §0 (it has no such key; harmless anyway) |
| M-F4 | Blaming "the loader" when the marks differ is wrong: on DIODE the loader is an identity (≤ 3e-5) | confirmed | Fault rule by per-pair agreement (§3) |
| M-F5, C-F3 | The copies and × .9 cannot fail except by code faults | confirmed | §4 says what each control can catch: copies are mechanics checks; the gate's makers' plant is the control with teeth. A depth-vs-photo shift is a stated limit (6 px gives −.025, 25 px gives −.099 in a reviewer's test) |
| M-F6 | The pooled median gives scene 00022 39% of the weight; the spec could mean the median of scene medians | confirmed, minor | Reading declared; the median of scene medians is printed, no vote |
| M-F7 | No rule if the DIODE plane row disagrees; the loader's plane row is biased for γ ≠ 0 when the axis is off-centre | confirmed | Plane rows marked from the raw reader; validation rule (§6); nothing goes to X28 unless validated |
| M-F8, C-F4 | Memory about 10 GB on a shared host | C-F4 refuted (80 GB per user), M-F8 confirmed as minor | float32 maps; the photo is kept only for the original read |
| C-F5 | Made-up files left behind on an early exit; turn exit codes not logged | confirmed | trap on EXIT; exit codes logged |

Not changed: the marks, the drop thresholds, the per-pair estimator and the copy control itself. These are fixed by the spec, and the reviewers found the derivation right. One reviewer suggested a printed makers'-lens copy control on the real data. It is covered by the gate plant and by the by-kind rule, so it was not added.
