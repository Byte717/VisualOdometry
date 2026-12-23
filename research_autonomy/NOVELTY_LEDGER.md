# Novelty ledger
Search results are read from summaries, not full papers, unless marked. "Not found" is not proof of absence.

| Claim | Status 2026-12-22 | Closest work |
|---|---|---|
| Averaging several metric depth models lowers scale error | Known technique | Ensembling; Distill Any Depth (arXiv 2502.19204) prefers selection over averaging, for relative depth |
| "Independent lineage" is what matters | Dropped by our own test (R2.A) | |
| Putting an SfM video on metric scale with a monocular metric model | **Published** | ORBIT++ (2608.22039): median ratio of Depth Pro to SfM depth; ViPE (NVIDIA): intrinsics, poses and near-metric depth for about 100K videos |
| One metric scale per scene as training label | Published in parts | StableDepth (ICCV 2025), AerialMetric (2606.29716), "Honey, I Shrunk the Arc de Triomphe!" (2606.02379), MetricScenes |
| Separate scale backbone, geometry frozen | Published | MAGE (2612.17342) |
| A single-image student trained without metric truth beats the *full ensemble* of its own teachers on unseen families, because cross-view size and measured focal add information | Not found | Would need: Gate 1, Gate 2, and the student test. ViPE-style labels are the nearest baseline and would have to be a control |

## Round 3 scouting, 2026-12-23 (eight agents; each report rechecked by a second one)
| Claim | Status | Closest work |
|---|---|---|
| Insert an object with a generative model and use it as a ruler | **Published** | Metric from Human (NeurIPS 2024): people painted with Stable Diffusion v2, 32 per image. arXiv 2609.37732 (Sep 2026): painted tiles are "unreliable" as a ruler, painted people are 2.2 to 3.8 times off at 85 mm |
| Editors insert objects at the right size | Mostly false | GenScale 2609.00525; ReFOCUS 2612.33982: about 6 times the expected area for one model, given a box hint |
| Metric size error of non-human inserted objects on real photos with true depth | Not found | narrow gap |
| Votes of a vision-language model on which *photo* is farther, turned into metric scale | Not found in two searches | ContextDepth 2612.15290 (depth-model errors on retrieved references); 2610.17976 warns that such models follow apparent size and height |
| Object-size priors from a language model | **Published** | UniMetric 2610.16945, MAGE 2612.17342. UniMetric pools many frames and drops sharply with one object |
| Low learning rate near 1e-6 for the encoder | Three independent recipes | MAGE 1.12e-6, WildMoGe 1e-6, FoundationGeo 1e-6. Block D used 1e-5 |

MAGE's lead over the best public model is about 8.5% on six shared sets (derived by the checker), not the 24% in its abstract, which leaves out MetricAnything and FoundationGeo.
