# X13, plan "cheap": one frozen network, a small trained head, teachers' answers stored once
Status, 2026-12-23: a plan. Nothing trained, run, downloaded or accepted. It needs the owner's yes, uses only GPUs the main test does not need, and does not depend on that test's result.

**In short.** Take the best single teacher, freeze it, and train a head of 0.6 million weights that moves its size and lens toward the average of all four. First test 1.37 GPU hours, everything 5.75 (cap 7). I expect it to fail: about 5 in 100 pass the first test, about 2 in 100 pass the end mark. Its use is a cheap answer before anyone pays for a large training run.

**Words.** Size error = |ln(predicted / true depth)|, middle value of a photo; places equal, then sets equal; no camera given. Correction c = ln(ensemble) - ln(student's start), middle value of a photo. Explained share = 1 - (squared copying error) / (squared error of one constant); 0 = no better than a constant, 1 = perfect copy.

## What stored numbers say (size error on seven exposed sets, 4,325 photos, 372 places)
| All four | MetricAnything | UniK3D | FoundationGeo | UniDepthV2 | MoGe-2 L | MoGe-2 B / S (K42) |
|---:|---:|---:|---:|---:|---:|---:|
| .099 | .112 | .124 | .125 | .158 | .141 | .158 / .182 |

Summed for this plan from stored errors per photo (`results/r4_C1/dimed_ensemble.tgz`, `results/r4_C1/runs/b0/panel`), places and weights as in `code/c1_score.py`, locked ETH3D scenes left out. No model was run.
- **Start = MetricAnything, not MoGe-2.** From MoGe-2 L a student must explain about 70% of the correction only to equal MetricAnything, which exists and costs the same. Small MoGe-2 (B, S) starts even farther away.
- **The most there is to win:** 11.5% [4.5, 17.4] less size error than MetricAnything (the report's 12.4% weighs photos equally, not places). Half the correction explained gives 3%, three quarters 6% (if copying mistakes are unrelated to the truth). One constant alone gives 2% in hindsight.
- **A rival without training:** the plain average of MetricAnything and UniK3D has .100, 0.6% [-3.7, 5.0] worse than all four, at half the cost. Seen in hindsight among all 14 part-averages, so it needs its own check.

## The student
- **Network:** MetricAnything point map (ViT-L; its parent MoGe-2 L has 326 million weights), all frozen. One network instead of four: smaller than the ensemble, not small in itself.
- **Head (about 0.6 million weights, the design of K3):** reads the last layer as an 8 x 8 grid, one attention step, two outputs: size c and lens l. Output depth = MetricAnything's depth x exp(c); the point map is rebuilt with the new lens.
- **Licence:** its card says Apache 2.0, but it was tuned from MoGe-2 (now non-commercial), and UniDepthV2 and UniK3D are non-commercial. So: research use only, no release without the owner's decision (D9).

## Photos (their depth labels are not used for copying)
- **First test:** 2,445 photos, one per place, from C1's training and stop places (7 families, on the cluster). 1,258 of them already have stored teacher answers from K22; that disk may be wiped between semesters.
- **Main run:** 10,378 more: up to 2 more per place (4,890), Infinigen2 1 per room (4,000), OctoSense 3 per drive (1,053), ORAD-3D 3 per drive (435). All on disk; MIT, Apache 2.0 and BSD-3 for the new sets, C1's sets as before. Left out: GND, M3ED, PBR-Rooms (large downloads, few or similar places).

## What is copied, and the loss
**Copied:** size and lens; the point map follows from both. **Not copied:** the shape, because this head cannot sharpen it. That gives up the ensemble's better shape (aligned error .051 against .060 on ZEDD). Also not the spread between teachers: in our tests it said little about which photo is wrong, so every photo has equal weight.

**L = |c' - c| + 0.5 |l' - l|** (' = head; c and l from the stored answers; l = ln focal length, ensemble minus MetricAnything; it counts half because it changes only the point map, not the depth)
Example: teachers say 4.0, 4.4, 5.0, 5.6 m. Mean of the ln = 1.550 (4.71 m), MetricAnything 4.0 m, so c = .164. The head says c' = .10 (4.42 m), and l' = .05 where l = .08. L = .064 + .5 x .030 = **.079**.

**Training:** AdamW 3e-4, batch 256, 3,000 steps (main 6,000), five seeds, step chosen on stop places.

## GPU hours (measured on one A4500: .32 s per teacher and photo in K22 with loading, 22 s per head)
| Step | Sum | Hours |
|---|---|---:|
| Time and memory of all five models on one GPU | | .10 |
| First test, answers | 1,187 new photos x 4 x .32 s = .42; 1,258 x .32 s for features = .11 | .53 |
| First test, heads | 6 left-out families x 5 seeds x 4 kinds = 120 x 22 s | .73 |
| **First test** | .10 + .53 + .73 | **1.37** |
| Main answers, one job per teacher | 10,378 x 4 x .32 s | 3.69 |
| Main heads, scoring | 25 heads x 44 s = .31; 4,325 photos x .32 s = .38 | .69 |
| **All** | 1.37 + 3.69 + .69, cap 7 | **5.75** |

## First test and the number that stops it
Leave one family out, train on the rest, six times (CARLA has 6 places and is never the one left out). **Stop if the explained share, averaged over the six left-out families, is below .50.** It must also hold on PanoInfinigen and MetricScenes (without its MegaDepth places), which no teacher lists as training data. Why .50: the main run has 5.2 times the photos; if the unexplained half shrinks with the square root (hopeful), .50 / 2.29 = .22 is left, so .78 is explained, and by the sums above the end mark needs .78.

## Compared, same photos, steps and seeds
Ensemble; each teacher; MoGe-2 L with and without its constant; **MetricAnything plus one constant**; the average of MetricAnything and UniK3D; the same head copying UniK3D only; **the same head trained on measured depth, no teachers**; the same head with answers shuffled between photos.
**End marks:** size error at least 5% below MetricAnything plus one constant, 95% interval above 0; at most 6% above the ensemble; at least 3.5 times faster than the ensemble. Scored once on the seven exposed sets, on which the four teachers were picked, so it is a description; a claim needs fresh photos and a new decision.

## Scenes kept apart
All photos of a place have one role. C1's 274 gate places stay closed. 20 OctoSense drives are out (New York, Jersey City, or no position). PanoInfinigen and Infinigen2 count as one group (same generator). No test, fresh or locked set is trained on.

## Worth and odds
- **Success:** nearly the ensemble's size accuracy at about a quarter of its cost. Compression, not a new method. **Failure:** 1.37 GPU hours spent, and 2,445 stored answers that any other plan can use.
- **Why the odds are low:** a linear head on frozen MoGe-2 features gained nothing on any left-out family (K5). K3's and K22's small heads were too noisy to read. C1 trained a whole encoder on measured depth, and its corrections share only 10% of their variation with the ensemble's on these sets. I expect an explained share of .1 to .3. New here: the target has no measuring noise, and the start is the best teacher.
- **Weakest point:** a frozen network may simply not contain what the other three see. A failure says nothing about training the whole network.
