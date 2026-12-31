# Three independent reviews, compared (2026-12-28, about 23:00)

Claude Opus agent, GPT-6.3-astra and GPT-6.2-sol-pro (OpenCode, sandboxed) got the same pack: results, per-photo errors,
data facts, code.  None saw another's answer.  Predictions were written before any of the seven diagnosis runs was read.

## First check of the predictions: `detail12` (all 12 encoder blocks)

| | expected dev AbsRel | beats base by 5 %? |
|---|---:|---|
| Opus | 0.262 | no |
| GPT-6.2-sol | 0.253 | yes |
| GPT-6.3-astra | 0.248 | yes |
| **measured (seed 0)** | **0.234** | **yes, 13 % (base 0.269; MoGe-2 copy 0.227)** |

Opus's reading that "four more blocks are not what is missing" is refuted at one seed.  All three expected less.

## Agreed by all three
- Train on the 396 new ARKit rooms (47 are in use).  First or second choice for each.
- Camera estimation is not the main cause of the size error.

## Agreed by two, checked against the code
- Zoom-out padding sets size: `_field` centres the log field over the whole canvas, padded border included, while the
  border has no labels (Opus, astra).  Confirmed (`candidates.py` `_field`, `data.py` `augment`).  Affects about half of
  the training photos.  Cheapest test: `--zoom-min 1.0`.
- The edge-loss weight depends on which micro-batch the two rendered photos land in (astra, sol).  Confirmed
  (`data.Stream` shuffles the batch).  Small, and the same for every run.
- Broad surface-shape supervision, as normals or depth ratios (astra, sol).  Untested.

## One reviewer only
- Opus: both pixel losses are near-L1 on log error, size included, so a photo with a wrong size teaches little shape
  (mechanism confirmed; effect size unknown).  `detail_split` (already written) removes it.  Shape and size should be
  reported beside raw error (adopted as a PREREG amendment before results).  Hold out some new Hypersim scenes: the
  rendered development set has only 5.
- Sol: a small size-correction readout on frozen predictions, minutes of work, tests whether the model has unused size
  information.  `more_data.py` overwrites its manifest with an empty list when restarted (confirmed; the finished
  manifests are now copied to `*.frozen`).  `train.py` does not compare the code digest on resume (confirmed).

## Claims of Opus re-computed here
Size error shared by all eight runs: 86 % (ARKit), 78 % (Hypersim) of its variance.  Raw gap base vs MoGe-2 on Hypersim:
95 % scene interval -0.008 to +0.072 (not established); shape gap solid in every scene.

## `detail12` against MoGe-2, by scene (seed 0)
Raw +0.007 (95 % interval -0.017 to +0.030): not told apart.  Shape +0.016 (+0.010 to +0.021): still behind.
NYU (report-only) 0.228 against 0.151: still far behind on that unfamiliar camera.
