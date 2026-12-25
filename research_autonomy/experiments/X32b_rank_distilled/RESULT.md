# X32b result: NOT READ: RECIPE HARMS

**Mark (primary, AbsRel_K after distillation): NOT READ: RECIPE HARMS.** This is the frozen rule of RULES §5 ("the gate comes first"). The full-model control F failed its do-no-harm gate. The family therefore gets no mark: not PASS, not KILL, not UNINFORMATIVE. The owner's question (is the Fisher signal a good guide to where rank goes, once every arm is distilled equally?) stays unanswered by X32b.

Frozen at 823def9 (RULES.md sha256 10e1f6f3…a61c; x32b.py 06a95678…; selftest 50/50) before any X32b number existed. Main run: Slurm 2110853, ilab3, RTX 4500 Ada, 7:59 elapsed. The job's `sha256sum -c` of the frozen code passed. Program exit 0, analyze exit 0.

## What happened

| | value |
|---|---|
| F probe, step 0 | 0.000000 (student = teacher in fp32, by construction; G1b 0.0) |
| **F probe, step 50** | **0.019107** (limit τ = 1e-3) → **gate FAILS** |
| F probe as RMS log error | 13.8 % (τ is 3.2 %) |
| F, residual size after 50 steps, √Σ‖BA‖²_F over the 96 matrices | 2.96 |
| F, training loss over steps 1–50 (bf16, pool photos), mean | 0.0121 (K 0.0084, U 0.0158) |
| F, skipped / non-finite / one-head steps | 0 / 0 / 0 |
| F, matrices with nonzero gradient at step 1 | B 96 of 96, A 0, old tensors 240 of 240 (as designed) |

- What fifty steps of recipe v3 do to a model that starts exactly at the teacher: its probe moves from 0 to 0.0191.
  - That is 19 times the limit.
  - It is also above X34's best untrained compression W-F, whose probe was 0.0133 (11.5 %). W-F's probe was the K-only v2 probe, so this comparison is indicative only.
- As the frozen rule says, once F failed, each arm ran only its own 50 gate steps. No arm was evaluated after training, and the untrained "before" evaluations were skipped (RULES §4).
- GPU used by X32b: 2.33 min (two smokes) + 7.98 min (main) = 10.3 min of the 72 allowed.

## Recount (blind)

A separate agent wrote its own code (`recount/recount.py`, output `recount/recount.out.txt`). It read only RULES.md, the recipe, records.jsonl and plan.json, and none of analyze.py's output. It found:
- τ = 1e-3 in plan.json, which agrees with the rules, and gate step 50.
- **F:** probe 0 → 0.019107, **FAIL** (19 × τ).
- **Arms:** all six PASS. C 1.958 → 0.627, A 3.460 → 0.166, D 2.917 → 0.216, E0 1.927 → 0.054, E1 2.283 → 0.073, E2 2.146 → 0.066. Each ran 50 steps, with none skipped and none non-finite.
- All seven stored gate values agree with the recount.
- **Data:** 200 records (200 photos, 21 drives), all (full, ref). There are no after or before records. No value is non-finite, and no pixel is bad (K and U both 0).
- **Full model:** AbsRel_K 0.089824 and AbsRel_U 0.186794, matching analyze.py's 0.0898 and 0.1868.
- **Not computed, by RULES §4–5:** completeness, the floor, conditions 1–3 and the A − mean(E) interval.
- **Mark: NOT READ: RECIPE HARMS.** It agrees with analyze.py's mark.

## Description only (RULES §5: never the mark)

**Full model on the 200 held-out photos** (KITTI, 21 drives of 2011-09-26; MoGe benchmark cut 750×375; 3600 tokens; fp32; raw metric depth, no alignment). K = true intrinsics given, U = intrinsics unknown.

| | AbsRel K | AbsRel U | mean \|ln scale\| K | mean \|ln scale\| U |
|---|---|---|---|---|
| full model | 0.0898 | 0.1868 | 0.0330 | 0.2086 |
| reference: X34 W-F (width pruning, no training, −24.8 % of the backbone) | 0.0881 | | | |
| reference: MoGe-2 ViT-B as released (104.7 M parameters) | 0.1425 | | | |

**The arms' 50 gate steps.** Probe = the v3 loss in fp32 on 20 photos *from the training pool*, not held-out error. All six arms passed their own gate (probe(50) ≤ probe(0)). These values are not read, and they say nothing about Fisher allocation:

| arm | probe step 0 | probe step 50 | √Σ‖BA‖²_F |
|---|---|---|---|
| C (uniform) | 1.958 | 0.627 | 3.53 |
| A (Fisher) | 3.460 | 0.166 | 3.25 |
| D (inverse) | 2.917 | 0.216 | 3.73 |
| E0 (random) | 1.927 | 0.054 | 3.26 |
| E1 (random) | 2.283 | 0.073 | 3.41 |
| E2 (random) | 2.146 | 0.066 | 3.15 |
| F (control) | 0.000 | 0.019 | 2.96 |

- All six trained-tensor files are kept on the cluster only (`results/x32b/run1/trained_*.pt`, about 50 MB each; sha256 in `results/run1/slurm.out.txt` and plan.json).

## What this shows, and what it does not

**Observed.**
- Recipe v3 harms a model that is already right. In 50 steps it moves the full model 13.8 % RMS (log depth) from itself on pool photos.
- The residual F learned from what is close to pure bf16 noise has a norm (2.96) close to the arms' (3.15–3.73), which had real errors to correct.
- The do-no-harm gate did its job: it stopped the family before a distilled number could be read.

**Hypotheses, not tested here.**
- *Adam turns noise into full-size steps.*
  - At a perfect start the only gradient is bf16 rounding noise. Adam divides each update by the gradient's own running size, so B (zero-initialised, lr 3e-4) moves about lr per step whatever the gradient's size.
  - X34 found that v2's AdamW updates at 3e-5 on the pretrained matrices tripled W-F's probe within 50 steps (a427779, 84aaea3); the same mechanism would explain that. v3 moved the large updates from the matrices to the residual; under this hypothesis it did not remove them.
  - The near-equal residual norms of F and the arms fit this. They do not prove it.
- *The old tensors may contribute.* Norms, biases and LayerScale gammas at 3e-5 with Adam move by up to about 1.5e-3 each over 50 steps. Some LayerScale gammas may be small compared with that. X32b did not separate the two.

**Not shown.**
- Nothing about Fisher-guided, uniform, inverse or random allocation.
- Nothing about held-out error after distillation.
- Nothing about whether a different recipe would rescue the arms.

## What could come next (not run; the lead decides)
- **A cheap F-only diagnosis** of which part of v3 does the harm. Each is 50 steps of F, about 22 s plus probes, under 3 GPU min in all, with no held-out photo:
  1. residual only;
  2. old tensors only;
  3. residual at 3e-5;
  4. v3 with a warmup or a larger Adam ε.
- F's probe is a clean tuning signal for any v4 recipe: it touches neither the arms nor the held-out photos. A recipe chosen on F alone, and frozen, could then rerun X32b's family. The held-out photos would still not be fresh (RULES §9).
