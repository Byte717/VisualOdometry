# X32 result: UNINFORMATIVE. A 24.8 % cut without training wrecks MoGe-2 in every arm.

**Verdict (pre-registered, RULES.md §5, primary AbsRel_K): UNINFORMATIVE.** Neither family passes the floor. With no training, every way of removing 24.8 % of the encoder leaves MoGe-2 at least 3× worse than the full model. So whether the Fisher score guides the cut well cannot be judged at this size.
- **Distillation (§8):** not run, because there was no PASS.
- **Blind recount:** an agent with its own code found the same 15 means, the same floor values and the same outcome (`recount/`).

**Run:** rules frozen at 6fd4461 (RULES.md sha256 aeda9ab6…be59). ilab3 Slurm job 2109490 on an RTX 4500 Ada: COMPLETED in 23:21 = 0.39 GPU h of the 1.5 cap. Outputs are in `results/run1/`; login names were scrubbed on the cluster.

**Gates:** all passed.
- G0: weights and sample sha.
- G0b: taps (5, 11, 17, 23).
- G1: written-out K depth vs `infer()`, difference 0.0.
- G1b: wrapper identity, 0.0.
- G2: counts. The target is 228,779,020 parameters, i.e. −24.83 % of the backbone, −24.50 % of MoGe's encoder module and −23.17 % of the whole model. Low-rank arms land at 228,777,984 (−1,036). The cut is not ≥ 25 %.

## Numbers
Protocol for every number: KITTI held-out, 200 photos from the 21 drives of 2011-09-26; MoGe benchmark cut 750×375; 3600 tokens; fp32; raw metric depth, no alignment. K = true camera given, U = camera not given. Means are over photos; intervals are 95 % drive-clustered, 10,000 redraws.

| arm | what | AbsRel K | AbsRel U | mean \|e\| K | mean \|e\| U |
|---|---|---|---|---|---|
| full | unmodified | **0.0898** | 0.1868 | 0.033 | 0.209 |
| C | uniform rank | 0.6041 | 0.4930 | 0.967 | 0.716 |
| **A** | rank ∝ Fisher | 0.3608 | 0.4134 | 0.451 | 0.537 |
| D_A | inverse | 0.6744 | 0.7071 | 1.158 | 1.263 |
| E_A0/1/2 | random orders | 0.7443 / 0.6083 / 0.3632 | 0.7583 / 0.6475 / 0.3193 | | |
| **B** | owner's loop on the 6 lowest-Fisher blocks | 0.8606 | 0.7608 | 2.072 | 1.593 |
| C_B | loop on evenly spread blocks 2, 6, …, 22 | **0.2825** | 0.3989 | 0.179 | 0.479 |
| D_B | loop on the 6 highest-Fisher blocks | 0.7889 | 0.7872 | 1.575 | 1.566 |
| E_B0/1/2 | loop on random blocks | 0.8743 / 0.7188 / 0.7693 | 0.8677 / 0.6682 / 0.7926 | | |
| B0 | B's blocks skipped (description) | 0.8682 | 0.7795 | 2.127 | 1.680 |
| B′ | literal neighbour tying (description) | 0.8475 | 0.6721 | 1.966 | 1.243 |

No arm produced a single bad (non-finite or ≤ 0) pixel.

**Floor values (K, verdict):**
- Family A: C/full = 6.73 [5.87, 7.69]; min(A, E seeds)/full = 4.02. Both are ≥ 3, so the family is uninformative.
- Family B: C_B/full = 3.15 [2.75, 3.63]; min(B, E seeds)/full = 8.00. The family is uninformative.

**What the frozen rules would have said without the floor:**
- **A:** it beats uniform rank by 40 % [37, 44]; D_A is worse than C (+0.070 [0.064, 0.077]); A is below every E seed, and A − mean(E) = −0.211 [−0.236, −0.189]. So the owner's literal pass (A beats C by ≥ 10 %, D worse than C) is met in numbers. But it is met among models 4–7× worse than full, and one random order, E_A2, does as well as A: A − E_A2 = −0.002 [−0.035, +0.026].
- **B:** worse than its uniform arm by a factor of 3 (1 − B/C_B = −2.05 [−2.21, −1.88]), and worse than random (B − mean(E) = +0.073 [0.056, 0.090]).

## What it shows (description, not verdict)
1. **No "little loss" at this size without training.** The best arm of all is the evenly spread loop C_B, at 3.1× [2.7, 3.6] full's AbsRel_K (|e| 0.18 against 0.03). The best low-rank arm is A, at 4.0× [3.4, 4.7]. Every arm fails the descriptive little-loss bound (≤ 1.10) by a wide margin. Whether training recovers it was not tested.
2. **The Fisher score mostly measures depth.**
   - Spearman with block index is 0.89, and the split-half reliability is 0.975.
   - Highest scores: blocks 23, 22, 9, 17, 18. Lowest: 2, 0, 5, 1, 7. The per-matrix rankings agree.
   - The closed record found the same with its "usefulness" score (partition_gradient E3/E4: it mostly re-discovers depth).
3. **Low gradient does not mean removable.**
   - The lowest-Fisher blocks are the earliest. Arm B removed blocks 1–5 and 7, so the loop re-runs block 0 five times, and B is the worst kind of choice (9.6× full).
   - Low rank in proportion to Fisher keeps the late blocks and taps 17 and 23 dense. That beats uniform rank, but E_A2, a random order that also leaves the late blocks and taps 11 and 17 dense, does as well. This matches the stated limits (depth, taps): nothing finer than "spare the late blocks" is visible.
4. **Threading back adds nothing in a frozen ViT.**
   - B's fitted scalars come out near 0, and B is only 0.008 [0.002, 0.013] better than plainly skipping the same blocks (B0).
   - The literal neighbour tying B′ is a little better than B (B − B′ +0.013 [0.002, 0.024]).
   - Every tie arm leaves the calibration stream far from the full model's: relative distance 0.73–0.96.
   - A re-run neighbour is no stand-in for a trained block unless something is trained.
5. **Without the true camera (U; description only):**
   - Family A passes the floor (C/full 2.64), but E_A2 beats A (A − E_A2 +0.094 [0.068, 0.118]), so A is not beyond random. Outcome: NEITHER.
   - Family B stays below the floor.

## Limits
- One model (MoGe-2 ViT-L) and one set (KITTI, exposed; drives from one city).
- No training of any arm.
- Three random seeds per family.
- The cut is 24.8 %, not 25 %.
- Prior work is cited from memory and unverified (RULES §10).

## Next (for the team lead to triage)
The question "does the gradient signal choose the cut better than uniform or random?" can only be informative at a size the frozen model survives, or with equal training for every arm.

| option | what | cost | odds of a real signal |
|---|---|---|---|
| a | the same arms at a cut the frozen model survives (e.g. 2 of 24 blocks, about −8 %) | about 0.3 GPU h | low: given points 2–3, I expect "spare the late blocks" again |
| b | equal short distillation for C_B, A, E_A2 and B before comparing | about 1.5 GPU h; a new pre-registration | low, for the same reason |
| c | close the Fisher question here | none | — |

Point 3 above supports closing. Any 25 %-smaller model would need training, which is the VO-Depth goal; their files were not touched.

## Files
- `RULES.md`, `BRIEF.md`, `review/REVIEW.md`: rules, brief, and the two review rounds.
- `code/`: the job, verdict and selftest code.
- `sample.json`: the photos.
- `results/run1/`:
  - run.out.txt, job.out.txt, sacct.out.txt;
  - fisher.json (scores per photo, block and matrix);
  - plan.json (fractions, ranks, loops, fitted scalars, counts);
  - records.jsonl (one line per arm and photo);
  - verdict.json, analyze.out.txt.
- `recount/`: the blind recount (own code, same result).
