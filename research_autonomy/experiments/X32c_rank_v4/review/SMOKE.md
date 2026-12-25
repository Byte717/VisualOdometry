# X32c smoke run (before the freeze)

Slurm 2112032 on ilab3 (RTX 4500 Ada), `code/smoke.sbatch`, **1:34** elapsed, exit 0. The full log, scrubbed of the login name, is `smoke1.out.txt`. As RULES §7 requires, no held-out photo was loaded and no loss, probe value or gate outcome was printed.

The job ran the final code: x32c.py f7debd8c…, analyze.py 2afa0d2c…, x32.py, x35.py and sample.json as frozen. It was submitted before the A_iii change was uploaded, but it waited in the queue and started after the upload. Its log shows the final hashes.

## Gates
- G0b taps (5, 11, 17, 23).
- Parameters: P* 227,226,880; residuals 0 (q = 0); matrix budget 224,848,128.
- G1: K 0.0, U 0.0. G1b: 0.0.
- G2, counted = formula for every arm:
  - C 227,226,624 (fraction 0.745);
  - A 227,225,600 (blocks 9, 10, 12 and 14–23 dense; taps 0.14/0.754/1/1);
  - D and E0–E2 227,225,600;
  - F 304,368,640;
  - **A_iii 227,226,624**: q = 31, X32b's A allocation (blocks 9 and 15–23 dense; taps 0.119/0.643/1/1).
- **Empty residual on CUDA (review point 1):** F 50 steps and C 20 steps, skipped 0, **non-finite 0**, one-head 0. The CUDA AdamW and gradient-norm paths handle the empty tensors.
- Nonzero gradients at step 1, for F and C: **B 0, A 0, small tensors 240 of 240**. That is recipe v4: only the small tensors train.

## Times and memory
- F: 50 steps with 2 probes in 21.2 s. One probe pass is 6.5 s, so 50 steps took about 8.2 s, **0.164 s a step**.
- C: 20 steps with 1 probe in 5.6 s. Peak GPU memory 9.71 GiB. Elapsed 86 s inside the program.

## Time limits (RULES §7)
- Slurm limit = ⌊60 − 1.57⌋ = **58 min** (`-t 00:58:00`). Hard stop = **54 min** (`--hard-stop-min 54`).
- GPU used so far by X32c: 1.57 min.

## Projection for the main run (minutes)

| part | estimate | source |
|---|---|---|
| setup: photos, SVD, G2 (8 builds), teacher targets | 3.5 | X32b main run: 469 s in all, less the evaluation, F and the arms' gate steps |
| full-model held-out evaluation, F's 50 steps | 1.5 | X32b: 66 s and 22 s |
| one verdict arm: 1300 × 0.164 s + 3 probes + after-evaluation + save | 5.1 | this smoke; X32b: 66 s per evaluation |
| six verdict arms | 30.6 | |
| untrained evaluations, 6 × 1.15 | 6.9 | |
| A_iii (q = 31, slightly slower) | about 5.5 | |

- The six verdict arms end near 36 min, the untrained evaluations near 42 and A_iii near 48, all under the 54-min hard stop.
- The hard-stop rule before the sixth arm: 5 + 5 × 5.1 + 1.2 × 5.1 ≈ 36.6 ≤ 54. The margin is about 30 %, above the reviewer's 15 % bar (review point 5).
- **Slower cases:**
  - At X35's 0.23 s a step (6.5 min an arm): 45.3 ≤ 54.
  - At the reviewer's pessimistic 0.27 s a step (7.4 min an arm): 50.9 ≤ 54. The six arms still run; some untrained evaluations and A_iii would be dropped, and those are description only.
