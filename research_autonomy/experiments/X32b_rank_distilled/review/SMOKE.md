# X32b smoke runs (before the freeze)

Both ran on ilab3 (RTX 4500 Ada) through `code/smoke.sbatch`. They covered gates G0 to G2, F's 50 gate steps and 20 steps of arm C on 8 pool photos. In line with RULES §7, they loaded no held-out photo and printed no loss, probe value or gate outcome. Full logs, scrubbed of the login name: `smoke1.out.txt` and `smoke2.out.txt`.

## Smoke 1 (Slurm 2110107, 0:43): stopped at G1b

- G0, G0b, G1 (K and U both 0.0e+00), SVD and G2 passed. All six arms counted 227,226,624 parameters (−25.000 % of the encoder module), and F counted 316,558,336.
- **G1b failed:** max relative difference of K and U depth between the dense student (zero residual) and the full model was 1.7e-5, over the limit of 1e-5. The job stopped with exit 3, as designed.
- **Cause:** a rounding difference, not a model difference. `LRLinear.forward` added the bias after the matrix product (`F.linear(x, W) + … + bias`). `nn.Linear` fuses the bias into the product (`F.linear(x, W, bias)`, one addmm). The two round differently in fp32. Through 24 blocks and the shift solvers that gave 1.7e-5.
- **Fix** (x32b.py `LRLinear.forward`): the bias is now fused into the frozen product, as `nn.Linear` does, and the residual is added after. The function is mathematically unchanged, and a zero B now adds exactly zero. The G1b limit stays at 1e-5.
- **Regression test** (selftest.py): "dense LRLinear with zero B is bit-identical to the original Linear" (`torch.equal` for every matrix of three toy blocks). The "zero B adds exactly nothing" check was updated to the fused form. Self-test: 50 of 50 checks pass.

## Smoke 2 (Slurm 2110707, 1:37): all gates pass

- x32b.py sha256 06a95678…f27e7 (the fixed code); x32.py, x35.py, analyze.py and sample.json are unchanged.
- G0b taps (5, 11, 17, 23). G1: K 0.0e+00, U 0.0e+00. G2: as in smoke 1.
- **G1b: 0.0e+00** (limit 1e-5).
- Nonzero gradients at step 1, for F and C alike: B 96 of 96, A 0, old tensors 240 of 240. As designed, B starts at zero, so A gets no gradient at step 1. The 240 are the ten norm, bias and LayerScale tensors in each of the 24 blocks.
- Skipped steps 0, non-finite 0, one-head steps 0.
- Times: F 50 steps with 2 probes 22.2 s; C 20 steps with 1 probe 6.4 s; one probe pass (20 photos) 6.7 s; peak GPU memory 9.87 GiB of 22 GiB; elapsed 89 s.

## Time limits set from the smokes (RULES §7)

- GPU time used by the smokes: 0:43 + 1:37 = 2.33 min. Both count against the 1.2 GPU h (72 min).
- **Main run:** Slurm limit = ⌊72 − 2.33⌋ = **69 min** (`-t 01:09:00`). Program hard stop = **65 min** (`--hard-stop-min 65`).

## Projection for the main run (minutes)

| Part | Estimate | Source |
|---|---|---|
| Setup: photos, SVD, G-gates, teacher targets | 6.5 | X35 run1: 165 + 200 photos in 74 s, teacher cache 104 s; smoke: SVD 7 s |
| Full model held-out eval | 1.1 | X32/X35 run1: 200 photos in 65–66 s |
| F, 50 gate steps | 0.4 | smoke 2 |
| One arm: 1300 steps + 3 probes + "after" eval + save | 6.5 | 1300 × 0.23 s (X35 run1: 1300 steps in 250–303 s; smoke 2's F rate is 0.18 s/step) + 3 × 6.7 s + 66 s |
| Six arms | 39 | |
| Untrained "before" evals, 6 × 1.1 | 6.6 | after the trained arms; their own hard-stop timer |

- Setup + full eval + F + 6 arms ≈ 47 min. The hard-stop rule before the sixth arm: 8 + 5 × 6.5 + 1.2 × 6.5 ≈ 48 ≤ 65.
- The before-evals end near 54 min, which leaves 11 min under the hard stop.
- If steps were 30 % slower than the X35 rate, the six arms would still finish (about 58 min). Only some before-evals would be dropped. Those are description only and do not enter the verdict.
