# Review of RESULT_E8a.md, round 1

2026-12-24. Independent reviewer. CPU only, 1 thread, `nice -n 15`, `~/.venvs/orin/bin/python` (torch 2.14.1).
I wrote only inside `verify/E8a_r1/`. Nothing of the builder's was edited.

## Bottom line
- Every pre-registered verdict in the RESULT is confirmed: HE1 supported on all three tasks; HE2 not supported;
  HE3 not supported; HE4 digits10 WORKS, planted FAILS, global FAILS; HE5 digits10 UNCLEAR, planted UNCLEAR,
  global WORKS.
- Every number in the RESULT tables matches my recomputation from the JSONL (0 mismatches beyond formatting).
- My own implementation reruns all 534 nets bit for bit: all 8544 compression rows have the same ranks, val and test.
- Two blocking issues. Both are text fixes. Neither changes a verdict:
  B1, the closing paragraph overstates the conclusion; B2, one wrong range in section 4.4.

## What I reproduced (counts)
- **Records.** All 7 files have the stated row counts (7, 102, 63, 3978, 459, 2652, 1989). There are 534 nets,
  8544 compression rows (16 per net) and 0 error rows. The 2448 tuning-seed rows have no test field at all. 0 rows go
  over budget. Budgets, stored values, bytes, seed bytes and leftovers recomputed from the layer shapes agree for every row.
- **Tables** (`recompute.py`, my own loader, marks and table builder; `common.paired_ci` for the CI). I compared
  121 table rows and items: every table in sections 2-5, the record counts, checks 2 and 3, and the costs. That is
  about 1400 numbers and marks. **0 mismatches.** The only differences are formatting (the RESULT writes `8.8e-5` and
  `0.900`, Python writes `8.8e-05` and `0.9`).
- I reran the builder's `e8a_analyze.py` on the current records. Its output is identical to `logs/e8a_analyze.log`,
  apart from one blank line that `--fig` adds. The figure CSV (39 rows) matches my numbers. The figure shows what the
  text says.
- **Rerun from scratch** (`rerun.py`). I reran all 534 nets, not a sample: 351 SGD, 156 AdamW grid and 27 AdamW
  lr-tuning nets, with final and tuning seeds. My code writes out the SGD update from the SPEC's rule and records
  the K-FAC moments without hooks. The damped roots, both greedy rules, the int8 factors, the four arms, c_l and
  erank90 are all my own code. Only the frozen test bed comes from `common.py`.
  - dense val equal in 534/534 nets; dense test equal in 390/390 final nets;
  - compression rows equal in 8544/8544 (ranks and val), and test equal in 6240/6240 final-seed rows;
  - c_l exactly equal in 534/534 nets; all per-layer statistics and Q exactly equal;
  - a_T agrees to 2e-13 relative. My float64 loop sums in a different order. No arm changes.
- **a_T and the decay grid** (`at_check.py`). I computed a_T from the 2 x 2 linear map in 60-digit arithmetic. The
  builder's a_T in all 63 grid rows and all 534 net rows agrees to 1.9e-13. My own bisection, rounded to 3
  significant digits, gives the same 15 SGD lambdas. The closed form gives the same AdamW lambdas. The SPEC's worked
  examples (0.301, 4.4e-6, 6.0e-18, 0.134) are reproduced. At the rounded lambdas the exact a_T is 0.6997 for aT0.7
  and 0.30098 for wd0.001. So the literal rule and the builder's "nominal a_T" rule pick the same cells for the
  primary SGD tests.
- **Pure-decay check** (my own loop: 132 runs, a random matrix and a seeded MLP layer, zero bias-like parameter):
  - SGD float64: error at most 1.1e-14 (48/48). AdamW float64 with the SPEC formula: at most 1.9e-13.
  - AdamW float32: I emulated "multiply by fl32(1 - eta lambda) in float32, T times". It equals torch's result bit
    for bit (max abs difference 0, 18/18). So the builder's explanation of the float32 miss is exactly right.
  - The SPEC formula misses 1e-5 in float32 (up to 4.0e-5 in my runs). SGD float32 misses only at decay 3e-2:
    1.3e-5 on digits10 and planted, and up to 97 on global, where a_T = 4.5e-46 underflows float32. Same as the
    builder. The bias-like parameter stays exactly 0.
- **Check 2.** I joined the records to `e7a_runs_*.jsonl` myself. Dense test and val, and both arms at rho 0.05,
  0.1 and 0.2 (test, val and ranks), are equal in 120/120 rows each. **Check 3**: 312/312. Extra int8 check against
  E7b: 30/30.
- **Code identity.** The current files give b4b6731d1ee23902, as recorded in every row. The analysis identity is
  b6fa401744fab1ee. Every protected file was last modified before the first E8a run. `SPEC_E8.md` was saved at 15:35;
  the selftest ran at 15:42.

## Implementation against the SPEC (read in the code and confirmed by the rerun)
- The SGD recurrence matches `torch.optim.SGD`: the momentum buffer starts as d_0, with no dampening and no
  Nesterov. AdamW applies the float32-rounded factor. The arms use that factor (deviation 1); the effect is 1e-4
  relative, so it is harmless.
- `seedA` stores a_T W_0 and adds it back after truncating W - a_T W_0 in the metric. `seedC` uses c_l rounded to
  fp32. c_l uses the same damped A and B as the truncation.
- The greedy rules (E6d for values, E7b for bytes), the budgets and the int8 accounting are as in E7a and E7b.
- HE1 is evaluated cell by cell. The (b) cells are wd0, aT0.9, aT0.7, aT0.5 and wd0.001. HURTS uses
  "mean <= -0.5 and CI upper < 0".
- HE4 is picked on the val of tuning seeds only; those rows carry no test field. The AdamW lr is the argmax of mean
  dense val at lambda 0 over the tuning seeds. The lambda-0 grid nets at the picked lr equal the lr-tuning nets (9/9).
- erank90 is the smallest k that reaches 90% of the energy, divided by min(m, n), in both metrics.
- The verdict words follow the pre-registered marks. Under 20 bootstrap seeds no HE1 or HE2 cell changes its mark.
- **Confounds checked.** SGD decays the biases, as the SPEC says ("coupled L2 on all parameters"). AdamW also decays
  them, by its default. The biases start at 0 and stay 0 under pure decay, so a_T is unaffected. No net diverged.
  a_T uses the recipe's lr and steps; the pure-decay runs confirm this.

## Mismatches
- None in the tables.
- In the text, two numbers are wrong (B2 below).

## BLOCKING issues

**B1. The closing paragraph ("What E8a means for the owner's direction") overstates the conclusion.**
This is a wording fix. No verdict changes.
- (a) "Storing a_T W_0 plus a K-FAC low-rank truncation of the rest is never HURTS against compressing W". This holds
  only at the primary setting (SGD, values protocol, rho 0.1). The RESULT's own secondary tables have HURTS cells:
  - SGD at rho 0.05, global: wd0 -2.3, aT0.9 -2.7, aT0.7 -1.6, aT0.5 -1.1;
  - AdamW, global: aT1 -1.9, aT0.7 -1.4;
  - int8, SGD, digits10: wd0.01 -1.2, wd0.03 -0.6;
  - int8, AdamW, global: aT1 -2.1, aT0.7 -1.4.

  The same paragraph names AdamW models as the next step, so the AdamW exception matters. (N2 below shows that the
  AdamW-global HURTS may come from an under-tuned lr. That is a reason to state the caveat, not to drop it.)
- (b) "it would recover the seed's share exactly". a_T is the exact coefficient of W_0 in the optimiser's update,
  but HE3 shows that the trained W projects on W_0 by more than a_T. Suggested wording: "it would know a_T exactly".
- (c) "would gain over compressing W only where a_T is near 1". On digits10 the gain is +6.3 at a_T 0.301 (SGD) and
  +5.7 (AdamW), and +1.1 at a_T 0.03.

**Suggested replacement for that paragraph's middle:** "At the primary setting (SGD, rho 0.1), storing a_T W_0
plus a K-FAC truncation of the rest is never HURTS against compressing W (worst cell -0.44, global a_T 0.9). It is
HURTS on global at rho 0.05, on global under AdamW at a_T 1 and 0.7, and in the int8 protocol on digits10 at decays
1e-2 and 3e-2. At rho 0.1 the gain over compressing W shrinks with a_T. On digits10 it is +23.5 at a_T 1, about +6
at a_T 0.3, about +1 at a_T 0.03 and 0 below 1e-3. On planted it is at most +0.7 under SGD and +1.0 under AdamW; on
global there is no gain."

**B2. Section 4.4 gives a wrong range.** The text says that in the whitened metric all three matrices have relative
erank90 "between 0.044 and 0.090 in every SGD cell except three". Over the other 24 cells the range is **0.047 to
0.093**. digits10 aT0.9, whitened W, is 0.093. The value 0.044 is planted wd0.03 R, which is one of the excluded
cells. Fix the two numbers; the qualitative claim stands.

## Non-blocking issues and suggested wording
- **N1. Planted's HE2 "supported" rests on a degenerate cell.** In planted wd0.03, 4 of 10 nets collapsed, and one
  collapsed net (seed 7) contributes +9.8. Without the collapsed nets the cell is +2.2 [-0.5, +5.0], 3/6, UNCLEAR.
  Then planted HE2 would also be not supported. Keeping collapsed nets follows E7a, and the SPEC does not exclude
  them, so the verdict stands. Suggest one sentence after the HE2 verdict. Global wd0.01 stays WORKS without its 2
  collapsed nets (+4.7 [+1.1, +10.1]).
- **N2. The AdamW lr picks are under-tuned, and this changes the global HE5 reading** (exploratory, `adam_edge.py`).
  I tried one lr past each grid edge, tuning-seed val only:
  - lr 1e-2 beats 3e-3 on digits10 (0.9712 vs 0.9601) and on global (0.8911 vs 0.8644);
  - lr 1e-4 does not beat 3e-4 on planted (0.8770 vs 0.8788).

  Final seeds at lr 1e-2:
  - digits10: Adv_Adam +28.6; Adv_SGD - Adv_Adam -5.0 [-11.8, +1.0]. Still UNCLEAR, but the sign flips.
  - global: Adv_Adam -0.5; difference +0.24 [+0.02, +0.49]. That is FAILS, not WORKS.
  - Adam's dense test rises to 0.971 on digits10 and 0.891 on global, from 0.965 and 0.859.

  The pre-registered HE5 verdicts stand, because the SPEC fixed the grid. But global's HE5 WORKS, and probably the
  AdamW-global HURTS cells in 4.1 and 4.3, reflect a weak Adam. Suggest adding these numbers to section 8 and
  softening "about as large as under SGD".
- **N3. The c_l finding is real, and it is specific to the K-FAC metric** (diagnostic in `rerun.py`, summary in
  `logs/probes.log`).
  - Against an unrelated start W_0' (the init of seed + 1000), the median c is about 0 in every cell (-0.14 to
    +0.14). So c_l near 1 is not an artefact of the metric.
  - In the plain Frobenius metric the projection stays close to a_T. On digits10 it is 1.01 at a_T 1, 0.55 at
    a_T 0.5, 0.19 at a_T 0.1 and 0.05 at a_T 6e-18.

  Suggest saying that "W keeps about 1 x W_0" holds in the K-FAC metric only. In the plain metric the share is a_T
  plus a small positive excess. HE3 stays not supported if "hidden layers" means layers 1-4 or all 6 layers
  (1/27 cells <= 0.1 either way).
- **N4. Check 1, as worded, did not pass in float32.** With the SPEC formula AdamW passed 0/27; SGD passed 21/24
  (it misses at decay 3e-2). The SPEC's stop rule names a wrong recurrence or a wrong optimiser call. My float64
  runs and the exact float32 emulation rule out both. Continuing was the faithful choice, and deviation 2 says so
  honestly. Still, the summary table should say plainly "check 1 failed as worded in float32; the cause is float32
  rounding, proven exactly".
- **N5. The int8 explanation is confirmed.** If the 8 seed bytes are given back, `seedA`'s greedy ranks equal
  `kfac-W`'s in 20/20 digits10 nets at decays 1e-2 and 3e-2.
- **N6. Some selections and marks are fragile, but no verdict changes.**
  - The HE4 pick moves if one tuning seed is dropped: digits10 becomes (wd0.01, kfac-W) without seed 100, and global
    becomes (wd0, kfac-W). The marks are robust: global's CI upper bound stays at 0.42-0.43 over 20 bootstrap seeds.
  - The HE5 planted mark (no prediction) is UNCLEAR under 18 of 20 bootstrap seeds and FAILS under 2.
- **N7.** Deviation 7 (the nominal-a_T rule) is harmless for the primary tests: the literal rule picks the same cells.

## Files (all in `verify/E8a_r1/`)
- `at_check.py`: a_T in 60 digits, grid and bisection, my pure-decay runs. Output `at_check.jsonl`,
  `logs/at_check.log`.
- `recompute.py`: every RESULT table recomputed and compared. Output `recompute_tables.md`, `logs/recompute.log`.
- `rerun.py`: independent rerun of all 534 nets with a per-row comparison. Output `rerun_sgd.jsonl`,
  `rerun_adam.jsonl`, `rerun_smoke.jsonl`, `logs/rerun_*.log`, all with exit 0.
- `probes.py`: collapsed nets, bootstrap seeds, AdamW consistency, figure CSV, HE4 stability, c_l placebo and the
  int8 seed bytes. Output `probes.jsonl`, `logs/probes.log`.
- `adam_edge.py`: exploratory AdamW lr past the grid edge. Output `adam_edge.jsonl`, `logs/adam_edge.log`.
- `logs/e8a_analyze_rerun.log`: the builder's analysis rerun on the current records.
