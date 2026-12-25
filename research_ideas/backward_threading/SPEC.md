# SPEC: backward threading (T-series)

Pre-registered 2026-12-24, before any T-series run. The owner's idea 2 as they meant it: take a trained
network, pick layers i < j, feed layer j's output back into layer i, run forward again from i; variation:
new layers on the backward path. Questions: what does the loop do to accuracy, efficiency, and how much the
model can learn? Compare with a plain network of the same parameter count, one of the same compute, and an
untrained-loop control. Record negative results.

Definitions, worked examples and predictions: `THEORY.md`. Shared code: `code/tcommon.py` (frozen;
checked by `code/test_tcommon.py`). Literature: `LITERATURE.md` (written by a separate chat).

## 0. Shared rules
- CPU only, `OMP_NUM_THREADS=1 nice -n 15`, Python `~/.venvs/orin/bin/python`, no downloads, no internet.
  At most 2 Python worker processes per experiment group at a time.
- Tasks from `../partition_gradient/code/common.py` (frozen): `planted`, `global`, `digits2`, `digits10`.
  New tasks in `tcommon.py`: `pointer_task` (pointer chasing, n = 6 nodes) and `task_randlabel` (random
  labels, capacity probe).
- Architectures: `mlp64` = `common.MLP` with 5 hidden layers of width 64 (**main**); `mlp32` = 5 x 32;
  `res64` = `tcommon.ResMLP` with 5 x 64. SGD momentum 0.9, batch 64 (pointer: batch 128), loss and
  evaluation from `common.py`.
- Thread (i, j), 1-based hidden layers, i < j <= 5; T = number of passes. Variants `rep`, `add`, `lin`,
  `mlp` as in `tcommon.Looped`. `rep` and `add` need i >= 2 (shape); `lin` and `mlp` allow i = 1.
  Pairs: rep/add 6 pairs (2 <= i < j <= 5); lin/mlp 10 pairs (1 <= i < j <= 5).
- Seeds: tuning 100, 101, 102 (val only); final 0-9. Test read once per (method, seed) in primary
  tables.
- Marks for a paired difference d (accuracy points, per-seed pairs, 95% percentile bootstrap CI,
  `common.paired_ci`): **WORKS** if mean >= +0.5 and CI lower > 0; **FAILS** if CI upper < +0.5;
  **UNCLEAR** otherwise. For damage (zero-shot): **HURTS** if the mean drop >= 0.5 and the CI of the drop
  excludes 0.
- A run whose loss becomes NaN or inf is recorded with `diverged: true` and scored with its measured
  accuracy if the predictions are finite, else with chance (binary 0.5, digits10 0.1, pointer: the
  majority-class rate of the test set). Divergences are counted and reported for every arm.
- Costs recorded for every model: parameters (all stored numbers), inference MACs per example
  (`Looped.macs`, `plain_macs`, `Adapted.macs`), training MACs = 3 x MACs x batch x steps.
- Base nets: `mlp64` recipes for digits10, planted, global are E6a's (lr 0.03 / 4000, 0.03 / 4000,
  0.1 / 2000; `e6c_kfac.picked_recipes()`); digits2 and the other architectures pick lr {0.01, 0.03, 0.1}
  x steps {2000, 4000} on val with the tuning seeds. A base net for seed s uses init seed s and the
  minibatch stream `Batches(n, 64, s)`.
- Selection, two stages, the same budget for every method: stage 1 picks the configuration (variant,
  i, j, T) at a fixed lr and step count by mean val accuracy over the tuning seeds; stage 2 picks lr and
  steps for that configuration from the method's grid. Controls get the same stage-2 grid. Ties go to the
  cheaper configuration (fewer MACs).
- Records: append-only JSONL through `tcommon.Recorder` (code identity in each row) in `results/`; logs
  in `logs/`. Entry points follow the repository template. Nothing dropped.

## T1. A loop added to a trained net (zero-shot, fine-tuned, loop-only)
Archs `mlp64` (primary), `mlp32` and `res64` (secondary). Tasks planted, global, digits2, digits10.
1. **Zero-shot** (`zs`, final seeds, every configuration reported, no selection): `rep` and `add`
   (alpha = 1) for the 6 pairs at T in {2, 3, 4, 8}; `lin` and `mlp` with a random frozen path
   (path_init='random') for the 10 pairs at T in {2, 3}. Record test and val accuracy, and the
   fixed-point ratio |z_2 - z_1| / |z_1| (mean over test inputs) for every pair.
2. **Fine-tune with the loop** (`ft-loop`): from the trained base, all parameters trained for S1 steps.
   Configurations: rep, add (alpha0 = 0), lin, mlp (zero path) x their pairs x T_train in {2, 3}
   (64 configurations). Stage 1 at lr 0.01, S1 = 2000; stage 2 grid lr {0.003, 0.01, 0.03} x S1
   {1000, 2000}. Test uses T = T_train.
3. **Controls** (same stage-2 grid, same base nets): `ft-noloop` (plain fine-tuning); `ft-adapter`
   (`Adapted(base, j, kind)` with the picked loop's j and kind; for a picked rep/add loop use `lin`);
   `ft-deeper` (`deepen(base, j, (T-1)(j-i+1+p))`, the MAC-matched untied control for the picked loop);
   `ft-loop-random` (the picked lin/mlp configuration with path_init='random', path frozen, base
   trained; for a picked rep/add loop: rep with the same pair, which is "untrained" by construction).
4. **Loop-only** (`lo-loop`): base frozen, only the path trained (add, lin, mlp; stage 1 at lr 0.01,
   S1 = 2000 over their configurations; stage 2 lr {0.003, 0.01, 0.03} x S1 {1000, 2000}).
   Control `lo-adapter`: base frozen, only an `Adapted` path trained (j and kind picked the same way).
- **HT1** (zero-shot): per task, the share of (pair, T) cells of `rep` and `add` that HURT. Prediction:
  at least 90%, and the drop grows with T (Spearman(T, drop) > 0 for most pairs). Mechanism prediction:
  across pairs, the drop rises with the fixed-point ratio (Spearman > 0.5 pooled per task), and `res64`
  is hurt less than `mlp64` at the same (pair, T) (paired over seeds).
- **HT2 (primary)**: `ft-loop` - `ft-noloop`, per task, `mlp64`. Prediction: FAILS or UNCLEAR.
- **HT3**: `lo-loop` - `lo-adapter`, per task.
- **HT4**: `ft-loop` - `ft-loop-random`, per task (does learning the loop matter?).
- Secondary: `ft-loop` - `ft-adapter`; `ft-loop` - `ft-deeper`; HT2 on `mlp32` and `res64`; the full
  64-configuration table on final seeds at lr 0.01 / S1 2000 (descriptive, not used for selection).

## T2. Looped nets trained from scratch; parameters, compute and capacity
Archs `mlp64` (primary) and `mlp32`. Tasks planted, global, digits2, digits10.
1. **Looped from scratch** (`sc-loop`): a fresh base wrapped in `Looped` and trained from init.
   Configurations rep, add (alpha0 = 1), lin, mlp (zero path) x their pairs x T in {2, 3, 4} (96).
   Stage 1 at the task's base recipe; stage 2 lr {0.01, 0.03, 0.1} x steps {2000, 4000}.
2. **Plain controls**, each with the same stage-2 grid:
   - `sc-plain-same`: the base architecture (equal parameters for rep, +1 for add);
   - `sc-plain-param`: plain MLP with n_extra = round(path parameters / (w^2 + w)) extra hidden layers of
     width w (parameters within 5% of the loop's; equal to `sc-plain-same` for rep/add);
   - `sc-plain-flop`: plain MLP with 5 + (T-1)(j-i+1+p) hidden layers (MAC-matched for i >= 2; for i = 1
     the closest depth, MACs reported);
   - `sc-plain-train`: `sc-plain-param` trained for round(steps x training MACs of the loop / training
     MACs of the plain net) steps at the loop's picked lr (training-compute matched).
3. **Efficiency frontier** (descriptive): plain nets of widths {16, 24, 32, 48, 64, 96, 128} x depths
   {1, 2, 3, 5, 8} at the task's base recipe, seeds 0-4; and the picked loop configuration of `mlp64`
   applied to bases of width {16, 32, 64}, seeds 0-4. Plot test accuracy against parameters and against
   MACs; a loop is "more efficient" if it sits above the plain frontier at its parameter count.
4. **Capacity** (`task_randlabel`, N in {2000, 4000}, d = 20, arch `mlp32`, 10,000 steps): train
   accuracy (the share of random labels memorised). Loop configurations as in item 1 at T in {2, 3, 4};
   selection by train accuracy on the tuning seeds (each seed is a fresh random data set); lr {0.01,
   0.03, 0.1}. Controls `sc-plain-param` and `sc-plain-flop` with the same grid.
- **HT5 (primary)**: `sc-loop` - `sc-plain-param`, per task, `mlp64`. Prediction: FAILS or UNCLEAR.
- **HT6**: `sc-loop` - `sc-plain-flop`. Prediction: FAILS (untied layers have more parameters).
- **HT6b**: `sc-loop` - `sc-plain-train`.
- **HT7**: capacity, `sc-loop` - `sc-plain-param` in train accuracy, N = 2000 and 4000 (marks as usual).
- Secondary: everything on `mlp32`; the frontier plots.

## T3. A task that needs iteration (positive control), extrapolation, and a CNN
1. **Pointer chasing** (`pointer_task`, n = 6, fresh training data every step, batch 128, val and test
   5,000 each per seed), K in {2, 3, 4}. Archs: plain MLP width 64 and 128, 5 hidden layers.
   Optimiser grid {SGD momentum 0.9 lr {0.01, 0.03, 0.1}, Adam lr {0.001, 0.003}} x steps {5000, 20000},
   the same for every arm. Arms: `sc-loop` (rep, add alpha0 = 1, lin, mlp; all pairs; T in {2, 3, 4, 5};
   stage 1 at Adam 0.001 / 20,000 steps), `sc-plain-same`, `sc-plain-param`, `sc-plain-flop`. Report the
   majority-class rate of each test set.
   - **HT8 (primary for T3)**: `sc-loop` - `sc-plain-param`, width 64, at K = 3 and K = 4. Prediction:
     WORKS. At K = 2: prediction UNCLEAR or FAILS (nothing to gain).
2. **Extrapolation** (exploratory, decided before running): `pointer_task(with_K=True)`; training draws
   K uniformly from {1, 2, 3} per example; the looped net runs T = K + c passes per example (c in {0, 1},
   picked on val at K <= 3; examples grouped by K inside a batch); plain nets get K only as input. Test
   K in {1, ..., 6} (fresh test sets per K), looped nets with T = K + c. Report accuracy per K for the
   loop, the plain nets, and the loop with T fixed at 3 + c.
3. **CNN** (exploratory, seeds 0-4): digits10 reshaped to 1 x 8 x 8; 4 conv layers 3 x 3, 16 channels,
   padding 1, ReLU, then global average pooling and a linear layer. Threads between conv layers (i, j),
   2 <= i < j <= 4, variants rep, add and lin (lin = a 1 x 1 convolution, zero init). Zero-shot loops,
   fine-tuning with the loop vs plain fine-tuning (as T1), and from scratch vs a CNN with the same
   parameters (one more conv layer for lin, as T2).

## What would change the conclusions
- If HT2 and HT5 FAIL but HT8 WORKS: loops add useful compute only where the task needs iteration; say
  so, and that ordinary classification at this scale is not such a task.
- If HT4 is UNCLEAR or FAILS (random frozen path does as well): any gain from fine-tuning with a loop is
  extra training or extra compute, not a learned feedback.
- If anything WORKS on the standard tasks, check it on fresh seeds 10-19 before reporting it as a
  result.
