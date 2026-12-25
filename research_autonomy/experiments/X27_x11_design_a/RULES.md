# X27 rules: kill test of X11's Design A, "real levels" (a narrow copy of the network, trained in V-cycles)

**Written:** 2026-12-24, first version about 21:30 EST, this version after two reviews (section 8), 21:57 EST (clock of this Mac). No GPU job of this test ran before it. Session X19/X27, started by the team lead (local_01a59c2b).
**Approved by the team lead** (owner's delegation, D146): about 0.5 GPU h with a hard cap of 1 GPU h, on iLab. The team lead's later note allows an idle lab desktop GPU outside Slurm, used under `nice`, after `nvidia-smi` and `who` show it free (section 6). No download. Writes only to this folder. No push.
**Reviewed** before any GPU job by two fresh agents (rules, code). Their findings and the changes they led to are in section 8.
**The source of the marks:** `experiments/X11_multilevel/LATER.md` lines 10 to 29 (Design A). Its design and its kill test are in `later_levels.md`, sections 3, 7 and 9. The marks below are LATER's and are unchanged.
**Program:** `x27.py` in this folder. It imports X11's own code (`research_autonomy/code/x11`, unchanged). The sha256 of the 9 imported modules are pinned in `x27.py`, and the run stops if they differ.

## 0. What was seen before these rules

Records of X11, read for this test:
- `RESULT.md`, `SPEC.md`, `STAGE1_REPORT.md`, `GPU_HOURS.md`;
- `stage2_results/target.1.json`;
- PA1's line on X11 ("unreadable").

Seen of the yardstick:
- Stage 1b's yardstick failed in X11. Over 8 to 128 steps, ordinary training showed no loss drop on images it had seen before.
- No curve of ordinary dev-A loss over thousands of steps exists in X11's records (they hold accuracy only).

Run before these rules: only `x27.py check` and `x27.py dryrun`. Both ran on the CPU at width 32 with made-up images; no real image was read. They test the program. They say nothing about the outcome.

**No GPU job of X27 ran before this file was committed.**

## 1. The bed, as in X11

- **Data.** Fashion-MNIST with X11's split: 50,000 train, 5,000 dev-A, 5,000 dev-B. The test images are never opened (X11's reader refuses them). dev-B is not used.
- **Network.** A fixed random map 784 → 1,568, then four ReLU layers 1,568 wide, then 10 outputs; 9.86 M trained weights.
- **Ordinary training** is X11's most accurate and fastest setting (target.1.json):
  - Adam with batch 128 and rate 2.5e-4, warmed up over 100 updates;
  - the output biases train in the first 2% of 3,900 u (78 u), as in its runs;
  - X11's own `Trainer.ordinary`, unchanged.
- **Target and work.** T_A = .90825 dev-A accuracy. W_OR = 1,424.53 u, ordinary training's median work to T_A. u = one step of 512 images.
- **Save points.** At 20% and 50% of W_OR (284.9 u and 712.3 u) of ordinary training, on X11's development seeds 1, 2 and 3. They are remade, because X11 kept none (checked on iLab, 2026-12-24 21:15).
  - A share of W_OR, not of each seed's own work: X11's seed 3 missed the target.
  - The 5% point of `later_levels.md` is left out, because LATER's marks use 20% and 50% only.

## 2. The design (later_levels.md section 3), as built

- **Groups.** 4 units of one layer form one unit of the narrow copy: 1,568 → 392 per layer, 1.08 M trained weights. They are found once at each save point, per layer, by pairing twice (heavy-edge matching).
  - Units are visited in random order; each free unit takes its free partner of largest affinity.
  - Then pairs are paired by the sum of their 4 cross affinities.
  - Units with no coupling at all (dead units) come last and fill up groups at random, as in X11.
- **Three groupings:**
  - **coupling:** X11's block coupling q (SPEC 5.2), same-layer blocks, measured at 4 times the plain size (16,384 pool images, 4,096 draws, 32,768 pairs), as X11's Stage 2 needed;
  - **random:** a random split into fours;
  - **similar:** the cosine of [incoming weights, bias, outgoing weights], as in later_levels [1].
- **Down (R):**
  - a narrow weight is the mean over receivers of the sum over senders;
  - biases are averaged;
  - output weights are summed over senders.
- **Up (P):** a narrow change goes to every member weight, divided by the size of the sender group. R P = identity.
- **One cycle:**
  1. z0 = R θ.
  2. Coherence term: τ = ∇L_c(z0) − Pᵀ∇L_f(θ), with γ = .125. It uses the batch and gradient of the last ordinary step (on the first cycle, a fresh big gradient, counted).
  3. 32 Adam steps of the narrow net on L_c(z) − γ⟨τ, z⟩, batch 128. Narrow Adam state is kept across cycles; 100-update warm-up; output biases fixed.
  4. Join θ ← θ + α P(z − z0), with α ∈ {0, 1}: α = 1 if that lowers the loss on 128 fresh training images.
  5. 4 ordinary steps (X11's step, checked bit for bit).
- **Batch.** Every step is batch 128, because ordinary training is. So narrow and big steps cost what LATER's sums assume relative to each other (a narrow step is 0.0969 of a big one).
  - Counted per cycle: 4 big steps 1.0 u; 33 narrow gradients 0.799 u; two forward passes for α 0.182 u; R and P 0.001 u; together 1.982 u.
  - Break-even in work for this build: e = .123. LATER's .11 assumed one forward pass for α at batch 512.
- **Equal counted work.** 300 u of cycles is 151 cycles. Then 200 common ordinary steps, as in `later_levels.md` section 7. Grouping cost is not inside the 300 u, because e is per narrow step; it is reported apart.
- **Narrow rates.** 2.5e-4, 1e-3 and 4e-3, applied per tensor.
  - P passes first-layer weights and biases on undivided, and inner and output weights divided by 4.
  - So the first-layer weights and biases get rate/4, the inner and output weights the full rate.
  - At rate 1e-3, every big weight then moves like one ordinary step of 2.5e-4.
  - Each grouping keeps its best rate (section 3). There is no edge rule. If the best rate lies at an edge of the grid, the RESULT says so, and a FAILS there is weaker.

## 3. e, as LATER and later_levels section 7 define it

- **Definition.** e = what one narrow step is worth in ordinary steps:
  - **e = (n* − 200 − 4C) / (32C)**, with C = 151 cycles;
  - n* = the number of ordinary steps that ordinary training from the same save point needs to reach the loss that the cycle arm has after its cycles and the 200 common steps.
- **The ordinary reference** runs 6,000 steps from the save point and is scored every 16 steps.
  - **Cut.** The reference is used only up to its lowest point: the scoring where the centred running mean over 5 scorings is lowest (the first, if tied). That is n_cut. A loss that turns up later (overfitting) does not enter.
  - **Fit.** The part up to n_cut gets a least-squares non-increasing fit (pool adjacent violators). The fit keeps step-to-step noise from making an early crossing.
  - **n*** is the first n at which the fit reaches the arm's loss, linear between scorings.
  - **Censoring.** An arm whose loss is below the lowest fitted value beat everything ordinary training reached. Its n* is a lower bound, taken at n_cut, and its e is a lower bound.
  - An arm whose loss is above the fit at n = 0 (worse than the save point) gets n* = 0, so e = −(200 + 4C)/(32C) = −.166. A loss that is not a number counts the same way and is reported.
- **Loss.** Primary yardstick: **dev-A loss** (mean cross-entropy over all 5,000 dev-A images, raw weights), as in later_levels.
- **Readability.** Before any arm is read, a yardstick is readable at a save point only if n_cut lies at or beyond a set position on all 3 seeds:
  - real bed: the e = .26 position, n ≥ 200 + 4C + .26 × 32C = 2,060 steps;
  - planted bed: the e = .5 position, n ≥ 3,220, so that PC1 can be read.
  - Otherwise the fallback **probe loss** is used at that point: training loss on 8,192 fixed training images per seed, which ordinary training sees in its normal epochs.
  - If neither is readable, the point is unreadable.
  - Why: dev-A loss of Adam at a constant rate can turn up (overfitting). A first crossing on a rising curve would make e too small and could fake a kill.
  - Expected: dev-A loss may well turn up within the 6,000 steps, so probe loss may decide one or both points. That would no longer be LATER's dev-A loss, so e on dev-A loss, where it is readable, is always reported beside the marked e.
- **Per arm.** For each grouping and narrow rate, the median of e over the 3 seeds. Each grouping keeps its best rate by that median (ties go to the lower rate): e*(grouping, point).
  - A median is exact only if its middle value is exact and no lower bound lies below it. Otherwise it is a lower bound.
- **Comparisons with bounds.**
  - "e* ≥ x" is true if the value or its bound is at least x. It is false only if the value is exact and below x. Otherwise it cannot be told.
  - "coupling ≥ 1.1 × max(random, 0)" is:
    - true if coupling (value or bound) reaches it and random is exact;
    - false if coupling is exact and below 1.1 × max(random's value or bound, 0);
    - otherwise it cannot be told.
  - A comparison that cannot be told never counts towards FAILS, nor towards a failed control.

## 4. Controls (decided before any run)

1. **Planted bed (positive control: levels must help).**
   - A 392-wide net with He initialisation, each unit copied 4 times at random places (inner and output weights divided by 4), so the 1,568-wide net is exactly that narrow net.
   - Ordinary training keeps the copies equal, so a narrow step is worth about one big step.
   - Same steps, save points (shares of W_OR) and arms, on seeds 201, 202 and 203.
   - **PC1 (the measure can see a saving):** the larger of e*(coupling) and e*(similar) is at least .5 at both points. Similar groups find the copies exactly (cosine 1). Coupling groups can miss dead copies.
   - **PC2 (the measure can see a better grouping):** e*(coupling) ≥ 1.1 × max(e*(random), 0) at both points.
     - PC2 only shows that a large planted advantage is visible. It does not show that a 10% difference can be resolved.
   - An unreadable planted point, or a comparison that cannot be told, means the control does not pass.
   - The share of found groups that equal true groups is reported for coupling and similar.
2. **Null control (no bias in the yardstick), real bed.**
   - Random groups with narrow rate 0: the cycles change nothing (α stays 0), but they use the same images and work.
   - Pass if |median e| ≤ .05 at each readable point.
   - Its 3 seeds' spread is reported as the noise scale. So is e of the best cell minus the same seed's null e; a mark that would flip under that correction is named.
3. **Void check (LATER: "the bed is void if the 392-wide net alone reaches the target").**
   - The 392-wide net alone, He initialisation, batch 128, rates 2.5e-4, 5e-4 and 1e-3, seeds 1 to 3.
   - Up to W_OR of its own counted work, about 58,800 steps or 150 epochs.
   - Output biases train in the first 2% of that budget (X11's rule).
   - Averaged weights with τ of 30, 100 and 300 u, starting as a copy at the first scoring at or after 32 u, as in X11. dev-A accuracy scored 200 times.
   - Work to target: X11's rule, the first crossing at two scorings in a row.
   - **Void** if any of the 9 settings (3 rates × 3 τ) reaches T_A on at least 2 of 3 seeds. Each setting's hit count is reported, and so is a best rate at the top edge (1e-3).
4. **Self-checks at full width before anything is trained** (the run stops if one fails):
   - R P = I;
   - Pᵀ is P's adjoint (difference over the sum of absolute products);
   - the planted copy gives the narrow net's logits;
   - τ = 0 on a copy;
   - the cycle's ordinary step equals X11's, bit for bit (within 1e-6);
   - restoring a save point repeats training.

## 5. Marks (LATER's, unchanged) and words

**Declared readings of LATER.** LATER gives the marks in one line each. These readings are ours:
- max(e(random), 0) in the coupling mark, so that a negative e(random) cannot make a ratio without meaning;
- "at both points" for the coupling kill, in parallel with Mark 1 (LATER names no points);
- WORKS for coupling also needs e*(coupling) ≥ .11;
- the design's e is the best of the three groupings;
- the void check made operational as above.

- **Mark 1, the design.**
  - **FAILS (dead)** if the best e* of the three groupings is below .11 at both points (median of 3 seeds). Only the published "start small, grow once" is then left.
  - **WORKS** if it is at least .11 at one readable point or more.
  - **UNCLEAR** if PC1 or the null control fails, if no point is readable, or if one point is unreadable and the other is below .11.
  - A WORKS is a screen ("not killed"), because it is the best of 9 cells, each the median of 3 seeds. The RESULT therefore names the yardstick that decided it and gives the best cell's per-seed e. It calls the WORKS "at the noise level" if a seed of the best cell is below .11, or if the margin above .11 is smaller than the null arm's spread. It says "saves no work in this build" if e* lies between .11 and .123.
  - It also gives the arm's dev-A accuracy against the reference's dev-A accuracy at n*.
- **Mark 2, the owner's coupling.**
  - **FAILS (dead)** if e*(coupling) < 1.1 × max(e*(random), 0) is true at both points (section 3, with bounds), or if Mark 1 FAILS.
  - **WORKS** if, at one readable point or more, e*(coupling) ≥ 1.1 × max(e*(random), 0) and e*(coupling) ≥ .11.
  - **UNCLEAR** if PC2 fails, Mark 1 is UNCLEAR, or anything else.
- **Void.** If the void check says void, the verdict reads "VOID: the narrow net alone reaches the target; Design A cannot be judged on this bed". Marks 1 and 2 are still printed.
- **Reported only, no mark:**
  - e* ≥ .26 (seconds on one GPU, LATER's sums);
  - e of the similar grouping;
  - dev-A accuracy after the arms;
  - α = 1 counts;
  - grouping work.

## 6. Procedure, budget, recount

- **Where.** The iLab lab desktop `python` (an RTX 4060), outside Slurm, as the team lead's note allows.
  - Checked idle at 21:37 EST: no user but this session, no process on the GPU, load .01.
  - Checked again just before the start with `nvidia-smi` and `who`.
  - The host name is in the run's first row and in the RESULT.
  - A detached process there keeps its access to `/common/users` after logout (tested at 21:38 with a file probe; no GPU used).
  - If the desktop is not idle at the start, the job goes to Slurm instead: `sbatch -J x27 -t 01:00:00 gpu.sbatch python ../x27/x27.py run ../../results/x27/rows.jsonl`.
- **One job.** From `$VO/code/x27`, with X11's 9 modules copied beside it in `x11/` and their hashes checked by the program:
  `setsid nohup timeout 58m nice -n 10 $VO/env/bin/python x27.py run $VO/results/x27/rows.jsonl > $VO/results/x27/run.log 2>&1 &`
  - Order: self-checks, real bed, planted bed, void check. The question comes first, and the void check is the cheapest to lose.
  - Rows are flushed one by one.
  - If the time limit cuts the job, the same command continues it, skipping items already written, only if the total stays within 1 GPU h; that counts as the same run.
  - On continuing, every save point is compared with the one written before (sha256 of the weights, number of updates). The run stops if one differs.
  - A repeat is allowed only for a program error, and is recorded.
  - GPU hours = wall-clock time of the process (desktop) or `sacct` (Slurm). Estimate: 0.3 to 0.7 GPU h. The arms are bound by kernel launches, not arithmetic.
  - The first arms' seconds are watched. If the projection passes 1 GPU h, the job is stopped and reported.
- **Judge.** `x27.py judge rows.jsonl` computes e, the controls and the marks from the rows alone, on the CPU.
  - Before any mark, it checks completeness: one row per item (9 void, 12 save, 12 reference, 36 groups, 114 arms), an end row, and passed self-checks.
  - Otherwise it prints INCOMPLETE and gives no marks.
- **Blind recount.** A fresh agent writes its own program from this file alone (not `x27.py`) and computes e, the controls and the marks from `rows.jsonl`. Every mark must agree; e within .005. A difference is reported with both values.
- **Files kept:** rows.jsonl, judge output, Slurm log, recount. They stay small (under 2 MB). No weights are kept.

## 7. Forecast (judgement, before the run)

- **Mark 1 WORKS** (e* ≥ .11 at one point or more): about 1 in 3. Most likely at the 20% point. later_levels section 9 expects e to fall after the early phase.
- **Mark 2 WORKS:** about 1 in 8. A 2024 paper found that the choice of merged neurons hardly mattered.
- **PC1 passes:** about 4 in 5. It could fail if Adam's state does not carry over well between levels.
- **Void:** about 1 in 6. A 392-wide net probably peaks below .908.

## 8. Reviews before the run, and what changed

Two fresh agents reviewed the rules and the code on 2026-12-24, between about 21:33 and 21:50 EST. Both said "ready after fixes". Every change below is in the judge, in RULES, or in how arms are stepped. None looked at any result: no GPU job had run.

**Changed:**
- **Censored values were compared as exact.** This was the code reviewer's blocker. If coupling and random both beat the bottom of an overfitting curve, they tie at the same bound, which would be a false coupling kill. Comparisons with bounds now follow section 3: a comparison that cannot be told never counts as a FAILS or as a failed control.
- **Readability used a fit over all 6,000 steps,** so later overfitting pulled the flat part early. Now the reference is cut at its lowest point first.
- **The planted bed's readability now reaches the e = .5 position,** so PC1 cannot fail from censoring alone.
- **The narrow rate did not match ordinary training per weight** (first layer and biases moved 4×). Rates are now per tensor.
- **The void check ranked settings in a way that could hide a void.** Now any setting with 2 of 3 hits makes the bed void. The averaged weights start as in X11.
- **Resume compared nothing.** Now save points carry a checksum.
- **The X11 modules are pinned by sha256.**
- **The judge checks completeness and duplicates,** and handles a loss that is not a number.
- **The adjoint check's normalisation was changed.**
- **The run order is now real bed, planted bed, void check.**

**Added to the report, with no change to the marks:**
- per-seed e of the deciding cells;
- the null arm's spread, and e minus the same seed's null e;
- the build's break-even (.123);
- "at the noise level" for a weak WORKS;
- e on dev-A loss beside the marked e;
- edge flags for the narrow-rate grid.

**Declared, not changed:**
- the readings of LATER (section 5);
- no edge rule for the narrow rates (a FAILS at the edge is called weaker);
- PC2 does not show 10% resolution.

**Not taken:**
- A fourth narrow rate. LATER says 3, and the 1 GPU h cap leaves little room.
- Pinning a Slurm GPU type. The run is on one desktop, and save points are checked on continuing.
