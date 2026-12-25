# X30 rules: a fair bed for X11's Design A ("real levels"), one run

**Written:** 2026-12-24, about 23:20 EST, before any GPU job of X30. Session X19/X27/X30, started by the team lead (local_01a59c2b).
**Approved:** by the team lead's pre-approval, on condition that this folder's CPU power check shows:
- (a) a void gate with margin;
- (b) PC1 power ≥ .8 at both points under X27's null spread;
- (c) Mark 1 power ≥ .8 at e = .22.

Further conditions:
- at most 2 GPUs at once and 1.5 GPU h in all;
- one fresh reviewer, who reads the power check;
- the commit made by path, the sha256 sent before launch, one run, a blind recount.

No push.

**Sources:**
- `PLAN.md`, the reasons;
- `power.py` / `power.out.txt`, numbers marked [P], computed from X27's rows only;
- X27's `RULES.md` (commit 6b25963). Every rule of X27 not changed here carries over.

**Program:** `x30.py`, built from X27's `x27.py`. X11's 9 modules are pinned by sha256.
**Seen before these rules:** X27's rows and results, and a CPU check and dry run of `x30.py` on made-up images (width 64). No GPU job of X30 has run.

## 1. Conditions of the pre-approval, as shown by the power check [P]

- **(c) Mark 1 power to see e = .22.** With 6 seeds and X27's noise moved to this bed with no reduction credited (σ .065 / .114), it is .98 at the 50% point and 1.00 at 20%.
  - **To read a WORKS** (the median reaches .11 and the noise gate passes), on the paired reading (section 3), the joint power is:
    - 1.00 at the estimated σ of .026;
    - ≥ .99 up to σ = .05;
    - .89 at σ = .06.
  - False WORKS over 24 cells stays at or below .0012 up to σ = .06 (power.out.txt section 7).
- **(b) PC1 power at both points under X27's null σ (.070 / .123), 4 planted seeds:**
  - 1.00 at X27's planted mean of .47;
  - ≥ .93 down to a planted mean of .32;
  - .87 at .30.
- **(a) The void gate** is stage 0 below. It runs first, alone. Nothing else runs unless it passes.

## 2. The bed (changes against X27 only)

- **Same as X27:**
  - the X11 net and Fashion-MNIST;
  - X11's ordinary training (batch 128, 2.5e-4), T_A = .90825, W_OR = 1,424.53 u;
  - save points at 20% and 50% of W_OR;
  - the probe of 8,192 training images per seed (X27's draw);
  - the 200 common steps, 300 u of cycles, γ = .125, 32 narrow and 4 big steps per cycle.
- **Groups of G = 16,** a 98-wide narrow copy. later_levels section 1 allows this further level. Groups are found by pairing four times (heavy-edge matching, dead units last). The groupings are coupling (X11 block coupling, 4 times the plain size), random and similar.
- **α ∈ {0, 1} on 512 fresh images,** as later_levels section 3 specifies.
  - Cycle 1.849 u, so C = 162 cycles (5,184 narrow steps).
  - C is the largest number within 300 u for which 4C + 200 is a multiple of 16.
  - Break-even in work: e = .106.
- **Narrow rates per tensor,** given as the move of a big weight per narrow step: 1.5625e-5, 6.25e-5, 2.5e-4 and 1e-3. Here 2.5e-4 equals one ordinary step.
  - The first-layer weights and the biases get that rate; the inner and output weights G times it.
  - Each grouping keeps its best move by median; ties go to the smaller move.
- **Common random numbers.**
  - The ordinary steps of every arm use the reference's own image stream.
  - Narrow steps, α images and the first τ gradient use a second stream, the same for every arm at a (seed, point).
  - So an arm whose cycles change nothing equals the reference exactly.
- **Window reading.**
  - An arm's loss is the mean of 8 readings, after 88, 104, …, 200 common steps.
  - The reference is read the same way: at each scoring, the mean of its last 8 scorings (fewer before step 112).
- **Seeds:** real 1 to 6, planted 201 to 204. Each bed also has one move-0 arm (random groups, move 0) per seed and point, which gives the zero point for the paired reading.
- **Ladder:** if G = 16 fails the void gate, G = 32 (49 wide; C = 166, 32C = 5,312, break-even about .098) with the same gate. If that fails too, stop.
- **General rule:** the narrow inner and output rates are G times the move. The readability positions are computed from C (section 3).

## 3. e and the yardstick (X27 section 3, with the window)

- e = (n* − 200 − 4C)/(32C), as in X27 (the unpaired e). It is reported for every arm.
- **The marked reading is the paired e:** e of the arm minus e of the move-0 arm on the same seed and point, on the same yardstick.
  - With common random numbers, the move-0 arm is the reference itself. The paired e therefore removes the zero point of the fit, which can sit a few hundredths away from 0 per seed (the pre-launch review: up to .09 on X27's curves).
  - It measures the same quantity as e: how many ordinary steps the arm's narrow steps were worth, against the reference read the same way at the same step.
  - The duplicates are paired the same way.
- **Cut and fit.** The windowed reference (6,000 steps, scored every 16) is cut at its lowest value (the first, if tied). The part up to the cut gets a non-increasing least-squares fit.
- **n*** is the first crossing of the fit, linear between scorings. Censoring, n* = 0 and non-finite values are as in X27.
- **Yardstick.** dev-A loss if, on every seed, its cut lies at or beyond the e = .26 position on the real bed (848 + .26 × 5,184 = 2,196 steps), or the e = .22 position on the planted bed (1,988). Otherwise probe loss under the same test. Otherwise the point is unreadable.
- **Medians and comparisons with bounds:** as X27 section 3. With an even number of seeds the median is the mean of the middle two. It is exact only if both are exact and no lower bound lies below them.

## 4. Controls

0. **Void gate (stage 0, its own job, before anything else).**
   - The 98-wide net alone (He initialisation, batch 128), seeds 1 to 3, rates 5e-4, 1e-3 and 2e-3, 150 epochs each.
   - Averaged weights with τ of 30, 100 and 300 u (X11's start), plus the raw weights, scored 200 times on dev-A.
   - **Fair** only if no run, with no τ and not with the raw weights, has two scorings in a row at or above T_A − 1 point (.89825). All 9 runs must have finished.
   - Otherwise the ladder (section 2).
1. **PC1 (positive control).**
   - A 98-wide net, each unit copied 16 times at random places.
   - Same save points and arms; seeds 201 to 204.
   - **Passes** if the larger of e*(coupling) and e*(similar) is at least .22 at both points.
   - The bar is the effect the test must be able to see (PLAN section 3). An unreadable planted point means a fail.
2. **PC2.** On the planted copy, e*(coupling) ≥ 1.1 × max(e*(random), 0) at both points, as in X27. A large planted advantage is visible; a 10% difference cannot be resolved.
3. **Rate-0 check (common random numbers).** This is a code check.
   - It covers the move-0 arms on both beds.
   - **Passes** only if every one of them has α = 1 in no cycle, and all 8 of its readings (dev-A loss, dev-A accuracy, probe loss) equal the reference's scorings at the same step: relative difference at most 1e-9.
   - If it fails, the code is wrong, and Mark 1 is UNCLEAR.
   - The unpaired e of these arms is reported as each seed's zero point, with no tolerance.
4. **Noise gate.**
   - On each real seed and point, one duplicate ordinary run of 4C + 200 steps on another image order, read like an arm and paired. Its e is pure measurement noise.
   - If the sample sd of the 12 paired duplicate values (readable points) exceeds .075, a WORKS cannot be read: Mark 1 is then UNCLEAR.
     - .075 is the σ at which the false-WORKS rate over 24 cells reaches about .05 (power.out.txt section 7). The first draft's .05 had no such basis.
   - A FAILS stays readable, because power is above .97 at every σ in the power check.
   - The duplicates are an upper bound on the noise of the arms, which share the reference's images.
5. **Self-checks at full width** (as X27, plus: similar groups find a copy of 16 exactly). A failure stops the run.

## 5. Marks: LATER's, unchanged, with X27's declared readings

- **Mark 1, the design.**
  - **WORKS** if the best e* of the three groupings is at least .11 at one readable point or more, and the noise gate passes.
  - **FAILS (dead)** if it is below .11 at both points.
  - **UNCLEAR** if PC1, the rate-0 check or the noise gate (for a WORKS) fails, if no point is readable, or anything else.
  - A WORKS is a screen, as in X27. Per-seed e, edge flags, and the break-even (.106) are reported.
- **Mark 2, coupling.**
  - **FAILS** if Mark 1 FAILS, or if coupling < 1.1 × max(random, 0) is true at both points.
  - **WORKS** if, at one readable point or more, coupling ≥ 1.1 × max(random, 0) and coupling ≥ .11.
  - **UNCLEAR** if PC2 fails, if Mark 1 is not WORKS, or otherwise.
  - Stated beforehand: at e near .22 a 10% difference is below the noise [P], so Mark 2 will probably read UNCLEAR unless e is large.
- **Bed:** fair only if stage 0 passes. The gate rows are judged with the main rows, and Marks 1 and 2 read "UNCLEAR (void gate not passed or not given)" unless they pass.

## 6. Procedure, budget, recount

1. **Stage 0** on the iLab desktop `python` (RTX 4060), outside Slurm, under `nice -n 10` and `timeout 20m`, after checking `nvidia-smi` and `who`:
   `x30.py gate 16 $VO/results/x30/gate16.jsonl`.
   Estimate .09 GPU h. If it fails: `gate 32`, the same way (.09). If that fails: stop and report.
2. **Main stage** (only if the gate passes), two jobs in parallel, on two idle RTX 4060 desktops (`python` and `perl`, both idle at 23:08), under `nice -n 10` and `timeout 50m`:
   - `x30.py run G rows_a.jsonl 1,2,3 201,202`
   - `x30.py run G rows_b.jsonl 4,5,6 203,204`

   Estimate about .35 GPU h each [PLAN section 5].
   - If a time limit cuts a job, the same command continues it, skipping finished items, with save points checked by sha256. This is allowed only while the total stays within 1.5 GPU h.
   - A repeat is allowed only for a program error, and is recorded.
3. **GPU hours** are the wall-clock time of each process; the total is reported.
4. **Judge:** `x30.py judge gate16.jsonl rows_a.jsonl rows_b.jsonl`. It checks completeness first (save 20, reference 20, duplicate 12, groups 60, arms 260, end rows, passed self-checks).
5. **Blind recount:** a fresh agent writes its own program from this file and X27's RULES alone and recomputes every mark from the rows. Marks must agree, and e within .005.
6. **Kept:** rows, the judge output, logs and the recount (a few MB). No weights.

## 7. Forecast (judgement, before the run)

- Gate passes with G = 16: about 3 in 5; with G = 32: about 4 in 5.
- PC1 passes: about 3 in 4.
- Mark 1 WORKS: about 1 in 8.
- Mark 2 WORKS: below 1 in 20.
- The most likely result is a fair FAILS.

## 8. The pre-launch review, and what it changed

One fresh reviewer read this file, `x30.py`, `power.py` and `power.out.txt` at about 23:30 EST. Verdict: "ready after fixes".

**Changed before launch:**
- **Blocker: the rate-0 check tested the curve fit, not the code.** A move-0 arm equal to the reference still reads e of −.04 to .09, because the fit pools flat stretches.
  - The check is now exact equality of readings (section 4.3).
  - The marked reading is the paired e, which removes that zero point.
- **Major: condition (c) ignored the vetoes.** The noise gate at .05 would likely have made a true WORKS unreadable.
  - The duplicates are now paired.
  - The gate is tied to the false-WORKS rate (.075).
  - The joint power to read a WORKS is computed (section 1; power.out.txt section 7).
- **Minor:** the ladder's C is now 166; the rates are G times the move; the positions come from C; marks need the void gate.

## 9. Second round, registered before stage 0's numbers were read and before the main stage

Two more reviews came back while stage 0 was running:
- the earlier review of PLAN and power check (five majors);
- a fast check of the section-8 fixes (one blocker).

Stage 0's accuracy values had not been read. Every item below is now part of the rules; where it differs, it replaces sections 1 to 8.

**Scope and wording.**
- **Groups of 16 is a change of design.** It is one coarse level, 1,568 to 98, not later_levels' nested third level (groups of 4 inside the 392-wide level). Coarser groups see less of each layer and may lower e.
- **All verdict words name "Design A with groups of 16 on Fashion-MNIST".** A FAILS kills that, not the owner's groups-of-4 Design A.
- **Untested,** and named as the next form: groups of 4 on a bed where the quarter-width copy falls short, for example a 392-wide big net with a 98-wide copy.
- **A FAILS is worded with the smallest e it excludes.** With the gates passed, about .15 (the second review's recomputation).

**Positive control.**
- **The PC1 bar was lowered after X27's failure,** from .5 (no basis) to .22 (twice the kill line). This is stated plainly. What PC1 now shows is that the measure is not broken at groups of 16.
- **The planted e* is reported as the build's credit factor κ.** If κ < .5, a FAILS is worded "kills this build (planted credit κ)".
- **Power.** The .995 figure holds for X27's planted mean. With 4 seeds the pass rate at both points is .93, .75 and .44 for planted means of .35, .30 and .25.

**Void gate (stage 0) guards.**
- **G1:** a run whose best accuracy (any τ or raw) lies in the last 20% of its scorings is run again on the same seed and rate for 300 epochs before the bed can be fair.
- **G2:** if the rate with the highest mean best accuracy is the top rate (2e-3), rate 4e-3 is added on all three seeds.
- Extensions count for hits like the first runs.
- **Declared limitation:** τ is in u (30, 100 and 300 u are about 21, 70 and 210 epochs of the 98-wide net), so the long averages lag. The raw weights are scored too, and they cover the short horizon.

**Noise gate and bias, per point** (with 6 paired duplicates per point, sample sd ddof 1):
- **A WORKS** is read only if the sd is at most .075 at every readable point.
- **A FAILS** is read only if the sd is at most .11 at every readable point. Otherwise Mark 1 is UNCLEAR.
- **Bias test:** |median paired duplicate e| must be at most .05 at every readable point. Otherwise Mark 1 is UNCLEAR. This takes over the role of X27's null control; the rate-0 arm stays a pure code check.
- **"At the noise level"** for a WORKS uses the duplicates' spread.

**Mark 2 resolution.** At a point, Mark 2's comparison is read only if |e*(coupling) − 1.1 × max(e*(random), 0)| ≥ 2 × .723 × sd of the paired duplicates. .723 is √(2π/12): a difference of two medians of 6. Otherwise that point cannot be told. Mark 2 FAILS still follows from Mark 1 FAILS.

**Registered changes from LATER and X27,** listed for clarity:
- 4 narrow rates (LATER: 3); the bottom rate is flagged as an edge, like the top;
- 6 real and 4 planted seeds (LATER: 3). The median of an even number is the mean of the middle two, exact only if both are exact and no lower bound lies below them;
- both windows are trailing means of 8 scorings: the arm's at total steps 736 to 848, the reference's at n − 112 to n. Both are taken before the cut and the fit.

**Blocker fixed (fast check).** The judge changed the zero-point entries in place, so every arm read after the move-0 arm (all similar arms and all duplicates) stayed unpaired.
- The zero points are now copied first, and a regression check asserts that every entry is paired. On rows with a perturbed zero point, none of 544 entries is mispaired.
- A zero point that is not exact makes the cell unreadable.
- An incomplete row set writes INCOMPLETE and stops.

**Also noted, numbers unchanged:**
- X27 had 9 cells per point, not 12, so its false-WORKS figures in power.out.txt are somewhat overstated.
- power.py also reads X27's `rows.judge.json`.
- Common random numbers remove image-order noise only for arms that never accept a move. The duplicates stand in for the rest as a proxy, not a proof.
