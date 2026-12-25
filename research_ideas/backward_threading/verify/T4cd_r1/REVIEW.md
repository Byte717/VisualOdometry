# REVIEW T4cd, round 1 (independent reviewer)

Reviewed: `RESULT_T4cd.md`, `code/t4cd_*.py`, `results/t4cd_*.jsonl`, against `SPEC_T4.md` (T4c, T4d) and SPEC.md section 0.
Everything I ran is in this folder. Python: `~/.venvs/orin/bin/python`, CPU, `OMP_NUM_THREADS=1 nice -n 15`.
I wrote nothing outside `verify/T4cd_r1/` and changed no builder file.

## Verdict in one paragraph
Every number in the RESULT matches the records (873 checks, 0 mismatches). Every rerun with the builder's code is
bit-equal (410 of 410 rows). An independent unstacked reimplementation at the builder's picks gives the same marks.
HT14 (WORKS) and HT16 (FAILS for every variant) are robust in every check I made. Two marks are not determined by the
protocol. They flip under an equally faithful unstacked implementation, because the selection sits on near-ties:
HT15 `mlp` - `add` (WORKS becomes UNCLEAR) and the T4d difference (WORKS becomes FAILS). These are blocking for the
wording of the conclusions, not for the recorded numbers.

## 1. What I reproduced (counts)
- **Recompute** (`recompute.py`, `logs/recompute.log`): my own aggregation of the JSONL (only `common.paired_ci` is
  shared). Parameter and MAC counts come from freshly built frozen modules. 873 checks of RESULT numbers: picks and
  tie counts, all HT14/15/16 tables, per-K tables, robustness table, the near-tie table and its pair counts, the
  overthinking tables, per-pass change and |z|, the hop table, the K-bit table, the T3 references, path sizes, all T4d
  tables, the post-hoc T4d table, costs, divergence counts, record counts and code identities. **0 mismatches.**
- I recomputed the base rate b(K, T) from regenerated test sets with my own decoder. It equals the hop rows.
- Code identities stored in the rows equal the current files (`455b2167...`, `f3f21093...`, `0c6b8007...`,
  `a9c93fb6...`). So no script changed after its runs.
- **Bit-for-bit reruns** with the builder's code, same stack layout (`rerun_repro.py`, `compare_repro.py`,
  `logs/compare_repro.log`): **410 of 410 rows equal in every field.** T4c: built-in T3 check 10, finals 40, shared 30,
  stage 2 120 (all 60 runs), near-tie 30 (3 runs). T4d: finals 70 (all 7 arms), stage 2 90 (`mlp`, `lin`, `plain_d7`),
  fresh seeds 20.
- **The T3 reproduction claim holds.** My rerun of the check equals T3's rows in val K 1-3 and test K 1-6 for 10 of 10
  seeds.
- **Independent unstacked reimplementation** (`indep.py`; frozen `Looped` and `MLP`, `torch.optim`, each K group
  run with its own T, my own data generators; `logs/analyze_extra.log`). At the builder's picks, seeds 0-9:
  - P (mean over K 4-6): `rep` 19.97 (builder 19.59), `add` 69.07 (69.06), `lin` 96.16 (96.78), `mlp` 85.43 (85.94).
  - HT14 +49.11 [+47.04, +51.14] WORKS; HT15 `mlp` - `add` +16.36 [+15.02, +17.80] WORKS; `lin` - `add`
    +27.09 [+25.04, +29.13] WORKS; HT16 FAILS for all four (-69.97, -61.67, -56.73, -57.32).
  - T4d at the builder's recipes: `mlp_23_T6` - `plain_d7` +2.03 [+1.33, +2.63] 9/10 WORKS.
  - No row is bit-equal to the stacked runs, as expected. Per seed, P moves by up to 6.8 points (`add`), so single
    seeds are rounding-sensitive. The seed means agree within 0.7 points at the builder's picks (up to 1.3 points at
    the other recipes I ran both ways).

## 2. Mismatches
None beyond rounding.

## 3. Checks against the SPEC (all passed unless said)
- Data seeds: val K 1-3 with 90,000 + 100 s + K; test K 1-8 with 80,000 + 100 s + K; stream 70,000 + s. My own
  generators give exactly the builder's val and test sets (seeds 0, 5, 9, 100, 102 checked), and test K <= 6 equals
  T3's sets.
- Nothing is chosen with K > 3 or with test. Stage-2 rows hold no test field (T4d rows hold only `test_majority`, the
  majority rate of the test labels). Picks recomputed by my own rule from val floats and from exact counts: same picks.
- Pair (2, 3) in every T4c and T4d loop row (the T3 check uses T3's `mlp_12`, as intended); `lin` F = 0, `mlp` G2 = 0 and c2 = 0, `add` alpha0 = 1 and trainable (asserted at
  construction in `indep.py`).
- Primary metric = mean of acc(K, K) over K 4-6 per seed, paired by seed. HT16 = mean over K 1-3 of
  acc(K, K + 2) - acc(K, K). The verdict words follow the marks.
- T4d matching: `plain_d7` has exactly the loop's 30,152 parameters; `plain_d25` has exactly its 103,424 MACs.
- RESULT 4.6 ("the K-bit columns of layer 1 stay at init"): true. In all 80 T4c nets with i = 2, the layer-1 columns
  of the K = 4-8 bits equal the init exactly (`kcols.py`, `logs/kcols.log`). In the i = 1 check nets (T3's `mlp_12`)
  they move by up to 0.15.
- Figure data (`figures/t4cd_extrap.csv`, `t4cd_pchange.csv`) equal the JSONL.

## 4. BLOCKING issues

### B1. HT15 `mlp` - `add` is not determined by the protocol (WORKS under one faithful implementation, UNCLEAR under another)
- Why: val at K <= 3 saturates. `add` has 2 recipes at 18,000 of 18,000, `lin` 5, `mlp` 5. Float rounding decides
  which recipes reach exactly 18,000. The tie rule then picks. In the builder's code the tie rule is read literally:
  fewer steps, then the smaller lr across optimisers, then SGD before Adam. Adam's lrs (0.001, 0.003) are smaller than
  every SGD lr, so an Adam recipe that reaches 18,000 wins the tie.
- My unstacked stage 2 (`indep.py c_s2`, 60 runs) moves recipe totals by a median of 4-99 answers per variant. It
  picks `add` Adam 0.003 / 20,000 (tied with SGD 0.01 / 20,000 at 18,000; builder 17,975) and `mlp` Adam 0.003 / 5,000
  (tied with SGD 0.01 / 5,000 at 18,000; builder 17,993). `lin` keeps its pick. `rep` moves to SGD 0.01 / 20,000.
- Fully unstacked protocol (my picks, my unstacked finals, seeds 0-9; `logs/analyze_protocol.log`):
  - HT14 `add` - `rep` +74.25 [+72.75, +75.73] 10/10 WORKS.
  - **HT15 `mlp` - `add` -2.25 [-5.52, +0.78] 4/10 UNCLEAR** (builder: +16.88 WORKS).
  - HT15 `lin` - `add` +2.02 [+0.19, +3.61] 8/10 WORKS (builder: +27.72).
  - HT16 FAILS for every variant (-71.22, -57.32, -56.73, -56.41).
- The builder's own stacked runs at those picks give the same picture: `mlp` - `add` -0.41 [-2.24, +1.39] 5/10
  UNCLEAR; `lin` - `add` +3.34 [+2.66, +3.96] WORKS; HT14 +74.80 WORKS.
- A third faithful implementation (the builder's code with one 5-net stack per tuning seed, `alt_stack.py`) keeps the
  builder's `add`, `lin` and `mlp` picks, so its marks equal the builder's. Under the other reading of the tie rule
  (SGD before Adam, then lr), the unstacked picks of `add` and `mlp` equal the builder's too
  (`logs/analyze_alt.log`). So the HT15 `mlp` mark depends on rounding together with the literal tie rule.
- What the RESULT says now: it reports HT15 WORKS for both, and "new layers on the backward path extrapolate better
  than plain add". Section 4.3 shows that some near-tied pairs FAIL, but it does not say that a faithful
  implementation actually picks such a pair.
- Suggested fix (wording only; the recorded numbers are right):
  - Keep HT15 `mlp` - `add` WORKS as recorded, and add: "not determined by the protocol: an unstacked rerun of the same
    protocol picks `add` Adam 0.003 / 20,000 and `mlp` Adam 0.003 / 5,000 (exact val ties at 100%, broken by the
    lr rule), and then `mlp` - `add` is UNCLEAR (-2.25 unstacked; -0.41 with the stacked runs at those recipes)."
  - `lin` - `add` WORKS in every implementation, but its size is +2.0 to +27.7 points depending on the pick. The
    summary's "+27.72" should carry that range.
  - The conclusion should read: `lin` beats `add` in every implementation; whether `mlp` beats `add` depends on the
    recipe pick, which val at K <= 3 cannot make.

### B2. The T4d mark is not determined by the protocol (WORKS with the builder's rounding, FAILS with an unstacked run)
- The best loop is picked on val: `mlp` 8,851 vs `lin` 8,749 of 15,000, a margin of 102. T3's round-2 review measured
  rounding moves of a median 49 and up to 232 answers. Deviation 6 says "No ties occurred in T4d (smallest gap 62
  answers), so the choice had no effect". That holds for exact ties only.
- My unstacked stage 2 of all four loops (`indep.py d_s2`) gives `lin` 8,793, `mlp` 8,660, `add` 8,482, `rep` 7,687.
  The best loop becomes `lin`. Its plain-param control is `plain_d6`: path 4,096 / 4,160 rounds to 1 extra layer, so
  25,992 vs 25,928 parameters.
- Fully unstacked T4d protocol (`plain_d6` stage 2 picks Adam 0.003 / 20,000, 8,736): **`lin_23_T6` - `plain_d6`
  -0.35 [-0.97, +0.33] 3/10 FAILS** (lin 58.35%, plain_d6 58.69%).
- The builder's own stacked code with `lin` as the best loop (`extra_checks.py plain6`: `plain_d6` stage 2 and finals,
  10-net stacks) gives the same answer: `plain_d6` picks Adam 0.003 / 20,000 (8,847); `lin_23_T6` - `plain_d6`
  **-0.44 [-0.99, +0.00] 3/10 FAILS**.
- The 5-net-stack variant of the builder's code gives the builder's totals (8,851 vs 8,749), so it keeps `mlp`.
- So the pre-registered T4d mark depends on which of two near-tied loops the pick lands on. `mlp` beats `plain_d7`
  robustly (+1.41 stacked, +2.03 unstacked). `lin` does not beat its own control in either implementation.
- Suggested fix: keep WORKS as recorded and add "not determined by the protocol: the best-loop pick is a near-tie
  (102 of 15,000); an unstacked rerun picks `lin`, and `lin` - `plain_d6` FAILS (-0.35 unstacked, -0.44 stacked)."
  Change deviation 6's "so the choice had no effect" to say this. Summary line and key finding should say the same.

## 5. Non-blocking issues and wording fixes
1. **The K-input claim holds and can be made sharper** (`extra_checks.py kswap`, builder nets, read-only).
   - On the K = 1-3 test sets, swapping the K bit to another trained value changes 0.01% (`lin`), 0.22% (`mlp`) and
     0.67% (`add`) of predictions. So "ignore the K input" is right for trained K values. `rep` changes 12%.
   - On K = 4-6 the never-trained bit costs more than 4.6 shows. Zeroing it is itself an input never seen in training.
     Setting the bit to K' = 3 gives P = 82.31 (`add`), 99.20 (`lin`), 96.59 (`mlp`), against 69.06 / 96.78 / 85.94
     with the normal input and 75.33 / 98.02 / 92.66 zeroed. Suggest adding one sentence to 4.6.
2. Summary line 37: "every arm sits near 58-60% test accuracy". `rep` is at 53.66% and `plain_d25` at 47.34%. Say
   "the loop, plain-same and plain-param".
3. Loop vs `plain-same` in T4d. The summary says the loop is "level with the 5-layer net". The fresh-seed check is
   WORKS (+0.70 [+0.02, +1.44]), and my unstacked rerun on seeds 0-9 gives +1.22 [+0.70, +1.73] WORKS. The primary
   seeds (+0.83) and 80,000 steps (+0.28) are UNCLEAR. Say "0.3-1.2 points ahead; UNCLEAR on seeds 0-9 and at 80,000
   steps, WORKS on fresh seeds and in an unstacked rerun". The builder's JSON key finding ("not clearly ... +0.70
   fresh") should name the fresh-seed WORKS.
4. 4.3 says the two `add` recipes with a sd near 25 were not looked at. Per-seed P: SGD 0.03 / 20,000: 90.1, 90.9,
   81.5, 27.4, 94.0, 91.8, 84.2, 57.6, 62.5, 25.8; SGD 0.03 / 5,000: 84.7, 80.7, 79.7, 31.4, 89.1, 90.6, 69.4, 35.6,
   36.2, 27.4. Seeds 3 and 9 are at 26-31% in both; seeds 7 and 8 are at 58-63% (20,000 steps) and 36%
   (5,000 steps).
5. Tie rule. With no lr shared between SGD and Adam, the literal "then SGD before Adam" can never apply. State this and
   the reading used, because it decides B1.
6. 4.5, "for the injected loops, the overthinking drop is what a one-hop-per-pass machine must show": true for `lin`
   (43.41 vs 43.66) and `mlp` (42.57). `add` is further off (38.19). Say "for `lin` and `mlp`".
7. Section 8: "(pi, s) inputs almost surely all seen". At 5,000 steps (the `lin` and `mlp` picks) about 0.1% of
   (pi, s) pairs are unseen in expectation (T3 4.6). "Almost all" is more exact.
8. Built-in check (b) in `t4cd_extrap.check` passes if at least 2 of 10 seeds are bit-equal. The run had 10 of 10, so
   no effect; a strict check would require 10.
9. Per-seed rounding sensitivity: at the same recipe and seed, unstacked and stacked P differ by up to 6.8 points
   (`add`). Only seed means should be read. Not a defect; worth one sentence next to deviation 1.

## 6. Process notes (mine)
- Runs: 4 bit-for-bit lanes, 3 unstacked lanes, the alt-stack runs and extra checks; all exit 0; no `error` rows.
  Logs in `logs/`.
- Once, a read-only JSON field listing (`python -c`, a few seconds, no training) ran while my two rerun lanes were
  running. So for a few seconds I had 3 Python processes. Every other time there were at most 2.
- `indep_smoke_c_final_lin_s0.jsonl` is my timing smoke test (1 row), not used in any number.

## 7. Files (this folder)
- Recompute: `recompute.py` -> `logs/recompute.log`.
- Bit-for-bit: `rerun_repro.py`, `laneA.sh`, `laneB.sh`, `rerun_*.jsonl`, `compare_repro.py` ->
  `logs/compare_repro.log`.
- Unstacked: `indep.py`, `laneC.sh`, `laneD.sh`, `laneE.sh`, `laneF.sh`, `indep_*.jsonl`; `analyze_extra.py` ->
  `logs/analyze_extra.log`; `analyze_protocol.py` -> `logs/analyze_protocol.log`.
- Third implementation (5-net stacks): `alt_stack.py`, `alt_stack_{c,d}.jsonl`; `analyze_alt.py` ->
  `logs/analyze_alt.log`.
- Extra checks: `extra_checks.py` (`plain6.jsonl`, `kswap.jsonl`), `kcols.py` -> `logs/kcols.log`.
- Helper: `vrec.py`.
