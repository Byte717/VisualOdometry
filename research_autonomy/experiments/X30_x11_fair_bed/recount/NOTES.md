# X30 blind recount: readings of the rules (written before the program ran)

Recounter: a fresh agent, 2026-12-25. Program: `recount/recount.py` (own code, from
X30 `RULES.md` and X27 `RULES.md` only). Output: `recount/recount.out.txt`.

Files opened: X30 `RULES.md`, X27 `RULES.md`, the row files `gate32.jsonl`,
`gate32_ext.jsonl`, `gate32_4e3.jsonl`, `gate32_4e3ext.jsonl`, `rows_a.jsonl`,
`rows_b.jsonl`, and (context for the ladder only) `gate16.jsonl`. Before writing this
file I looked only at the structure of the rows (kinds, keys, counts, step positions,
start/end times), not at any loss, accuracy or e value.

## Constants (G = 32 via the ladder)
- C = 166 (section 2 ladder). 4C = 664, 32C = 5,312, 4C + 200 = 864.
- e = (n* - 864) / 5312. n* = 0 gives e = -864/5312 = -0.16265.
- Readability positions from C (section 2 "general rule"): real bed e = .26 position
  864 + .26 x 5312 = 2,245.12 steps; planted bed e = .22 position 864 + .22 x 5312 = 2,032.64.
  The cut (a scoring step, a multiple of 16) must be >= that number, on every seed.
- Break-even in work: from the start row's costs, cycle = 1.7824 u, 4 big steps = 1.0 u,
  so 32 e x .25 u = .7824 u gives e = .0978 (rules: "about .098").
- Narrow moves of the grid: 1.5625e-5, 6.25e-5, 2.5e-4, 1e-3. The move-0 arm (random
  groups) is the zero point, not a fifth grid entry: it is excluded from the best-move
  choice (its paired e is 0 by construction).

## Window, cut, fit, n*
- Arm (and duplicate) loss = mean of its 8 readings (common steps 88..200, i.e. total
  steps 752..864) of the yardstick column (dev-A loss = column 1, probe loss = column 3).
- Windowed reference at scoring n = mean of the raw scorings at n-112 .. n (8 scorings);
  fewer (all from 0 to n) before n = 112.
- Cut: the windowed reference's lowest value, first index if tied (section 3 of X30
  replaces X27's centred 5-scoring mean). As a diagnostic only, the program also
  prints the cut under X27's centred-5 rule applied to the windowed curve; it does not
  enter any mark.
- Fit: unweighted least-squares non-increasing fit (pool adjacent violators) on the
  windowed values at n = 0, 16, ..., n_cut.
- n*: first n where the fit is <= the arm's loss L, linear between scorings:
  n* = n[k-1] + 16 (fit[k-1] - L) / (fit[k-1] - fit[k]).
  L >= fit(0) gives n* = 0 (exact). Non-finite L gives n* = 0 and is reported.
  L < min(fit) (strictly) gives a lower bound n* = n_cut.

## Yardstick (per bed and point)
- dev-A loss if the cut of the windowed dev-A reference is >= the position on every
  seed of that bed (6 real, 4 planted); else probe loss under the same test; else the
  point is unreadable. The duplicates use the real bed's yardstick at that point.

## Paired e
- paired e = e(arm) - e(move-0 arm), same bed, seed, point, yardstick.
- arm exact and zero point exact: exact. Arm a lower bound, zero point exact: lower
  bound. Zero point not exact: that seed's paired entry is unreadable, and any median
  using it is unreadable (rules 9: "makes the cell unreadable").

## Medians with bounds
- Even n: mean of the two middle values (ordering by value or bound; at equal value an
  exact entry sorts before a bound). Exact only if every entry at sorted positions
  0 .. n/2 is exact (i.e. both middle entries exact and no lower bound below them);
  otherwise a lower bound.
- Best move per grouping: the largest median value (value or bound, as a number); exact
  ties go to the smaller move. Edge flag if the best move is 1.5625e-5 or 1e-3.

## Comparisons with bounds (X27 section 3)
- "x >= t": true if value or bound >= t; false only if exact and < t; else cannot tell.
- Best of the three groupings ">= t": true if any grouping is true; false only if all
  three are false; else cannot tell.
- "coupling >= 1.1 max(random, 0)": true if coupling (value or bound) reaches it and
  random is exact; false if coupling is exact and below 1.1 max(random value or bound, 0);
  else cannot tell.
- A comparison that cannot be told never counts toward a FAILS or a failed control; a
  control that is not true is "not passed" (Mark 1 / Mark 2 then UNCLEAR).

## Controls
- PC1 (planted, paired e*): max(e*(coupling), e*(similar)) >= .22 at both points;
  an unreadable planted point fails it.
- PC2 (planted): coupling >= 1.1 max(random, 0) at both points (bounds rule). The
  Mark 2 resolution rule of section 9 is read as applying to Mark 2 only (no
  duplicates exist on the planted bed).
- Rate-0 check: all 20 move-0 arms (both beds): alpha_ones == 0, and each of the 8
  readings' dev-A loss, dev-A accuracy and probe loss equals the raw reference
  scoring at total step 664 + common step, with |a - b| <= 1e-9 x max(|a|, |b|).
  Unpaired e of these arms printed as zero points.
- Noise gate (section 9 replaces 4.4): per readable real point, sample sd (ddof 1)
  of the 6 paired duplicate e. WORKS readable only if sd <= .075 at every readable
  point; FAILS readable only if sd <= .11 at every readable point. The pooled 12-value
  sd of 4.4 is printed for information only.
- Bias test: |median of the 6 paired duplicate e| <= .05 at every readable real point.
- kappa: read as the planted bed's best e* per point (the PC1 quantity,
  max(e*(coupling), e*(similar))); the FAILS wording uses the smaller of the two
  points' kappa ("kills this build" if < .5). All three groupings' planted e* are printed.

## Marks
- Mark 1 WORKS: void gate fair, rate-0 passes, PC1 passes, bias passes, WORKS noise
  gate passes, and best e* >= .11 (true) at one readable real point or more.
- Mark 1 FAILS: void gate fair, rate-0, PC1, bias pass, FAILS noise gate passes, both
  real points readable and "best e* >= .11" false (all exact, below .11) at both.
- Otherwise UNCLEAR. Void gate not fair: "UNCLEAR (void gate not passed or not given)".
- Mark 2, precedence as read: void gate not fair -> UNCLEAR (void gate ...); Mark 1
  FAILS -> FAILS ("still follows from Mark 1 FAILS"); Mark 1 not WORKS -> UNCLEAR;
  PC2 not passed -> UNCLEAR; then per readable real point: the comparison is told
  only if |e*(coupling) - 1.1 max(e*(random), 0)| >= 2 x .723 x sd_dup(point) (and
  the bounds rule tells it); FAILS if "coupling >= 1.1 max(random,0)" is told false at
  both points; WORKS if at one point or more it is told true and coupling >= .11 is
  true; else UNCLEAR.
- Verdict words name "Design A with groups of 32 (49-wide copy) on Fashion-MNIST": the
  rules name groups of 16, the registered first rung, but the ladder moved to G = 32.
  A FAILS states the smallest excluded e as the rules' registered "about .15" (computed
  by the review for the G = 16 plan; not recomputed here), with kappa wording if
  kappa < .5, and says the owner's groups-of-4 Design A is untested.

## Void gate (G = 32)
- Runs: the 49-wide net, seeds 1-3, rates 5e-4, 1e-3, 2e-3, 150 epochs (gate32.jsonl).
  Each curve row: [u, acc tau30, acc tau100, acc tau300, acc raw]; all 201 rows are
  treated as scorings. A run "finished" if its row exists with the full step count of
  its epochs (58,593 for 150, 117,187 for 300) and 201 scorings.
- Hit: two consecutive scorings >= .89825 in the same column (per tau or raw). The
  looser reading (any column in each of two consecutive rows) is printed too; the gate
  verdict uses the looser one if they differ (conservative for "fair").
- Hits are counted on every gate row given (base, extensions, 4e-3 runs and their
  extensions), including extensions the guards did not require ("extensions count for
  hits like the first runs"). Hits on the required set only are printed too.
- G1: a run's best accuracy = max over all 4 columns and all rows. "In the last 20% of
  its scorings" read as: some row attaining that max has u >= .8 x u(last row) (any
  occurrence; the first-occurrence reading is printed too). Such a run requires a
  300-epoch run on the same seed and rate. G1 applied to the base runs and to the
  4e-3 runs; not applied again to extensions (the rules give one extension).
- G2: per rate, mean over the 3 seeds of the base runs' best accuracy; if the highest is
  2e-3, 4e-3 is required on seeds 1-3 (and G1 then applies to those runs). G2 is not
  iterated beyond 4e-3; if 4e-3 has the highest mean, that is printed as a top-edge flag.
- FAIR only if all required runs exist and finished, and no given run hits.
- Process notes (from start/end times only): the 300-epoch and 4e-3 jobs started before
  the base job ended, i.e. pre-emptively; gate32.jsonl and gate32_ext.jsonl each have
  two start rows (a resumed job). Extra runs can only add hits, so this does not make
  the gate easier to pass.
- Context only: gate16.jsonl is read to confirm that G = 16 failed (the ladder's
  condition); it does not enter any G = 32 number.

## Completeness
- Main rows: save 20, reference 20, duplicate 12, groups 60, arm 260 (every
  (bed, seed, point, grouping, move) of the grid plus the move-0 arms exactly once),
  one end row per file, every check row passed, start rows g = 32 and C = 166, arms
  with C 166, common 200, 5,312 narrow and 864 big steps, readings at 88..200.
  Two start rows per file (a resumed job) are allowed by the rules.

## Addendum, written after the single run (nothing above was changed)
- `recount.py` ran once (`~/.venvs/orin/bin/python -I recount.py`, exit 0). No rerun.
  Before that run, and before any value was seen, three guards for unreadable medians
  were added (None checks in kappa, Mark 1 best e* and Mark 2); they did not trigger.
- Reading left open, not computed: G1 could also be read per column ("the best of any
  one tau or raw column lies in the last 20%"). The long-tau columns tend to peak late,
  so under that reading run (seed 1, rate 4e-3) might need a 300-epoch run that the rows
  do not contain. Under the reading registered above (the run's single best over all
  columns, any or first occurrence) every required extension is present. The run's own
  choice of extensions (all 9 base runs, and 4e-3 on seeds 2 and 3) matches neither
  reading exactly; extra runs only add chances to hit, and none hit.
- Ties in the best-move choice were exact zeros: arms whose cycles never accepted
  (alpha = 1 in no cycle) equal the reference exactly, so their paired e is exactly 0.
