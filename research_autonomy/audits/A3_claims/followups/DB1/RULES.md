# A3 follow-up DB1: how much of MetricAnything's lead is specific to DDAD, a set it trained on. Rules

**Status:** written 2026-12-25 by session A3. Frozen when committed together with `db1.py`; the commit id is the freeze. Before the freeze only `db1.py selftest` (made-up numbers) has run.

**Approval:** the team lead, under D146, message of about 01:15 EST on 2026-12-25 ("A3-DB1: APPROVED"), with two conditions taken over here. First, DDAD's unit is its 23 drive groups (`experiments/X20_ddad_second_truth/scene_drives.json`, sha256 9a452c53…). Second, clean challengers come only from documented training lists already in the repository; a run whose list is missing counts as "exposure unknown" and is left out of the clean group (no lookup is routed). Scope: CPU only, stored errors only, one reviewer, a blind recount of the verdict-bearing numbers. Budget: at most .3 CPU hour. Commits by path in this folder only.

**Where it comes from:** idea A3-DB1 in `team_lead/inbox/ideas/IDEAS_a3.md` (cycle 1), answering A3's top major finding F004. MetricAnything is one of the "two still do" and the only clear whole-photo lead. It lists DDAD and Virtual KITTI as training data, and a plain leave-out of DDAD and KITTI also removes MoGe-2's worst set, so it cannot separate exposure from a set effect.

## Question
When DDAD is left out of the seven benchmarks, how much more does MetricAnything's size error ratio against MoGe-2 plus the constant (.0407 ln) worsen than the ratios of challengers whose documented training lists do not contain DDAD? What is MetricAnything's lead with that DDAD-specific part taken out?

## Status of the result: [E], post hoc, description with a registered reading rule
All seven sets are exposed. The idea was formed after the per-set results of Table 5 and A3's finding were known, and a desk value (about −4.5 points from DDAD, in the old additive form) is in the ideas file. Nothing here is confirmatory. "Specific to MetricAnything on DDAD" is an association, not proof that training on DDAD caused it.

## Exposure, from the repository's records only
- **MetricAnything:** DDAD and Virtual KITTI are listed for training (`code/train_overlap.md`, read-first item 3 and the scoring-set table). It is the treated run.
- **Clean on DDAD** (scoring-set table of `code/train_overlap.md`): FoundationGeo-1.1 "test only", UniDepthV2-L "test only", UniK3D-L "not listed". These three form the clean pool. That file's own caveat holds: "not listed" is not "unseen" (above all for UniK3D-L).
- **Virtual KITTI:** no record in the repository gives its status for FoundationGeo-1.1, UniDepthV2-L or UniK3D-L (the KITTI row is about KITTI itself). By the team lead's condition they are "exposure unknown" for it, so **the KITTI masks have no clean pool and are description only**.
- All four models, and MoGe-2, list Argoverse 2, which shares Detroit and the Bay Area with DDAD (`train_overlap.md`, read-first item 4). So D′ measures what is specific to MetricAnything beyond near-exposed peers, not exposure against a truly unseen set.
- The training lists of the other published runs are not in the repository: exposure unknown, left out.

## Data (stored only)
- **Cut photos, camera unknown:** `results/dimed_errors/errors_44runs.npz`, read through `e28_without_diode.read_public` (sha256 prefix checked there). Runs: `metricanything_pointmap`, `foundationgeo`, `unidepth_v2`, `unik3d`, and `moge2` (the published run, as in Table 5).
- **Whole photos (description only):** `results/x22/*.jsonl`, read through `code/x22/judge.py::load` with `judge.value`, X22's coverage rule: a map that covers less than 99% of the measured points counts as lost. A photo lost for any of the five runs is dropped for all of them, and the count is printed. DIODE keeps its cut errors (not run again), as in X22. A description gate compares MetricAnything's whole-photo lead with Table S7 (7.7).
- **Places:** the paper's places on six sets. On DDAD, its 23 drive groups, built with PU1's frozen `pu_lib.DdadScenes` and `pu_lib.drive_groups` (rule "file") from X20's `scene_drives.json`. `db1.py` checks the file's sha256 and that there are 23 groups. The duplicate photo `val/001879/CAMERA_05` gets the unit of `val/000148/CAMERA_05`, as in PU1 (`pu_lib.DDAD_DUP`). A description row repeats everything with the paper's 50 DDAD blocks.

## Definitions (ratio form, scale-free; reviewer, point 1)
- Baseline: MoGe-2 plus .0407 on every photo's signed error e (section 5.4).
- ρ_r(S): run r's mean |e| over the sets S (places equal within a set, sets equal) divided by the same for the baseline. Its lead is 100·(1 − ρ), as in Table 5.
- **Δ′_r(mask) = 100·ln(ρ_r(seven) / ρ_r(seven minus mask))**, in log-points. A run that is better by the same factor on every set has the same Δ′ as an otherwise equal run.
- **D′(mask) = Δ′_MetricAnything − mean of Δ′ over the clean pool.** D′ < 0 means MetricAnything's ratio worsens more without the masked set than the clean runs' ratios do: part of its lead is specific to that set.
- **Adjusted lead** = 100·(1 − ρ_MA(seven)·exp(−D′/100)): MetricAnything's lead with the set-specific part taken out. It still includes whatever Virtual KITTI may bring on KITTI.
- **Intervals:** 10,000 redraws of whole places within each set (`e28_without_diode.means`, its seed 20261223 per set). Every run, every mask and every plant uses the same redraws (paired). Reported as the 2.5 and 97.5 percentiles.
- **Placebo:** each clean run in turn is treated as if it were the exposed run and compared with the other two (mask DDAD). Their three D′ values sum to 0 by construction. They show how far the clean runs spread among themselves.

## Reproduction gate
MetricAnything over MoGe-2 plus .0407, cut, camera unknown, paper places, seven sets, must give 13.8 (Table 5) to within .05 points. Otherwise VOID. The interval is printed as description only: Table 5's own interval came from other draws, and Table S7 gives 13.8 [8.4, 19.0].

## Controls and kill marks
- **K1, placebos:** all three placebo intervals (mask DDAD) must include 0. If one excludes 0, the clean runs do not share one change, the difference in differences is not valid, and DB1 is killed.
- **K2, power (replaces the filed plant; reviewer, point 2):** each clean run in turn gets a home gain on DDAD. Its |e| there is multiplied by the factor that raises its seven-set lead (point value) by the desk size, 4.5 points. That run is then scored as a placebo against the other two. Each planted D′ interval must lie below 0. If one does not, the design could not see a desk-sized part, and a null reading becomes "inconclusive"; a "shown" reading is unaffected.
  - Why the filed plant was replaced: it made MetricAnything's DDAD errors 20% smaller and checked that D moved by the planted amount. That holds algebraically on every redraw (largest gap 4e−16), so it could never fail.
- **K3, precision:** the width of D′'s interval (mask DDAD) must be at most 14 log-points. If K1 or K3 fails, drop the analysis and keep only A3's disclosure wording.

## Reading rule (mask DDAD, cut, camera unknown, drive groups), fixed before the run
- **D′'s interval below 0, and its point value outside the range of the three placebo point values:** "about −D′ log-points of MetricAnything's lead over MoGe-2 plus the constant are specific to DDAD, a set it lists for training, beyond what three challengers without DDAD in their lists lose" [E, cut, U, post hoc]. Then the adjusted lead is read: "still leads" if its lower end is above 0, else "not shown ahead after the DDAD-specific part is taken out". Either way, add "on seven sets with KITTI's possible exposure left in".
- **D′'s interval below 0, but its point value within the placebo range:** "below 0 but within the spread of the clean runs"; not read as specific to MetricAnything (reviewer, point 5).
- **D′'s interval above 0:** "a part of the other sign"; no exposure reading.
- **D′'s interval includes 0:**
  - if K2 fails: "inconclusive";
  - if its lower end is below −4.5: "neither shown nor ruled out (a desk-sized part fits)" (reviewer, point 3);
  - else: "no DDAD-specific part is shown, and one of desk size is ruled out".
- In all cases except the first, the adjusted lead is printed as description only (reviewer, point 4).
- KITTI masks, the paper's DDAD blocks and whole photos are printed as description and do not change the class.

## What DB1 cannot answer (to be said with any use of it)
- It cannot separate exposure from any other DDAD-specific strength of MetricAnything, for example its decoder or its handling of DDAD's tall crops.
- It says nothing on Virtual KITTI and KITTI, and the adjusted lead keeps KITTI's possible exposure in.
- Argoverse 2 overlaps DDAD's cities for all models.
- Three clean runs are a small pool, and model-to-model spread enters only through the placebo range, not through the intervals.

## Run and recount
- `python db1.py selftest` must pass first. The self-test includes a model that is better by the same factor on every set: its D′ must include 0. Then run `python db1.py run` once, writing to `run.out.txt` here, with `OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I`.
- **Blind recount** of the verdict-bearing numbers only, by a fresh agent that reads this file and the data, writes its own program, and does not see `db1.py` or `run.out.txt`. It recounts:
  - the gate;
  - D′ and the adjusted lead for mask DDAD, with intervals;
  - the three placebos and their range;
  - the width;
  - the three power plants;
  - the class.
  
  Agreement: point values within .1, interval ends within .3 (within .6 if it cannot reuse `e28_without_diode.means`), and the same class.

## Review
One fresh reviewer (2026-12-25, about 01:40 EST) read these rules, `db1.py`, the code it imports and `code/train_overlap.md`. It ran only the self-test and checks on made-up numbers. Verdict: "freeze after the fixes". All 10 points are taken over:
1. **D was not scale-free.** A run 20% better on every set gave D +2.1 [+1.3, +3.0]. D now uses the log ratio, and the self-test has that case; it now gives an interval that includes 0.
2. **The plant could not fail.** It is replaced by the power check K2.
3. **K3 is loose.** A "neither shown nor ruled out" reading is added for intervals that reach below −4.5.
4. **The adjusted lead is read only when D′ is shown.**
5. **"Shown" now needs D′ outside the placebo range.** The range is printed.
6. **KITTI's exposure stays in the adjusted lead.** This is said in the reading rule and under "cannot answer".
7. **DDAD unit fixes:** PU1's duplicate-photo rule, a sha256 check, rule "file", a check for 23 groups, and labels that cannot be truncated.
8. **Whole photos use X22's coverage rule.** Lost photos are dropped and counted, with a description gate against Table S7.
9. **The gate checks the point value only.** The interval is description, because Table 5's interval came from other draws.
10. **The clean pool is justified.** UniK3D-L's "not listed" caveat is added.

After the fixes the self-test passes, including the uniform-scaling case (D′ −.28 [−.90, +.33]).
