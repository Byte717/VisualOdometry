# X26: the fair retest of K44. Rules, written before any GPU job or any X26 number

**History**
- First version written 2026-12-24, 21:10 to 21:24 EST.
- Revised after two fresh reviews (code; science) from 21:40 to 21:55 EST, and after a third fresh re-review from 22:10 to 22:20 EST. Findings are listed at the end.
- The made-up-data selftest of `x26.py` passed after each revision.
- No real X26 number exists yet.

**Approval:** the team lead, delegated by the owner (D146), in a message to this session about 21:05 EST, filed as D151 (21:19 EST).
- Budget: a hard cap of 4.2 GPU hours, iLab through Slurm, no download.
- Expected use is about 2.3 to 2.8 GPU hours, above D151's estimate of 2.2 but within the cap.
- The lead's conditions 1 to 6 are all taken in below, and so is the lead's queue note (about 21:35 EST): Slurm only, queued behind X22 and X27, never on shared desktops.

**Why this test.**
- PA1 classed K44 as *borderline*: b_lens .40 [−.16, .73] against its GO bar "interval above 0", reopen item 2 in `reasonedIdeas/other_directions_checks/power_audit/RESULT.md`.
- PA1 found **no proxy flag** for K44. The intervals there are K44's own 90% ones, as printed.
- The lens guess is the larger part of MoGe-2's size error. It carries about 58% of the squared error on DIMED: camera part .112, size part .095 (`experiments/X12_reasoned_ideas/ideas_raw_attack.md`, H2).

**What X26 removes.**
- K44's gate asked indirectly whether C1's branch had learned lens repair, from C1's saved corrections, and that readout could not see its own bar.
- X26 runs the experiment the gate guarded: AMENDMENT_1's X5.2 seed 0. That is the same branch trained on a target made with the true focal, compared with S0 at the home sites.
- **The question changes with it.** X26 answers X5.2's home question, "without lens error in the target, does this recipe read size better?". K44's own question, "did C1 learn lens repair?", stays as K44 left it.

## What stays exactly as reviewed

- **K44's GO bar** (family-equal mean |L| ≥ .03 and b_lens interval above 0) is not decided again. K44's STOP stands as a record. X26 reports b_lens of S0 and X5.2 next to it.
- **The deciding mark** is AMENDMENT_1's home look, unchanged:
  - **go on** if X5.2's b_size exceeds S0's by at least .10, with the paired 90% interval (AMENDMENT_1's level; 2,000 site draws with `default_rng(0)`) above 0;
  - **HOME STOP** otherwise.
  - Words: L = e − e_K, MoGe-2's error with its own focal minus its error with the true focal. a = a run's ln S minus frozen MoGe-2's ln S. Fit a = −b_lens·L − b_size·e_K on home site means, families equal.
- **The code:** the reviewed `code/x5_lens.py` (md5 9fddb596…) and the modules it imports, at the checksums in `x26.py` (EXPECT). `x26.py check` stops if any differs. `c1_score.py` on the cluster is an older version (9af5…) than the repo's. It is used only by steps X26 does not run, so it must not be synced before X26 ends.
- **The recipe:**
  - S0 = `s0_700_0`: C1 configuration (b), 700 steps by D34, seed 0.
  - X5.2 = the same configuration and seed, trained on the new index: C1's lines in C1's order, with only e replaced by e_K, measured with the view's true field of view. The drop rule is not applied again (K44 NOTES.md 1–7).
  - One seed.
- **Home:** the 673 `stop_clean` photos, 147 sites in five families. `last.pt` of both runs. Each run must repeat its own logged last step within .002 per family, or nothing is printed.

## What X26 changes (all in `x26.py`; nothing else)

1. **Where things are written.**
   - x5_lens's results folder is X26's own, `$VO/results/x26`. K44's step-1 stop targets are copied in and made read-only (chmod 444), with sha256 recorded. K44's folder is only read.
   - The steps also write fresh paths:
     - the new index `/freespace/local/$USER/train/c1k` (8 index files and symlinks to C1's JPEGs; `check` asserts it is absent);
     - the run folder `x52_0` in C1's runs folder (log, config, best.json, best.pt, last.pt; about 0.6 GB; asserted absent);
     - a copy `frozen_<new key>.npy` in C1's runs folder. Its name is known only inside `link()`, so it is not asserted absent. A clash would need an earlier c1k, which is asserted absent, and would copy identical bytes.
   - Nothing is written to `/freespace/local/$USER/x26`.
2. **The gate check.** `need('gate', 'GO')` is lifted, because K44 said STOP and these rules reopen it. **No other check is lifted.** No GO file is written.
3. **The depth guard.** `predict.score` already applies the guard (`require`). X26 makes it explicit in the target step and passes the view's id, so a stop names the photo. For a good map the arithmetic is unchanged.

## Feeding (fixed, the lead's condition 3)

- Both runs see C1's own cut (`x5_lens.cut`, which repeats `train_c1.py targets`).
  - View 0 is the largest crop symmetric about the photo's true principal point.
  - View 1 is a seeded crop, also centred there, with scale .6 to 1 and aspect e^±.4.
  - Targets are computed on the crop at source resolution: MoGe-2 at 2,400 tokens, fp16, no mask.
  - The branch reads JPEGs shrunk to a longer side of at most 700, at 1,200 tokens.
- This is a cut, not the whole photo, and it is the same for S0 and X5.2 in every view. Only the target differs, so the feeding question of X16 and X17 cannot explain a difference between the two runs.
- Because the crops are centred on the true principal point, L here is the focal-guess error on centred crops. That matters only when reading the result beyond these runs.
- No benchmark photo and no MoGe benchmark loader are used.

## Data and closed sets

- **Used:** C1's training views and stop views in its seven training families (ARKitScenes, Argoverse 2, CARLA, Hypersim, PanoInfinigen, TartanAir, MetricScenes). No picture of a gate site is opened.
- **Status:** everything is exposed **[E]**. A result can reopen the idea; it cannot establish a method.
- **Not used:** benchmark, reserved, locked, Wanderland or MAN TruckScenes data.
- **Depth guard:** `models.load` is used throughout; `require_saved` does not apply.
  - **A bad map stops the job.** No photo is skipped; the lead decides.
  - A view without e_K (under 50 usable pixels) keeps its old e (K44 NOTES.md 6). More than 10 such views stop the job.

## Controls. All gates must pass before the long GPU steps

**A. On CPU, from C1's saved corrections at home** (seeds b0, b1, b2; K44's own inputs). They follow `x26.py controls`; s is the observed site-level sd of the seed differences, and the noise uses `default_rng(26)`.

1. **Positive, size (the deciding statistic).** Plant −c·e_K onto a seed's own corrections, plus seed-sized site noise (`x3.noise`, sd s·√2, so the site part is about 1.1·s). Use c = 0, .10, .15, .20, with 20 draws for each of the three seeds.
   - **Gate:** at c = .20 (twice the bar), the home rule says go on in at least 80% of the 60 trials.
   - The go-on shares at 0 (a false go-on rate), .10 and .15 are reported as a power curve.
2. **Negative, seed noise.** The three pairs of C1's seeds, with no plant. **Gate:** no pair may reach the bar in either direction: no go on, and no fall of .10 or more with its interval below 0. Which seed comes first is arbitrary. m_C1 = the largest |size rise| is reported.
3. **Negative, lens-drop leak (the deciding statistic).** b_lens is fitted in each family alone on C1's mean arm. Arm 1 = another seed plus b_lens,f·L, which removes that family's lens repair. This imitates a branch that simply drops its lens repair. **Gate:** the home rule says go on in none of the six ordered seed pairs. The leak is reported.
4. **Negative, shuffled focal.** The site-mean part of L is permuted among sites within each family (200 shuffles, seeds 0 to 199); each photo keeps its own deviation. On K44's own arm, at most 10% of the 90% intervals of b_lens may lie above 0.

**Report only:**
- the coverage of a −.40·L lens plant (whether b_lens recovers .40), with noise as in control 1;
- the within-family correlation of L and e_K at home site means.

**B. On GPU, the first step of the job: the exact-recipe seed null.** S0's own seeds 0, 1 and 2 (`s0_700_*`, same recipe, same target) at `last.pt`, through x5_lens's own readout. This costs about 0.1 GPU hour.
- Each run must repeat its logged last step within .002.
- **Gate:** as A2, no pair may reach the bar in either direction.
- m_exact = the largest |size rise| over the three pairs. It is the seed margin used in the reading below.

**If any gate fails:** no further GPU step, and a report to the lead.

**After the run, report only:** b_lens of S0 and X5.2 with the site-level shuffled focal (seeds 1000 to 1199).

**What the controls cannot show:**
- C1's corrections come from a 1,700-step recipe (hold 550). S0 and X5.2 use 700 steps. Gate B covers the exact recipe but only for the same target. Whether a same-seed, different-target pair diverges more than two seeds do is not tested.
- **A training-level placebo is not run.** That would be X5.2 trained on e_K plus L permuted within family. Its targets are arithmetic, but it would need about 1.5 to 1.7 GPU hours more and break the 4.2 cap. Without it, a go on shows that the branch read size better after the target changed to e_K. That the lens error is the cause, and not any change of target spread or robust-loss weights, would need the placebo. It is proposed only after a go on.

## Verdict

- **AMENDMENT_1's word decides what follows.**
  - On **go on**: seed 1 and the dev-half score need a new approval, and so does the placebo.
  - On **HOME STOP**: X5.2 is closed for this recipe.
- **Reading for the lead,** using the PA1 classes, with d = the size rise [value, 5%, 95%] and m = m_exact:
  - **go on** (AMENDMENT_1's word, unchanged). Report-only: "go on within the seed margin" if d's value minus m is below .10;
  - **informative HOME STOP**: d's upper end + m < .10. A rise of .10 is excluded at 90%, with one seed, after the seed margin;
  - **borderline HOME STOP**: any other HOME STOP. It closes X5.2 for this recipe as the mark says, but it settles nothing about the idea.
- **What each result shows:**
  - go on: after the target changed to e_K, this recipe read size better at home;
  - HOME STOP: it did not.
  - Neither is evidence on new data.

## Commands: `run.sh` (ilab1 only, detached)

```
X26_AFTER=afterany:<X22 job>:<X27 job> setsid nohup bash $VO/x26/run.sh > $VO/results/x26_run.log 2>&1 < /dev/null &
```

- `run.sh` runs `check` and `controls` on CPU. Both may be rerun safely: a rerun reports the stored result and writes nothing.
- It then submits **one** Slurm job on ilab1, queued behind the jobs named in X26_AFTER. That job runs, in order and each under its own time limit:
  1. the null (15 min);
  2. the targets (90 min);
  3. the training, `train_c1.py fit` with exactly S0's settings (125 min);
  4. the home look (20 min).
- The limits sum to **4 h 10 min**, under the 4.2 h cap.
- **The first failure ends the job.**
- **GPU hours** come from `sacct` (one GPU).
- **A restart is allowed** only for a step that hit its own limit, and only if the new limit is at most 4.2 h minus the hours used so far minus the limits of the steps still to run. Otherwise stop and report.
  - The target step skips finished family folders.
  - Training cannot restart. Without `last.pt` the run ends as "not finished", never as HOME STOP.
- **Every look writes once.**
- `python $VO/x26/x26.py after` (CPU) follows the job.
- **Identities** (sha256, at the commit of these rules):
  - `x26.py`: in `HASHES.txt` next to this file;
  - `run.sh`: in `HASHES.txt`.

  The cluster copies at `$VO/x26/` must match before `run.sh` starts.

## After the run

1. **Blind recount.** A fresh agent recomputes the home readout from `home_records.jsonl` and the stop targets with its own code, using x5_lens.read's protocol: `default_rng(0)`, families sorted, sites redrawn per family per draw.
   - Point values must agree within 1e-6, and interval ends within .005.
   - The word must agree unless an interval end lies within .005 of its bar. Then the case is reported as "verdict at Monte Carlo precision".
2. **Report to the lead:**
   - the sha256 of these rules, `x26.py` and `run.sh` before running;
   - then AMENDMENT_1's word and the reading;
   - the controls and the seed null;
   - the GPU hours used.
3. **Keep:** the X26 results folder, and the training records of x52_0 (log, config, best.json).
   - `best.pt` and `last.pt` of x52_0 (about 0.6 GB) are kept until the lead decides.
   - `c1k` (links and index files only) is kept with them.

## Odds, written before the run (K44 judge, AMENDMENT_1)

The .10 mark is met in about 0.1% of the judge's made-up worlds without crowding out, and about 77% with it. A PASS of the whole X5.2 is about 2%. The expected result is HOME STOP.

## Review record (2026-12-24, before any GPU job)

- **Code review:** ready after fixes.
  - Two blocking bugs were fixed: a numpy bool broke the JSON write, and write_once opened the file before serialising, so a crash left an empty file. A `%` sign also broke a print.
  - Also fixed:
    - the write paths are now listed;
    - checks on S0, C1's frozen cache and existing targets now run before any GPU job;
    - the jobs are chained;
    - the controls exit non-zero on failure.
- **Science review:** ready after fixes.
  - The planted controls were exact identities, so they are now noisy, at the bar, with a power curve.
  - The photo-level shuffle was lenient and is now site-level.
  - A lens-drop leak null on the deciding statistic was added.
  - The seed null on the wrong recipe was replaced by the exact-recipe null B.
  - The three-way reading was relabelled, and its overclaims removed.
  - The feeding wording was corrected.
  - The depth guard names the view.
  - A restart budget rule and a Monte Carlo tolerance for the recount were added.
- **Re-review:** ready after fixes.
  - The seed gates now look both ways (the review reproduced a −.15 seed difference that passed).
  - The leak gate now runs over all six ordered pairs.
  - The run is one queued Slurm job with step time limits, behind X22 and X27, and survives a two-job cap.
  - `check` and `controls` can be rerun after a dropped session.
  - The seeds are listed.
  - A false go-on rate (c = 0) was added.
  - The wording on the frozen copy, the GPU hours and the leak sign was corrected.
- **Not taken:** a GPU-level placebo arm (cap).
- **Selftest** (`python x26.py selftest`, made-up data, about 6 minutes on a Mac):
  - a .30 rise reads go on, and no rise reads informative HOME STOP;
  - a .15 size difference in seed b1 or b0 makes the controls refuse, and a rerun repeats the stored verdict;
  - a second write is refused.
