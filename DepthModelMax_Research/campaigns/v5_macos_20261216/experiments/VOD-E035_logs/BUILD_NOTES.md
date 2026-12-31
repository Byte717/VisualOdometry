# VOD-E035 driver: build notes

Authority: Amendment 35 in `experiments/VOD-PREREG.md`. The registered experiment has not been run. No arm was scored
against ground truth and no dev_select or dev_estimate frame, prediction or label was read during the build or the fixes.

## Needs a decision or an action by the lead

1. **VOD-E036 is stopped and needs a resume.** Its own guard stopped it at update 251 of 1000 (21:58:47, swap grew
   816 MiB > 768). This happened while my 132-frame memory check was running beside it, so I probably contributed. Its checkpoint
   `latest.pt` was saved at update 251. I did not restart it. E035 refuses to start while it runs.
2. **Solve budget.** The constrained knapsack uses 37,128,192, not the 37,129,728 of Amendment 35 section 4, because the
   same section also requires H0's parameter count or fewer. This changes the selected allocation. The code-event line
   carries the note. Append it before the knock-in.
3. **Swap limit.** It is unchanged: 768 MiB. The driver now restarts by itself after a memory stop, each time with a new
   swap baseline (rules below). If that is not acceptable, start it with `E035_GUARD_RETRIES=0`. Addendum 36.1 loosened
   the same limit for E036. I did not copy that here.
4. **Stray files.** The build created `experiments/VOD-E035_logs/` (`driver.log`, `driver.pid`, `identity.json`,
   `identity.log`, `status.json`, empty `done/`) by an early mistake. They are not results. Move them aside before
   installing. The stale `driver.pid` can no longer block a start.

## Install and run

1. Copy the 8 driver files, `tests/` and this file (not `smoke/`) to `experiments/VOD-E035_logs/`.
2. Run `python e035lib.py code-event` in that folder and append the printed line to `events.jsonl`. After any later edit
   of a driver file, every registered stage HOLDs until a new line is appended.
3. Connect the charger, then run
   `bash /Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E035_logs/run_e035.sh --detach`
4. Watch with `monitor_e035.sh --follow 30` in the same folder.

The same command resumes after any stop. `--until gate` stops before any label or dev frame is opened. On battery power
the start is refused unless `--on-battery` is given.
Exit codes: 0 done, 10 check failed, 11 another job or the detached run did not stay up, 12 HOLD, 13 memory or disk
guard, 130 signal.

## Design

| Stage | What it does |
|---|---|
| identity | pinned sha256s, vodepth identity, code event (runs every time) |
| folds | freezes `folds.json`; never rewritten |
| knockin | 23 variants per train frame; null must be exact; `all` must equal H0 run directly (one frame per family) |
| sw | w = 1 regression, then one allocation per fold and one for all groups |
| buildcheck | rebuilds H0 through the SW build path; must give digest 13b3f268 |
| fold0-2 | H0, A, W, P fitted on the other folds and read on the held-out frames |
| gate | G35a, G35b, admission; `decision.json` is written read-only and never replaced |
| reads | final arms built and frozen by digest, primary saved, then controls and arm rows on dev_select |
| trainread | H35b from the held-out predictions frozen at the gate |
| verdicts | H35a, H35b, Use rule, null reading, descriptive tables |

`reads`, `trainread` and `verdicts` HOLD without `decision.json`. The code identity is asserted at the start of every stage.

**Done records.** `done/STAGE.json` holds the digests of the six Python files and the sha256 of the stage's inputs and
outputs. They are checked before a stage is skipped, and every stage checks all earlier ones. Any difference is a HOLD.
If a driver file must be fixed in the middle of the run, finished work counts only if the new code event names its core
id: `python e035lib.py code-event --accept-core ID`. The gate checks the code of every fold again and `decision.json`
records it.

**Memory stops.** Limits: free memory < 20 %, or swap growth > 768 MiB. They are also checked every 5 s inside a HYB
build, and room for the build is checked before it starts. After a stop the driver waits for three steady readings with
55 % free, swap at most 4,096 MiB above the first start, and no other vodepth job. Then it restarts the stage. At most 5
restarts per run and 2 h per wait. A disk stop is final.

**Temporary resume files.** The built SW model (0.9 GB) and each refitted block are kept in `vod/cache/e035_resume/`
until the stage has finished, then deleted. They are bound to the code and inputs, and checked by sha256 and digest.
They are skipped if the disk cap has no room. No fold model stays on disk after its stage.

## Choices where the registration was silent

1. Final arms use all 33 groups for weights and refit.
2. Inner folds are assigned again inside each fit set (per family, in hash order, round-robin) and frozen in `folds.json`.
3. eps selection: the weights of each inner path exclude its own held-out groups. The eps of a block is shared by all
   paths and chosen from the pooled error, so it is not fully nested. All of this stays inside the fit groups.
4. Solve budget: see above. The digests that 37,129,728 would give are recorded. The regression uses 37,129,728.
5. Rank floor: rank >= H0 rank / 2 exactly (23 -> 12). The trust region is per matrix, or per composed MLP. An item with
   error 0 in H0 must stay at 0.
6. The refit weights tokens equally over frames; there is no extra family balancing.
7. G35b: rms = root of the equal-family mean of family mean squares; |mean| = absolute equal-family mean of family means.
8. Each variant's variance uses its own mutual mask with the teacher mask; under 50 pixels is a failure, not an exclusion.
9. U depth of H0, A and P on held-out frames is saved at the gate and pinned by sha256 in the fold files, which
   `decision.json` pins. H35b reads these, so no fold model is rebuilt after the decision. Not model tensors.
10. H35b common mask = primary and H0. Dev common mask = all rows read. H35b frames under the pixel minimum are listed.
11. W is also gated, for information; it can never be primary.
12. A missing bootstrap bound gives "not estimable" and fails the gate. It never gives a verdict.
13. The saved primary holds raw O3 weights. Apply the rescale of section 8 before export, heal or fp16 use.

Limitation: the 48 closed-form statistics frames are the same in every fold, as registered. All 48 are train frames, in
26 of the 33 groups, with 19 / 20 / 9 in outer folds 0 / 1 / 2. "Held out" therefore covers the SW weights and the refit,
not those statistics. H0 has the same exposure. `decision.json`, `h35b.json` and the verdict files say so.

## Review findings and what was done

| Finding | Result |
|---|---|
| swap guard ends the chain at a build (blocking) | real; bounded restarts, resume files, checks inside and before the build |
| `--detach` claims success; BUSY matches any text (major) | real; start checks run in front, the reached state is printed, only Python jobs match |
| done markers hold only a time; gate pools code versions (major) | real; digest-bound records, gate and decision check the code |
| solve budget not on record | real; note in the code event and `sw.json` |
| independence statements too strong | real; reworded, caveat in H35b and verdicts |
| map.json recipe fails for 2 shared tensors | real; `package_keys` names every tensor, reload check uses the package file |
| old failure reason reported | real; only lines of the present attempt, or the signal number |
| stale or reused driver.pid | real; command line is checked, file removed at exit |
| no sleep prevention | real; caffeinate while the driver runs, battery HOLD |
| damaged primary not noticed on resume | real; checked by sha256 and written again |

Not taken: stopping on swap growth only when free memory is also low. It would loosen the given limit.

## Tests and smoke

- `tests/test_e035.py`: 62 passed, 0 skipped. Run with
  `E035_REPO=/Users/Shared/Code/Projects/VisualOdometry python -m pytest -p no:cacheprovider tests/test_e035.py`.
  The runner tests use stub tools in a temporary fake repository.
- Smoke chain on the present driver files: 6 train frames, blocks 5-6, fold 0 only, forced admission, invented depth
  labels. All its stages finished and a second run skipped all of them. Its numbers are not results.
- It ran beside VOD-E036 and was stopped on purpose in fold0 after the first refitted block. The resumed run took the
  model and the block from the resume files. Arms A, W and P are bit-identical to those of the earlier uninterrupted smoke,
  and so are the final arms and the saved tensors.
- Real memory stops (a pre-build room check that was set too high, since corrected) went through wait and restart.
  A real code edit between two runs gave the HOLD.
- `tests/memcheck_refit.py` repeats the 6 smoke frames to the registered size. At 132 frames, free memory fell from 62 %
  to 35 %, beside VOD-E036. A second 132-frame check was cut off when system swap jumped by 1 GB within 3 s.

Not exercised with real models: fold1, fold2, blocks 7-18 on student paths of an SW build (13 to 15 ran on H0 copies), a
restart after a swap stop, and rewriting a lost primary (tested with stubs). The no-admission branch of the stage scripts
is untested; its rule is unit-tested. The `rows_eq.py` check of the H0 dev row was not run.

## Runtime

Measured beside VOD-E036: knock-in 20 s per frame (12 s alone), HYB build 5 to 6 min (4 min alone), refit 20 s per block
at 44 frames. Extrapolated for a run alone: knock-in 26 min, 5 builds 20 min, 8 refits up to 90 min, the rest 15 min.
Total about 2.5 h, or 3 h with contention. Waits after memory stops come on top.
