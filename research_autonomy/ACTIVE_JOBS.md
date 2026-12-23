# Active work
State at 2026-12-23 14:07 EST. The cluster login is open since 13:50.

## 1. State at 14:07 EST (login open since 13:50, ticket valid to 2026-12-24 13:36)
**Done:** S0 (700 steps for all prototypes, D63). K3 NOT READ, K4 KILL, K40 NOT SHOWN, K50 number only, K25 KILL, K44 STOP, so X5.2 is not trained (D63, D64).

**Running on ilab1 (Slurm)**
- K41 is done: PASS, 407 hosts (D75). Nothing of it runs. Its cut pictures in `/freespace/local/$USER/x4/K41/full` on ilab1 are needed by K1b: do not remove.
- K1b: scored once 15:13 EST (D86). Nothing of it runs.
- 2101402 `x1_K2`: started by the K2 agent of `wf_0a37b9eb-9a4`; that agent scores it.
- `x2_k22` (heads 3,4 in 2101739; ensemble to be started again after two leftover maps are redone, D79): the average's error and the heads of K22, trained by folds; no score (`score` is a step of its own, for the lead, after review and commit). It reads K3's features through links: do not remove them.
- K23 is done (D78): part A reached its mark, B, C and D missed. Nothing of it runs.
- K24 (do more places help?): workflow `k24-more-places`, started 14:44; amendment, opponent, build, review; no training before the lead commits.

**Workflows (do not start again)**
- `wf_b197b71e-113` K22 (build, review, repair; stops before the score). It runs because K3 was not read (its amendment). The lead commits the code, then runs the one scoring command.
- `wf_0a37b9eb-9a4`: K2 running; K3 and K4 are reported and committed. `wf_0be316e2-7d1`: K11, K13, K18. `wf_252da359-aff`: K23. `wf_ee83051e-70b`: statistics of the ruler error, repair. `wf_f4d9f5eb-5cf`: judge, opponent and final wording for the open readings of section 5. Finished: K50 build, scoring code, truth code.
- **Commit reviewed code before each scoring run (D47).** The state of 13:51 is in fd77eea; K11 and K18 changed since.

K53 is scored (D87). **Queue:**; K22 scoring; K23 scoring; rehearsal of claim 1 on DDAD and Argoverse 2 (.1 GPU hour) once its code is final. Dropped or closed on paper: K47, K16, K51 (D74).

**Dataset session (ilab3):** chain running since 13:51. The ruler-only scenes come first, because the ruler error decides whether claim 1 is run.
- **Complete at 14:00:** TruckScenes, scored places (3,300 files, by its own check). Wanderland ruler scenes: 40 of 40, 26 groups; names and file sizes checked by the lead against `groups/wanderland_ruler40.json`.
- **Also complete:** ruler trucks (165 scenes, 26 of 26 places whole), raw fisheye photos (all 627 checked), OctoSense (371 of 382 recordings; 11 are missing at the source). **Running:** EgoDepth-Bench (11.3 GB), Infinigen2, then forest scans and Xperience 2. Its exit codes are always 0 and mean nothing; go by logs and files.
- Its `truth_err.py` never runs on `truck` or `wander`, not even as a trial: the ruler error is measured once, with `code/x6_truth.py` and `code/x6_tau.py`.

## 2. Before claim 1 may run (nothing has been measured)
Text: `experiments/X6_claim1/PROTOCOL.md` (DRAFT). Points: `OPEN_POINTS.md`. Order: code reviewed and committed, scene lists committed (done), ruler error measured once, slots filled, owner told the odds, "REGISTERED" in a commit of its own, then one run. τ_total above .025 in either set, or fewer than 20 ruler places: no run without the owner.

## 3. Agents and sessions (run ids of the lead's session)
| Who | Task | What the lead does with it |
|---|---|---|
| Driver (Opus, xhigh) `ace76dd0c0b459b72` | jobs 4 and 5 returned 14:19 (D74): draft and endings revised; advises to end the method search after K22 | send it each new result; the stop is the owner's decision |
| `wf_c2965f4a-38b` | done 14:35: the judge calls the idea queue empty (D76) | goes to the owner together with K22's verdict |
| `wf_0be316e2-7d1`, K13 | waits for the lead: answer in `experiments/X2/K13/LEAD_RULING.md`; the agent takes no messages, so a new agent carries it out if it ends without having read it | amendment 2, check, commit, then one score |
| `wf_0be316e2-7d1`, K11 | dry run on ilab2; will send the md5 of the frozen script | commit it before any label is scored |
| `wf_2ad9f567-744` | three readers and an editor on `reports/PAPER_DRAFT.md` | give accepted points to the driver |
| `wf_a1e60604-151` | `code/x6_score.py`: DONE, reviewed, committed c313aaa | add the three stops of D68 together with the changes of the section 5 ruling, then one more review |
| `wf_d8857c49-ff4` | `code/x6_truth.py`: DONE, second review filed (`evidence/review_truth_2.md`) | its `ruler` command must refuse to run (D66); then commit |
| `wf_ee83051e-70b` | `code/x6_tau.py` (statistics of the ruler error), second version from the text, comparison | commit; settle open readings in section 5 |
| `wf_9d7be8e7-915` | small Wanderland photos: facts, judge, opponent, final ruling (D70) | put it into sections 4, 5, 9; more ruler scenes only if it says so ; restarted 14:18 with the later facts and four more questions (D73) |
| `wf_f4d9f5eb-5cf` | open readings of section 5, before any ruler number; first judge done, second judge (points 7 to 13), opponent and final wording to come | put the final wording into the plan, change the code once, review |
| `wf_0a37b9eb-9a4` | K2, K3 with K4 | commit code before each score, then read the result |
| `wf_0be316e2-7d1` | K11, K13, K18 | commit code before each score, then read the result |
| `wf_252da359-aff` | K23 | commit code before the score, then read the result |
| Dataset session `local_405a1c92-2351-4ba3-a9fe-90f8d90ec9d1` | rod lengths of UK digs, then the chain of 1.8 | pass each batch to the driver |

**Closed since the last version:** C1 FAIL; K1 not valid; K5 between; K6, K7 kill; K42 described; K46, X9.1, X9.2, K52 closed on paper.
**Waiting for the owner:** `ilab login`. Not urgent: SYNS account, ZOD e-mail, Objectron licence, Apple licence for the Depth Pro 2 giant model (section 9a of the plan), author line of the paper.
Rules in force: `context/driver/OWNER_2026-12-23b.md`, D15 to D60. Weekly usage 58% at 13:27 EST, resets 21:00 EST; stop exploration near 85%.

**The owner's Mac is overloaded**, mostly by other projects' sessions, which must be left alone. One light process at a time there.
- Workflow `wf_81dc5485-7e9` (14:51 EST): independent check of K13's changed script (md5 fa1e5fe9...). The lead has read the change and found nothing wrong. When it says ready: commit `x2_sign.py` and `AMENDMENT_2.md`, then fetch, masks, count, maps, scoreB on ilab, each once, each with the word `partA-not-run-D60`.
- K24: design done; judge, opponent and ruling are running (`wf_8c0679e0-5f7`, started again 14:56 EST with the driver's points). Stops before any training.
- K11: frozen script committed (ce28fa0); its agent runs the foot tracks on ilab2 (2 to 3 hours, no scale printed), then bike, then one score.
- **Main test first (D83): `experiments/X6_claim1/BLOCKERS.md`.** Ruling on the ruler error is in (D84); the ruling on photo sizes too (D85). The 12 extra ruler scenes are on disk (52 folders, 50 counted). Last code change: `wf_8f54c035-a3f`.
- `wf_fbdc9d2e-938`: shared check for wrong map shapes and empty maps, UniDepthV2 repair in one place; built in a separate worktree, branch `research/depth-guard`. May be merged once reviewed: K2, K22, K53 and K1b are done.
- `wf_6c6f8580-d7d`: K24 part 0 only (rules, code, review); stops before its one score. The arms are not trained.
- K13: scored signs run on ilab2 (`results/x2/K13/run1.txt`: fetch, masks, count), then maps and the one score.
- K22: scored once 15:18 EST, not read (D88). Nothing of it runs. K3's features on ilab1 are no longer needed by K22.
- K2: scored once 15:16 EST, PASS (D89). Nothing of it runs. Workflow `wf_0a37b9eb-9a4` ended.
- Dataset session: all downloads finished 15:19 EST.
- K24 part 0: scored once 15:36 EST, not resolved (D90). Nothing of K24 runs.
- K13: count reached (71 signs, 33 fronts); scored once 15:48 EST, KILL (D91). Nothing of K13 runs.
- **15:56 EST (D92):** workflow `wf_0be316e2-7d1` (K11, K13, K18) stopped by the lead, its programs on ilab2 ended, files kept. Do not start it again.
- `wf_bc63c1ca-404`: multilevel training by coupled groups: prior work, two designs, one plan, two reviews, repair. Done; plan with the owner since 17:10 EST (D94, corrected D95). **Approved 17:45 EST (D96).** Stages 0 and 1 are being built.
- Still running: `wf_8f54c035-a3f` (main test, last code change), `wf_fbdc9d2e-938` (depth map check): done, merged 16:23 EST (D93), also in `code/ra` on the cluster.
- **17:45 EST:** `wf_fc8e12c9-89e` builds X11 Stages 0 and 1 (`code/x11/`): engine, Stage 1, two reviews, repair, second look. Stops before any run on Fashion-MNIST. Then the lead commits, runs Stage 0 (with the five timed runs) and Stage 1 once, and reports to the owner. Data: `/common/users/$USER/vo/data/fashion_mnist`, MD5 as published; nobody reads the two t10k files before the final scoring.
- To add to `experiments/X6_claim1/PROTOCOL.md` once its reviewers are done: a wrong or empty depth map halts the run, nothing is scored, the owner is asked (so far only in `RUNBOOK.md`, step 7).
- **17:46 EST, main test:** `review:plan` is back, not ready: 2 blocking points (settings: ruled in D97; laser point just under 80 m: repair in `x6_truth.py`), 13 minor. `review:break` still runs, then the repair. When it returns, check that `LEAD_RULING_settings.md` is carried out.
