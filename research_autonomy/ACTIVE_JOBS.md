# Active work
**OLD, kept for the record. The state is in `CURRENT_STATE.md`. As of 2026-12-24: no job of ours runs; the main test is STOPPED by the owner (D131), and no depth model may see MAN TruckScenes or Wanderland; X11 is closed (D127, D128); nothing is searched online in this chat (D132).**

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
- **18:50 EST, X12:** `experiments/X12_reasoned_ideas/`: Stage A rules and their review, and the literature check (Stage B) run as one workflow; no GPU, no download. Then the lead commits the rules, and only then are the stored records scored.
- **19:15 EST, main test:** code committed (f257998) and sent to ilab3 (`/freespace/local/$USER/claim1/repo`; `head.sh` there has the runbook's settings). Step 0 done: chain self test 8 of 8 worlds, five models on exposed photos, `join` 80 lines. Plan text in a second look. **Next: commit the text, `send`, step 1 (dry run).**
- **19:15 EST, BLOCKED: the shared iLab login dropped at 19:12** (network fine, connection lost). The owner must run `ilab login`. No job of ours was running on ilab3; X11's build may miss the cluster too.
- **19:43 EST:** main test: plan text committed (dab199b), step 1 (dry run) waits for the owner's `ilab login`. X12: rules frozen (D100), literature done; next: two separate programs for E12/N3 and E76 on made-up data and the E28 trace (workflow), commit, one run; then Stage C (ideas). Weekly usage 77% at 19:42, reset at 21:00 EST.
- **20:12 EST, main test, step 1 (dry run) under way.** Login is back (20:03). First try of the cut: trucks 6 of 6 photos; the one Wanderland dry scene was not on the disk (only three files of it, in `fresh_test/wanderland/_one`). It is being fetched with the same two functions as the other scenes (`experiments/X6_claim1/evidence/dry_fetch.py`; log `claim1/log/dry_fetch`); no rule and no test code changes. Then: move `claim1/dry` aside, repeat both cuts in an empty folder, `x6dry` masks, `dry` drawings, list of laser files, two readers.
- **20:21 EST, main test:** dry run made (D101): 9 drawings, no crash. Two readers at work (workflow `wf_ac1f1702-6de`). The yes/no lines in `claim1/log/dry_draw` are not read before both have answered. Then: J=8 in the runbook, commit, `send`, step 3.
- **20:41 EST, main test HALTED at step 2 of the runbook.** Both readers, apart, gave the same nine answers: 2 right (truck scene 23160c4b, both cameras), 7 wrong (truck scenes 0044384a and 30b0fa9f, both cameras; all 3 walking photos). Far things fit, near things do not (`experiments/X6_claim1/fault_hunt/readers.json`). By the plan (section 5, dry run) the values of these photos may now be opened to find the fault; that was done from about 20:37 EST on (scripts `claim1/open1.py` to `open5.py`) and is written down here. Nothing of the scored or ruler scenes is opened; step 3 does not start. Folder with the four scenes only: ilab3 `claim1/fault`.
- **20:42 EST:** fault hunt running: workflow `wf_c18988b5-7cc` (task wm3p94yfa), files in `experiments/X6_claim1/fault_hunt/`. When it ends: read both judges, decide repair or owner (D102). Also running: X11 repair (`wf_fc8e12c9-89e`), X12 comparison of the two programs (`wf_87fd7d96-1f4`).
- **21:07 EST, five more teams started at about 20:57** on the owner's word ("go all out and run as many processes as you can", 20:52). Reading and paper work only: no GPU, no download, no commit, no fresh photo. The usage limit is weekly; it stood at 82% at 20:59 and was reset at 21:00, so most of this counts for the new week. The 15% reserve holds again.
  | Workflow | Task | What | Writes |
  |---|---|---|---|
  | `wf_11eb1f73-3c1` | wxh0s0741 | main test: 8 audits of silent assumptions, 1 judge | `experiments/X6_claim1/audit_silent/` |
  | `wf_5dd68998-2b8` | w3d01oesj | X12 Stage C: 9 idea angles, 3 rejecters, 1 judge (at most 5 kept) | `experiments/X12_reasoned_ideas/ideas_raw_*.md`, `IDEAS.md` |
  | `wf_70ee198d-db9` | wq686dbnv | multilevel idea: 7 other ways to build it, check, choice (proposal only) | `experiments/X11_multilevel/later_*.md`, `LATER.md` |
  | `wf_1ea55f04-50c` | wopyqkjt3 | paper draft: 6 checks, 1 merge (draft not edited) | `reports/draft_check/` |
  | `wf_929b2acf-86d` | whuzfh2nd | small model that copies the ensemble: 4 designs, licences, attack, one page (draft, no training) | `experiments/X13_small_model/` |
  Older ones still at work: fault hunt `wf_c18988b5-7cc`, X11 second look `wf_fc8e12c9-89e`, X12 comparison `wf_87fd7d96-1f4`. Order of reading when they return: fault hunt, audit, X12 Stage A run, X11 Stage 0, the rest.
- **21:16 EST, X11:** code ready and committed (D103). Next: `checks.py time real` (seconds only), a workflow prepares the amendment (rulings 1 to 5 of D103), the lead decides and commits it, then on ilab1 one job at a time: `shuffled`, `planted`, `gain` (commands in the result of wu43megey and in `NOTES_build.md`); report to the owner after about 4 GPU hours.
- **21:25 EST, Mac:** Telegram had hung and taken 6 to 7 of 10 cores; it is closed now (it ended by itself between 21:21 and 21:25, after the owner had quit it; the owner also allowed forcing it, which was not needed).
- **21:40 EST:** `wf_e4d78471-e32` (task wnzn3xccr) puts the checked corrections into the paper draft: numbers script, editor, two reviewers, repair. It alone may touch `reports/PAPER_DRAFT.md`, `PAPER_ENDINGS.md`, `code/endings_test.py`, `code/paper_numbers_2.py`. Returned and closed: X13 page (D105), X11 other ways (D106), draft check (D107).
- **21:46 EST:** `wf_bd215904-b58` (task w1dkl1h17) writes X12 `RESULTS.md`, redoes the E28 list (`E28_DEPENDENT.csv`, `E28_TRACE.csv`), then review and repair. Returned and closed: Stage A programs (D108), the one real run (D109).
- **21:49 EST:** ruler-check proposal team starts (`experiments/X6_claim1/ruler_check/`, made-up data only; may change `code/x6_odds.py`, nothing else of X6). Returned and closed: audit (D110), Stage C ideas (D111).
- **22:00 EST, check when wc0z6iodd returns:** in `ruler_check/advice_need.md` the road results may rest on 4 made-up scenes instead of 24 (another adviser stopped the loop by a too broad name pattern, reported it; a note lies in the folder). Rule for all later briefs: stop programs by process number only.
- **22:06 EST, promises to the dataset session** (`local_405a1c92-2351-4ba3-a9fe-90f8d90ec9d1`; it reports the owner's words "Yes, after those" for its benchmark check, given in that session): (1) tell it when BOTH the main test and X11 are finished, or when one ends without a result; (2) keep `results/dimed_errors/errors_44runs.npz`; (3) still open from before: send it the result of the fault hunt; (4) do not run the DIODE lens test here as well: it is step 3 of its plan; if X12 needs it earlier, tell it first.
- **Hint for X12 E28, reported by that session, not checked here:** the DIODE lens question may need no 2.77 GB download. 771 photos of MoGe's copy (1024 x 768) lie on the cluster under `vo/data/moge_eval/DIODE`, with 675 pairs that differ only by a 20 degree turn. This would settle the lens of MoGe's copy, not how the official files store distance. Use it in `SUMMARY.md` (X12) when the cost of this step is given.
- **22:27 EST:** `wf_2d1e35ed-6f4` (task w8kzj1kc7), after the misfit: size of the fault, stricter truth cells, per-scene measurement, fair ways on; two adversaries. Writes `experiments/X6_claim1/after_misfit/`; reads only the four open scenes on ilab3. Then the lead writes ONE page for the owner together with `ruler_check/` (wf_88ced2e2-791). Fault hunt closed (D112); the dataset session has been told and was asked for untouched sets whose laser fit is documented.
- **22:38 EST:** X12: check of 20 new rows of the E28 list, check of our texts against the full ideas file, then SUMMARY.md and one reviewer. Writes only `experiments/X12_reasoned_ideas/`.
- **22:41 EST:** paper draft committed (f84f606, D114). Next small team: DIODE camera in the draft (writes reports/PAPER_DRAFT.md, PAPER_ENDINGS.md, NUMBERS.md, draft_check/, code/endings_test*; script paper-draft-diode-camera).
- **22:41 EST:** the dataset session answered: no untouched set is open, has 70 places and a proven fit. Its pick: SYNS (owner's account) with the New England scans (already on disk), both green outdoors. Copy: `experiments/X6_claim1/after_misfit/note_dataset_session.md`. Its corrected entries are committed. Use it on the owner's page.
- **23:11 EST:** paper draft with the DIODE camera committed (D116). Seen: a new folder `research_ideas/partition_gradient/` at the top of the repository, made by another session of the owner from 22:39 on (cut data and weights into parts, train apart, merge; layer gradients for compression; small CPU tests). Not ours: do not touch, do not commit, do not read its results into X11 before X11's own runs.
- **23:15 EST: WAITING FOR THE OWNER:** main test, stop here (A, lead's advice) or one repair trial (B): `experiments/X6_claim1/OWNER_PAGE.md`, D117. Nothing on the two fresh sets before the answer. After A: ending E into the draft (tenth reason, two false sentences out, abstract length), check of the laser on a fixed random sample of exposed photos by two readers, question drafts without our numbers, tell the dataset session. After B: amendment with the seven conditions of `after_misfit/review_fairness.md` and the truck height, first on made-up data. Also open: owner's yes or no to closing X12.
- **23:43 EST:** X11 Stage 1 runs on the real images with code 487ba6d78afb20ad (D118). `shuffled` PASS (job 2104532); `planted` started (2104534); then `gain`, `measure`, `mechanism` by hand, reading each word first. Log: `slurm/x11_PART_JOB.log`, results `results/x11/stage1/`. Main test still waits for the owner (D117).
- **00:28 EST, 2026-12-24:** X11 `gain` (18.2% at most, no group run reached OR's target, `STAGE1_MISS.md`, D120) and `measure` done; `mechanism` runs (job 2105304, about 22 minutes, 1 GPU). When it ends: log the hours, write the Stage 1 report to the owner (SPEC 13 f: checks, savings, word on the mechanism, time per run, new estimate of the hours, the warning about speed). Workflow `wf_88ced2e2-791` (ruler-check proposal) is still with its reviewer.
- **00:58 EST, 2026-12-24:** X11 Stage 1 finished (D122, `STAGE1_REPORT.md`). Workflow `wf_76c713af-abd` (task wxi164y9k): one agent checks that report; two write `code/x11/stage2.py` and `marks.py` (tuning, final runs, words); two reviews, repair, second look. No run on real images. When it ends: correct the report if needed and send it to the owner, read the second look, commit, copy to the cluster, start `ordinary` (Stage 2, step 1) unless the owner has said stop. Ruler-check team finished (D121). No cluster job of ours is running.
- **2026-12-24, 11:44 EST:** `wf_7dab1d37-30e` (task wibub23nm): can the repair trial of the main test pass at all? Files `experiments/X6_claim1/repair_trial/` (gate, foot, trucks, JUDGE); ilab3 `/freespace/local/$USER/claim1/repair/`. May fetch at most 1 GB, of the three OPEN truck scenes only (`fetched_trucks.csv`). When it ends: read JUDGE.md, rule, then the plan. No Slurm job of ours runs. Login ticket valid to 12-25 11:03.
- **2026-12-24, 12:42 EST:** `wf_7dab1d37-30e` returned: NO-GO (D130). Nothing of ours runs. Waiting for the owner.
- **2026-12-24, 13:33 EST:** workflow `paper-without-the-test` runs three tracks: ending E into `reports/PAPER_DRAFT.md` (it alone may touch the paper files, `code/endings_test.py`, `code/paper_numbers_3.py`), rules for the truth check of the older sets (`experiments/X14_old_truth/`, sample not opened), questions to the makers (`after_misfit/QUESTIONS_TO_MAKERS_2.md`, not sent). Then: lead reads and commits the rules, the check runs once, slot {{OLDTRUTH}} is filled, the draft goes to the owner. The dataset session was told that both tests are over; it may start its approved benchmark check.
  Restarted at once as `wf_2ef683f0-74b` (task wj05j5kpr) with the rule "nothing online" (D132).
