# Handoff
**OLD, kept for the record. The state is in `CURRENT_STATE.md`. As of 2026-12-24: no job of ours runs; the main test is STOPPED by the owner (D131), and no depth model may see MAN TruckScenes or Wanderland; X11 is closed (D127, D128); nothing is searched online in this chat (D132).**

1. Read `RULES.md`, `CURRENT_STATE.md`, then the newest file in `context/driver/`. **The owner's message of about 16:00 EST rules (`context/driver/OWNER_2026-12-23e.md`, D92): main test first; the method search has one idea, multilevel training by coupled weight groups (`experiments/X11_multilevel/`), and nothing of it runs before the owner has seen the plan. The other points of `OWNER_2026-12-23d.md` (D83) still hold.**
2. iLab: run `ilab status`. If it says NOT LOGGED IN, the user must run `ilab login` in their own terminal. Never ask for the password.
3. Remote base: `/common/users/$USER/vo` (env, code, weights, results, logs). Large data: `/freespace/local/$USER` on the node that runs the job.
4. `ilab run` shares one connection with about 10 sessions; keep parallel calls to 6 or fewer.
5. Check `ACTIVE_JOBS.md` and `squeue -u $USER` before launching anything.
6. Never push. Never touch locked or reserved data (see `context/INITIAL_CONTEXT.md`).
7. Cluster limits met so far: jobs run on one node at a time, a group GPU cap, 2,000 threads per user (cap library threads), no `--cpus-per-task`. Plain background processes die at logout; use Slurm.
8. (Done; kept for the record.) Gate 1 is scored once: `arms.py gate1` per family, then `gates.py gate1` over all of them, only after FIORD is reviewed and hashed in `experiments/R2/PANEL.md`.
9. Locked ETH3D scenes ship inside the public benchmark. Drop them whenever that panel is rebuilt (`code/prep_video.py`, `eth()`).
10. (Done; kept for the record.) Sweep analysis: `experiments/R3_explore/gpu-sweep/test.py <dir> judge`, once, when all five `results/r3/sweep/*.jsonl` hold 400 `END` lines. Narrow lens: `experiments/R4_final/A_lens/analyse.py <dir> <out.json>`.
11. Code that scores anything is reviewed and committed BEFORE the scoring run (D47), and each kill test is read once. Logs named `*.log` are ignored by Git: name them `.txt` if they belong to the record.
12. The laser's own error ("ruler error") is measured once, only by `code/x6_tau.py` and only on the scenes in `experiments/X6_claim1/groups/ruler_places.csv` (D66). The dataset session's `truth_err.py` never runs on TruckScenes or Wanderland.
13. **Do not remove K3's features** on ilab1 (`/freespace/local/$USER/x1/K3/full`, 14 GB): K22 reads them through links. They may go only after K22 is scored and no job reads them.
14. Background programs outside Slurm are ended when the last login on that machine closes. Call the site's own `keep-job <hours>` on that machine first.
15. **Bad depth maps (D79, D93):** `models.load` and `predict.py` repair UniDepthV2 and stop on a map of the wrong shape or without values. Read `code/DEPTH_GUARD.md` before writing a script that runs a model or reads saved maps. Maps made by UniDepthV2 before 2026-12-23 at an affected size are wrong: use new output folders.
16. **K24:** its training arms are not run (owner, D83). Only part 0 (stored predictions of K23, CPU) is allowed, after its own review and commit, scored once.
17. **After registration of the main test:** a one-page plan for one small model that copies the four-model ensemble. The owner sees it before any training.
18. **Stopped tests are not negative results:** `experiments/STOPPED_2026-12-23.md`. Do not count K11 or K18 as failed.
