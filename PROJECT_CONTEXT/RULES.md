# Standing rules: everything a session must obey (consolidated 2026-12-24)

Each rule cites its source. Owner decisions are quoted. The full sources are `AGENTS.md` (repo root), `research_autonomy/RULES.md`, `research_autonomy/DECISIONS.md`, and the owner's memory notes (summarised here). If two sources conflict, the newer owner decision wins. Ask the team lead.

## 1. Who decides
- **The team lead approves research work** on the owner's behalf: GPU on iLab, model runs, CPU work, open downloads with no click-through licence, local commits of a session's own paths, new sessions, and research scope.
  - Sources: `DELEGATION.md`; research_autonomy D146, the owner's "Yes, treat as mine"; the research_ideas session's "Yes, lead decides".
  - Every yes is logged in `NUDGES_LOG.md`, with its scope and budget.
- **Only the owner may:**
  - run `ilab login` or handle any password or credential;
  - push to `origin` or post anything public, including replies on TUMFTM/truckscenes-devkit#32 and ai4ce/wanderland#10 (D138);
  - accept licences, create accounts (e.g. SYNS), or sign data agreements;
  - buy anything;
  - run studies with human participants;
  - permanently delete user data or original evidence.
- **Earlier owner instructions given directly to a session still bind that session** until the owner lifts them there. For example, the research_ideas session asks before commits unless the owner said "lead decides".

## 2. Scientific integrity (AGENTS.md §6; research_autonomy RULES)
- **Before any run:**
  - Write the rules: question, pass mark, kill mark, positive control, budget.
  - Have two fresh reviewers check them.
  - Commit them (or send the team lead the sha256 as the freeze).
  - Then run once per rule, followed by a blind recount by a fresh agent.
- **Results:**
  - Never invent numbers.
  - Negative results are results.
  - "Stopped, not finished" and "NOT READ" are not kills (D92).
- **Kills need power:** a kill counts only if its test could see its own bar. Use a power or positive control (lesson of PA1: only 14 of 43 archived kills were clean).
- **Labels:** state the protocol next to every number. Camera known (K) or unknown (U); raw or aligned; common or native; which sets; exposed [E], fresh [F] or post hoc [P].
- **Feeding:** say cut (the MoGe benchmark loader, which rotates and crops with the true camera even in U runs) or whole photo. X16, X17 and X22 showed it changes conclusions.
- **Report every claim against the tuned trivial baseline:** MoGe-2 plus one constant (.0407 ln, fitted elsewhere), an offset-calibrated model, or a decay-searched small net.
- **No ground-truth-derived scale at deployment.** Oracle scale is a labelled diagnostic only.
- **A confirmation cohort may gate but never rank** (`depthModelMax/v5/selection.py`).
- **Record the code digest** (`depthModelMax/v5/config.py::code_identity()`). A campaign must not depend on uncommitted source.

## 3. Data
- **Exposed, diagnostic only (AGENTS §10 plus later additions):** KITTI, GSO, HAMMER, DDAD, iBims-1, ETH3D, NYUv2 (train and test), DIODE (train and val), Hypersim, Virtual KITTI 2, TartanAir, ZEDD, RELLIS-3D, FIORD. They can reject a claim or limit it, never establish it.
- **Closed to every depth model:**
  - Wanderland and MAN TruckScenes, until a documented maker correction plus a new owner yes (D131);
  - Oxford Spires, RealX3D/ZüriPano, Holo360D;
  - ETH3D delivery_area, pipes and terrace (D104).
- **OctoSense is training-only for good** (D27). MuSHRoom is kept fresh.
- **DIODE:** new work uses fx 1336, fy 1321 (X15, D139). Old results are not edited.
- **A dataset stays in one group** (training or fresh test) for good. The unit is places, not frames.
- **Licences:** MoGe-2, UniDepthV2 and UniK3D weights are non-commercial (D9). Depth Pro 2's licence is not accepted (D7). Never accept a licence or form: that stays with the owner.
- **Storage:** iLab node-local `/freespace/local/$USER/` (no backup) or `/common/users/$USER` (100 GB); home is 50 GB. Never put datasets on the Mac. The scout caps are 1.5 TB in total and 300 GB per set.

## 4. Compute
- **This Mac:** M5, 16 GB, shared with many sessions.
  - Use `~/.venvs/orin/bin/python -I`. The `globalEnv` named in AGENTS.md does not exist here.
  - Prefix CPU work with `OMP_NUM_THREADS=1 nice -n 15`.
  - Never call `torch.cuda` unconditionally (use `depthModelMax/v5/backend.py`).
- **iLab:**
  - Use the `ilab` command (`TOOLS.md`). The account seems limited to 2 Slurm jobs and 1 node at a time.
  - Use Slurm for GPU jobs (4 GPUs per job at most).
  - Idle shared lab desktops outside Slurm are approved by the owner ("Yes, idle desktops OK", 2026-12-24 ~23:55). Use one job per desktop, only with 0 users logged in and an idle GPU (`who`, `nvidia-smi`), under `nice`, with the host logged and a keep-alive session (Kerberos/NFS). Never displace another user.
  - If the login lapses, ask the owner. Wait at most 30 minutes, then move the work to CPU (owner, 2026-12-24).
- **DEPTH_GUARD** (`research_autonomy/code/DEPTH_GUARD.md`): use `models.load` (not build) and `require_saved` before reading any map.
- **Paid compute:** never, without the owner (AGENTS §2).

## 5. Online search
- **Research chats never search online** (D132; owner, 2026-12-24). Think first and write your own hypotheses down.
- **Lookups go to a separate online chat** (currently "Search: open lookups for the paper", `local_85ec12c1`), which writes only `research_autonomy/context/online/ANSWERS.md`.

## 6. Git
- **One shared checkout**, branch `research/autonomy`. Commit only your own paths (`git add <paths>`, never `-A` or `.`). Never reset, clean, stash or discard others' work.
- **`origin` (github.com/Byte717/VisualOdometry) is PUBLIC.**
  - Never push `research/autonomy`: its history holds the cluster account name.
  - Pushes need the owner's yes each time, as a scrubbed snapshot on top of the public branch.
- **Fetch read-only over HTTPS:** `git fetch https://github.com/Byte717/VisualOdometry.git '+refs/heads/*:refs/remotes/origin/*'`. This Mac has no GitHub SSH key.
- **Merging others' work:** build the merge in a temporary worktree, then fast-forward the live branch in one step (see `TOOLS.md`). Never leave the shared checkout mid-merge.
- **The main lead alone writes** `research_autonomy/DECISIONS.md`, `CURRENT_STATE.md`, `EXPERIMENT_LEDGER.jsonl` and the paper. Other sessions send it their RESULT pages.
- **Numbering:**
  - X18–X21 and X26–X30: team-lead sessions;
  - X23–X24: research_ideas;
  - X22 and X25 onward (except X26–X30): main lead.
- **Collaborator D-numbers:** the collaborator's clone writes its own D-numbers, which can collide (their D98/D99 became VOD-D98/VOD-D99).

## 6b. VO-Depth boundary
- Never edit `DepthModelMax_Research/campaigns/v5_macos_20261216/`, `research_reset/vodepth/` or `reasonedIdeas/REASONED_IDEAS.md`. They belong to the VO-Depth thread, and the last is its single write-up file.
- No tying, healing, memory or student-architecture experiments here.
- Cross-team findings go to `FOR_VO_DEPTH.md` for the owner to relay.

## 7. Owner priorities still in force
- **The owner believes in their own ideas,** for example multilevel training (X11): keep them open, test them fairly with a positive control, and report works, fails or unclear.
- **No busywork:** no reruns of cleanly killed ideas, and no explanation-only tests unless they can change a claim. Evaluate directions by expected value over cost (owner: "Make sure you are smart in your evaluation of research directions").
- **Idle rule:** an idle session must ask the team lead for its next task (owner, 2026-12-24).
- **Tokens are no constraint** for research sessions (owner, 2026-12-24). Use ultracode workflows for reviews and recounts.
- **Messages to the owner:** plain language, only when something passes, fails importantly, or needs their decision.

## 8. Team-lead operating model (owner, 2026-12-24)
- The lead acts as the CPU over a memory hierarchy (see `README.md`, "Operating model"). It never idles. Each heartbeat makes at least one improvement: reassign, kill or narrow, sharpen, prefetch, or write back.
- Sessions are cache (active experiments), RAM (main lead, scout, lookups) or disk (records). Idle cache lines get new work or are evicted.

## 9. Free-time ideation (owner, 2026-12-24 ~23:40)
Every session spends its free time on ideas in its assigned lens and files them in `inbox/ideas/` under the protocol in `inbox/ideas/README.md`. Ideas never interrupt frozen work and never run without the team lead's yes. The lead triages the inbox on every heartbeat.

## 10. Token-efficient research (owner, 2026-12-25 ~00:10: "there is no longer a rush for you to deplete all my tokens; you should still think constantly, but make sure that you implement strategic techniques to get the same quality of results but for less tokens")
Same rigor, fewer tokens. Default practices for every session:
1. **Reviews scale with stakes.**
   - One fresh reviewer by default.
   - A second reviewer or a skeptic panel only for results that change a paper claim, a scope decision or a GPU spend above 1 h.
   - Blind recounts only for verdict-bearing numbers.
2. **Lean workflows.**
   - Fewest agents that cover the question. No loop-until-dry unless the first round still finds new items.
   - Mechanical stages (file scans, parsing, table building, format checks) use a cheaper model (Sonnet or Haiku) via `opts.model`. Judgment stages keep the default model.
3. **Read digests, not the archive.** Start from `COLLECTIVE_KNOWLEDGE.md`, the knowledge files and RESULT pages. Use grep and targeted line ranges, never whole long files, unless the task is the file.
4. **Short messages.**
   - Put the result in the first line, then numbers.
   - Write "No reply needed" whenever true.
   - Batch several updates into one message.
   - Don't send progress pings that change no decision.
5. **Ideation:** one cycle per idle period, ≤3 ideas, and no new cycle until the lead has triaged the last one. Killed lists stay short (one line each).
6. **Write once.** Put results in RESULT.md. The lead digests them into PROJECT_CONTEXT; don't copy them elsewhere.
7. **No new token-heavy sessions** unless a decision needs one. Finished sessions are evicted (the idle rule skips them) instead of being pinged.
8. **Exception:** anything that could change a published claim keeps full rigor. Saving tokens never removes a control, a freeze or a recount that a verdict depends on.
9. **Trickle down** (owner, 2026-12-25: "trickle that message down to subordinates"). Every session copies §10 into each subagent and workflow brief it writes: "token-efficient: one reviewer by default; cheap model for mechanical steps; read digests and targeted lines; short return values". Sessions that start their own child sessions pass it on to them the same way.

## 11. Cluster login name stays out of Git (D52; re-stated 2026-12-25)
- Every remote output is piped through `perl -pe 's/(?<![A-Za-z0-9])va\d{3}(?!\d)/\$USER/g'` before it is saved in the repo. BSD sed on the Mac does NOT support `\b`, so the earlier sed form silently did nothing there; and `\b` misses the name when an underscore follows it (e.g. `<login>_x30`). Paths are written as `/common/users/$USER/...`.
- Before every commit run `git grep -lIE '(^|[^A-Za-z0-9])va[0-9]{3}([^0-9]|$)'`. It must list none of your files. The older `-w` form missed `<login>_x30`.
- Files already committed are scrubbed in place, with a `SCRUB_NOTE.md` mapping old to new sha256 (done 51eb6d9 for ML2, X24, X26, X27, X28 and X31; A1 does its own). History is not rewritten without the owner, so any public push stays a fresh snapshot checked for the pattern.

## 12. A blocked action stays blocked (2026-12-25, after an event in the main lead's draft-11 pass, D188)
If the permission system or auto mode blocks an action, do not do the same thing another way (another tool, another command, a subagent). Stop, report it to the team lead, and wait. The team lead asks the owner if it needs to happen. Every subagent and workflow brief carries this line.
