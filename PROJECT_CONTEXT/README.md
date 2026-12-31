> **Quick plain-language update:** read `__LATEST__.md` at the repo root first. The team lead keeps it current, in simple words.

# PROJECT_CONTEXT: start here

This folder holds all the context a new chat needs to pick up the VisualOdometry research where it stopped. It is maintained by the team-lead session. `team_lead/` is a symlink to this folder, kept so that older paths still work.

**Rule for every new chat:** read this file, then the files in the reading order below, before doing anything. Don't redo work that is listed as done. Ask the team lead (or the owner, for the items reserved to them) before starting new work.

## Reading order (about 15 minutes)
1. `README.md` (this file): the map, the people and the rules in brief.
2. `STATE.md`: what is running, what just finished, and what waits on whom. **Read this first if you have only a minute.**
3. `RULES.md`: every standing rule in one place: owner decisions, integrity, data, compute and git.
4. `COLLECTIVE_KNOWLEDGE.md`: a dense digest of everything established, with numbers, protocol labels and status tags.
5. `DIRECTIONS.md`: the current strategy, what each track should do next, and what was dropped and why.
6. `INDEX.md`: where every track's own records live in the repository.
7. As needed:
   - `knowledge/*.md` (deep area files);
   - `SESSIONS.md` (who is who; session ids);
   - `TOOLS.md` (iLab, Python, git, messaging);
   - `HISTORY.md` (timeline);
   - `OWNER_DECISIONS.md`, `DELEGATION.md`, `NUDGES_LOG.md` (every approval given), `LEAD_LOG.md` (every check).

## The project in five lines
- **Goal:** metric depth (metres) from one RGB photo, from the owner's mission of 2026-12-22. The base model is MoGe-2 ViT-L. The repo is named VisualOdometry, and visual odometry is being weighed as a next stage.
- **What was found:**
  - Models get a scene's shape mostly right and its size often wrong (one scale per photo).
  - No new method beat MoGe-2 plus one fitted constant.
  - The registered search ended negative. The paper (draft 9 and later) is a diagnostic study of controls for size gains.
- **New on 2026-12-24:**
  - The benchmark loader's crop changes published conclusions (X16, X17, X22).
  - Only 14 of 43 "kills" were clean (PA1).
  - The ground-truth-error bound failed (TB1).
  - Several retests are running (X18, X20, X21, X23, X24, X26, X27).
- **New since 2026-12-28 (NEXTGEN):** the owner's new goal is a smaller model (≤ 0.40× MoGe-2 ViT-L, default) that beats the major metric-depth models. Read `plans/NEXTGEN/STATE.md` first, then `INDEX.md` → NEXTGEN and `COLLECTIVE_KNOWLEDGE.md` §2.7.
- **Delta-space lab (2026-12-29 → 30, owner's idea):** digest in `knowledge/delta_space.md`. The raw records stay local in `delta_space_lab/` (git-ignored at the owner's request); its `STATUS.md` says which agents are running and how to add threads without clashing.
- **A second human collaborator** (GitHub Byte717, who owns the GitHub repo) runs a separate "VO-Depth Mac campaign" with their own Claude. See `knowledge/vo_depth.md`, and don't duplicate or disturb it.

## People and roles
- **Owner (Varun, this Mac):** the only source of decisions. Since 2026-12-24 at about 20:30 EST, the team lead approves research work (`DELEGATION.md`, research_autonomy D146). The owner keeps: `ilab login`, any public push or post, licences and accounts, purchases, studies with people, and permanent deletion.
- **Collaborator (Byte717):** pushes to `origin/main`. Its VO-Depth work arrives through `git fetch` and is merged into `research/autonomy` (merge 209754f, fix 21ba8fd).
- **Team lead** (session "VisualOdometry research team leadership", `local_01a59c2b-9601-4c23-bce2-f30891f3b043`): monitors all sessions, approves, steers, and keeps this folder current. A heartbeat check runs every 30 minutes.
- **Main depth lead** (session "Code and model architecture summary", `local_94896277-…`): the only writer of `research_autonomy/DECISIONS.md` and the paper.
- **Experiment sessions:** see `SESSIONS.md`. Each writes only its own `research_autonomy/experiments/X##_…/` folder and reports to the team lead.

## How to resume
- **As the team lead:**
  1. Read `STATE.md` and the tail of `LEAD_LOG.md`.
  2. List sessions (`mcp__ccd_session_mgmt__list_sessions`).
  3. Read the newest messages of any changed session (`tools/tx.py`).
  4. Answer pending approvals.
  5. Re-arm the 30-minute heartbeat (`CronCreate`; the prompt text is in `TOOLS.md`).
- **As a research session:** read your brief, `RULES.md` and `COLLECTIVE_KNOWLEDGE.md`. Write rules before any run, get two fresh reviews, commit only your own folder, run once, and have a blind recount. Report to the team lead.
- **As the owner:** `STATE.md` → "Waiting on the owner" lists everything that only you can do.

## Operating model (owner, 2026-12-24 ~22:30 EST: "you are a lot like the cpu for these different processes … you must ALWAYS be working to improve what is already there")
The team lead is the **CPU**. It schedules, decides and never idles. The other layers form a memory hierarchy:
| Layer | Who / what | Holds | Lifetime | Lead's job |
|---|---|---|---|---|
| **Registers** | the lead's own working context | the current decision | one turn | decide, then write it down |
| **Cache (L1)** | active experiment sessions (X18, X20/X21, X23/X24, X26, X27, …) | the hot working set of one bounded question each | hours | feed them work; evict on finish; never let one sit idle |
| **RAM** | long-lived sessions with deep context: the main lead (paper and DECISIONS), the dataset scout, the lookups chat | warm context that is costly to rebuild | days | route to them only what needs their context; keep them loaded |
| **Disk** | `PROJECT_CONTEXT/`, `research_autonomy/` records, git history, memory notes | everything durable | permanent | write back after every result (write-through); a new chat must recover from disk alone |
| **Cold storage** | iLab `/freespace`, `/common/users` | data, runs, checkpoints | until cleanup | ledgered, never on the Mac |

Scheduling rules:
1. **Every pass must improve something,** even when nothing has reported. Pick at least one: reassign idle capacity; kill or narrow low-value work; sharpen a running test; prefetch the next question (prepare the brief before the slot frees); refresh the knowledge on disk.
2. **Idle is waste:** an idle session either gets the next ranked task or is evicted (marked done, so the idle rule skips it).
3. **Priorities:** paper-changing work first, then work that unblocks other work, then cheap decisive tests, then exploratory work.
4. **Resources:**
   - GPU slots (2 Slurm jobs, 1 node): order them by priority and use idle desktops for small jobs.
   - The CPU on this Mac is shared.
   - Tokens are no constraint.
5. **Token efficiency** (owner, 12-25 00:10): same quality for fewer tokens; see RULES §10. Reviews scale with stakes, workflows stay lean with cheap models for mechanical stages, messages are short, and nobody gets idle pings.
6. **Write-through:** every approval goes to `NUDGES_LOG.md`, every result to `COLLECTIVE_KNOWLEDGE.md` and `STATE.md`, every check to `LEAD_LOG.md`.
