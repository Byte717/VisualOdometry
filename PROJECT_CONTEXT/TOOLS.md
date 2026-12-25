# TOOLS: how to do the routine things

## iLab (Rutgers cluster)
- The `ilab` command is at `~/.local/bin/ilab`.
  - `ilab status`
  - `ilab run HOST 'CMD'`
  - `ilab put LOCAL REMOTE` / `ilab get REMOTE LOCAL`
  - `ilab hosts`
- It reuses one SSH login that only the owner opens: `ilab login`, or since 2026-12-24 `ilab login HOST` for any of the 69 allowed machines in `~/.config/ilab/hosts`.
  - Switching machines needs `ilab logout` first, which cuts access for running jobs.
  - Host keys for 68 of the 69 machines are known (`specification` was down). Checking stays strict.
- Never handle the password. If the command says NOT LOGGED IN, ask the owner, wait at most 30 minutes, then move the work to CPU.
- **GPUs:**
  - Slurm (`sbatch`, `-n 1`, ≤4 GPUs per job; the account seems limited to 2 jobs and 1 node at a time). The default partition is ilab1–4 plus rlab1–4, 6 and 7.
  - Lab desktops (e.g. `python`, RTX 4060) are outside Slurm. Use them only when idle (check `nvidia-smi` and `who`), under `nice`.
  - Non-Slurm processes are killed after 24 CPU hours.
- **Desktop GPUs (scan of 2026-12-24 ~23:45):** RTX 4060 8 GB on assembly, basic, batch, butter, c211-2, candle, cpp, crayon, frost, python, perl. GTX 1660S 6 GB on c211-3, cp, c211-i3, cd, grep. GTX 1060 3 GB on several h*/c211-i1. Scan: `ilab hosts | xargs -P 6 -I{} ilab run {} "nvidia-smi --query-gpu=name,memory.used --format=csv,noheader; who | wc -l"`. Desktops see `/common/users` (NFS), not `/freespace`. **Detached desktop jobs can lose NFS access when the launching shell's Kerberos cache expires** (X30, 2026-12-24 23:33): keep a keep-alive session open, write rows incrementally, make jobs resumable.
- **Slurm group limit (sacctmgr):** gres/gpu=8, mem=768G, node=1. iLab Slurm rejects `#SBATCH -c`.
- **Storage:** `/freespace/local/$USER` (node-local, no backup), `/common/users/$USER` (100 GB), home (50 GB).

## Python on this Mac
- Use `~/.venvs/orin/bin/python -I` (torch 2.14, scikit-learn, scipy). The repo's `.venv` lacks scikit-learn, and the `globalEnv` named in AGENTS.md does not exist.
- Prefix CPU work with `OMP_NUM_THREADS=1 nice -n 15`.

## Git
- **Fetch** (read-only; the repo is public; this Mac has no SSH key):
  `git fetch https://github.com/Byte717/VisualOdometry.git '+refs/heads/*:refs/remotes/origin/*'`
- **Merging `origin/main` into `research/autonomy` safely while other sessions work** (done 2026-12-24, commits 209754f and 21ba8fd):
  1. Build the merge in a temporary worktree: `git worktree add --detach <tmp> research/autonomy`, then `git merge --no-commit origin/main`.
  2. For EACH conflicted file, check whether the other side edited it after the common base: `git diff --numstat <base> origin/main -- <file>`. Loop with `-z`/xargs; zsh does not split `$VAR` on newlines.
  3. Resolve the conflicts and commit there with identity `-c user.name="Varun Akella" -c user.email=<owner email>`.
  4. In the live tree, check that there is no `.git/index.lock`, nothing staged, and that the branch tip still equals the merge's first parent. Move aside any untracked files the merge adds, then `git merge --ff-only <commit>`. If the tip moved, rebuild the merge.
  5. Remove the worktree.
- **Never push** without the owner's yes (see RULES §6). Commit only your own paths.

## Talking to sessions
- **List:** `mcp__ccd_session_mgmt__list_sessions`.
- **Read:** `python3 PROJECT_CONTEXT/tools/tx.py <transcript.jsonl> all 2000`. Transcripts are at `~/.claude/projects/-Users-<owner>-Programming-collaborations-VisualOdometry-VisualOdometry/<session-uuid>.jsonl`; the uuid is in each session's note.
- **Message:** `SendMessage` with `to` set to the `local_…` id.
  - Make the first line self-contained.
  - Quote the owner verbatim when relaying an approval.
  - Some sessions accept only the owner's own words in their own chat.
- **Start a session:** `mcp__ccd_session__start_session` with `initiation` set to `user_asked` (only on a turn the owner began), a `fresh` context, and `use_worktree: false`. Give a full brief that includes the word "ultracode" and the reporting line to the team lead.
- **Heartbeat:**
  - `CronCreate` with cron `13,43 * * * *`, recurring; session-only, dies with the session; 30-day expiry.
  - The prompt is the team-lead heartbeat: list sessions, read the changed ones, answer approvals, apply the idle rule, check git hygiene, check the maker issues (read-only), run `ilab status`, update this folder, and tell the owner only what matters.

## Maker issues (read-only, never reply)
- `gh issue view 32 --repo TUMFTM/truckscenes-devkit --json comments --jq '.comments|length'`
- the same for `ai4ce/wanderland` #10.
- Any new comment goes to the owner. Replies need the owner's yes (D138).
