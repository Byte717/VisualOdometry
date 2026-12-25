# STATE: live state of the project (team lead keeps this current; last update 2026-12-24 ~23:35 EST)

The session roster is in `SESSIONS.md`. Every approval is in `NUDGES_LOG.md`. Every check is in `LEAD_LOG.md`. `TEAM_STATUS.md` is the older, more detailed table.

## Usage (account plan limits)
- Weekly all-models: **65% used** at 23:02 EST on 12-24; resets 2026-12-31 02:00 UTC. **Owner, ~23:10: use it all for the next hour, no reserve.** The dataset scout self-limits at 75%: tell it the owner lifted that if it stops.

## Git
- **Branch:** `research/autonomy`. Head ≥ 21ba8fd: the merge of `origin/main` (209754f) plus the fix that carries over the collaborator's VOD-D98/VOD-D99.
- **Not pushed.** origin is public; pushes need the owner.
- **Uncommitted:** `PROJECT_CONTEXT/` (this folder; never committed yet), the folders of running experiments, `research_autonomy/context/online/ANSWERS.md` (Q-X23, Q-X23b), the X19 blind-agent notes, `results/r4_C2/`.

## Overnight 12-24 to 12-25 (historical; all finished, see OVERNIGHT_LOG_2026-12-25.md)
| Exp | What | Session | State | Cap |
|---|---|---|---|---|
| **X25** (was X22b) | Table 5 token/resolution sweep (1,200/1,800/3,600; 7 sets incl. DIODE), whole and cut | main lead | RUNNING on ilab3 since 23:18 (rules 6c828ae; 10 jobs, ≤4 at once; end after ~01:30) | ≤4 GPU h, ≤4 GPUs |
| **X30** | fair bed for the owner's multilevel idea (real levels) | ex-X19/X27 session | RUNNING (frozen 322aae7; void gate first) on the python/perl desktops | ≤1.5 GPU h, ≤2 GPUs |
| **X28** | HAMMER ruler: is HAMMER's truth at the right metric scale? (two whole-photo verdicts hang on it) | x28-hammer-ruler `local_cf5529b7` | started ~23:30; rules → reviews → step 0 desk (lookups chat) → step 1 CPU | step 2 download needs lead yes |
| **X29** | verdict ledger for draft 10 (5 axes + EDGE) + feeding-shift table + options memo | x29-verdict-ledger `local_98689a05` | RUNNING (rules 31ab891) | CPU ≤1 h |
| X23 | crop mechanism (MoGe-2, KITTI only); step 0 CPU, step 1 ≤0.15 GPU h | research_ideas | FROZEN 30e3843; waits for the login, then Slurm | as approved |
| X24 | X22 audit, NARROWED | research_ideas | DONE: reproduced, 58/60 cells; UniK3D-L K convention rerun approved (≤.02 GPU h) | ≤0.3 GPU h |
| X20 / X21 | DDAD second truth (8-scene pilot only) / NYUv2 sensor type (one room only) | dataset scout | X21 frozen (e0c8c16) but Google Drive quota blocks Redwood ≤24 h; X20 rules not frozen (shift gate rebuilt a third time); both need iLab | ≤10 GB, ≤10 CPU h joint |
| place units + power triage | are NYUv2/DDAD intervals too narrow (correlated blocks)? then which PA1 reopen items are readable | directions review `local_fe81ab42` | approved ~00:05, task 1 first | CPU ≤1 h each |
| **A1** | blind replication of every headline number in draft 10 (positive control: 3 planted errors) | a1-replication `local_019dbdc2` | started | CPU, many agents |
| **A2** | correctness audit of the analysis code behind the paper (finders → verifiers → loop until dry) | a2-code-audit `local_e16c2df3` | started | CPU |
| **X31** | DIODE truth convention: axis vs ray from X15 turn pairs (≤0.5 CPU h) | x31-diode-axis-ray `local_acc60679` | started | CPU |
| **A3** | red-team of draft 10's CLAIMS (7 lenses incl. 3 simulated venue reviewers; adversarial verify) | a3-claims-redteam `local_22fe065f` | started | read-only |
| **Protocol survey** | how MoGe, DIMED, UniDepth/UniK3D, Metric3D, DA2/DA3, Depth Pro, ZoeDepth etc. feed test photos and use K; do leaderboards mix protocols? (ONLINE chat, one file) | protocol-survey `local_2a8ac72a` | started | internet allowed; writes `context/online/PROTOCOL_SURVEY.md` |
| **VO track plan** | decision-ready plan for a visual-odometry track (design only) | vo-track-plan `local_8e2d44e0` | started | no runs; `PROJECT_CONTEXT/plans/VO_TRACK/` |
| VO-Depth | collaborator's campaign; E005 heal running on their Mac since 21:58 (6 h cap) | other checkout | see `knowledge/vo_depth.md` | theirs |

## Finished tonight
- **X18:** DONE (SCOPE_MEMO 30c1437); the session is evicted.
- **X26:** DONE (closed, not readable at its bar; 510f137). Its session is now on the place-unit check, then the power triage.
- **X27:** DONE (VOID, D154). Its session is now on **X30** (fair-bed design, CPU).
- **X18:** done on both feedings. SCOPE_MEMO pending the recount. Test A is a decisive KILL on cut and whole photos (per-drive oracle +.0073 cut / +.0061 whole ln). Test B "not shown".
- **X19:** done (TB1 confirmed).
- **X22:** done (D152, D155).
- **X26:** CLOSED, CONTROLS FAIL at 0 GPU h. No rerun.
- **X27:** VOID (D154): the bed is too easy; marks UNCLEAR.
- **PA1:** done (D151). The reopen list is PAUSED until a positive control passes on a real bed.

## Just established (details in `COLLECTIVE_KNOWLEDGE.md`)
- **X22:** with the true camera, the constant hurts MoGe-2 by −15.3% on cut photos but only −6.7% [−9.7, −4.0] on whole photos.
  - U leads on whole photos: MetricAnything +14.9 (+7.7 over MoGe-2 plus the constant); UniK3D +9.5 (CI touches 0); FoundationGeo +4.2, not shown (it was +11.3 on cut photos).
  - With K, UniK3D beats MoGe-2 plus the constant on whole photos: +14.0 [1.5, 24.4].
- **X18 Test A:** even a perfect per-drive metric anchor buys only +.0073 [.0035, .0115] ln beyond one constant on KITTI [E, P_cut]. So a VO metric source is not worth a scope change for size alone.
- **PA1:** only 14 of 43 archived kills are clean (D151).
- **TB1:** the truth bound fails on DDAD and NYUv2 (D148).
- **X17:** the crop drives the KITTI gap.
- **D149:** HAMMER's ruler is unresolved (nothing published).

## Running now (12-25 noon)
- **Compression deep dive:** X34 width pruning `local_82ac44cd` (Slurm 2109710) and X35 loops plus deltas `local_65beaf28` (Slurm 2109673) are running. X32b is approved (research_ideas `local_993df2bd`). X32 and X33 are done. See `knowledge/compression.md`.
- **X36, the largest Depth Pro 2** on the paper's protocol: main lead `local_94896277` (owner: "Run the Depth Pro 2"). It stops if a click-through is needed.
- **Draft 11 framing:** option B (the lead decides, per the owner), plus TOPICS.md, both with the main lead.
- **findings/unik3d_diode_camera/:** the protocol-survey session `local_2a8ac72a` builds it. The lead pushes it as its own branch (the owner asked).
- **Snapshot push of everything:** after all of the above lands.

## Waiting on the owner
The owner is back (12-25 morning). Open items are in `OWNER_RETURN_BRIEF.md`.
0. ~~`ilab login`~~: restored by the owner 00:01 EST, 12-25; the ticket runs to 23:44 on 12-25. Lapses happen about every 1–2 h of idle, so watch for them.
1. **Paper:** the title and frame. X29's options memo will inform it; the main lead proposes keeping the current title. Also the author line, the human reader (to be named later, D142), and whether to publish the plan and the older endings. The Depth Pro 2 licence is asked only if X29 shows the count matters.
2. ~~Commit `PROJECT_CONTEXT/` locally~~: done by the team lead at 00:15 under the delegation (local only, never pushed). Revert with `git revert` if unwanted.
3. **Relay `FOR_VO_DEPTH.md` to the VO-Depth thread** (it cannot be messaged from here). Settle with the collaborator who approves VO-Depth GPU requests, and agree on VOD-D### numbering.

## Waiting on the team lead
- **Public push (the owner asked, 12-25 morning):** after X32 lands and the sessions are idle. ONE snapshot commit on top of public 255116b goes to the new branch `research-snapshot-2026-12-25` over HTTPS with gh credentials, after rescanning it (login name, secrets, big files, email). Never the raw history.
- X28/X29/X23/X24 approvals as they report. The lookups chat gets one batched request (X28 step 0 + X29 novelty question) when those sessions send it.
