# SESSIONS: who is who (Claude Desktop sessions on the owner's Mac)

Message a session with `SendMessage` (`to` = its `local_…` id). Read its transcript with `tools/tx.py ~/.claude/projects/-Users-<owner>-Programming-collaborations-VisualOdometry-VisualOdometry/<uuid>.jsonl`. The live status of each session is in `STATE.md`.

| Role | Sidebar title | Session id | Transcript uuid | Writes | Approvals from |
|---|---|---|---|---|---|
| **Team lead** | VisualOdometry research team leadership | `local_01a59c2b-9601-4c23-bce2-f30891f3b043` | `06d182e9-…`, continued as `26b05bc5-…` | `PROJECT_CONTEXT/` | owner |
| **Main depth lead** | Code and model architecture summary | `local_94896277-747d-4bbe-b614-4a9377ad4f58` | `2c7203d2-3682-45a3-aac4-0ed4243ddfe9` | `research_autonomy/` (DECISIONS, CURRENT_STATE, ledger, paper; X1–X17, X22, X25+) | team lead (D146) |
| Dataset scout (child of main lead) | Find metric depth datasets | `local_405a1c92-2351-4ba3-a9fe-90f8d90ec9d1` | `a38c4b9b-3f1a-412e-bf31-cd5327e1e724` | `DATASET_CANDIDATES.md`, `X20_ddad_second_truth/`, `X21_nyu_sensor_type/`; may use the internet | team lead |
| research_ideas (owner's ML ideas, now depth X23/X24) | GPU cluster model optimization exploration | `local_993df2bd-4bbf-4940-bcf0-c603bcf15a0b` | `2a935b23-40d8-4821-a50d-b60effcfbfa7` | `research_ideas/`, `X23_crop_mechanism/`, `X24_x22_audit/` | team lead for X23/X24 (owner: "Yes, lead decides"); otherwise the owner |
| Directions review, then PA1, then X26 (closed: CONTROLS FAIL) | Research directions review | `local_fe81ab42-16f0-48b2-9be6-39d9bdf3e54b` | `d9337308-3d42-4824-8584-963536ab6499` | `reasonedIdeas/OTHER_DIRECTIONS*`, `reasonedIdeas/other_directions_checks/`, `X26_k44_retest/` | team lead; its own permission check refused the X26 launch, which only the owner can allow there |
| X18 information ladder | X18 information ladder and metric-anchor rung | `local_6e34de88-ff61-4bfd-b50f-973a89bca41f` | `2bb82415-8da3-4a6a-82c7-82abdf260f46` | `X18_information_ladder/` | team lead |
| X19 recount, then X27 (VOID, D154) | X19 truth-error bound closeout (TB1 recount) | `local_5b48245b-125f-485a-9f1c-175dbe418ff4` | `837284eb-bb62-475b-8ccd-96578641bdbe` | `X19_truth_bound_closeout/`, `X27_x11_design_a/` | team lead |
| X28 HAMMER ruler | X28 HAMMER ruler | `local_cf5529b7-f5a7-4c86-86cb-b1e1c68f5ed0` | — | `X28_hammer_ruler/` | team lead |
| X29 verdict ledger | X29 verdict ledger for paper draft 10 | `local_98689a05-2986-4384-ad0a-20db7b1c9862` | — | `X29_verdict_ledger/` | team lead |
| A1 replication | A1 blind replication of draft 10 numbers | `local_019dbdc2-df4a-4b07-8f91-4fece5c3de39` | — | `research_autonomy/audits/A1_replication/` | team lead |
| A2 code audit | A2 code audit of the paper's analysis code | `local_e16c2df3-b806-4136-b7bc-3c29784b6d14` | — | `research_autonomy/audits/A2_code_audit/` | team lead |
| A3 claims red-team | A3 statistical red-team of draft 10's claims | `local_22fe065f-daab-4eea-9e83-a27d4b374838` | — | `research_autonomy/audits/A3_claims/` | team lead |
| X31 DIODE axis or ray | X31 DIODE axis or ray (truth convention) | `local_acc60679-1753-4614-9bf5-67d376461a0e` | — | `research_autonomy/experiments/X31_diode_axis_ray/` | team lead |
| Protocol survey (online) | Protocol survey: how metric-depth evals feed photos | `local_2a8ac72a-9f96-4efb-9a6f-320ccd0fa035` | — | `research_autonomy/context/online/PROTOCOL_SURVEY.md` only; internet allowed | team lead |
| VO track plan | VO track plan (design only, for decision) | `local_8e2d44e0-e5ce-4911-805e-fb56d5eb3d57` | — | `PROJECT_CONTEXT/plans/VO_TRACK/` | team lead |
| Online lookups (child of main lead) | Search: open lookups for the paper | `local_85ec12c1-07c8-46a4-b06e-feab43a87e9e` | — | `research_autonomy/context/online/ANSWERS.md` only; internet allowed | team lead / main lead; STANDBY |
| (done) Visual odometry research directions | — | `local_487fca90-…` | — | a Claude Docs page | — |
| (done) Literature chats | backward threading; seed + low-rank | `local_071353ae-…`, `local_3468fff1-…` | — | `research_ideas/*/LITERATURE*.md` | — |
| (side chats) | btw: … | `local_4bafd440-…`, `local_52d5570e-…`, `local_d6dad92d-…` | — | nothing | — |

**Outside this checkout: the VO-Depth thread.** It works in another checkout, `/Users/Shared/Code/Projects/VisualOdometry`, on branch `main`, with git user Byte717, and pushes to `origin/main`. It has its own Claude and its own rules (handoff: `knowledge/vo_depth_HANDOFF_2026-12-24.md`):
- a student ≥25% smaller than MoGe-2 L (≤248,176,158 params);
- no quantization;
- an original architecture;
- all write-ups go into `reasonedIdeas/REASONED_IDEAS.md` only;
- a 5.4 GB download cap;
- MPS tests are allowed;
- Lambda GPU work needs its owner.

Our notes for it are in `FOR_VO_DEPTH.md`, which the owner relays. It cannot be messaged from here: coordinate through git (records in `DepthModelMax_Research/campaigns/v5_macos_20261216/`) and through the owner.

| x33-signal-audit | X33 which signal predicts block importance | `local_501e236e-50be-442f-83b4-4174faebc29d` | 12-25 | research_autonomy/experiments/X33_signal_audit/ | running |
| x34-width-pruning | X34 width pruning at -25% | `local_82ac44cd-f4e6-4f70-b09c-4f2b88166a9e` | 12-25 | research_autonomy/experiments/X34_width_pruning/ | running |
| x35-loops-lowrank | X35 loops + low-rank deltas, distilled | `local_65beaf28-0c4f-4b61-a98a-640a6b34aa83` | 12-25 | research_autonomy/experiments/X35_loops_lowrank/ | running |
