# INDEX: where every track's records live

Each track keeps its own records. This folder only digests them and points to them. Paths are relative to the repo root.

## Active tracks (2026-12-24)
| Track | Folder | Start with | Owner of the files |
|---|---|---|---|
| **Main depth campaign + paper** | `research_autonomy/` | `CURRENT_STATE.md` (top bullet), `DECISIONS.md` (D1–D152+, VOD-D98/99 at the end), `reports/PAPER_DRAFT.md` (reading copies in `reports/for_owner/`), `reports/NUMBERS.md` | main lead (only writer of DECISIONS, CURRENT_STATE, ledger, paper) |
| Experiments X1–X17, X22, X25+ | `research_autonomy/experiments/X*/` | each folder's `RESULT.md` / `SPEC.md` / `RULES.md` | main lead |
| **Team-lead experiments** X18–X21, X26–X30 | `research_autonomy/experiments/X18_information_ladder/`, `X19_truth_bound_closeout/`, `X20_ddad_second_truth/`, `X21_nyu_sensor_type/`, `X26_k44_retest/`, `X27_x11_design_a/` | `RULES.md`, then `RESULT.md` | each experiment session |
| research_ideas experiments X23–X24 | `research_autonomy/experiments/X23_crop_mechanism/` (moved from `research_ideas/x23_crop_mechanism/`), X24 later | `RULES.md` | research_ideas session |
| **Directions review, TB1, PA1** | `reasonedIdeas/OTHER_DIRECTIONS_2026-12-24.md` (+`_long`), `reasonedIdeas/other_directions_checks/{truth_bound,power_audit}/RESULT.md` | the RESULT pages | directions-review session |
| **Reasoned ideas (owner's idea rounds 1–17)** | `reasonedIdeas/REASONED_IDEAS.md` (5,711 lines; rounds 10–17 came from the collaborator) | §9 and the last rounds | append-only |
| **VO-Depth campaign (other checkout; handoff `knowledge/vo_depth_HANDOFF_2026-12-24.md`; our notes `FOR_VO_DEPTH.md`)** | `DepthModelMax_Research/campaigns/v5_macos_20261216/` (VOD-PREREG, `experiments/VOD-E00*`), code `research_reset/vodepth/` | `knowledge/vo_depth.md` here, then its CURRENT_STATE.md | collaborator (Byte717); don't edit |
| **Owner's ML ideas (closed)** | `research_ideas/partition_gradient/`, `research_ideas/backward_threading/` | each `REPORT.md` | research_ideas session; closed by the owner ("Close both lines") |
| Online lookups | `research_autonomy/context/online/ANSWERS.md`, `QUESTIONS.md` | the latest headings (Q-X23, Q-X23b) | lookups chat |
| Owner's own words | `research_autonomy/context/driver/OWNER_2026-12-2*.md` | newest file | main lead |

## Older history (closed; read only for evidence)
| What | Folder |
|---|---|
| V2–V5 model code | `depthModel/`, `depthModelMax/` (V5 under `depthModelMax/v5/`), `train/`, `src/`, `utils/`, `scripts/` |
| V5/V6 research archive, campaigns, benchmarks, paper drafts | `DepthModelMax_Research/` (README, `campaigns/`, `benchmarks/consolidated/`, `paper/`) |
| PMCN research | `research_pmcn/` (`PMCN_REPORT.md`) |
| research_reset (architecture investigation S1–S12) | `research_reset/` (`CURRENT_STATE.md`, `ARCHITECTURE_DECISION.md`) |
| V5 reconnaissance | `V5_RECONNAISSANCE.md` |
| Old training reports (Nov 2026) | `reports/` |
| Third-party code | `interest-points/Depth-Anything-V2` |

## Off-repo locations
- **iLab:** `/freespace/local/$USER/` (node-local; x1–x10, train, c1_overlap, …), `/common/users/$USER/` (lens_check, x20, vo, dataset_lists). Data never lives on the Mac.
- **Memory notes** (persistent across chats): `~/.claude/projects/-Users-…-VisualOdometry/memory/` (MEMORY.md index: iLab access, owner priorities, public-GitHub rules, Python env, no online search in research chats, research_ideas closed, team lead is approver).
- **Session transcripts:** `~/.claude/projects/-Users-…-VisualOdometry/*.jsonl` (read them with `tools/tx.py`).

- Compression deep dive (X32–X35, 12-25): `knowledge/compression.md`; literature `research_autonomy/context/online/COMPRESSION_LIT.md`; UniK3D DIODE findings (public): `findings/unik3d_diode_camera/` (being built).

- `__LATEST__.md` (repo root): the latest important history in simple words, for the owner. Update it after every major result.
