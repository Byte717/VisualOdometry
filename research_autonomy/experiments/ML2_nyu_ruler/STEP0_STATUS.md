# ML-2 step 0: status (2026-12-24, ~23:55 EST, X18 session)

**Superseded (2026-12-25):** the team lead approved the download; the file was fetched to ilab3 (DOWNLOAD_LOG.md) and step 0 goes on under RULES.md.

**STOPPED at step 0.1, as the spec says: NYUv2's official labelled file is not on the cluster or on this Mac. Nothing was measured, no rule was needed yet, nothing was downloaded.** Spec: `team_lead/inbox/ideas/IDEAS_main-lead.md`, ML-2 (approved for step 0 only, CPU ≤ .5 h, no download).

## What was searched (read-only `find`, `ls`, `du` through `ilab run`; no transfer)
| Place | Result |
|---|---|
| ilab1, ilab3: `$HOME`, `/common/users/$USER`, `/freespace/local/$USER` | No `nyu_depth_v2*`, no `*labeled*.mat`, no `splits.mat`, no `*nyu*.mat`/`.h5`; no `.mat`/`.h5`/`.hdf5` file over 100 MB anywhere |
| ilab2: the same three places (first search only) | Nothing found (`/freespace/local/$USER` is 8.2 GB) |
| ilab4 | No `/freespace/local/$USER` |
| `/common/users/$USER/vo/data/moge_eval/NYUv2` | 654 folders, each `image.jpg`, `depth.png`, `meta.json` (intrinsics only): no labels |
| `/common/users/$USER/vo/data/mb/NYUv2` | 654 `.npz` with keys `rgb` (480x640x3), `depth` (480x640 float32), `K`; `index.jsonl` (id, family, scene = photo id): no labels |
| `/freespace/local/$USER/devpack/records/bench/NYUv2` (ilab3) | One `moge2.jsonl` (model records) |
| `/freespace/local/$USER/b1/...` (ilab3) | B1's edited pictures with inserted persons and doors: not NYUv2 labels |
| This Mac (Spotlight: `nyu_depth_v2`, `labeled.mat`) | Nothing |

## What would let step 0 go on
The official file `nyu_depth_v2_labeled.mat` (NYU's page, about 2.8 GB, no form, no licence line; cite Silberman et al., ECCV 2012). From memory, to be checked when the file is read, not before: it holds the 1,449 labelled photos with per-pixel object labels, instance ids, names and scene names, in the official order. Its `scenes` field would also settle the scene order of `research_autonomy/context/online/ANSWERS.md` (Q-NYU-scenes) for good. Storage would be ilab3 `/freespace/local/$USER/` (data never on the Mac). The team lead asked for a separate yes before any such download.

When the yes comes: rules first (`RULES.md` here: usable-object definition, the ruler-noise measurements where truth error cannot enter, the go/no-go simulation with its 80% mark at about 60 rooms and noise .05 or 35 rooms and .03), committed before any label is read; then the count and the simulation, within the step-0 CPU budget.
