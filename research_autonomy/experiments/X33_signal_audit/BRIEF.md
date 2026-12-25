# X33 brief (from the team lead, 2026-12-25; verbatim)

Background (from the session that started this one):
The owner reopened "backward threading" compression on 2026-12-25 and asked for a deep dive with several parallel branches. The goal: compress frozen MoGe-2 ViT-L (the base model of our metric-depth paper) by ≥ 25% of encoder parameters, with no quantization and little loss, using signals of "where learning happened" to decide what to keep, compress, or thread back.
- **X32** (another session, frozen 6fd4461, job queued on ilab3) tests Fisher-weighted SVD and loop-threading against uniform, inverse and random controls on KITTI.
- **The branches:** X33 (you) asks which signal is right. X34 tests width pruning. X35 tests loops plus low-rank deltas with distillation.
- **Shared ground:** all branches use X32's photo split (calibration from 7 KITTI drives not recorded on 09-26, held-out from 21 drives on 09-26) and X32's metrics, so results compare directly.
- **Standing rules:** rules frozen before any number, a planted control, a kill mark, one fresh reviewer and a blind recount. The team lead approves within these caps; the owner keeps the iLab login, public pushes and licence decisions.
- **Earlier result:** the 12-24 record on small MLPs found K-FAC-chosen updates best and closed the line; the owner has now reopened it.

Task:
You run **X33, the signal audit**, one branch of the owner's deep dive into compressing a frozen metric-depth model. Report to the team lead (session "TEAM LEAD") with SendMessage, ≤ 8 lines per report.

**Question.** For frozen MoGe-2 ViT-L, which per-block signal best predicts the real cost of removing or compressing that block? And is the ranking a property of the model, or of the scene domain?

**Read first (≤ 15 min):**
- `research_autonomy/experiments/X32_backward_threading/RULES.md` (frozen 6fd4461) and its code: the sibling experiment, with the shared photos, metrics and Fisher definition. Copy what you need into your own folder; never edit X32's files.
- `research_ideas/partition_gradient/REPORT.md` and `research_ideas/backward_threading/REPORT.md`: the closed 12-24 record.
- `PROJECT_CONTEXT/RULES.md` §10–12 and `PROJECT_CONTEXT/TOOLS.md` (iLab, Slurm, desktops).

**Design (put it in RULES.md and commit before any real number):**
1. **Ground truth.** Over X32's 64 calibration photos (`sample.json`, sha 47679ab0…), measure the error change when block i is skipped (identity), for all 24 blocks. Also measure it when block i's weights are replaced by a truncated SVD at the rank that removes 25% of that block's parameters. Use X32's metrics: AbsRel and mean |ln scale|, with the true camera given and not given, protocol printed beside each number. Repeat on X32's 200 held-out photos as a check.
2. **Signals** on the same 64 photos:
   - (a) Fisher, X32's definition: the mean squared gradient of the depth loss, through MoGe's shift solve;
   - (b) OBD saliency, Σ F·w² per block;
   - (c) the fine-tuning delta ‖W_MoGe − W_DINOv2‖/‖W_DINOv2‖ per block (literally "where learning happened"). This needs the public DINOv2 ViT-L/14 weights: check the licence first, ≤ 1.5 GB, and log the download;
   - (d) block influence, 1 − cos(block input, block output);
   - (e) random.
3. **Prediction, written before any data.** For removal cost, second-order theory says (b) should beat (a), because removal sets Δw = −w and the loss is about ½·ΔwᵀFΔw. Record whether it holds.
4. **Domain.** Recompute signals and ground truth on 64 indoor photos from a development split of an exposed indoor set (e.g. iBims-1 or NYUv2), from places disjoint from anything held out. Report the Spearman correlation between the KITTI and indoor rankings.
5. **Marks:**
   - PASS: a signal reaches Spearman ρ ≥ .6 with the removal cost, its interval excludes .3, and it beats random.
   - KILL: every signal's interval includes 0.
   - Use a planted positive control, e.g. a synthetic signal equal to the ground truth plus noise at a known ρ, which must be recovered. Also check the ground truth's split-half reliability.

**Caps and process:**
- ≤ 0.5 GPU h on iLab (Slurm on ilab3, or an idle desktop per TOOLS.md), ≤ 3 GB downloaded.
- Rules and program committed first, one fresh reviewer, one run, a blind recount of the verdict numbers only.
- Folder `research_autonomy/experiments/X33_signal_audit/`; commit by path only; never push.
- Pipe cluster output through `sed -E 's/\bva[0-9]{3}\b/$USER/g'` (§11). A blocked action stays blocked (§12).
- No online search; send novelty questions to the team lead.
- The owner keeps `ilab login`. If it lapses, tell the team lead and wait.

**Done:** RESULT.md with the signal-vs-ground-truth table, the domain correlation and the marks, plus a ≤ 8-line report. X34 and X35 may cite your table, as description only.
