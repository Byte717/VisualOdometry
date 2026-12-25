# X34 brief (from the team lead, 2026-12-25; verbatim)

"You run **X34, width pruning**, one branch of the owner's deep dive into compressing a frozen metric-depth model. Report to the team lead (session "TEAM LEAD", id `local_01a59c2b-9601-4c23-bce2-f30891f3b043`) with SendMessage, ≤ 8 lines per report.

**Question.** At −25% of MoGe-2 ViT-L's encoder parameters, with no quantization, does structured WIDTH pruning guided by a learning signal beat uniform width pruning? MLP hidden units take about two thirds of each block's parameters; attention heads are the rest. And how does width pruning compare with X32's depth arms (whole-block removal or threading) at equal size?

**Read first (≤ 15 min):**
- `research_autonomy/experiments/X32_backward_threading/RULES.md` (frozen 6fd4461) and its code. Reuse its photo split (`sample.json`, sha 47679ab0…), its loader, its metrics and its Fisher definition (through MoGe's shift solve). Copy them into your folder; never edit X32's files.
- `research_ideas/partition_gradient/REPORT.md`: the closed 12-24 record.
- `PROJECT_CONTEXT/RULES.md` §10–12 and `PROJECT_CONTEXT/TOOLS.md`.

**Design (RULES.md committed before any real number):**
1. **Arms**, all at −25% of encoder parameters (±0.5%), with no retraining in the main read:
   - **W-F:** per-unit saliency from the calibration photos (e.g. squared gradient × activation, or OBD per unit, stated in the rules), with each block's budget allocated by block Fisher;
   - **W-U:** uniform width per block, units ranked by weight magnitude;
   - **W-D:** inverse allocation;
   - **W-R:** random allocation, 3 seeds.
   - State how heads and MLP units share the budget, and keep that split the same in every arm.
2. **Metrics:** X32's, i.e. held-out AbsRel and mean |ln scale| with the true camera given and not given, protocol printed beside every number, using X32's drive-clustered noise rule.
3. **Marks:**
   - PASS: W-F beats W-U by ≥ 10% relative error, and W-D is worse than W-U.
   - KILL: W-F within noise of W-R.
   - Planted positive control: make a few units' outputs decisive (e.g. scale them up and check that a saliency ranking finds them), or another control that can fail, stated in the rules.
4. **Description:** your best arm against X32's best arm at equal size, once X32's result is committed (read it after your own result is written).
5. **Optional recovery:** ≤ 0.5 GPU h of distillation from the full model, the SAME budget for W-F and W-U, using teacher outputs only (unlabeled frames from the calibration drives are fine). Report how much of the loss each recovers.

**Caps and process:**
- ≤ 1.5 GPU h on iLab (Slurm on ilab3, or an idle desktop per TOOLS.md), ≤ 2 GB.
- Rules first, one fresh reviewer, one run, a blind recount of pass/kill numbers only.
- Folder `research_autonomy/experiments/X34_width_pruning/`; commit by path only; never push.
- Pipe cluster output through `sed -E 's/\bva[0-9]{3}\b/$USER/g'` (§11). A blocked action stays blocked (§12).
- No online search; send novelty questions to the team lead.
- The owner keeps `ilab login`. If it lapses, tell the team lead and wait.

**Done:** RESULT.md with the four arms, the marks and the comparison with X32, plus a ≤ 8-line report."

Background in the same message (summarised): the owner reopened "backward threading" compression on 2026-12-25 (goal: compress frozen MoGe-2 ViT-L by ≥ 25 % of encoder parameters, no quantization, little loss, using signals of "where learning happened"); X32 tests depth-wise options, X33 audits the signal, X35 tests loops plus low-rank deltas with distillation; all branches share X32's photo split and metrics; standing rules: rules frozen before any number, a planted control, a kill mark, one fresh reviewer and a blind recount.
