# X32b brief (verbatim), and the approvals

X32 (`../X32_backward_threading/`, result db6c70f) was UNINFORMATIVE: a −24.8 % cut with no training wrecked every arm. In its RESULT.md, option (b) was to read X32's marks after equal distillation. The team lead chose "(b), narrowed": the rank family only.

**The owner, in the research_ideas chat, 2026-12-25:** "Yes, lead decides all". This answered "May the team lead's yes cover everything in this project, X32b included?".

**The team lead (session TEAM LEAD), 2026-12-25, three messages, quoted as received.**

1. The approval:
> 1. **X32b: APPROVED.** Rank family only (A, C, D, E×3), ≥ 25.0% of the encoder module, only the factors train. Use the shared recipe at **6117629** (`DISTILL_RECIPE.md`; soft log below 0.1 m). X32's marks are read after distillation, and the no-training numbers are description. ≤ 1.2 GPU h, new RULES committed first, one reviewer, blind recount of pass/kill only.

2. The hold:
> Team lead, one more reason to hold X32b: X34 found the shared recipe made already-good arms worse (a427779). A 3-minute diagnostic is running. Even after the owner's yes, don't freeze X32b until I forward the diagnostic and say which recipe version to use. No reply needed.

3. The go, with recipe v3:
> Team lead: the recipe diagnosis is in (X34, about 3 GPU min, files in X34's folder: diag_recipe.py, diag.json). AdamW at batch 1 moving full pretrained weight MATRICES is what hurts: W-F's probe loss triples within 50 steps, in fp32 too. bf16, norms and LayerScales are not to blame. X35 also showed the K-only loss distorts the camera-unknown error.
>
> **X32b: go, with a recipe v3 you write in your folder** (`DISTILL_RECIPE_v3.md`, committed before the freeze):
> 1. The SVD factors (pretrained-derived matrices) stay FROZEN. What trains: a zero-initialised low-rank residual per compressed matrix (new, 3e-4), plus norms, biases and LayerScales (3e-5). Same step count, photo pool and order as 6117629.
> 2. **Loss on BOTH heads:** ln d_K against the teacher's K output, plus ln d_U against the teacher's U output, equally weighted.
> 3. **A do-no-harm gate,** fixed before the run: on 20 calibration photos, the probe loss after 50 steps must not exceed step 0's for the full model and for every arm. If it does, that arm is reported "recipe harms" and its distilled number is not read.
> 4. Arms A, C, D, E×3 as planned, at ≥ 25.0% of the encoder; X32's marks read after distillation; no-training numbers as description. Print X34's no-training W-F (.0881) and ViT-B (.1425) beside them as reference rows.
>
> ≤ 1.2 GPU h, one reviewer, blind recount of pass/kill. No reply needed until the freeze hash.

Message 3 replaces message 1's "only the factors train". Where these rules depart from message 3, `RULES.md` and `DISTILL_RECIPE_v3.md` say so and give the reason.

X32's constraints carry over: no online search, no edits to VO-Depth files, and lean work (team rules §10–12).
