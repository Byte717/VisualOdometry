# X34 pre-freeze review (one fresh reviewer, 2026-12-25) and what was done

## Round 1, on the first draft (no-training verdict, optional distillation of W-F and W-U)
The reviewer read RULES.md, BRIEF.md, all of code/, the smoke notes and the pinned DINOv2 code. No X32 result file was opened. They ran only `selftest.py` (40/40 then).

**Verdict:** "Freeze: yes after fixes."

**Checked and found sound:**
- **Counts:** a head is 262,336 parameters, an MLP unit 2,049; the arms remove 75,589,656, which is X32's cut + 36. The masks count and check exactly these entries.
- **Zeroing equals removal:** the qkv row layout t·1024 + h·64 + d and the proj channel layout h·64 + d match the pinned `attention.py:41,50`. G1c checks this on the real block 0.
- **Gate and saliency math:** the centred gradient A − μB; heads grouped 16 × 64; mean compensation equals the gate at c = 0 with x → μ; the checkpoint fallback keeps the means right.
- **Fisher pass:** identical to X32's.
- **Arms:** W-D reverses W-F's counts; W-R uses one permutation for heads and units; uniform is 12 / 3,071; compensation is off only in W-F0 and W-U0; weights are restored bit-identically after the control, every arm and every distillation.
- **Distillation:** both arms got the same steps, order and lr; the removed entries get exactly zero gradient; only teacher outputs from calibration drives are used.
- **No leakage:** no held-out photo affects any choice.
- **analyze.py** matches the rules.
- **The control change after smoke1** is legitimate.

**Findings (severity) and what was done:**
1. **(major) The planted control could fail for no real reason.** κ came from the 64-photo saliency, but the ranks were re-measured on 16 photos, and the smoke runs (4 photos) never tested that difference. The losses were also discarded.
   Done:
   - the control is now a function, `planted_control()`;
   - it measures pre and post on the same 16 photos, each pass with its own means;
   - it stores the losses, and names "non-finite loss or saliency" as a failure reason;
   - RULES §5 says so.
2. **(major) The informative floor labels two readable outcomes UNINFORMATIVE.** Done, RULES §5 and `analyze.family`:
   - "profile wrecked, W-U not" is now NEITHER (profile wrecks, uniform does not);
   - "W-U wrecked, profile not" still reads the allocation test: KILL if it holds, else UNINFORMATIVE (W-U wrecked), and never PASS.
   - Selftest cases added for both.
3. **(minor) The size claim holds for the backbone, not for MoGe's encoder module** (−24.497 %, 0.003 points outside ±0.5 %). Done: RULES §3 says "encoder" means the DINOv2 backbone (X32's reading) and states all three figures.
4. **(minor) The wording of condition 1** ("the interval of that ratio"). Done: "the drive-clustered interval of r = 1 − X/U lies above 0".
5. **(minor) The node was not pinned.** Done: `#SBATCH -w ilab3`.
6. **(minor) The control had a confound, and its scope was unstated.** Done:
   - units and heads are planted in separate passes;
   - RULES §5 says the control tests wiring, indexing and the κ² scaling, not whether saliency predicts the damage of a 25 % cut.
7. **(minor) Selftest gaps.** Done:
   - the control function is tested on a toy net, where it passes when wired right and fails when the measurement is mis-indexed;
   - the floor cases and NOT DECIDED are tested.
8. **(minor) The distillation time estimate was stale.** Done: RULES §7/§9 use smoke3's measured 0.36 s per step.

**Changes made between rounds for other reasons** (see RULES §0):
- **Distillation is the primary read, at the lead's request after X32 landed.** It uses the shared DISTILL_RECIPE.md (X35 commit 2c20b04): 1300 steps, lr 3e-5 for pretrained weights, bf16 autocast, mirrored inputs, warm-up then cosine, clip 1.0. The arms distilled are W-F, W-U, W-R0 and W-D, then W-C, W-R1 and W-R2 if time remains.
- **W-C** is "LS-repair (CORP-like, my reconstruction, not CORP)". It follows the lookup's §CORP_METHOD (commit 1f7bd68): MLP units only, CORP's score E[x²]·‖W₂ col‖, a uniform split, and the centred ridge repair with λ = 1e-3.
- **ViT-B and ViT-S** are added as released, as description rows.
- **d_ref** is added.
- **After smoke4**, the control's unit limit was widened to the top 2 % (82 of 4,096); see `SMOKE.md`.

The selftest now has 53 checks, all passing.

## Round 2, on the redesign (same reviewer)
**Verdict:** "freeze: yes after fixes"; all 7 findings minor. Selftest 53/53.

**Checked and found sound:**
- the round-1 fixes;
- the match with the recipe: steps, order, schedule, clip, bf16 scope, skip rules, teacher cache with mirrors, depth truth deleted;
- the decision rules and NOT DECIDED;
- W-C against §CORP_METHOD (score, centred ridge B and c, fold-in, λ = 1e-3, stated departures, size);
- the ViT rows, excluded from the best-arm picks;
- the widened control limit ("legitimate");
- the budget.

**Findings and what was done:**
1. **RULES §8 G2 was wrong for W-C.** Done: it now states W-C's own counts (384 heads, 61,413 units, 75,589,659 zeroed).
2. **Two paragraphs of SMOKE.md were stale.** Done.
3. **The file to be frozen was not the one smoke4 ran.** Done: a fifth smoke run on the exact file to be frozen (SMOKE.md).
4. **The time budget is tight** (0.4 s per step). Done:
   - RULES §7/§9 say that W-C's, W-R1's and W-R2's distillations and part of the later reads may not fit;
   - W-S moves into the first untrained group, since it explains a KILL.
5. **The pool size was not checked.** Done: the job asserts 165 photos outside smoke mode.
6. **(for the lead) The recipe text and X35's reference code use different losses:** X35's code uses a soft log with ε = 0.1 m. Done:
   - X34 follows the recipe text, stated in RULES §7;
   - the lead is told;
   - `kd.jsonl` logs the share of dropped pixels.
7. **d_ref handled bad pixels differently from X35.** Done: pixels bad in either model are dropped, and their count is recorded.
