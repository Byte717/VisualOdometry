# X32b pre-freeze review (one fresh reviewer, 2026-12-25)

The reviewer read BRIEF, the v3 recipe, RULES, x32b.py, analyze.py, selftest.py and both sbatch files. It also read the x32/x35 functions x32b.py calls, and MoGe's `infer`, solver and DINOv2 code.

They ran the CPU selftest: 46 of 46 passed. They checked the stated numbers: P*, the budget, q = 31, C's 0.7042 and qkv rank 540–541, A's and D's dense blocks, the tap fractions, and the cuts of 25.0001 %, 25.345 % and 23.648 %.

They found no gradient, LRLinear, counting, groups, autocast, restore or records bug that would crash on the GPU or silently compute the wrong thing.

Verdict: **"freeze: no (fix points 1, 2, 3, 5)"**. All seven points were taken.

| # | severity | point (reviewer, shortened) | fix |
|---|---|---|---|
| 1 | major | The time only just fits: at 0.30 s/step the hard stop falls before E2, giving NOT DECIDED. | The six untrained ("before") evaluations, description only, now run after all trained arms, while time remains. analyze no longer needs them. RULES §4 updated. The smoke's projection goes in `SMOKE.md`. |
| 2 | major | RULES made F's failure non-blocking without a reason. F is the only gate with teeth. Harm confined to dense matrices would bias condition 1, since A, D and E have 40 dense matrices with residuals and C has none. | F failing → NOT READ: RECIPE HARMS, as the lead's rule names "the full model". The job runs F first; if it fails, the arms run only their 50 gate steps and nothing is evaluated. RULES §5 gives the reason. |
| 3 | minor | analyze checked completeness before the gate, against "the gate comes first". The step from "arm not read" to "no family mark" had no stated reason. | analyze tests the gates (F and arms) first. RULES §5 adds the reason: conditions 1–3 need all six arms. Selftest cases added: F fails; failed gate plus incomplete arm; PASS without the before stages. |
| 4 | minor | τ's justification mixed X34's K-only v2 probe with the v3 probe, and MSE with RMS. | Reworded: τ = 1e-3 is an RMS of about 3.2 %, about 0.27 of W-F's 11.5 % in RMS, and 25× the bf16 floor of 4e-5. |
| 5 | minor | Pre-freeze artefacts were missing: `frozen.sha256`, `SMOKE.md`, the limits set from the smoke. The sbatch files cited §8 instead of §7. | Smoke run, then `SMOKE.md`, `-t` = 72 − smoke minutes, hard stop 4 min under, `frozen.sha256`, all committed with RULES. The section references are fixed. |
| 6 | minor | After a gate failure, `last` is short, so the next hard-stop check underestimates. | `last = max(last, …)`: the longest arm so far. The untrained evaluations keep their own longest time. |
| 7 | minor | The limits did not record that X32, X34 and X35 already read the 200 held-out photos, or that X34's held-out finding motivated v3. | Added to RULES §9. |

After the fixes: selftest 49 of 49 (three verdict cases added).

After smoke 1 (`SMOKE.md`): G1b stopped the job (1.7e-5 > 1e-5). `LRLinear.forward` now fuses the bias into the frozen product as `nn.Linear` does; a regression check was added; selftest 50 of 50; smoke 2 passed every gate, G1b 0.0.
