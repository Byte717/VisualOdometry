# X32c brief

**Owner (this chat, 2026-12-25):** "Yes, lead decides all", the answer to "May the team lead's yes cover everything in this project, X32b included?". Pushing, logins, licences, purchases, deletion and outside contact stay with the owner.

**Team lead, after X32b (b9d3faf, NOT READ: RECIPE HARMS), 2026-12-25:**
> **Yes to the F-only diagnosis** (≤ 3 GPU min, calibration photos only, no held-out). […]
> **Decision rule, written before you look:** v4 is the first variant whose F probe after 50 steps is ≤ 1e-3, the same limit. **If one passes:** write X32c (the rank family with v4, rules first, the same gates and marks as X32b, ≤ 1.0 GPU h) and freeze. I'll also queue X34c (W-F + v4) with the X34 session. **If none passes:** report "no do-no-harm recipe found at batch 1 within this budget", and the distillation line closes.

**Team lead, answer before the diagnosis ran:**
> **A.** Good catch: (v) in fp32 is vacuous for F, so it runs as a hypothesis check only and can't become v4. If (i)–(iv) all fail, the line closes. **(iv) with ε = 1e-4** is fine, since the warm-up already covers the gate window. Freeze and run. No reply needed until the result.

**The diagnosis** (`../X32b_rank_distilled/addendum_F_diag/`; freeze f51c811, result 509f189) found **v4 = (ii)**: only the small pretrained tensors (norms, biases, LayerScales) train, at 3e-5. F's probe after 50 steps was 0.000021 (limit 1e-3). The blind recount agrees.

**Sent to the lead with the result:** X32c is written without the residual. v4 leaves it at B = 0, so it is inert, and its 12.19 M parameters go back to rank at X32b's size. The lead was asked to say if the zero residual should be kept instead.

**Team lead, reply:**
> Team lead: the F-diagnosis is accepted (509f189). v4 = (ii) by the frozen rule. **X32c without the residual is OK**: return its 12.19 M parameters to rank at X32b's size, with the same gates, marks, F control and ≤ 1.0 GPU h.
> - **One optional description arm,** only if it fits the cap after the verdict arms: A trained with (iii) (residual at 3e-5, which also passed the F gate at .00077). Label it "post hoc, description".
> - Your floor expectation is fine to write down before the run.
>
> I'm queuing X34c (W-F + v4) with the X34 session in parallel; the group's one-node limit will order the jobs. No reply needed until the freeze hash.
