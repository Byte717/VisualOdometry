# Knowledge: backward threading (owner's "idea 2 as meant"), T1-T4

Reader digest for the team lead, written 2026-12-24 ~17:45 EST from files only (no runs, no internet).
`BT/` = `research_ideas/backward_threading/` (repo-relative). Whole folder is **untracked in git** (owner OK needed to commit).

Conventions for every number below (unless stated):
- Metric = test accuracy, in points. d = paired difference (loop minus control), mean [95% bootstrap CI over seeds] wins/n.
- Seeds 0-9. "fresh" = seeds 10-19. Selection on val with tuning seeds 100-102. Test read once.
- Marks: WORKS = mean >= +0.5 and CI lower > 0; FAILS = CI upper < +0.5; UNCLEAR = otherwise; HURTS = zero-shot drop >= 0.5 with CI > 0 (`BT/SPEC.md` §0).
- CPU only, Apple M5. No depth data was used, so depth protocol labels (common/native, known/unknown intrinsics, raw/aligned) **do not apply**.
- Thread (i, j): the output z of hidden layer j goes back into the input of layer i, and layers i..j run T passes.
  - `rep` c = z (the literal idea, no input injection).
  - `add` c = u + αz. `lin` c = u + Fz (1 new layer). `mlp` c = u + G2 relu(G1 z + c1) + c2 (2 new layers).
  - `lin` and `mlp` are the owner's "new layers on the backward path".
  - Nets: `mlp64` = 5×64 ReLU MLP (main), `mlp32`, `res64`. Source: `BT/THEORY.md` §0.
- Status tags:
  - [ESTABLISHED] = independent review done.
  - [MEASURED] = single pass; T4cd's review was running at 17:41.
  - [UNREVIEWED] = numbers from the T4cd reviewer's in-progress logs (no REVIEW.md yet).
  - Lit = from `BT/LITERATURE.md` (a separate internet-allowed chat; its own tags *agent/summary, unconfirmed* carry over).
  - No D-ids: this track sits outside `research_autonomy/`'s decision log.

## 1. Bottom line
On small CPU nets (synthetic `planted`/`global`, sklearn 8×8 digits, a 4-conv CNN), feeding layer j back into layer i gives **no free accuracy, no efficiency gain and no extra capacity on ordinary classification** in all three regimes.
- **Zero-shot** loops damage trained nets. Damping reduces the damage but never yields a gain.
- **Fine-tuned** loops tie plain fine-tuning.
- **From-scratch** loops: their equal-parameter wins did not replicate on fresh seeds. They sit below the plain accuracy-vs-MACs frontier (9/12 points) and memorise less (−3.44).

The one clear positive is **pointer chasing**, a task built to need iteration:
- Loops with **input injection**, run T = K passes, extrapolate to hop counts never trained.
  - T4c, mean of K = 4-6: `lin` 96.78%, `mlp` 85.94%, `add` 69.06%; `rep` 19.59%; 7-layer plain net 28.65%.
- New backward-path layers beat plain injection there (+27.72 / +16.88) at the builder's picks. **Pick-dependent:** the T4cd reviewer's in-progress unstacked protocol (logs 17:47, unreviewed) moves `add`'s pick to Adam 0.003/20k (P 94.14), giving `mlp` − `add` −2.25 UNCLEAR, `lin` − `add` +2.02 WORKS (§3b T4c).
- But the loops:
  - never settle to a fixed point;
  - drop to 0.0-1.9% with one pass too many (K = 1-3);
  - must be told how many passes to run;
  - change their variant ranking with the training recipe.

Every mechanism here is published (lit). The contribution is a small, fully controlled replication.
Nothing has touched depth. The decisive next step is a fixed-point / progressive-loss test on CPU (§5 Q1; pre-registered as T5 at 17:41). Then, only with an owner yes, a weight-tied, input-injected refinement head on a frozen depth backbone against untied heads at equal parameters and equal MACs (§5 Q2).

## 2. Timeline (2026-12-24; times EST = file mtimes)
| time | event | source |
|---|---|---|
| 09:36 | SPEC.md (T1-T3 pre-registration) and THEORY.md written before any run | `BT/SPEC.md`, `BT/THEORY.md` |
| 09:46 | LITERATURE.md written by a separate internet chat (session local_071353ae). The T1 builder read only its headings | `BT/LITERATURE.md`; `BT/RESULT_T1.md` §8 |
| ~10-11 | T1 runs (~1 h 15 min). Review r1 11:09: no blocking issues; 475/475 rerun rows; 758 numbers checked | `BT/RESULT_T1.md` §8-9; `BT/verify/T1_r1/REVIEW.md` |
| ~11-12 | T2 runs. Review r1 11:40: 3 blocking issues (FLOP control for i = 1; missing fresh-seed check; divergence count), repaired. Review r2 12:12: none; 93/93 rows; 1,565 numbers | `BT/RESULT_T2.md` repair + r2 sections |
| 12:07 | SPEC_T4 written after T1-T3 results: exploratory, hypotheses fixed before T4 ran | `BT/SPEC_T4.md` |
| ~12-16 | T3 runs. Review r1 13:41: 3 blocking issues (5k-step stage 1 changed the pick; FLOP control; counts), repaired. Review r2 16:19: 2 blocking issues on what K = 4 means, applied | `BT/RESULT_T3.md` §9-10 |
| 16:23 | REPORT.md last edited. §5 (T4) and §9 (next steps) are still **placeholders** | `BT/REPORT.md` |
| 16:26-16:37 | T4ab runs. RESULT 16:43. Review r1 17:01: no blocking issues; 2,139 numbers checked; the reviewer's own fresh seeds keep every T4a conclusion | `BT/RESULT_T4ab.md`; `BT/verify/T4ab_r1/REVIEW.md` |
| 16:26-16:58 | T4cd runs (~32 min). RESULT 17:02 | `BT/RESULT_T4cd.md` |
| 17:06-17:41+ | T4cd review r1 **in progress**, no REVIEW.md yet. So far 410/410 rerun rows are bit-equal (T4c 230, T4d 180) | `BT/verify/T4cd_r1/logs/compare_repro.log` |
| 17:40 | Lead nudge to the research_ideas session (local_993df2bd); see §6 | `team_lead/NUDGES_LOG.md` |
| 17:41 | SPEC_T5 pre-registered (Q1(a) test) | `BT/SPEC_T5.md` |
| 17:43 | PLAN_NEXT: one-page depth-refinement plan for the owner; nothing run | `BT/PLAN_NEXT.md` |
| 17:47 | Reviewer logs: the unstacked protocol changes the T4c `add`/`mlp` picks and the T4d best loop; HT15 size and the T4d mark are pick-dependent (unreviewed) | `BT/verify/T4cd_r1/logs/analyze_protocol.log` |
| 17:48 | T5 smoke test running (`t5_run.py unit --smoke`); reviewer's `alt_stack.py` runs still going | process list |

## 3. Results

### 3a. Answer to the owner's literal question, by regime
The question: what does the loop do to accuracy, to efficiency, and to how much the model can learn?
| regime | accuracy | efficiency | capacity | status |
|---|---|---|---|---|
| **A. Zero-shot loop on a trained net** | Damages. `rep` falls to near chance. `add` hurts too. Damping, averaging and a val-picked best cell never beat the base (HT9 FAILS 8/8) | +MACs for a loss | n/a | [ESTABLISHED] T1, T4a |
| **B. Loop added, then fine-tuned** | Ties plain fine-tuning (HT2 FAILS 4/4 on mlp64, 8/8 on mlp32/res64). Ties an adapter (HT3). Learned vs random path: no gain shown | more MACs, no gain | n/a | [ESTABLISHED] T1 |
| **C. Trained from scratch** | Ordinary classification: no replicated win at equal parameters or equal MACs. Iterative task: wins at K = 3 (+0.65, fresh +0.80). **Extrapolates to more hops with injection** | 9/12 loop points below the plain frontier; 1.7-2.8× MACs | memorises less (−3.44) | [ESTABLISHED] T2, T3; [MEASURED] T4c/d |

Limits of the one positive (regime C, pointer chasing):
- **No fixed point.** The per-pass change |z_{t+1} − z_t|/|z_t| stays 1.0-1.7 up to t = K+4. [MEASURED] `BT/RESULT_T4cd.md` §4.4
- **Overthinking.** acc(T = K+2) − acc(T = K), mean over K = 1-3, = −56.59 (`lin`) to −71.65 (`rep`). With T = K+1 the injected loops score 0.0-1.9% on K = 1-3 (`add` 13.28% at K = 6). [MEASURED] §3, §4.4
  - Post hoc explanation: the loop does one hop per pass and ignores the K input. A pass count of K+1 can never give the K-hop answer, because the maps have no self-loops.
  - So the right pass count must be **supplied (T = K)**. That is an oracle stopping rule.
- **Recipe sensitivity.** Recipes near-tied on val (within 50/18,000 at K ≤ 3) span up to 31 points of extrapolation accuracy; identical-val (18,000) ones up to 18 (`lin` 79.77-97.63). `add` at Adam 0.003/20k (93.44) beats `mlp`'s pick (85.94). The `lin` vs `mlp` order flips between recipes.
- **No new graphs.** Almost all n = 6 inputs were seen in training (unseen share ~1e-3 at the 5k-step `lin`/`mlp` picks). "Extrapolation" means more passes plus one never-trained K bit, not new graphs. `BT/RESULT_T3.md` §4.6
- **One-hot K handicaps plain nets.** The K ≥ 4 bits are never on in training (partly by construction).
- **Not compute-matched across variants.** `lin` and `mlp` cost 12,288 and 16,384 MACs per extra pass, against 8,192 for `add`.

### 3b. Results table
Rows are grouped by experiment. Each cell starts with its status tag.

**T1: loop added to a trained net (mlp64, seeds 0-9)**
| claim | numbers | source |
|---|---|---|
| Zero-shot `rep` damage | [ESTABLISHED] Drop 32-52 points (planted, global, digits2); 83-87 (digits10); near chance | `BT/RESULT_T1.md` §3.4 |
| Zero-shot `add` (α = 1) damage | [ESTABLISHED] Drop 1.4-3.4 (planted, global); 14.2-81.1 (digits); grows with T on digits | T1 §3.4 |
| How many cells HURT | [ESTABLISHED] 48/48 planted, digits2, digits10; 36/48 global | T1 §3.4 |
| Damage tracks the fixed-point ratio \|z2−z1\|/\|z1\| | [ESTABLISHED] Spearman (n = 120): planted +0.89, global +0.90; digits +0.21 / +0.16. Mostly the rep-vs-add contrast; within one variant +0.41..+0.71 (reviewer) | T1 §3.4, §9 |
| Residual net (res64) | [ESTABLISHED] Hurt less on digits (48/48, 47/48 cells); on planted/global only ~half (25/48, 27/48); every res64 drop grows with T | T1 §3.4(d) |
| HT2 (primary): ft-loop − ft-noloop | [ESTABLISHED] planted +0.00 [−0.17, +0.17]; global −0.56 [−0.76, −0.34]; digits2 +0.03; digits10 −0.06. All FAILS. Repeats on mlp32/res64: 8/8 FAILS | T1 §3.1, §4.2 |
| HT3: lo-loop − lo-adapter (base frozen) | [ESTABLISHED] −0.09, −0.49, −0.03, −0.08. All FAILS | T1 §3.2 |
| HT4: learned path − random frozen path | [ESTABLISHED] digits2 −0.17 FAILS; digits10 +0.31 UNCLEAR; planted/global **untested** (the pick was `rep`, so the control is the same model) | T1 §3.3, §9 |
| vs adapter, vs MAC-matched deeper net | [ESTABLISHED] FAILS 4/4 each | T1 §4.1 |
| T4b HT12: did the fine-tuned path "switch off"? | [ESTABLISHED] Cutting to T = 1 changes −0.03 / +0.03. The paths **never moved off their zero start**: the digits bases already have train acc 1.0, loss 1.9e-05, gradient ~1e-4 (reviewer). Not "switched off" | `BT/RESULT_T4ab.md` §3.4; `BT/verify/T4ab_r1/REVIEW.md` §4.1 |

**T2: loops trained from scratch (mlp64)**
| claim | numbers | source |
|---|---|---|
| HT5 (primary): equal parameters | [ESTABLISHED] planted +1.82 [+1.19, +2.47] WORKS, fresh −2.83 [−10.90, +1.76] UNCLEAR. global +0.62 [+0.18, +1.01] WORKS, fresh +0.19 [−0.13, +0.50] UNCLEAR. digits2 +0.22 UNCLEAR. digits10 −0.36 FAILS. Planted fresh includes one loop run diverged at step 17 (scored 50%); without it +1.04 [+0.08, +2.05] 6/9 (exploratory). Pooled seeds 0-19 global +0.41 [+0.13, +0.68] (descriptive) | `BT/RESULT_T2.md` HT5, §4e |
| HT6: equal MACs | [ESTABLISHED] planted +2.55 WORKS, fresh −2.76 UNCLEAR; global +0.27 UNCLEAR; digits FAILS | T2 HT6 |
| HT6b: equal training compute | [ESTABLISHED] planted +3.16 WORKS, fresh −1.96 UNCLEAR. global +0.84, fresh +0.66 [+0.10, +1.11] WORKS. But on test, plain-param − plain-train = +0.22 (global) and +1.34 (planted): the control **overfits** when trained longer. The loop vs equal parameters on global fresh is +0.19 UNCLEAR | T2 HT6b; T2 r2 notes |
| Efficiency frontier (seeds 0-4) | [ESTABLISHED] 9/12 loop points below the plain frontier. Planted width-64 is +0.25 (a tie). A 16×3 plain net (897 params) scores 90.34%, level with the width-64 loop's 90.59% | T2 §4c; `BT/figures/t2_frontier.png` |
| HT7: capacity (random labels, mlp32) | [ESTABLISHED] N = 4000: 92.74 vs 96.18% train accuracy, −3.44 [−4.94, −1.93] FAILS. N = 2000: all arms 100% | T2 HT7 |
| Divergence at the plain net's recipe | [ESTABLISHED] 131/1,152 stage-1 runs (T = 2: 5/384; T = 3: 57/384; T = 4: 69/384). Not a controlled comparison | T2 findings |
| Secondary, mlp32 digits10, vs MAC-closest 11×32 net | [ESTABLISHED] +2.89 [+1.92, +3.78]; fresh +1.69 [+0.97, +2.36]. WORKS on both seed sets, against an untied deeper net. The only replicated non-pointer WORKS not traced to a weak control (others that replicate: HT6b global on mlp64 and mlp32, overfitting control; mlp32 global HT6, failed control runs). Source hypothesis (untested): the deep narrow 11×32 control trains worse (93.67% test at 100% train) | T2 findings, §4b |
| T4b HT13: cut from-scratch loops to T = 1 | [ESTABLISHED] Hurts: +27.79, +64.44, +70.08, +2.19 (fresh +24.04, +67.74, +79.97, +2.08). The loops use their passes | T4ab §3.5 |

**T3: pointer chasing (n = 6, width 64)**
| claim | numbers | source |
|---|---|---|
| HT8, K = 3 | [ESTABLISHED] +0.65 [+0.46, +0.86] 10/10 WORKS (`mlp_12_T4` at 100.00% on every seed vs `plain_d7` 99.35%); fresh +0.80 WORKS | `BT/RESULT_T3.md` §3.1 |
| HT8, K = 4 | [ESTABLISHED] Recorded −2.26 [−2.64, −1.89] FAILS, but **not determined by the protocol**: 9-net stacks give FAILS, 6-net stacks UNCLEAR, unstacked +1.01 [+0.60, +1.44] WORKS; nothing WORKS on fresh seeds. Width-128 plain nets reach 98.65-99.01% | T3 §10 |
| HT8, K = 2 | [ESTABLISHED] +0.06 FAILS (every arm ~100%, as predicted) | T3 §3.1 |
| Extrapolation (exploratory, reviewed twice): train K = 1-3, run T = K | [ESTABLISHED] K = 4/5/6: 88.65 / 82.96 / 78.26%. Plain nets 10.8-47.1%. vs plain-param +75.60 / +37.86 / +50.46. Fixed-T = 3 loop: 40.79 / 32.11 / 52.22 | T3 §4.4 |
| CNN on digits10 (5 seeds) | [ESTABLISHED] Zero-shot 30/30 cells HURT (drops 70.8-88.4). Fine-tune −0.11 FAILS. From scratch −0.22 UNCLEAR | T3 §4.5 |

**T4a: zero-shot fixes (damping, averaging, noise control)**
| claim | numbers | source |
|---|---|---|
| HT9 (primary): best val-picked damped/averaged loop vs base | [ESTABLISHED] FAILS 8/8 (arch × task). mlp64 planted −0.52, global −0.81; res64 −0.19 / −0.19 (CI < 0). Reviewer fresh seeds: FAILS 8/8; 0/1,920 cells gain | T4ab §3.1; review §5 |
| HT10: damping η = 0.25 vs η = 1 | [ESTABLISHED] Hurts less in 175/180 (97.2%) on mlp64 and 162/168 (96.4%) on res64. Still HURTS in 137/180 and 133/168 | T4ab §3.2 |
| HT11: loop vs a random move of matched size | [ESTABLISHED] res64: the loop hurts less in 156/192 (81.2%); per task: planted 36/48, global 24/48, digits 48/48 each. **mlp64: 0/181; noise hurts less in 167/181** | T4ab §3.3; review §4.3 |
| Explosion of \|z\| | [ESTABLISHED] On digits \|z_8\|/\|z_1\| reaches 1,662.55 (res64 digits2 `add`, η = 1); with η = 0.1 at most 3.24 | T4ab §4.3 |

**T4c: which backward path extrapolates, pair fixed at (2, 3)** (P = mean acc over K = 4-6 at T = K)
| claim | numbers | source |
|---|---|---|
| HT14 (primary T4c): `add` − `rep` | [MEASURED] +49.47 [+46.86, +51.92] 10/10 WORKS. Near-tied recipe pairs: 15/15 WORKS | `BT/RESULT_T4cd.md` §3, §4.3 |
| HT15 (owner's variation) | [MEASURED] `mlp` − `add` +16.88 [+13.99, +20.02]; `lin` − `add` +27.72 [+25.37, +30.08]; both WORKS. Over near-tied recipe pairs: 30/35 and 25/35 WORKS. `mlp` − `lin`: −10.84 at the picks, +8.54 at T3's shared recipe | T4cd §3, §4.2-4.3 |
| P per variant | [MEASURED] `rep` 19.59, `add` 69.06, `lin` 96.78, `mlp` 85.94. T3 plain-param 28.65; majority class ~17.3 | T4cd §4.1, §4.7 |
| Recipe spread (val within 50/18,000 of the pick) | [MEASURED] P ranges: `add` 62.48-93.44; `lin` 68.34-97.63; `mlp` 85.94-98.46 | T4cd §4.3 |
| HT16 (overthinking) | [MEASURED] T = K+2 vs T = K, mean over K = 1-3: FAILS for all 4 variants (−56.59 to −71.65), as predicted. T = K+1 (K = 1-3): 0.0-1.9% for injected loops | T4cd §3, §4.4 |
| One hop per pass (post hoc) | [MEASURED] Output = π^T(s) for 95-100% (`lin`) and 82-99% (`mlp`) of inputs at T = 1..12. acc(K, K+2) is 43.41 / 42.57, close to the chance-of-2-cycle rate b = 43.66 | T4cd §4.5 |
| No fixed point | [MEASURED] Per-pass change 1.0-1.7 for add/lin/mlp; never falls toward 0. `rep` \|z\| grows from 10.2 to 192 | T4cd §4.4 |
| Paths stay active | [MEASURED] α 0.714, \|F\| 6.593, \|G2\| 4.584 | T4cd §4.8 |
| Untrained K bit | [MEASURED] Zeroing it raises P: `add` +6.27, `lin` +1.24, `mlp` +6.73. Reviewer in progress (unreviewed): `mlp` with the bit set to K' = 3 gives P 96.59 vs 85.94 | T4cd §4.6; `BT/verify/T4cd_r1/logs/analyze_extra.log` |
| Protocol dependence (logs 17:47, after this digest was first written) | [UNREVIEWED; reviewer in progress] Unstacked finals at the builder picks reproduce (P `add` 69.07; HT15 +16.36 / +27.09). Fully unstacked protocol: float rounding moves `add`'s pick to Adam 0.003/20k (tied at 18,000) and `mlp`'s to Adam 0.003/5k. P `rep` 19.89, `add` 94.14, `lin` 96.16, `mlp` 91.89. HT14 +74.25 WORKS; `mlp` − `add` −2.25 [−5.52, +0.78] UNCLEAR; `lin` − `add` +2.02 [+0.19, +3.61] WORKS; HT16 FAILS for all. So HT15's size is **not determined by the protocol** (as T3 K = 4) | `BT/verify/T4cd_r1/logs/analyze_protocol.log`, `analyze_extra.log` |

**T4d: harder pointer task (n = 8, K = 6, no K input)**
| claim | numbers | source |
|---|---|---|
| Best loop vs equal-parameter plain net | [MEASURED] `mlp_23_T6` − `plain_d7`: +1.41 [+0.68, +2.09] 9/10 WORKS; fresh +1.49 WORKS |  T4cd §4.9 |
| vs 5-layer plain net | [MEASURED] +0.83 [−0.41, +1.86] UNCLEAR; fresh +0.70 [+0.02, +1.44] 7/10 WORKS; at 80k steps +1.08 (vs plain-param) and +0.28 (vs 5-layer, UNCLEAR) | T4cd §4.9 |
| Other loops; protocol dependence | [MEASURED] Only `mlp` beats plain-param (`rep` −5.09, `add` −0.85, `lin` −0.48, FAILS). [UNREVIEWED; reviewer in progress, 17:47] Fully unstacked protocol picks `lin` as best loop: T4d mark `lin` − `plain_d6` −0.35 [−0.97, +0.33] FAILS. At the builder recipes unstacked `mlp` − `plain_d7` +2.03, − `plain_d5` +1.22 (both WORKS). The T4d mark is pick-dependent | T4cd §4.9; `BT/verify/T4cd_r1/logs/analyze_protocol.log` |
| Caveats | [MEASURED] The main arms (`mlp` loop, `plain_d5`, `plain_d7`) sit at ~58-60% at 20k steps and ~65-66% at 80k, still improving (`rep` 53.66%, 25-layer plain 47.34%). The loop costs 3.5× the MACs of `plain_d7`. The deeper control is handicapped | T4cd §4.9 |

### 3c. How the results map onto known families (lit = LITERATURE.md; own = BT results)
| family | lit says | own result | agree? |
|---|---|---|---|
| Weight-tied recurrence / looped depth: Universal Transformer, Schwarzschild 2021b, Saunshi 2025, bViT | Equal params: loops usually win. Equal FLOPs: tie or loss on ordinary tasks, win on reasoning. Narrow tied nets lose badly (bViT-S −10). Memorisation tracks unique parameters (Saunshi T3, Kapl, Ouro ~2 bits/param) | Equal params: wins did **not** replicate. Equal MACs: no. Capacity −3.44 | Partly: own small MLPs are weaker than the lit's equal-param wins. FLOPs and capacity agree |
| Training-free looping of pretrained nets: Lys 2026, Chen 2026, Jastrzebski 2018, Sun 2024 | Naive loops hurt almost always. Damped/averaged middle loops on residual nets: 0-2.6 points. Matched noise hurts more than the loop. No measurement found on nets **without** residuals | Naive hurts. Damping reduces harm with **no** gain. Noise is worse than the loop on res64, but **better** on non-residual mlp64 | Agree, plus one new datum (non-residual nets) |
| Convert, then fine-tune: Bae 2024, McLeish 2025, Marchenko 2026, ETD 2025 | Gains on math/reasoning after 15-84B-token uptraining. Training compute often not matched | No gain on classification (tiny scale; digits bases saturated) | Different regime; not a contradiction |
| Input injection / recall: Bansal 2022, Anil 2022, TRM, DEQ's x every iteration | Recall is what makes extrapolation work (prefix sums at 512 bits: 0-11% without vs 96-97% with) | HT14 +49.47 | **Agree**; own replication |
| Deep equilibrium / path independence: Bai 2019, Anil 2022, monDEQ 2020 | Tying + injection are needed for path independence. Path-independent models improve monotonically with extra test passes | No loop reached a fixed point. Pointer chasing *has* no fixed point, so this family is **untested** by own work | [OPEN] |
| Progressive loss / sampled pass counts: Bansal Alg. 1, Geiping, McLeish curriculum | Avoid overthinking. Fixed-count training does not extrapolate past its count | Never tried. All T-series loops trained at a fixed T (or T = K per example) | [OPEN] |
| New backward-path layers: dasNet, Predify, CNN-F, AbSViT; per-pass LoRA (Bae); linear adapter (Geiping/McLeish); scalar gate (Marchenko) | "Controlled study of backward-path size at equal params and compute: **not found**." Marchenko: a learned per-step projection switched its middle pass off | `lin`/`mlp` > `add` on extrapolation; not compute-matched; recipe- and pick-dependent (`mlp` − `add` UNCLEAR under the reviewer's unstacked protocol, in progress). No effect on trained-net fine-tuning | Own exploratory result fills a gap the lit names (unreviewed) |
| Normalisation (per-pass BN, sandwich norm, final LN for DEQ) | Needed for stable loops | Own MLPs have no norm. `rep` \|z\| explodes; 131 divergences | Consistent |

Citation note: THEORY.md §6 credited "recall" to Schwarzschild 2021; the lit chat corrected this to Bansal 2022 (`BT/REPORT.md` §6).

## 4. Negative / killed results (one line each; cause in brackets)
- [KILLED] Zero-shot `rep`/`add` loops on trained MLP/res/CNN nets. Cause: idea. The later layers were trained on z_1's distribution (THEORY §1). Same as lit. T1, T3 §4.5.
- [KILLED] Damped/averaged zero-shot loops as a gain (HT9 0/8, fresh 0/8). Cause: idea at this scale. T4ab §3.1.
- [KILLED] Fine-tuned loop > plain fine-tune / adapter (HT2, HT3). Cause: idea on planted/global, **weak proxy** on digits (saturated bases). T1 §3, review notes.
- [NOT SETTLED, not negative; run in full, not stopped] HT4 (does a learned path matter?). Cause: **weak proxy**. Untested on planted/global (control identical); digits saturated. T1 §9.
- [NOT REPLICATED] From-scratch equal-parameter wins (HT5 planted/global). Fresh marks are UNCLEAR, not FAILS; planted fresh hinges on one loop run diverged at step 17 (without it +1.04 [+0.08, +2.05] 6/9, exploratory); a 16×3 plain net ties the planted loop (frontier). Cause: idea or seed noise, not separated. T2 §3, §4c, §4e.
- [KILLED] Loops as compute-efficient (HT6, frontier 9/12 below). Cause: idea. T2.
- [KILLED] HT6b global as a loop win. Cause: **weak control**; the longer-trained plain net overfits. T2 r2.
- [KILLED] Loops store more (HT7 −3.44). Cause: idea; matches the lit. T2.
- [UNDETERMINED by the protocol, not negative; run in full, not stopped] HT8 at K = 4 (recorded FAILS). Cause: **protocol**; float rounding decides a near-tied pick (three faithful implementations: FAILS / UNCLEAR / WORKS). T3 §10.
- [KILLED for fixed-count (T = K) training] Overthinking-free loops on pointer chasing (HT16, FAILS as predicted). Cause (post hoc, tested): **task semantics** (one hop per pass with no self-loops), not a defect of the loop. T5 tests multi-pass / random-T training. T4cd §4.5.
- [UNCLEAR, not negative; run in full, not stopped] T4d loop vs 5-layer net (+0.83 UNCLEAR; fresh +0.70 WORKS; 80k +0.28 UNCLEAR). Cause: **scheduling**; the step grid is too short and all arms are still improving at 80k. T4cd §8.
- [FAILS either way; size inflated] mlp32 digits10 HT2 −9.03 [−26.31, −0.25] FAILS: loop seed 2 diverged (step 161) and is scored at chance; without it −0.43 [−0.71, −0.15] 1/9, still FAILS. T1 §4.2.

## 5. Open questions (ranked), each with what settles it and its cost
Q1 and Q2 together are the 3-regime answer's "what next".

**Q1. Can a learned, injected loop converge (fixed point) and survive extra passes?** [OPEN]
- Why it matters: this is the property depth refinement needs. T-series loops need an oracle T.
- Settle on CPU with two variants:
  - (a) Pointer task with **progressive loss + sampled T** (Bansal-style). Lead's pre-set marks: pass if acc(T = K+2) is within 5 points of T = K on K ≤ 3 **and** at least 90% of the T4c gain is kept; else stop. `team_lead/NUDGES_LOG.md` 17:40.
    - Note: on pointer chasing this requires the net to *learn to halt* via the K input, which the T4c nets ignore.
    - **Now pre-registered as T5** (`BT/SPEC_T5.md`, 17:41): `add`/`lin`/`mlp` at their T4c picks, schemes `multiT` (loss on passes K..K+4) and `randT` (K + e passes, e ∈ 0-4). PASS if H = mean_{K=1-3}[acc(K, K+2) − acc(K, K)] ≥ −5 **and** P ≥ 0.9 × T4c P (`add` 62.15, `lin` 87.10, `mlp` 77.35). That is looser than the lead's "90% of the gain over `rep`" (for `lin`: P ≥ 89.06). HT17 (primary): at least one PASS; builder's prediction: no (fails on extrapolation). Exploratory `scalarK`. ~3 h, 2 processes. `code/t5_run.py unit --smoke` was running at 17:48.
  - (b) A synthetic task whose answer **is** a fixed point. Example: propagating sparse cues over a 1-D/2-D field, where the needed passes grow with the field size.
    - Read: per-pass change → <0.05; error flat for T in [T_train, 4·T_train]; plain-param and plain-flop controls.
- Cost: CPU, T4cd-scale (~32 min wall for T4c + T4d). No download, no owner yes needed (current scope).

**Q2. Decisive bridge into depth (iterative refinement).** [HYPOTHESIS; lead/agent proposal, not owner-approved]
- The agent's one-page plan for the owner's yes now exists: `BT/PLAN_NEXT.md` (17:43; nothing run). It uses d_{t+1} = d_t + R(f, d_t) on cached frozen-encoder features f, re-injected every pass.
  - Arms: tied loop; untied stack (T× params, same FLOPs); one wide pass; `rep`; no refinement.
  - Metrics: AbsRel and δ < 1.25, raw and median-aligned (labelled diagnostic).
  - Marks: (a) within 1% relative AbsRel of untied at 1/T_train params; (b) 2·T_train no worse; (c) beats no refinement.
  - Order: ~500 dev images on CPU, then a GPU run on iLab only if steps 1-2 pass.
  - Needs from the owner: a yes, the checkpoint and subset, and whether local inference is allowed.
  - Its marks differ from the lead's Q2 marks below.
- Setup: frozen depth backbone; small refinement head; weight-tied block; backbone features **re-injected every pass**; refines log-depth.
- Training: random T plus progressive loss.
- Arms: untied head at equal parameters; untied head at equal MACs; `rep` (no injection); T = 1.
- Data: development split only for ranking, scene-grouped CIs, protocol labels per AGENTS.md §6.
- Pass:
  - the loop beats equal parameters with CI > 0, **and**
  - error is non-increasing for T up to 2·T_train, **and**
  - the per-pass change shrinks.
- Kill: the loop is ≤ the equal-MACs head, or it degrades past T_train.
- Prior from own work: never loop a pretrained depth net zero-shot (regime A). Fine-tune-only conversion is unlikely to pay (regime B). Only regime C with injection has a positive.
- Related depth/flow refinement methods (RAFT-style GRU refinement, DEQ-flow, iterative-bin monocular depth) are *(mem, not in LITERATURE.md, unchecked)*. Per the owner's rule, any check goes to a separate lit chat.
- Cost:
  - Needs model runs and probably a GPU, so it **needs an owner yes and a one-page plan**. GPU hours: not found in any source.
  - Scope stays single-image monocular depth (AGENTS.md §2: no optical flow or SLAM).
  - Whether stored backbone features exist: not checked.

**Q3. Is the `lin`/`mlp` > `add` ranking real at equal compute and recipe-robust?** [OPEN]
- Settle: compute-matched variants (e.g. `add` with more passes or width vs `lin`/`mlp`). Report the result across all near-tied recipes instead of the single pick. T4cd §8 says this was never run.
- Already shaken (reviewer in progress, unreviewed): under the unstacked protocol `add` reaches P 94.14, and `mlp` − `add` becomes −2.25 UNCLEAR (§3b T4c).
- Cost: CPU, under 1 h.

**Q4. Why does val inside the training range not predict extrapolation (31-point spread)? Why are two `add` recipes bimodal (sd ~25)?** [OPEN]
- Settle: per-seed inspection. Add a development K = 4 split, declared as such (it leaks extrapolation into selection, so label it).
- Cost: minutes.

**Q5. K-input confound.** [OPEN]
- Settle: retrain with no K input (or K as a scalar), so that the pass count is the only "more hops" signal.
- The reviewer's K-bit results are in, unreviewed (`analyze_extra.log`). Setting the unseen K bit to the trained K' = 3 raises P:
  - `add` 69.06 → 82.31; `lin` 96.78 → 99.20; `mlp` 85.94 → 96.59.
  - Zeroing the bit gives 75.33 / 98.02 / 92.66.
  - So the untrained K bit costs the loops up to ~13 points.
- Cost: CPU ~30 min.

**Q6. Does T4d's loop beat the 5-layer net when fully trained?** [OPEN]
- Settle: longer runs until a plateau, three arms, fresh seeds.
- Cost: CPU, a few hours (80k steps ran fine).

**Q7. Does the advantage survive wider plain nets (width-128 plain hits 98.65-99.01% at K = 4) and unseen graphs (larger n, held-out maps)?** [OPEN]
- Settle: T3's width-128 stage 1 was cut, so run it; then a held-out-graph test.
- Cost: CPU, hours.

**Q8. Close the paperwork.** [OPEN]
- Fill REPORT §5 (T4) and §9 (next steps).
- Finish the T4cd review, then fold its corrections into RESULT_T4cd.
- Get the owner's OK to commit `research_ideas/`.
- Cost: agent time only.

## 6. Owner decisions vs agent recommendations constraining this track
OWNER (decided):
- Asked the question: take a trained net, feed layer j's output back into layer i < j. Effects on accuracy, efficiency and capacity. Variation: new layers on the backward path. `BT/REPORT.md` l.3-6; `research_ideas/partition_gradient/REPORT.md` l.215.
- No internet in the research chat. One separate lit chat may write one file. Think first. Memory `think-first-search-elsewhere`; `BT/LITERATURE.md` header.
- Nothing on GPU, no model runs, no downloads without an explicit owner yes and an approved plan. Memory `driver-loop`; AGENTS.md §2-3.
- Side tests are ended as "stopped, not finished", never reported as negative. Memory `driver-loop`.
- `origin` is public: ask before each push, and never push local history. Memory `keep-research-private`.

AGENT (designed or recommended; not owner decisions):
- The whole protocol was written by the research_ideas agent: SPEC §0 (CPU only, `OMP_NUM_THREADS=1 nice -n 15`, at most 2 workers, seeds, marks, fresh-seed rule for any WORKS, divergence → chance) and the T4 follow-up.
- The main lead ruled (2026-12-23 23:11, `research_autonomy/ACTIVE_JOBS.md` l.102) that `research_ideas/partition_gradient/` is "not ours": do not touch, do not commit, do not read its results into X11. The rule was written before `BT/` existed, so it covers BT only by extension. X11 has since closed (FAILS), so it is moot.
- Team lead nudge, 17:40 (`team_lead/NUDGES_LOG.md`):
  - close both REPORTs with the 3-regime answer;
  - optional bounded fixed-point / progressive-loss test with the pass/kill marks in Q1;
  - a one-page graduation plan per track for the owner (no run);
  - ask the owner to commit.
- The directions review lists "loops → iterative depth refinement bridge" as lead prior (iv). `team_lead/NUDGES_LOG.md`.

Pending with the owner:
- commit of `research_ideas/`;
- any depth bridge run (GPU or model). `BT/PLAN_NEXT.md` asks for a yes or no, the checkpoint and subset, and whether local inference is allowed. Not yet confirmed as delivered to the owner.

## 7. Key files (paths under `BT/` unless absolute-from-repo)
- `REPORT.md`: track summary. T1-T3 done; §5 and §9 are placeholders; §1/§4 still say "T4c tests it", now stale.
- `THEORY.md`: symbols, the zero-shot damage argument with a 1-D worked example, cost table, pointer-chasing rationale. Prior-work cites are *(mem)*.
- `SPEC.md`, `SPEC_T4.md`, `SPEC_T5.md`: pre-registrations (T4 and T5 are exploratory).
- `PLAN_NEXT.md`: one-page depth-refinement plan awaiting the owner (Q2).
- `RESULT_T1.md` … `RESULT_T4cd.md`: results. Each ends with reviewer corrections, except T4cd (review pending).
- `LITERATURE.md`: lit verdict table (§1), zero-shot evidence (§3), three regimes (§4), iteration tasks (§5), design choices (§6), fair-experiment checklist (§8).
- `verify/T*_r*/REVIEW.md`: independent reviews. `verify/T4cd_r1/` is in progress; its `logs/analyze_protocol.log` and `analyze_extra.log` already hold the pick-dependence results.
- `code/tcommon.py` (frozen; `Looped`, MAC counters; test `code/test_tcommon.py`).
- `code/t1_lib.py`, `t2_lib.py`, `t3_pointer.py`, `t3_extrap.py`, `t3_stack.py`, `t4cd_lib.py`: the experiment libraries.
- `code/t*_analyze.py`: print every RESULT number.
- `results/t*.jsonl`: append-only records with code identity.
- Nets (git-ignored): `results/t1_nets`, `t4ab_nets`, `t4cd_nets` (~18/14/22 MB).
- Figures, each with its CSV:
  - `figures/t1_zs_drop.png`, `t2_frontier.png`, `t3_extrap.png`;
  - `t4ab_zs_drop.png`, `t4cd_extrap.png`, `t4cd_pchange.png` (per-pass change).
- `logs/t4ab_analyze.log`, `logs/t4cd_analyze.log`: full printed tables.
- Python: `~/.venvs/orin/bin/python` (the AGENTS.md globalEnv path does not exist on this Mac).

## 8. Risks and pitfalls for a newcomer
- **Untracked work in a shared checkout.** The whole `BT/` is untracked (`??` in git status), and all sessions share one checkout. Never `git clean`, stash or reset. Commit only after the owner's OK.
- **Unreviewed T4c/T4d numbers.** Quote them as [MEASURED] until `verify/T4cd_r1/REVIEW.md` exists.
- **Stale REPORT.md.** §1 says new layers are "not yet tested", but T4c tested them. §5 and §9 are empty.
- **Float rounding flips picks.** Stacked vs unstacked training changes near-tied picks. T3 K = 4: three faithful implementations gave three different marks. In-progress T4cd review: T4c `add`/`mlp` and the T4d best loop change too. Report results across near-ties, not just the pick.
- **Val inside the training range cannot rank extrapolation.** Recipes within 50/18,000 val answers differ by up to 31 points on K = 4-6 (identical-val ones by up to 18).
- **Pass counts are supplied.** The loops are told T = K. Any claim of "test-time compute scaling" is false here: extra passes destroy accuracy.
- **One-hot K.** Bits for K ≥ 4 are never trained. This handicaps plain nets and costs the injected loops 1.2-6.7 points when the bit is zeroed. Setting it to K' = 3 recovers up to ~13 points (reviewer, unreviewed; Q5).
- **"Extrapolation" ≠ new inputs.** Almost all of the 93,750 n = 6 (π, s) inputs were seen in training. Expected unseen share: 1.38e-12 at 20k steps; 1.08e-3 (~100 inputs) at 5k steps, the T4c `lin`/`mlp` picks (`BT/RESULT_T3.md` §4.6).
- **Misreadings to avoid:**
  - HT4 is "untested" on planted/global, not "failed".
  - HT12 is "never switched on", not "switched off".
  - HT6b global = the control overfitting.
- **Not compute-matched.** `lin`/`mlp` cost more MACs per pass than `add`; T4d's loop uses 3.5× the MACs of its equal-parameter control.
- **Divergence.** SGD lr 0.1 caused every new T4c/T4d divergence. T4b's one fresh divergence is T2's planted seed 16 rebuilt (lr 0.03, step 17). A diverged run is scored at chance by the SPEC, which can swing a mean (mlp32 digits10: −9.03).
- **res64 sign artefact.** The res64 loop's move is non-negative by construction, so the cosine/growth readings are partly structural (T4ab review §4.4).
- **Lit numbers.** Numbers tagged *(agent)* or *(summary, unconfirmed)* in LITERATURE.md were not checked by the lit chat itself. Do not cite them as verified.
- **Depth transfer is pure hypothesis.** No result connects these findings to MoGe or monocular depth; `BT/PLAN_NEXT.md` is only an unrun plan (`/private/tmp/.../maps/research_ideas.md` summary). Any depth bridge must keep AGENTS.md §6 integrity rules: no GT-derived scale at deployment, development-only ranking, protocol labels.

Verified by checker 2026-12-24: 47 claims checked, 18 fixed.
