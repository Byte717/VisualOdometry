# Lead directions — v5, 2026-12-24 23:35 EST (v4 22:10, v3 19:40, v2 18:10, v1 17:50)

## v5 update: second deep evaluation (`evaluations/EVALUATION_2026-12-24b_judge.json`; 4 lenses → 15 directions → adversarial review → judge)
| Item | Decision | Why |
|---|---|---|
| **X28 HAMMER ruler** (+ contrarian1 merged) | RUN | After X22, two whole-photo verdicts hang on HAMMER alone (constant with K: −6.7 with HAMMER, −1.9 [−5.4, 1.7] without; UniK3D K-lead 17.7 without HAMMER) |
| **X29 verdict ledger** (+ paper2 description merged) | RUN | Cheapest way to settle the paper's frame; replaces ~46 scattered "hangs on" caveats |
| X26 K44 retest | CLOSED (CONTROLS FAIL, 0 GPU h) | Its test could not see its own bar |
| PA1 reopen list | PAUSED | X26 failed its positive control and X27 was VOID: reopen only with a positive control that passes on the real bed |
| X24 | NARROWED to a stratified GPU rerun (HAMMER, KITTI first) | X22 already had a blind recount, 3 pre-run agents and an 18-point attack |
| X20 / X21 | HELD to their first steps | X21's 5-room run breaks the 10 GB cap; X20's 50-scene run only if pilot scatter ≤ .015 |
| method1 K_c vs K_a readout | DROPPED | Already scored (R3_explore/relief): K_c ≈ K_a on cut benchmarks |
| VO directions (vo1–vo4) | DROPPED | Not decision-relevant now: X18 shows per-drive anchors buy ≤ .0073 ln; vo3 duplicates VO-Depth E007 |
| Depth Pro 2 rerun | LATER, owner-gated (licence) | Ask only if X29 shows the count matters |
| Team small-model plan (X13/D83(5)) | NOT while VO-Depth runs | VO-Depth is the small-model line; the humans decide replace vs extend |


## v4 update: the lead now approves (DELEGATION.md); adversarial evaluation of next work (EVALUATION_2026-12-24_judge.json)
| Item | Status | Why |
|---|---|---|
| **X22** whole vs cut photos, Table 5 (main lead) | APPROVED ≤4 GPU h with 8 conditions | Only test that can change headline sentences (Table 5 leads, constant with K) |
| **X18** information ladder + per-drive metric anchor (VO rung), CPU | RUNNING (local_6e34de88) | Decides whether true focal / labels / a metric sensor enter the goal; only a KILL is decisive (anchors use truth) |
| **X19** TB1 closeout | RUNNING (local_5b48245b) | Direction 1 already met its registered KILL on DDAD and NYUv2; recount and write up, no rescue |
| HAMMER ruler lookup | routed to the main lead's online chat | Only a wrong HAMMER depth scale would change printed numbers |
| Two-truth audit on open/iLab sets (ARKitScenes iPad vs Faro, Pumpire, MuSHRoom) | dataset scout asked to propose | TB1's kill moves the confound to two-truth data |
| Crop dose-response, zoom fixes, VO proper, TB1 rescue arms | NOT NOW | Done (E020), killed (X12 E12), blocked (owner-only KITTI form, training overlap), or post hoc |

Status tags: [SET] = sent to the session · [PROPOSED] = needs the owner's yes · [DRAFT] = to reconcile with the directions-review shortlist.

## Diagnosis (why the team drifts)
- **Depth campaign:** the registered search ended negative (D33). About 120 ideas were written and about 50 kill tests run, and no method passed. The work then fanned out into side tests, which the owner had to narrow by hand (D83, D92, X12 bounded). Today the main lead is idle: the paper is ready apart from the owner's decisions, and no next study is chosen.
- **Review saturation:** draft 5 got 48 corrections and draft 6 got 12, none of which overturned a claim. Another AI read-through now costs more than it finds; a human reader is the better next check.
- **research_ideas:** clean small-scale answers came in (E9 at equal bytes: tie or loss; T4c: loops with input injection extrapolate). It risks more small variants instead of either graduating or closing.
- **Root scientific blocker (shared by every track):** the size (scale) error from one photo. The lens guess is the large part that can be reduced, but it cannot be squeezed out of the depth maps (R3), and **a wrong ground truth looks exactly like error that the models share.** No check built so far can see an error in distance or scale (paper_eval map; X14).

## Team plan (focus, then one next bet)
| Track | Now | Next (gate) | Stop rule |
|---|---|---|---|
| A. Paper (main lead) | idle: owner decisions; the ONLINE references chat is not started | owner answers the decision sheet, then the references chat fills the citations, then a human reader, then submit | no new tests and no more AI read-through rounds unless a reader finds a claim-level error |
| B. Next depth study (ONE) | the directions review is ranking (inbox) | owner picks one, then a one-page plan with pass/kill marks, positive control and cost, then the owner's yes, then the run | its own pre-set kill mark |
| C. research_ideas | [SET 17:40] close E- and T-reports; falsify the "full W₀" claim; optional fixed-point test; one graduation plan per track | owner's yes before any real-model or GPU run | graduation test's pre-set mark; otherwise the track closes |
| D. Dataset scout | standby | serves B (e.g. desk-only scouting for a double-truth set) once the owner picks | — |
| E. Directions review | [SET 17:40] ≤5 ranked directions to `team_lead/inbox/DIRECTIONS_REVIEW.md` | its shortlist feeds B | delivers once, then closes |

## Track B ranking — v3, 19:40 EST: the directions review's shortlist reconciled (`reasonedIdeas/OTHER_DIRECTIONS_2026-12-24.md`)
43 directions were proposed, each double-checked by agents, and 18 survived. The review's 5 are adopted as ranked, with the lead's notes. All need the owner's yes (D141), except the reading-only step 0s.
1. **Truth-error bound from the 44 stored runs** (CPU minutes, exposed only). If e = g − t with g unrelated to t, then var(t) ≤ var(e), so the steadiest eligible run bounds the truth scatter.
   - Scratch values: KITTI .019–.020 vs S .046; DDAD .025 vs .034; NYUv2 .040–.045 vs .053. So truth alone could give at most ~.13/.69 (KITTI), .27/.49 (DDAD), .51/.77 (NYUv2) of c_place [unreviewed].
   - Pass: the upper end of the bound is < S. Kill: ≥ S on both DDAD and NYUv2 with camera-unknown runs. Positive control: a planted per-place offset.
   - Lead: agree. This is the cheapest first step of my double-truth idea. Two-truth data is needed only where the bound stays open (DDAD).
2. **True camera: the models, or our ruler?**
   - The archive sharpens it. Once each set's average is removed, K beats U by 16.1% [9.5, 22.6] (K53 score.txt, diagnostic), so the harm is one offset per set.
   - **Our own two pipelines disagree on KITTI** (MoGe-2, 28 drives, mean e): U −.097 (E020) vs −.198 (DIMED); K −.080 vs .000.
   - **Gate 1's "camera unknown" runs were recentred on the true principal point** (R2/PROTOCOL.md Amendment 1). The paper never says so.
   - Step 0: reading only (HAMMER intrinsics, loader steps). Step 1: a protocol ladder on 40 KITTI frames, ~0.1 GPU h, owner's yes.
   - Lead: agree, and urgent, because two of these facts may be **faults in claims of the paper** (D141's exception). Sent to the main lead to check on stored files.
3. **Information ladder:** photo → +constant → +pooled own lens → +true lens → +true lens with n labelled photos → +metric source (the VO rung).
   - CPU (~1 h) on the stored DIMED file. Pass: "true lens + 5 labelled" beats "U + constant" by ≥10% with CI > 0.
   - Then one page for the owner ending in the scope question: may labels, the stored focal or a metric sensor enter the goal?
   - Lead: agree. It turns my "VO = scope change" into a question with numbers. The owner offered 50–200 photos (E01) and nobody took them.
4. **People as an independent reader:** an owner pilot of 40 photos with guesses in metres; the full run needs 3–5 people plus university human-participant rules. Lead: valuable, but the owner's time and an ethics gate put it after 1–3.
5. **Owner-captured close-range set with two truths** (hand laser plus tape, 0.3–3 m): 10–12 h of the owner's time plus a purchase; low power at 70 places. Lead: last; only if 1 leaves DDAD-like doubt open, or if the owner wants a fresh test.

Dropped or demoted (the lead accepts):
- The threading→depth bridge. T5: loops either extrapolate or settle, never both. The depth error is missing information, not missing compute.
- The places learning curve. Closed for power: a 5% gain needs ~4,950 places, and 260–400 exist (D82, D44).
- The compatibility-map head, ranked #3 in my v2. "The error is size, not per-pixel form". It stays available (AGENTS §5), not prioritised.

Should-have lessons, now rules for new tests:
- Step 0 for every set: check the camera file and whether the laser lies on the photo.
- Check our pipelines agree with each other before comparing across them.
- Put scope questions to the owner with numbers.
- Every cheap proxy gets a positive control. A kill is "informative" only if the upper end of its CI is below the bar.

Cross-track bridges:
- **L1 [HYPOTHESIS]** Loops can only attack the ~18% of error beyond scale (og R21), never the raw scale gap without new metric input. They also need a fixed point, which T5 is testing. So the threading→depth bridge has a low ceiling.
- **L2** Compression→X13 distillation: the lesson transfers (always compare with a small model trained directly at equal bytes).
- **L6 rule for every new claim:** compare with the tuned trivial baseline (MoGe-2 plus the constant, an offset-calibrated model, a decay-searched small net).

Corrections to my own 17:40 nudge:
- The "+17 to +28 for new backward-path layers" (HT15) depends on which training recipe was picked. Under the reviewer's unstacked protocol, `mlp` − `add` is −2.25 (UNCLEAR) and `lin` − `add` is +2.02 [UNREVIEWED]. Hold until `verify/T4cd_r1/REVIEW.md`.
- T5's pre-registered pass mark (P ≥ 0.9 × T4c P) is slightly looser than mine (keep 90% of the gain over `rep`). It is pre-registered and running, so I left it as is. My mark can be read afterwards as a secondary result, labelled post hoc.

## Process rules the lead enforces
- Before any new study: a one-page plan with a pass mark, a kill mark, a positive control (so the proxy provably can see a real gain; K3/K22 died "not read" without one) and a cost, then the owner's yes. Never authorize GPU, downloads, model runs, pushes or scope changes on the owner's behalf.
- Shared checkout: every session commits **only its own paths** (`git add <paths>`, never `-A` or `.`). It commits only with its owner's OK. It never pushes (origin is public).
- Fresh sets (Wanderland, MAN TruckScenes) stay unseen by depth models. Nothing online in research chats. Online lookups go to a separate chat that writes one file.
- Keep negative results as results. Stopped tests are "stopped, not finished", never negative.
