# Next stage for threading: recommendation (for the owner's decision; nothing has run)

**Owner decision, 2026-12-24: the threading line is closed.** The owner chose to close it; the minimal depth
test in `PLAN_NEXT.md` was not run. Reopen only if the owner asks.

2026-12-24, rewritten at about 18:30 after T5 and the T4cd review (the first version, written at 17:43, came
before both). One page.

## Recommendation: close the threading track
On everything measured here, threading j back to i gives no accuracy, efficiency or capacity gain on ordinary
tasks, and its one positive regime cannot be turned into "think longer at test time". The depth project's own
measurements also cap what a refinement loop could win there. I would not spend GPU time on it unless the owner
wants the depth version tried for its own sake; a minimal form with honest odds is below.

## Why (all small-scale, CPU, reviewed unless marked)
- **No training:** a loop on a trained net hurts in almost every cell; damped and averaged loops hurt less but
  never help (0 of 1,920 settings gain; T1, T4a).
- **Fine-tuned:** no gain over plain fine-tuning on any task; the loop path never grows from its zero start
  (T1, T4b).
- **From scratch:** no reliable gain at equal parameters or equal compute (wins did not replicate on fresh seeds),
  and loops memorise random labels worse (T2).
- **The one positive regime:** on pointer chasing, with the input re-fed each pass, a loop trained on 1-3 hops
  handles 4-6 unseen hops (`add` beats the plain loop by +49.5 to +74 points in every implementation; T4c).
  New backward-path layers help in most near-tied training recipes (one layer: 25 of 35 recipe pairs; up to +28
  points) but lose at others (one layer -16 points at the next recipe the protocol would pick), and validation
  cannot tell the recipes apart (T4cd, two review rounds).
- **But it cannot think longer:** run two passes more than the number of hops and accuracy falls by 57-72 points
  (T4c). Trained to hold its answer under extra passes, the loop does settle (extra passes cost 0-1 point), but
  extrapolation falls to 30-33%, about a plain net's level, in 6 of 6 arms; the `add` loop switched its feedback
  off (T5, my pre-registered prediction; reviewed, no blocking issues). On this task a loop either extrapolates without
  settling or settles without extrapolating, never both. The reason is measured: to stop after K hops it reads K,
  and the inputs for K > 3 never appear in training.
- **Literature (separate chat):** the mechanism and the conversion of trained nets are published; at equal compute
  loops win only on iterative reasoning tasks (`LITERATURE.md`).

## The ceiling on a depth version (from the team's depth archive, not measured here)
`team_lead/COLLECTIVE_KNOWLEDGE.md`, item L1 and og R15/R21: raw depth error is mostly one scale per photo (an oracle
scale cuts MoGe-2 ViT-L raw AbsRel by 65%), and the focal length cannot be read from a model's own outputs. So a
refinement loop on frozen features with no new metric input could at best attack the roughly 12-18% of error left
beyond scale, never the scale gap itself.

## If the owner still wants the depth version: the minimal test, and my odds
- Weight-tied, input-injected refinement block on a frozen depth model's cached features (d_{t+1} = d_t + R(f, d_t)),
  against an untied stack of the same depth, a FLOP-matched single block, and no refinement; median-aligned AbsRel
  as the main metric (the only error a loop can touch), raw reported beside it.
- Questions and my odds: (a) the tied loop matches the untied stack at a fraction of its parameters: about even
  (iterative refinement with tied weights is standard in flow and depth networks, from memory, not checked);
  (b) extra passes at test time help: low, under 20%, given T5; (c) a raw-error gain above a few percent: very
  low, by the ceiling above.
- Cost: CPU on cached features first (a few hours, once the owner names a checkpoint and dev subset and allows
  local inference under the depth campaign's rules); a GPU run only if (a) passes.
- What I need from the owner: close the track (my recommendation), or a yes for the minimal test with the
  checkpoint and data named.
