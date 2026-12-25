# Plan for the next stage: compression as seed + low-rank update (for the owner's yes; nothing has run)

**Owner decision, 2026-12-24: the compression line is closed.** The owner chose to close it; the ResNet test in
`PLAN_NEXT.md` was not run. Reopen only if the owner asks.

2026-12-24. One page. Needs the owner's yes for: a GPU (Rutgers iLab, the owner logs in), one public dataset
download, and the compute below. No paid compute.

## Where the small-scale work left this idea
- E6-E9 on 5 x 64 MLPs (digits10, two synthetic tasks), all reviewed. With every byte counted and weight decay
  tuned for every method (E9), the best seed + low-rank compression only **ties** a small dense net on digits10
  (+0.2, UNCLEAR) and **loses** on planted (-5.2) and global (-1.2). Once decay is tuned, keeping the seed adds
  nothing clear (HE10).
- What did hold: K-FAC is the right metric for choosing the low-rank part (+7 to +10 over cruder metrics, E7b);
  quantising the factors matters more than any allocator (E7b); a recipe-derived scale a_T on the seed removes
  the collapse under weight decay (E8a).
- So the small test bed has no case left for the seed method. The only open question is whether it behaves
  differently on a real network, where width matters more than in these MLPs.

## The one question for the next stage
On a real convolutional network trained from a recorded seed, does "a_T-scaled seed + K-FAC low-rank update,
int4 with refit" beat the standard ways to get a small model at equal bytes?

## Why a self-trained network, not a public checkpoint
The method needs the exact random initialisation. Public checkpoints do not ship it. With a public base instead
of the seed, the method becomes delta compression of a fine-tune, which is published (BitDelta and related,
`LITERATURE_CHECK.md`). So the test trains its own network from a known seed.

## Design
- Model and data: ResNet-18 on CIFAR-10 (one public download, about 170 MB), standard SGD recipe with weight decay
  5e-4, 3 seeds. Train / val / test split fixed before any run; every choice on val.
- Arms at equal **all-bytes** (biases, scales, ranks and seed counted), budgets 2%, 5% and 10% of fp32:
  1. a_T-scaled seed + K-FAC low-rank update (int4 factors, refit), K-FAC moments from the last epochs;
  2. K-FAC truncation of W itself (no seed), same storage;
  3. post-training quantisation of W at 2-4 bits with a Hessian-aware rounding baseline (GPTQ-style, written
     here, no new library);
  4. a small ResNet trained from scratch at the same bytes, with its own decay search;
  5. the same small ResNet distilled from the full one;
  6. arms 1-3 followed by a short recovery fine-tune, with the rivals given the same extra steps.
- Reporting: test accuracy, mean and 95% CI over seeds, paired by seed. The decay check of E8a/E8c (does the net
  keep more of W_0 in the K-FAC metric than a_T says?) is reported on the real network too.

## Decision rule, fixed now
- Continue (to the project's own depth model, as delta compression of its fine-tunes) only if arm 1 beats the
  best of arms 2-5 by at least 1 point at some budget, with the CI over seeds above 0.
- Otherwise close the line, and state in the report that on both MLPs and a ResNet the seed adds nothing over
  standard compression at equal bytes.
- My odds: arm 1 beats the best of arms 2-5 by 1 point or more: low, about 15%. E9's pattern (decay tuned, every
  byte counted, the seed adds nothing) is the likely outcome; arm 1 may still beat arm 2 at the 2% budget.
- If the owner prefers not to spend GPU time on 15% odds, closing the line now is a reasonable choice: E6-E9 already
  answer the question at small scale, and what survives is method knowledge (section "Where the small-scale work
  left this idea").

## Cost and risks
- About 12-20 GPU-hours on one iLab GPU (3 seeds x 1 base + small and distilled rivals; compression is cheap).
  Storage under 5 GB. Main risk: K-FAC for convolutions needs per-layer patch moments; I would write and unit-test
  them on CPU first, then move to the GPU.
- What I need from the owner: yes or no; if yes, the iLab login when the CPU unit tests pass, and a yes for the
  CIFAR-10 download.
