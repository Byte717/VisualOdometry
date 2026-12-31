# Delta-space and angle codes: the owner's idea, tested (2026-12-29 → 12-30)

*Interim digest, 2026-12-30 22:30 EST. Six angles are still running; this file will be updated when they finish.*

## The idea (owner, paraphrased; verbatim in the lab's `RULES.md`)
- **Delta-space:** read a transform (a network block, a training step, extra context) as a displacement field. Its flux, flow and circulation should measure "how much better it got".
- **Idea 1:** instead of random vectors, place items on a sphere so that similar things get similar angles, encode differences as distances and angles, then compress with a lower-dimensional map.
- **Goal:** a model that compresses its context better and so can use a longer span.

## Where the records are
- **`delta_space_lab/` at the repo root. It is local only, ignored by Git at the owner's request (2026-12-30), so it is not on GitHub.** It holds `RULES.md` (owner's words, rules), `PROGRAM.md` (angles, protocols, tools), `STATUS.md` (live table and session IDs), `angles/<ID>/` (`SPEC.md`, `RESULT.md`, `NOTES.md`, `freeze/`, raw results), `reviews/` (spec reviews, blind recounts), `literature/` (verified prior work) and `study_r1_r2/` (rounds 1-2, formerly `research_ideas/delta_space/`).
- **iLab:** models (gpt2, pythia-70m, pythia-160m; MIT/Apache) and WikiText-2 raw v1 in `/common/users/$USER/delta_space_lab/` (1.10 GB, listed in `ASSET_LEDGER.json`). CPU only (ilab1-3), no Slurm, no GPUs.
- **Protocol:** WikiText `train` for fitting, `validation` for development, `test` only through a frozen SPEC. One fresh reviewer per SPEC; one blind recount per confirmation. Verdicts: WORKS (gain ≥ margin, CI above 0), FAILS (a gain of the margin is ruled out), UNCLEAR. Post hoc work is labelled exploratory.
- **Words:** *nats/token* is the model's average loss (lower is better). *Span* is how many past tokens fit in a fixed memory: span = M / (n_k·b + o), with M the memory per layer in bits, n_k the numbers stored per token, b the bits per number and o the per-token overhead. Memory below is often given in fp16-token units: one unit is the fp16 K and V of one token in one GPT-2 layer (24,576 bits).

## Rounds 1-2 (2026-12-29; small MLPs on synthetic trees, 2-D spirals, 8x8 digits; confirmed with fresh seeds)
1. The flow machinery is exact (expansion, shear, rotation; divergence theorem, Stokes, Liouville: 22 of 22 checks).
2. The flux of compression (coding rate) did **not** measure improvement (rho −0.15 spirals, −0.55 digits): blocks keep squeezing after the task is solved.
3. Work against the task's own loss does track improvement (rho +0.70 / +0.69) and beats 1 − cos on spirals (+0.21 [+0.09, +0.33], WORKS), **but no delta-space measure beat "earlier blocks matter more"** (rho +0.85 / +0.73).
4. Efficiency (share of motion that goes downhill) FAILS or UNCLEAR; rotation is not shown to be wasted motion.
5. Idea 1: codes placed by meaning beat random codes by far. The nested angle code lost to a plain linear code with the same information (−5 to −10 points), because each finer angle is scaled by the sines of all coarser ones (≈ ×0.72 per level). What helps is the even spreading of values before quantising (+2.5 points at 8 bits per item): quantile quantisation, a known method that needs no sphere.

## The lab (2026-12-30): 13 angles on GPT-2 small, Pythia and toy models
| ID | Question | Status | Result (protocol) |
|---|---|---|---|
| A0 | Readings of the idea, angle map, skeptic list | done | `IDEAS.md`; wave-2 proposals W2-1..W2-5 |
| A1 | Prior work (the only web-enabled agent) | done | 28 citations checked (5 corrected); follow-up below |
| A2 | Theory and 30 predictions | done | Round 2's ×1.14 came from min-max clipping at 2 bits, not angles; polar = Cartesian with matched codebooks; keys 12.5× more sensitive than values |
| A3 | KV-cache codes (incl. sphere/angle codes) at equal memory | running (SPEC drafted) | Validation, exploratory, GPT-2, 48 windows: at M = 64 fp16-token units, the best coded arm (older tokens at fewer bits, sphere code) keeps 330 tokens, ppl 41.5 vs 79.3 for StreamingLLM; vs a restarted exact window −0.253 nats [−0.383, −0.097]. The true far past beats unrelated filler in every tested arm (−0.12 to −0.24). Owner's nested angles 3 b: ppl 73.9 vs flat sphere 64.0. Most arms are published (KIVI, QuaRot, TurboQuant, PolarQuant) |
| A4 | Delta coding of the KV cache | SPEC reviewed, 2 blockers being fixed | Validation, exploratory: deltas along tokens (literal optical flow) only tie direct coding (CacheGen-like); value deltas carry 1.0-1.6× the raw energy; delta-guided eviction or merging loses to sinks + window or random. Deltas along depth (residual stream coded as layer-to-layer deltas, K/V recomputed) looked best (+0.327 nats over the best fp16 policy at M = 64), **but the review found layer 0 was free for the coded arms (worth ≈ 0.25 nats) and recomputation costs ≈ 78-156× a normal step**. The arm is the published XQuant-CL (2025) |
| A5 | Block flows inside GPT-2 | SPEC reviewed, fixing | Validation: first-order work ≈ 0 per block and cannot rank blocks (rho +0.02 vs depth +0.94); per window beyond depth it beats 1 − cos (+0.40 / +0.23), weak in Pythia; the "wasted" orthogonal motion is needed |
| A6 | Sphere token embeddings | SPEC in review | Validation, 1000 steps, 3 seeds: similarity (PPMI-SVD) init beats random −0.095 nats, shrinking with training; owner's nested-angle init +0.004 (no gain); frozen 16-dim similarity code + learned map costs +0.026 vs the full table with 512× fewer parameters |
| A7 | Superposition memories with angle keys | done, recount matches | Test, seeds 100-119: similarity keys beat random keys (+0.36, FHRR, WORKS), but every memory loses to a smaller table of class averages (FAILS); owner's nested-angle code −0.286 (FAILS); about F/21 pairs per F reals |
| A8 | Delta-space penalties as training objectives | done, recount matches | Test, 20 seeds: owner penalties 16 of 16 FAIL vs the best known arm; kinetic penalty makes residual states far more codable on digits (+0.249) but costs 0.53 accuracy points (UNCLEAR); epoch alignment with the loss-descent direction adds information on digits (+0.195, WORKS), UNCLEAR on spirals |
| A9 | Recall span of tiny transformers | review applied, frozen, test running | Validation: keys normalised to the sphere with a learned temperature recall ≥ 256 pairs at key width 4 vs 35 for raw dot products (width 3: ≈ 100 vs 11-14); both parts needed. Published as QK-norm (2020+), but no published recall study was found |
| B1 | What far context adds to a token's states | done, recount matches | Test, both models, 14 of 14 verdicts as predicted: the far-context delta is high-dimensional (≈ 40 of 768 Fisher directions carry half the loss effect, ≈ 250 carry 90%: ≈ 3× compression, not 10-100×). GPT-2's StreamingLLM gap is largely an artefact (unrelated filler recovers 0.61 of it; a restarted window is 0.40 nats better); not seen in Pythia |
| B2 | Attention as a flow (curl) for choosing what to evict | done, exploratory | Curl is not a useful eviction signal; measuring each head's failures on train text works best |
| B3 | RoPE angles and span (Pythia-160m) | review applied, frozen, test running | Validation: one rotary pair (wavelength 6283) limits extrapolation; capping its out-of-range angles recovers most of the damage, but a restarted window ties it (−0.009 [−0.032, +0.014]). Capping is published (LM-Infinite, Self-Extend); slow pairs are known (YaRN, "critical dimension") |

## Prior work found (A1, sources opened; `delta_space_lab/literature/LITERATURE_VERIFIED.md`)
- A4's depth-delta arm = **XQuant-CL** (Tomar, Hooper et al., arXiv 2508.10395, 2025): Llama-2-7B WikiText-2 fp16 5.47 → 5.48 at 3 bits, 5.57 at 2 bits, vs KIVI-2bit 6.20.
- A9's sphere keys = **QKNorm** (2020), Swin V2 cosine attention, QK-norm in ViT-22B; these report training stability, not recall.
- Delta coding of KV along tokens = CacheGen; epoch alignment ≈ Jastrzebski 2018; the kinetic penalty ≈ Karkar 2020.
- Nobody has published GPT-2 perplexity for keeping vs re-encoding positions after truncation.

## What holds for the owner's ideas so far
- **Similarity geometry helps; the literal nested-angle code does not.** Placing similar items near each other helped in every world tested (codes, memories, embeddings, keys). The nested angle construction lost every time to a flat code with the same information.
- **The sphere helps where scale is the problem.** Unit-norm keys with a learned temperature (A9) and storing a vector's radius apart from its direction (A3, A6) helped; both are known methods.
- **Delta-space as a measure is exact but rarely beats simple baselines** (depth, 1 − cos, per-head profiling). Its best use so far is training-step alignment on digits (A8).
- **For span:** no confirmed span gain over a fair baseline yet. In exploratory runs, coded caches keep 3.6-5.3× more tokens at equal memory and beat a restarted exact window (A3, 16 target positions). Confirmation is pending.

## Pitfalls learned (apply to any future span test)
- **A truncated window with absolute positions is a weak baseline.** In GPT-2 most of its loss is "missing keys", not missing information (B1). Always include a restarted exact window and an unrelated-filler control.
- **Count every bit and every free input.** Layer 0 rebuilt from token ids is free context (A4 review). With unlimited recomputation, storing the token ids alone reproduces the exact model, so report compute per step next to memory.
- **iLab's idle reaper** (`/usr/libexec/killidle.sh`, cron :03 and :33) kills detached jobs in closed ssh sessions, and `killjob.sh` kills sessions above 24 CPU-hours. `delta_space_lab/tools/rlaunch.sh` sets the users' exemption files in `/run/user/UID`.

## Next
Finish A3, A4, A5, A6, A9 and B3 (review → freeze → test → blind recount), then write `delta_space_lab/SYNTHESIS.md` and update this file. GPU steps (when access returns): repeat the equal-memory span test in a RoPE model at 1B+ scale against XQuant-CL, KIVI and a restarted window, with compute per step reported.
