# Brief C of 2026-12-31 (owner, pasted in chat; saved verbatim): positional encoding, attention modifications, camera-aware attention

Source: the owner's message in the chat after the stage 18 report (second paste).  Verbatim below.  Brief B is in BRIEF_20261231_B_dual_resolution.md.

```
Append the following investigation to the existing research
campaign. Do not interrupt running jobs, discard previous
experiments or duplicate completed work.

We are investigating modifications to pretrained DINOv2 for
monocular metric depth estimation. The objective is improved
relative geometry, metric accuracy, camera generalization and
computational efficiency.

Continue using the RTX 4080 for training. Preserve the existing
research protocol, datasets, statistical verdicts and sealed
confirmation sets.

First review the following research:

- Differential Transformer (arXiv:2410.05258)
- Differential Transformer V2 (Microsoft)
- Linear Differential Vision Transformer (arXiv:2511.00833)
- Talking-Heads Attention (arXiv:2003.02436)
- Super Attention (arXiv:2403.01643, latest revision)
- RoPE-ViT (arXiv:2403.13298)
- RoFormer (arXiv:2104.09864)
- DINOv3 (arXiv:2508.10104)
- What DINO Saw (arXiv:2603.16840)
- UniDAC: Universal Metric Depth Estimation for Any Camera
- RayRoPE (arXiv:2601.15275)
- ViT-AdaLA (arXiv:2603.16063)

Inspect their implementations where available. Determine how
each mechanism can be adapted to our architecture without
unnecessarily destroying pretrained representations.

PHASE 1 — POSITIONAL ENCODING

This is the highest priority investigation.

Implement configurable alternatives to DINOv2's existing
absolute positional embeddings:

P0. Original pretrained positional embeddings.
P1. Absolute embeddings + gated 2D axial RoPE.
P2. Absolute embeddings + gated mixed-frequency 2D RoPE.
P3. Camera-normalized RoPE.
P4. Angular camera-ray RoPE.
P5. 2D ALiBi with different distance penalties across heads,
    including unrestricted global heads.

For P3 and P4, investigate replacing ordinary spatial coordinates
with camera-aware coordinates.

Given patch centre (u,v), focal lengths fx,fy and principal
point cx,cy:

x = (u-cx)/fx
y = (v-cy)/fy

For P3, use normalized coordinates (x,y).
For P4, investigate angular coordinates:

theta_x = atan(x)
theta_y = atan(y)

Also consider geometrically correct spherical ray coordinates.

Design appropriate frequency scaling so the resulting rotations
span useful ranges. Ensure intrinsics are updated correctly
following image resizing, cropping and augmentation.

Evaluate known intrinsics and estimated intrinsics separately.
Include equivalent controls receiving the same camera information
through ordinary feature conditioning, so we can isolate the
benefit of rotary encoding itself.

Initially introduce RoPE in the last four transformer blocks,
using identity-preserving initialization or progressive
adaptation. Investigate applying it throughout the encoder if
the initial evidence is promising.

Keep CLS and register tokens separate from spatial rotations.

Repeat our camera-consistency experiments using controlled
zoom, crop, resolution and aspect-ratio changes. Measure
prediction consistency on corresponding scene points alongside
absolute accuracy.

PHASE 2 — ATTENTION MODIFICATIONS

Independently investigate:

A0. Original pretrained attention.

A1. Talking-Heads Attention.
Introduce learnable projections across attention heads before
and after softmax. Initialize both mixing matrices as identity
matrices to preserve pretrained behaviour.

A2. Differential Attention.
Compute two attention distributions and subtract one from the
other using a learned coefficient:

O = (softmax(Q1 K1^T / sqrt(d))
    - lambda * softmax(Q2 K2^T / sqrt(d))) V

Investigate pretrained-compatible initialization, including
starting with a zero differential contribution.

A3. Differential Transformer V2-style attention with shared
keys and values, paired query heads and efficient kernels.

A4. Differential attention applied exclusively to spatial
refinement or decoder features, leaving global scale prediction
unmodified.

A5. Selective differential attention in only a subset of heads,
preserving conventional attention in the remaining heads.

A6. Hybrid linear and differential attention, if supported by
the preceding results and the existing linear attention study.

Start with modifications to the final two to four transformer
blocks before expanding throughout the network.

Investigate whether differential attention improves boundaries,
thin structures and foreground-background separation while
preserving large-scale geometry.

PHASE 3 — SUPER ATTENTION

Investigate Super Attention theoretically and experimentally
only where computationally justified.

The original N×N learned token mixing matrix becomes prohibitively
large at high resolutions.

Consider instead:
- Low-rank factorization with ranks 8, 16 or 32.
- Spatially shared token mixing.
- Coordinate-conditioned mixing weights.
- Resolution-independent parameterizations.

Do not train a dense N×N parameter matrix throughout the model
unless there is compelling evidence to justify it.

PHASE 4 — COMBINED ARCHITECTURE

Only after establishing independent benefits, combine the best
performing positional encoding and attention modifications with
the previous dual-resolution architecture:

- Standard pretrained global DINOv2 encoder.
- High-resolution local or linear-attention encoder.
- Global metric scale MLP.
- Camera estimation head.
- Camera-aware positional encoding.
- Lightweight geometry fusion decoder.
- Differential spatial refinement where justified.
- Optional zero-mean log-depth residual refinement.

Avoid introducing all modifications simultaneously.

Also evaluate whether the improved single-encoder architecture
eliminates the need for a second encoder entirely.

PHASE 5 — EXPERIMENTAL METHODOLOGY

Use the strongest verified current small model as the baseline.
Reuse existing checkpoints and results where directly comparable.

Maintain the original 8,000-step comparison protocol.
Preregister hypotheses, expected failure modes and promotion
criteria before inspecting results.

Use one-seed screening and promote promising candidates to
three-seed verification.

Initial screening targets:
- At least 5% relative improvement in shape AbsRel with no
  more than 2% relative regression in raw AbsRel, OR
- At least 5% relative improvement in raw AbsRel with no
  meaningful geometry regression.

Also retain candidates demonstrating substantial independently
verified improvements in camera robustness or efficiency.

Measure:
- Raw metric AbsRel.
- Scale-aligned AbsRel.
- Global scale error.
- Depth discontinuity accuracy.
- Thin-structure accuracy where measurable.
- Low- and high-frequency geometry error.
- Camera and resolution consistency.
- Active parameters and FLOPs.
- Actual inference latency and peak VRAM.
- Training time and convergence.

Account for loss of fused attention kernels when benchmarking
attention modifications.

Target approximately 25M parameters and 110 GFLOPs for compact
models, with larger models permitted as diagnostic controls.

EXECUTION

Implement these changes as modular configuration options.
Verify numerical stability, gradients, checkpoint compatibility
and pretrained-output equivalence wherever applicable.

Use the existing remaining GPU budget intelligently. Prioritize
the most informative experiments instead of exhaustively
training every combination.

Do not download new datasets or access sealed confirmation
images without explicit authorization.

Maintain PREREG.md, ANALYSIS.md and CURRENT_STATE.md.

Investigate whether any successful mechanism represents a
defensible original contribution specifically to monocular
metric depth estimation. Distinguish established prior art from
our modifications.

The primary research question is whether incorporating camera
geometry directly into transformer attention can improve metric
depth generalization while preserving pretrained visual
representations and our computational efficiency advantage.

Execute the experiments, adapt subsequent experiments according
to measured evidence, and deliver a clear architectural verdict.
Do not stop after writing a plan.
```
