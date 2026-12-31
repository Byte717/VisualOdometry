# Brief B of 2026-12-31 (owner, pasted in chat; saved verbatim): global and local encoders, linear attention, metric reconstruction

Source: the owner's message in the chat after the stage 18 report.  Verbatim below.  See BRIEF_20261231_C_positional_attention.md for the second paste of the same message.

```
Add the following architectural investigation to the current
research campaign. Prioritize this over speculative architecture
searches, but do not interrupt experiments already running.

I want to investigate combining MoGe-2's explicit metric scale
estimation with Depth Pro's global and local feature extraction,
alongside linear attention for computational efficiency.

The proposed architecture is:

RGB image
├── Global DINOv2 ViT
│   ├── CLS token → Scale MLP
│   ├── Camera estimation head
│   └── Global spatial features
│
├── High-resolution local ViT
│   └── Detailed spatial features
│
└── Lightweight feature fusion decoder
    ├── Relative geometry
    ├── Optional constrained detail refinement
    └── Metric depth reconstruction

The global encoder should understand scene layout, object
relationships and absolute scale. The local encoder should
recover fine geometry, boundaries and small structures.

PHASE 1 — Establish architectural value

Implement and compare:

A. Single global ViT-S + MoGe-style scale MLP.
B. Global ViT-S + local ViT-S + scale MLP, using conventional
   attention and Depth Pro-style multiscale crops.
C. Same as B, with shared encoder weights.
D. Global ViT-S + high-resolution linear-attention ViT-S,
   processing the entire high-resolution image without crops.

Include our current strongest model and MoGe-2 copy as controls.
Reuse existing results only where protocols are identical.

Keep the decoder, supervision, training data and optimization
budgets controlled. Compare actual training and inference costs.

PHASE 2 — Linear attention

Read ViT-AdaLA (arXiv:2603.16063), EfficientViT and relevant
recent research on converting pretrained vision transformers
to linear attention.

Investigate:
- Conventional softmax attention.
- Kernel-based linear attention.
- Hybrid attention with every third layer retaining softmax.
- Exact softmax attention for CLS queries while spatial
  queries use linear attention.

Do not blindly replace pretrained attention and assume the
resulting degradation reflects architectural capability.
Implement appropriately bounded attention and feature alignment
against the original frozen encoder.

Consider reusing existing training images for this alignment.

PHASE 3 — Metric reconstruction

Independently evaluate:
- Our existing metric prediction mechanism.
- MoGe-2-style global scale MLP.
- Depth Pro-style canonical inverse depth and focal conversion.
- Scale MLP with focal-conditioned camera rays.

For the final variant, construct camera rays using
r(u,v) = inverse(K) @ [u,v,1].

Inject these into the geometry decoder and use the scale MLP
for absolute metric scale. Avoid redundant scale corrections.

Test known and estimated intrinsics separately.

Do not introduce an independent focal ViT until an oracle
focal-length experiment demonstrates sufficient potential.

PHASE 4 — Optimization

If dual-resolution processing demonstrates a measurable
advantage, investigate reducing its computational footprint
through weight sharing, a shallower local encoder, selective
attention and lightweight feature fusion.

Investigate combining the winning architecture with the
previously proposed zero-mean log-depth residual decoder,
provided the geometry diagnostics justify it.

Maintain two objectives:
1. A compact model targeting under 25M active parameters.
2. A higher-accuracy model targeting under 100M parameters.

Larger experimental models are permitted as diagnostic controls.

EXECUTION

Use the current RTX 4080 campaign infrastructure and remaining
approved compute budget. Do not download additional datasets
without existing authorization.

Preregister experiments. Use one-seed screening followed by
three-seed verification of promising candidates. Avoid running
the entire combinatorial search blindly.

Measure raw AbsRel, scale-aligned AbsRel, scale error, boundary
accuracy, actual inference latency, FLOPs, VRAM and parameters.

Compare equal-step and equal-compute results separately.

Search for prior art corresponding to the complete architecture.
Identify what is genuinely original, what is borrowed and what
can be demonstrated through controlled ablations.

Keep sealed confirmation data untouched.

Implement and execute the experiments, continuously recording
results. Adapt subsequent experiments based on evidence.
Do not stop at a research proposal or architecture document.
```
