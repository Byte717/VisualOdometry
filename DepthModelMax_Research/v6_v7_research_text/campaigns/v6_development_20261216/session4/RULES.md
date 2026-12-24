# V6 Session 4 — user prompt (verbatim), saved before any work (2026-12-17)

# DepthModelMax V6 — Session 4: Metric Representation Learning

The first three V6 experimental campaigns are complete. No learned calibration or independent evidence mechanism passed the development generalization gate.

Stop pursuing additional post-hoc calibration variants.

The new hypothesis is that metric generalization requires adapting spatial representations inside the pretrained depth model rather than correcting its completed predictions.

## Objectives

Implement and execute a bounded, small-scale training experiment investigating direct metric representation learning.

Preserve V6 and all historical results.

Read AGENTS.md, the three completed V6 reports, CURRENT_STATE.md, NEXT_EXPERIMENTS.md and the independent theory review.

## Experimental design

Use the existing MoGe-2 ViT-B foundation as the initial development model.

Compare:

- T0: unmodified foundation.
- T1: previous frozen calibration head, historical control.
- T2: frozen encoder with a trainable dense metric decoder or decoder adapters.
- T3: parameter-efficient adaptation of the final encoder blocks and metric decoder.
- T4: T3 with explicitly camera-aware geometric supervision, if justified.

The purpose is to determine whether adapting spatial representations produces transferable metric information unavailable to the previous global calibration head.

Do not train from scratch.

Do not simply make another MLP larger.

Initially use identity-initialized residual adapters or LoRA where architecturally appropriate.

Retain pretrained geometry through appropriate regularization and geometry-preserving supervision.

Investigate direct metric-depth supervision, relative geometric relationships between pixels, explicit camera supervision and valid cross-view consistency.

Study Metric3D, UniDepthV2 and MoGe-2 training formulations as implementation references. Do not claim that their established techniques are novel.

## Controlled supervision

Investigate whether existing calibrated data can provide useful paired observations with known camera geometry.

Where justified, investigate synthetic rendering with independently varied camera intrinsics, viewpoints, distances and physically plausible scene geometry.

Do not confuse globally scaling an entire scene and camera translation, producing an indistinguishable image, with recoverable metric supervision.

Synthetic data must provide meaningful visible scale cues. Synthetic-only gains do not establish real-world generalization.

Keep corresponding observations within the same data partition.

## Training authorization

Bounded local training is authorized.

Use Apple M5 MPS where feasible, with gradient accumulation, activation checkpointing and conservative memory monitoring.

Use the existing environment:

source /Users/Shared/Code/Globals/globalEnv/bin/activate

Start with numerical and gradient smoke tests.

Then execute short, matched training runs on the existing train buckets.

Begin with ViT-B. Larger-model experiments require positive held-out evidence.

Set a predeclared optimizer-step budget before training. Do not perform an extensive hyperparameter search.

If local backpropagation proves impractical, measure the blocker and prepare a small GPU pilot configuration for owner approval.

No paid cloud training or new dataset/model downloads are authorized in this session.

## Evaluation

Preserve all previous evaluation safeguards.

Never access confirmation or locked final partitions.

Evaluate unknown and known camera regimes separately.

Use the original adequately sampled leave-one-family-out and leave-one-dataset-out comparisons.

Measure raw AbsRel, aligned AbsRel, oracle-scale error, depth ratios, full-map geometry, worst-family regression and catastrophic failures.

Compare against the original foundation, constant calibration and the untrained ViT-L + FoundationGeo ensemble where appropriate.

Preserve the original generalization gate. Do not modify it after seeing results.

Report improvements in metric representation separately from improvements caused by ordinary domain-specific fine-tuning.

## Stop conditions

Do not repeat unsuccessful session-2 or session-3 experiments.

If adapting the spatial representation does not improve held-out performance, stop and report the result.

Do not automatically escalate to larger foundations or additional training.

Identify whether the remaining blocker is supervision quality, data diversity, architecture or insufficient experimental power.

## Deliverables

Create V6_REPRESENTATION_LEARNING_REPORT.md.

Include actual training curves, model architecture, trainable parameter counts, gradient statistics, memory measurements, held-out results, comparisons against controls and a recommendation about whether a larger GPU pilot is justified.

Maintain persistent experiment records and resumable checkpoints.

Do not overwrite previous source, results or reports.

Current cumulative download ledger: 17,281,869,330 bytes.

Remaining download allowance: 12,718,130,670 bytes.

Preserve the remaining budget.

The objective is to test a genuinely different learning mechanism, not to continue searching indefinitely for marginal improvements.
