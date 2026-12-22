# Session 11 — local metric-depth research

## Superseded GPU authorization

> Approved: up to 20 GB of downloads and 12 cumulative GPU-hours, with a hard $30 total expenditure cap on ur token usage
>
> Prioritize ordinary full-objective fine-tuning using diverse, reliable metric supervision and the established data strategies of leading papers.
>
> Compare against the untouched pretrained model and matched training controls. Evaluate generalization on independent indoor and outdoor dataset families.
>
> Do not spend compute repeating rejected objectives without new supporting evidence. Use staged training and early stopping to preserve the budget.
>
> Record learning curves, GPU utilization, actual costs and per-dataset results.
>
> Work autonomously through the approved pilot. Stop only upon reaching the resource limits or encountering a genuine blocker.
>
> The final report must determine whether there is sufficient evidence to justify larger-scale training and identify a credible path toward an original research contribution.

The owner replaced the GPU request with the local-only brief below. Cloud investigation stopped immediately. A read-only console navigation had failed when its browser tab closed; no login, provider API mutation, lease, instance, paid service or pending compute operation was created. No cloud account was queried after the change. The project has no new billable cloud resources created by this session.

## Active brief

> # Objective
>
> Develop a competitive single-image monocular metric depth estimation model capable of generalizing across indoor and outdoor environments and supporting an original research publication.
>
> Absolute metric accuracy and geometric accuracy are the priorities. The final model has no parameter count, architecture size, or inference latency restrictions.
>
> # Strict resource constraints
>
> - All experiments must run locally on the current Mac.
> - Use Apple MPS acceleration wherever practical.
> - Zero expenditure.
> - Do not access Lambda, rent GPUs, provision cloud instances, purchase credits, or initiate paid services.
> - Cancel any pending cloud compute operations and verify that no billable resources were provisioned.
> - Reuse existing model weights, datasets, dependencies, and cached features.
> - Request approval for substantial new downloads.
> - Use the existing Python environment at `/Users/Shared/Code/Globals/globalEnv/bin/activate`.
> - Respect available physical memory and storage. Do not disable memory safeguards.
> - Long unattended local training runs are acceptable.
>
> Local hardware limitations constrain experimental screening, not the eventual model architecture.
>
> # Phase 1: Recover research state
>
> Read the current research state, Session 1–10 reports, experimental results, and training configurations.
>
> Session 10 established:
>
> - Ordinary fine-tuning substantially improved raw metric accuracy on development datasets.
> - Scale-aligned geometry did not improve at the reported endpoint.
> - Verified depth-ratio supervision did not demonstrate transferable improvements.
> - End-to-end adaptation was sensitive to learning rate but stabilized with a lower encoder learning rate.
>
> Do not repeat rejected experiments unless there is substantive new evidence.
>
> Identify the strongest existing trained checkpoint, available training datasets, and unresolved research questions.
>
> # Phase 2: Establish a strong training reference
>
> Investigate and reuse the proven training and data preparation strategies employed by leading monocular metric depth models.
>
> Build the strongest feasible ordinary MoGe-2 training baseline using:
>
> - Original pretrained weights.
> - Upstream training objectives.
> - Diverse indoor, outdoor, real and synthetic metric supervision where available.
> - Appropriate dataset balancing.
> - Reliable depth labels and masking.
> - Mixed-resolution training where practical.
> - Progressive encoder unfreezing.
> - Separately configurable learning rates for the encoder, geometry decoder and metric scale predictor.
>
> Use existing verified datasets before acquiring new ones.
>
> # Phase 3: Meaningful local training
>
> Adapt the proposed Session 10 GPU pilot to local MPS execution.
>
> Benchmark actual training throughput and memory consumption before selecting the training configuration.
>
> Investigate:
>
> - Gradient accumulation.
> - Activation checkpointing where supported.
> - Progressive training resolution.
> - Frozen, partially unfrozen and fully trainable model configurations.
> - Appropriate precision settings supported by the current hardware.
> - Efficient data loading and cached preprocessing.
>
> Select the configuration that provides the strongest meaningful training experiment within local resource constraints.
>
> Do not reject promising approaches based solely on a few dozen optimizer updates.
>
> Conduct longer runs, potentially thousands of updates, where learning curves justify continuation. Record validation performance throughout training and checkpoint at regular intervals.
>
> Training should be resumable without repeating completed work.
>
> # Phase 4: Determine what improves generalization
>
> Perform controlled comparisons to identify the effects of:
>
> 1. Training dataset diversity.
> 2. Data quality and label reliability.
> 3. Training duration.
> 4. Encoder adaptation.
> 5. Training resolution.
> 6. Metric scale supervision.
> 7. Geometry supervision.
>
> Use identical data and matched training budgets when comparing individual architectural or objective changes.
>
> Measure both absolute metric accuracy and scale-aligned geometric accuracy.
>
> Do not prioritize improvements on previously exposed development datasets at the expense of unseen-domain performance.
>
> # Phase 5: Research contribution
>
> Once a strong ordinary training baseline is established, investigate what prevents it from achieving better generalization.
>
> Based on measured evidence, identify a small number of genuinely distinct architectural or training innovations.
>
> Do not limit yourself to lightweight correction heads. Larger architectures, additional representations, complementary pretrained encoders and substantial architectural changes are permissible if justified.
>
> Screen these ideas using affordable local experiments.
>
> Use appropriate controls to distinguish the proposed innovation from additional parameters, additional data, increased training duration or improved initialization.
>
> Assess novelty against relevant research literature before recommending a candidate as a paper contribution.
>
> If an approach fails, document the mechanism and move to the next evidence-backed direction rather than repeatedly tuning the same unsuccessful idea.
>
> # Phase 6: Evaluation
>
> Use rigorous, reproducible evaluation with:
>
> - Raw metric AbsRel.
> - Scale-aligned AbsRel.
> - RMSE.
> - Delta accuracy.
> - Depth boundary quality.
> - Long-range relative-depth accuracy.
> - Prediction coverage.
> - Per-dataset and aggregate performance.
>
> Preserve scene-disjoint and dataset-disjoint partitions.
>
> Never use locked evaluation data for training, model selection or hyperparameter tuning.
>
> Distinguish known upstream training exposure from genuinely independent evaluation.
>
> # Autonomous operation
>
> Operate as the research engineer responsible for progressing the entire project.
>
> Do not stop after individual experiments to ask what to do next.
>
> When experiments fail, diagnose the failure, design appropriate follow-ups, and continue autonomously.
>
> Prefer executing meaningful experiments over generating speculative architectural proposals.
>
> Minimize AI usage by maintaining concise logs, persistent configurations and automated experiment scripts. Where feasible, automate sequential training and evaluation runs so they can continue without continuous LLM involvement.
>
> Only interrupt the user for significant new downloads, destructive operations, or genuinely blocking issues.
>
> Do not recommend or initiate paid compute during this campaign.
>
> # Deliverables
>
> Maintain the current research state and a persistent research journal.
>
> Produce one comprehensive `SESSION11_REPORT.md` containing:
>
> - Executive summary.
> - Experimental configurations.
> - Learning curves.
> - Training throughput and memory consumption.
> - Per-dataset results.
> - Matched baseline comparisons.
> - Architectural diagrams where relevant.
> - Ablation studies.
> - Failed hypotheses and their limitations.
> - Best-performing checkpoint.
> - Reproducible training and evaluation commands.
> - Evidence-backed recommendations for subsequent research.
> - Assessment of whether the findings support an original research contribution.
>
> Continue until meaningful local experiments have been exhausted or a compelling research direction has emerged.
>
> The objective is genuine scientific and engineering progress, not merely completing another session. Do not fabricate positive results or claim that insufficiently trained models establish definitive architectural conclusions.

Base Git revision at start: `34247f8`, with earlier S8–S10 research records and the state file preserved. Read the [S10 report](../s10/FINAL_REPORT.md), [source review](../s10/SUPERVISION_SOURCES.md), and [data preparation findings](../../DATASET_READINESS.md).
