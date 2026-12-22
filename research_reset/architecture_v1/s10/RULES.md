# Session 10 — campaign brief

Read the Session 9 final report, research journal, protocol and historical research state.

The previous campaign found no architecture worthy of large-scale training. However, its actual decoder adaptation experiments were limited to 24 optimizer updates, reduced resolution, frozen encoders and frozen metric scale prediction.

We must now distinguish architectural limitations from insufficient training and supervision.

Your objectives are:

1. Establish the strongest feasible ordinary fine-tuning baseline using existing pretrained models and proven upstream training objectives.
2. Investigate the supervision and data preparation pipelines used by leading metric depth foundation models.
3. Construct a reliable supervision pipeline, including independently verified cross-region depth relations where supported by available data.
4. Evaluate whether changes in supervision, training objectives or architecture outperform ordinary fine-tuning on identical data and matched training budgets.

Prioritize meaningful training experiments over further tiny residual probes.

Conduct convergence studies at increasing training budgets. Where feasible on the Mac, use hundreds or thousands of optimizer updates rather than stopping at a few dozen. Measure whether training has actually converged before rejecting an objective.

Explore end-to-end adaptation, including the metric scale predictor, where computationally practical. Do not assume that the final architecture must remain lightweight or use frozen backbones.

Separate improvements attributable to:

- Additional or cleaner training data.
- Training objectives.
- Architectural changes.
- Increased training compute.
- Resolution.

Preserve rigorous dataset-disjoint evaluation and locked test partitions.

Work autonomously. Do not interrupt the campaign after individual experiments. Adapt the experimental plan based on measured outcomes.

Reuse existing resources wherever possible. Request approval for significant new downloads or paid GPU compute, providing a single consolidated resource request.

If local compute becomes the limiting factor, design the smallest meaningful GPU pilot capable of settling the remaining research questions. Do not require a tiny CPU experiment to demonstrate state-of-the-art performance before recommending such a pilot.

Produce one comprehensive final report with learning curves, matched comparisons, measured improvements, failed hypotheses and a justified recommendation for the next training campaign.

The ultimate goal remains competitive single-image metric depth estimation and a defensible research publication, not merely improving an existing model on its training distribution.
