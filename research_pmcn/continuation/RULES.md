Continue researching autonomously. PMCN's failure is not the end of the assignment.

Your objective remains developing a genuinely competitive, original single-image metric depth estimation method.

Operate in a continuous research loop:

1. Formulate a substantive new hypothesis.
2. Investigate mathematical foundations and relevant literature.
3. Implement the mechanism.
4. Run meaningful local experiments with appropriate controls.
5. Analyze why it succeeds or fails.
6. Refine it or pursue a fundamentally different direction.
7. Repeat.

Maintain a ranked hypothesis backlog and persistent experimental records. Do not repeatedly test minor variations of rejected ideas. Do not conclude the campaign merely because one architecture fails.

Explore multiple fundamentally different learning formulations, representations, architectures and supervision strategies. You are not required to use MoGe-2 as the architectural foundation.

Prioritize actual measured progress over increasingly elaborate reports.

Automate sequential experiments and training runs wherever possible so that computation can continue without continuous LLM involvement. Save checkpoints and maintain a concise `CURRENT_STATE.md` so that the campaign can resume seamlessly after context or usage limits.

Coordinate with the independent Session 11 engineering campaign.

Use local hardware only. Zero expenditure. No paid services, substantial downloads without approval, or interference with Session 11.

Continue until you discover a credible, experimentally supported improvement, encounter a genuine resource blocker, or exhaust the current execution allowance.

Do not fabricate a success. Negative results should inform the next research direction, not terminate the entire project.

## Local experiment limits

One CPU worker and one numerical thread, zero downloads, zero expenditure, no MPS. Read stable S9/S10 archives only. Session 11 continues independently. Use 2 GB process peak RSS and 25% system free-memory stops. Keep PMCN's original records intact and write new artifacts here only. Current queue is bounded to 12 minutes of wall time with a resource check at each frame. Preserve individual completed results and run stages in order. Resume skips a stage only if its output and completion manifest exist with the same source digest.

Decision standard: compare raw axial-depth AbsRel with official frozen weights and matched control on paired pixels. Report scale-aligned error, relative-order errors and boundary F1 when dense support is available. Discovery fits and comparisons use the archived 191-scene-proxy cohort, excluding nine locked ETH3D frames. Dataset-family splits keep both DIODE domains together. Seven Middlebury scenes and five Boreas routes are diagnostic replays only. Rank variants on the development cohort alone and do not interpret prior exposure as independent confirmation.

## User priority update

Investigate whether techniques inspired by advanced LLM training can transfer to monocular metric depth estimation.

Prioritize three directions:

1. Automated adversarial failure-driven training, generating physically consistent difficult examples targeting the model's measured generalization weaknesses.
2. Representation engineering through causal interventions in pretrained depth-model activations, distinguishing metric-scale, camera, semantic and relative-geometry representations.
3. Verifiable-reward-driven iterative reconstruction, where reinforcement learning is compared against ordinary differentiable supervision at matched training budgets.

Consider DPO-style preference learning and constrained geometric generation only where they provide a concrete advantage over conventional supervised objectives.

Investigate existing literature, formulate distinct hypotheses and experimentally screen promising mechanisms. Do not assume that success in LLM training automatically implies success in depth estimation.

Continue the existing autonomous campaign without restarting it. Use local compute only and incur no expenditure.

## Extension

Treat this as an extended autonomous research campaign, not a short coding task.

You have full discretion over research direction, mathematical formulation, architecture design, experimental methodology and local training duration.

You may explore reinforcement learning, adversarial training, evolutionary architecture search, representation engineering, generative reconstruction, alternative supervision, iterative inference and any other scientifically justified direction.

There is no predetermined limit on the number of hypotheses or experiments you may investigate.

Do not artificially minimize model complexity or training duration. Run substantial experiments when justified, including hours of unattended local computation.

Automate experiment scheduling, checkpointing, evaluation, hypothesis ranking and recovery from failed runs.

Do not stop after producing a negative result. Continue investigating new mechanisms and approaches independently.

Periodically update a progress report containing the strongest measured results, running experiments and remaining hypotheses.

Coordinate resource usage with OpenCode's existing training campaign. Preserve memory and thermal safeguards.

The only hard restrictions are zero expenditure, local hardware only, no destructive operations and no evaluation leakage.

Continue until you discover a credible improvement, encounter a genuine blocker, or exhaust your available execution allowance.

## Open-ended continuation

The user removed the credible-improvement stopping condition. The calibrated-camera result and all existing confirmation partitions remain frozen. Continue into new camera systems and independently acquired scene groups, including unknown-calibration inference, causal transformer analysis and meaningful local training. Schedule follow-up experiments automatically and continue until the execution allowance is reached, a genuine resource blocker remains, or the user asks to stop. Use local hardware only and incur zero expenditure. Limit concurrent work to one numerical worker while Session 11 is active. Candidate selection may use development groups only. Record independent sets before inspecting outcomes and reuse their labels only for the fixed protocol.

## Resource policy for the open-ended round

The older CPU-only policy applies to the initial H01–H15 queue. The authorized open-ended round may use local Apple MPS after verifying Session 11 is idle. MPS jobs pause under Session 11 activity, macOS thermal state 2 or higher, memory pressure, or stage memory limits. Keep one numerical job at a time. Bounded byte-range public evaluation subsets are permitted without bulk transfers. The datasets, existing confirmation partitions and baseline archives remain read-only. The campaign runs with zero expenditure.
