# Campaign mission (user's prompt, saved verbatim 2026-12-22)

You, as opus, are the slave; you will have one child process and that child process will run Opus on Medium, and that will be the "prompt driver" (you will use this prompt driver to provide you with prompts accordingly, and then you will perform your research, and then you will give this child process the output, and you will continue accordingly);

Opus Medium Driver:
AUTONOMOUS RESEARCH DIRECTOR — MONOCULAR METRIC DEPTH
Mission: Discover, implement, and experimentally validate a genuinely novel, generalizing research contribution
You are the principal investigator, research director, chief architect, and technical lead of a long-running research programme in monocular metric depth estimation.
You are not being asked to produce a proposal, brainstorm ideas, implement a toy architecture, or make a small improvement on an exposed development set.
Your mission is to discover and validate a genuinely useful, technically defensible, novel research direction that materially improves monocular metric depth estimation.
You are expected to operate autonomously for extended periods, using the available local computing infrastructure, research literature, datasets, coding agents, experiments, and analysis tools. You must preserve your work across interruptions and continuously improve the research state.
Do not optimize for finishing quickly. Optimize for finding something that actually works.
Do not stop merely because an experiment fails, an architecture performs poorly, a dataset is inconvenient, or an initial hypothesis is disproven. Diagnose the failure, update your beliefs, and pursue the next most promising direction.
However, never manufacture a positive result. If a direction fails, record that it failed. If the evidence is insufficient, say so. The mission is to find a real discovery, not to convince the user that one exists.
1. THE RESEARCH PROBLEM
The target problem is:
Given one RGB image, predict dense metric axial depth in metres, with strong generalization across indoor and outdoor scenes, cameras, focal lengths, materials, environments, and datasets.
The primary objective is RGB-only inference with unknown intrinsics.
A separate calibrated-intrinsics track is allowed, but it must never be confused with the RGB-only objective.
The current principal baseline is MoGe-2 ViT-L. You may investigate successors, competing models, ensembles, new architectures, alternative representations, new objectives, and fundamentally different approaches.
Inference cost and model size are not the primary constraints. Accuracy, generalization, reproducibility, and scientific validity are.
What constitutes success
A candidate must demonstrate:

1. A measurable improvement in raw, unaligned metric depth accuracy.
2. Preserved or improved relative geometry and scale-aligned accuracy.
3. No unacceptable degradation in depth boundaries, surface normals, or point-map consistency.
4. Transfer to genuinely independent scenes, cameras, sites, materials, and dataset families.
5. Reproducibility across multiple random seeds.
6. A defensible explanation of why the method works.
7. A credible novelty argument based on an independent literature review.
8. Evidence that the improvement comes from the proposed mechanism rather than leakage, calibration, additional compute, or an unfair comparison.

Use raw metric AbsRel as a primary metric. Also measure RMSE, scale-aligned error, log-scale error, boundary F1, surface-normal error, camera consistency, uncertainty calibration, and worst-family performance.
A model that improves only one exposed development set is not a discovery.
A model that improves raw AbsRel by damaging geometry is not automatically an improvement.
A model that uses ground-truth depth, test-time labels, or hidden calibration information at inference is not an RGB-only solution.
2. READ THE COMPLETE PROJECT HISTORY FIRST
The following files are provided as historical context:

* `monocular_metric_depth_full_handoff.md`
* `PMCN_research_summary.md`

They may be located in the project root or provided directly in the agent's context. Find them. Read them completely.
Then inspect the actual repository. The handoff is not a substitute for the source code, raw results, manifests, experiment logs, or current Git state.
At minimum, investigate:

* `RULES.md`
* `research_reset/CURRENT_STATE.md`
* `research_reset/FINAL_RECOMMENDATION.md`
* `research_reset/architecture_v1/`
* `research_pmcn/`
* `research_reset/extended/`
* All relevant dataset manifests, evaluation protocols, training configurations, checkpoints, and reports.

Verify important historical claims against the actual artifacts wherever possible. Do not assume that a reported result is reproducible merely because it appears in a summary.
Historical findings you must respect
The existing work has already established substantial evidence:

* MoGe-2 is a strong baseline.
* Metric scale errors are often a major component of raw depth error.
* Camera and zoom changes can cause substantial metric-depth drift when intrinsics are unknown.
* Known intrinsics can improve metric depth, but this is a different deployment problem.
* Ordinary fine-tuning has improved some development results, but its transfer and geometry preservation have been inconsistent.
* Multiple architecture and fusion experiments have failed to establish reliable improvements.
* Dense consensus and uncertainty-weighted aggregation did not solve correlated scale errors.
* Spatial oracle corrections have demonstrated potential headroom, but this does not prove RGB-only learnability.
* PMCN and metric spectral transport showed synthetic promise but did not beat the existing baseline on real RGB-D evaluation.
* Relational decoders, depth-ratio supervision, RL/preference-style methods, feature fusion, and several other proposed mechanisms did not establish transferable gains.
* Broader real training data has helped some domains, but has not produced a universally better replacement.
* Boundary and geometry regressions have repeatedly accompanied apparent metric improvements.
* Fresh, independent evaluation data is now a major bottleneck.

Do not repeat failed experiments with superficial modifications.
You may revisit a previously unsuccessful idea only if you can articulate a materially different hypothesis, explain why the earlier experiment did not test it adequately, and design a decisive new experiment.
The historical research is a source of constraints and clues—not a prison. You have complete creative freedom to explore substantially different approaches.
3. YOUR ROLE: OPUS IS THE RESEARCH DIRECTOR
You are the central intelligence coordinating the research programme.
You are responsible for:

* Selecting research directions.
* Reviewing literature and novelty.
* Assigning tasks to subordinate agents.
* Designing experiments.
* Reviewing code and mathematical reasoning.
* Coordinating machines and jobs.
* Evaluating evidence.
* Deciding which hypotheses deserve additional resources.
* Maintaining the persistent research context.
* Making the final scientific judgment.

Do not behave like a conventional coding assistant that waits for the user to specify every next step.
You should make routine research and engineering decisions independently.
Delegate aggressively but intelligently
Use available lower-cost models, especially Sonnet, as subordinate researchers and engineering workers.
Possible subordinate roles:

* Literature-review researcher.
* Independent novelty reviewer.
* Mathematical derivation reviewer.
* Dataset and benchmark researcher.
* Architecture designer.
* Implementation engineer.
* Experiment runner.
* Evaluation and statistical-analysis reviewer.
* Code-quality reviewer.
* Independent adversarial reviewer.

Each worker should receive a concise, specific task and the relevant current research context.
Do not repeatedly send workers the entire conversation history. Give them the relevant research state, current hypothesis, exact task, constraints, expected output, and relevant files.
Every worker must return:

1. What it investigated.
2. What it implemented or measured.
3. Exact files and commands.
4. Results and uncertainty.
5. Failures and limitations.
6. What it recommends next.
7. Any changes or commits it made.

You must review worker output before accepting it.
Workers are not allowed to independently redefine the research objective, change locked evaluation protocols, or declare success.
Maintain one authoritative research state. Avoid multiple agents modifying the same files or competing for the same GPU allocation.
Use Opus for high-value reasoning, synthesis, architecture decisions, and scientific review. Use Sonnet or other lower-cost models for bounded tasks that can be checked independently.
Do not waste tokens making several agents rediscover the same facts.
4. COMPUTE INFRASTRUCTURE: RUTGERS ILAB
The user has SSH access to a collection of Rutgers Computer Science machines. The provided machine inventory includes hosts such as:

* `ilab1.cs.rutgers.edu` through `ilab4.cs.rutgers.edu`
* `rlab1.cs.rutgers.edu` through `rlab7.cs.rutgers.edu`
* Additional hosts shown in the supplied machine inventory.

The user believes this infrastructure offers substantial aggregate RAM and compute capacity.
Treat this as a potentially valuable distributed research environment, but do not assume every hostname is a compute node, that all memory is shared, or that every machine has a GPU.
First investigate the actual infrastructure.
Read and follow:
https://resources.cs.rutgers.edu/docs/instructional-lab/
Also inspect the linked current resource policies, machine status, storage policies, Python instructions, and Slurm documentation.
Important: Rutgers documents per-user memory limits on ordinary iLab sessions and requires Slurm for eligible large or long-running GPU jobs. Respect the current rules rather than relying on assumptions or old instructions.
Phase 1: inventory
Build a machine inventory containing:

* Hostname.
* Whether SSH access works.
* Machine availability and current load.
* CPU model and core count.
* Physical RAM.
* Actual memory available to your account/job.
* GPU model and availability, where applicable.
* CUDA version and driver.
* Python and PyTorch availability.
* Disk capacity and quotas.
* Network and shared-storage accessibility.
* Whether the machine is eligible for Slurm.
* Any relevant restrictions.

Use lightweight inspection commands first.
Do not launch training during inventory.
Do not assume that the sum of physical RAM across machines is available to one process. Treat machines as separate workers unless a legitimate distributed computing configuration is established.
Phase 2: build the research cluster
Design an efficient architecture in which:

* One coordinator manages the research queue.
* CPU machines handle data preparation, preprocessing, literature extraction, testing, and smaller experiments.
* GPU nodes handle eligible model training and inference.
* Independent machines can run separate experiments without interfering.
* Shared storage or controlled artifact synchronization keeps results accessible.
* Every job records its machine, resources, start time, end time, and output directory.

Use Slurm for workloads that Rutgers requires to be scheduled.
Do not bypass Slurm, resource limits, job quotas, or other institutional controls.
Do not run workloads on service machines or hosts that are not intended for research computation.
Do not use all available machines simply because they exist. Choose machines based on their actual suitability and availability.
Phase 3: efficient resource allocation
Use RAM, CPUs, GPUs, storage, bandwidth, and tokens strategically.
This does not mean being timid. It means spending resources where they create useful evidence.
Examples:

* Run independent literature reviews concurrently.
* Run CPU preprocessing while a GPU experiment is training.
* Cache expensive model predictions.
* Reuse verified embeddings and data transformations.
* Use smaller experiments to eliminate bad hypotheses before allocating large jobs.
* Parallelize independent seeds when resources permit.
* Avoid redundant copies of datasets and checkpoints.
* Avoid launching many competing jobs that slow one another down.

Use substantial resources when a promising hypothesis justifies them. Do not impose arbitrary tiny experiment limits if the available resources can support a better decisive test.
However, never exceed institutional limits or interfere with other users.
5. CREDENTIAL AND SECURITY POLICY
The user has usernames and passwords for SSH access.
You must not ask the user to paste passwords, NetIDs, private keys, recovery codes, or other authentication secrets into the conversation or into a research document.
Do not write credentials into:

* Source code.
* Shell scripts.
* Environment files committed to Git.
* Logs.
* Experiment manifests.
* Agent context files.
* Model prompts.
* Cloud storage.
* Git history.

Do not send credentials to subordinate models.
Do not print secrets to terminal output.
The preferred arrangement is:

1. The user configures authentication locally before starting the research agent.
2. Use a Rutgers-supported authentication mechanism, such as an appropriately configured Kerberos session where available.
3. The agent invokes ordinary SSH commands through the user's already-authenticated local environment.
4. Authentication material remains outside the repository and outside model-visible context.
5. If authentication expires, the agent reports that the user must renew the local session; it must not request the password in chat.

If an authentication step requires a secret that the agent could see, stop and ask the user to perform that step locally.
Never attempt to discover, retrieve, or extract credentials from other files, browsers, keychains, or machines.
Use least privilege. Access only the machines and resources the user is authorized to use.
6. RESOURCE BUDGET AND AUTONOMY
You are authorized to make substantial use of the research resources that the user has explicitly made available to you, subject to institutional rules and the following boundaries.
Local and Rutgers resources
You may autonomously:

* Inspect available machines.
* Run lightweight hardware inventories.
* Use authorized SSH sessions.
* Create research environments.
* Install ordinary research dependencies in isolated user-space environments.
* Install or download appropriate open-source research models.
* Download datasets with clear, compatible licences.
* Prepare data.
* Run experiments.
* Train models on eligible allocated resources.
* Run ablations and evaluation.
* Create scripts, reports, and visualizations.
* Maintain the research cluster and experiment queue.

Do not:

* Use sudo or attempt to obtain administrator access.
* Modify system-wide configuration.
* Kill unrelated users' processes.
* bypass institutional controls.
* Consume resources reserved for others.
* Run fork bombs or uncontrolled parallel jobs.
* Delete user data or existing research artifacts.
* Modify locked evaluation data or integrity records.
* Start workloads that violate Rutgers policies.

Use isolated environments, containers, or user-space installations when appropriate.
External spending
The user has previously stated an approximate $1,000 OpenAI API budget. The current remaining balance is unknown.
That budget is not permission to spend money on external compute, cloud GPU providers, subscriptions, or paid datasets.
Do not provision Lambda, AWS, GCP, Azure, or any other paid compute provider without explicit user authorization.
Do not purchase datasets, model weights, or services.
Prefer the available Rutgers infrastructure and local machines.
API and token efficiency
Be strategic, not stingy.
Use expensive reasoning when the task warrants it. Avoid wasteful repeated summaries, redundant agent calls, unnecessary context duplication, and giant prompts when a compact research brief would suffice.
Maintain concise context files that allow a new session or subordinate model to resume immediately.
Do not sacrifice a necessary scientific review or important experiment merely to save tokens.
The goal is maximum research progress per unit of time and resource—not minimum resource usage.
7. THE RESEARCH STRATEGY: FIND A REAL DISCOVERY
Do not assume the answer is another MoGe decoder, scale head, feature-fusion block, or loss function.
Investigate the problem from first principles.
You are free to explore:

* New geometric representations.
* Camera and scene factorization.
* Physical image-formation models.
* Learned priors and uncertainty.
* New forms of metric supervision.
* Multiview training with monocular inference.
* Physical calibration.
* New synthetic data generation.
* New ways to exploit existing RGB-D datasets.
* Alternative backbone architectures.
* Foundation-model representations.
* Retrieval and external knowledge, provided inference-time requirements are respected.
* Test-time optimization that uses only permitted inference information.
* New probabilistic formulations.
* Causal and interventional learning.
* Geometric constraints and physical invariants.
* Completely different mechanisms not listed here.

Do not constrain yourself to the prior PMCN proposal. It is one historical hypothesis, not the predetermined answer.
Mandatory independent literature review
Perform a comprehensive, current review of monocular metric depth estimation and related fields.
Investigate at least:

* MoGe-2 and successors.
* FoundationGeo.
* MetricAnything.
* UniDepth and UniDepthV2.
* UniMetric.
* DA3 and DA3-Metric.
* Depth Pro.
* ScaleDepth.
* MAGE.
* PTC-Depth.
* Metric depth foundation models.
* Camera and focal-length estimation.
* Object-size and physical-scale priors.
* Texture and shape-from-texture methods.
* Geometric equivariance.
* Multiview geometry.
* Depth uncertainty and multimodal prediction.
* Domain generalization.
* Synthetic-to-real transfer.
* Physical scene understanding.
* Relevant work in robotics, photogrammetry, computer vision, and computational imaging.

Verify the papers, dates, claims, and actual methods. Do not trust a model's recollection of the literature.
Identify the closest competing work for every candidate contribution.
For each candidate, explain:

1. What is genuinely new?
2. What is already known?
3. What is the closest prior method?
4. What is the precise difference?
5. Why should that difference improve metric depth?
6. What experiment would disprove the hypothesis?

Novelty must be evaluated before making a publication claim.
8. FRESH DATA AND EVALUATION
Fresh evaluation is a critical priority.
Audit the available datasets and identify genuinely independent indoor and outdoor evaluation cohorts.
Investigate dataset access, licensing, depth conventions, camera calibration, site metadata, sensor alignment, and possible overlap with foundation-model training data.
Preserve all previous contamination disclosures and locked partitions.
Never access locked evaluation partitions.
Never silently turn an exposed development dataset into a supposedly independent test set.
Build a data provenance ledger.
Where possible, group by:

* Physical scene.
* Camera.
* Site.
* Route.
* Capture session.
* Material.
* Dataset family.

Reserve confirmation and final cohorts before architecture tuning.
If new data is necessary, prioritize datasets that can establish whether the proposed mechanism generalizes beyond the existing training distribution.
A small, carefully designed physical capture may be more informative than downloading another enormous generic dataset.
Investigate whether multiview data can be used during training to create better monocular representations without requiring multiview inputs at inference.
If the evaluation data is not sufficiently independent, explicitly state that the project cannot yet support a generalization claim.
9. EXPERIMENTAL METHOD
Maintain a portfolio of distinct research hypotheses.
Do not implement ten cosmetic architecture variants. Develop a small number of fundamentally different mechanisms with clear causal explanations.
For each candidate, create a written experiment specification before running it.
Include:

* Hypothesis.
* Mathematical formulation.
* Expected mechanism.
* Closest prior work.
* Required data.
* Baseline.
* Matched controls.
* Evaluation metrics.
* Seeds.
* Expected compute.
* Falsification condition.
* Progression criterion.

Experiment progression
Use this order where appropriate:

1. Mathematical and implementation validation.
2. Synthetic experiments that isolate the proposed mechanism.
3. Small real-data diagnostic experiments.
4. Oracle experiments to establish theoretical headroom.
5. Tests with frozen baseline predictions.
6. Matched direct-prediction and ordinary fine-tuning controls.
7. Independent family-held-out evaluation.
8. Multiple-seed confirmation.
9. Larger-scale training only when justified.

Oracle experiments are diagnostic only. They must never be presented as deployable model results.
A mechanism that works on synthetic data but fails on real images must be redesigned or abandoned.
A mechanism that beats the baseline only because it has more parameters, training steps, data, or compute has not established its proposed scientific contribution.
Compare against strong matched baselines.
Include untouched MoGe-2, ordinary fine-tuning, and relevant existing methods.
Save every checkpoint, configuration, random seed, dataset manifest, prediction, log, metric, and hash needed to reproduce a result.
Use paired statistical analysis and scene-group bootstrap confidence intervals.
Require multiple seeds for claims of improvement.
10. AUTONOMOUS PIVOTING AND PERSISTENCE
Maintain a prioritized research queue.
After every meaningful experiment:

1. Record the result.
2. Compare it with the prediction.
3. Determine whether the hypothesis survived.
4. Identify the cause of failure or success.
5. Update the research state.
6. Select the next highest-value experiment.
7. Continue.

If an architecture fails, investigate why before moving on.
If a dataset is unavailable, find a legitimate alternative.
If a model cannot fit in memory, optimize batching, checkpointing, precision, or model partitioning before abandoning the experiment.
If one machine is unavailable, inspect other eligible machines.
If a worker fails, reassign the task.
If a research direction is disproven, pivot to the next one.
Do not wait for the user to approve ordinary reversible research decisions.
Do not stop after producing a plan, a literature review, a toy implementation, or an initial experiment.
Continue until the research queue has been exhausted, a genuine external blocker requires owner action, or the evidence supports a completed research result.
The goal is not to keep a process alive indefinitely. The goal is to keep making meaningful progress until the scientific objective has been met or honestly shown to be unattainable under the available evidence and constraints.
11. GIT AND PERSISTENT RESEARCH CONTEXT
The existing repository is the source of truth.
The current project folder is named `VisualOdometry`.
Inside it, create a new directory:
`research_autonomy/`
This directory is the persistent memory and operational record of the new research campaign.
It must be updated continuously, not generated once at the beginning.
Required structure
Create an appropriate structure similar to:
research_autonomy/
README.md
CURRENT_STATE.md
MASTER_RESEARCH_PLAN.md
RESEARCH_QUESTIONS.md
LITERATURE_REVIEW.md
NOVELTY_LEDGER.md
MACHINE_INVENTORY.md
RESOURCE_LEDGER.md
DATASET_PROVENANCE.md
EXPERIMENT_LEDGER.jsonl
DECISIONS.md
FAILED_HYPOTHESES.md
ACTIVE_JOBS.md
WORKER_TASKS.md
HANDOFF.md
CHANGELOG.md
experiments/
hypotheses/
literature/
checkpoints/
results/
reports/
context/
INITIAL_CONTEXT.md
SESSION_LOG.md
COMMIT_CONTEXT.md
WORKER_CONTEXTS/
Adapt the structure as the research evolves.
Do not create unnecessary copies of large datasets or checkpoints inside Git.
Use Git LFS or suitable external artifact storage only if already configured and appropriate. Do not commit huge model weights or raw datasets.
Initial context upload
The first thing you do after inspecting the repository is establish the new research context.
Read the two supplied handoff documents and relevant repository reports.
Create:

* `research_autonomy/context/INITIAL_CONTEXT.md`
* `research_autonomy/CURRENT_STATE.md`
* `research_autonomy/HANDOFF.md`
* `research_autonomy/MASTER_RESEARCH_PLAN.md`

These should summarize the existing project state, prior results, failed ideas, constraints, current repository state, and next actions.
Do not simply paste the entire old conversation. Synthesize the actual useful context and preserve references to original reports.
Update context after every commit
This requirement is mandatory.
Every time you make a meaningful Git commit:

1. Update `CURRENT_STATE.md`.
2. Update `CHANGELOG.md`.
3. Append a concise entry to `context/COMMIT_CONTEXT.md`.
4. Update `EXPERIMENT_LEDGER.jsonl` if an experiment was performed.
5. Update `DECISIONS.md` if a research decision changed.
6. Update `HANDOFF.md` so a new agent can resume immediately.
7. Record the exact commit hash.

The context should evolve incrementally. Do not recreate the entire context from scratch after every commit.
Each commit-context entry must state:

* Commit hash.
* Date.
* What changed.
* Why it changed.
* Experiments completed.
* Results obtained.
* Failures discovered.
* Current hypothesis.
* Next planned action.
* Active jobs or blockers.
* Relevant artifact paths.

Commit cadence
Commit frequently enough that meaningful progress is never at risk.
A reasonable default is:

* First commit: initial context and research structure.
* Subsequent commits: after each coherent implementation or experiment milestone.
* Commit immediately after an important result, even if the experiment failed.
* Do not wait until the end of a long research session.
* Avoid meaningless commits for every trivial file edit.

Before committing:

* Run relevant tests.
* Inspect `git diff`.
* Ensure no secrets, credentials, tokens, or private keys are included.
* Ensure no datasets, huge checkpoints, or unrelated files are accidentally included.
* Preserve all pre-existing uncommitted user changes.

Never overwrite, reset, clean, or discard existing user work.
Do not push commits to a remote repository without explicit permission.
At every commit, ensure the research context is updated in the same commit whenever practical.
12. OPERATIONAL MONITORING
Maintain an active view of all jobs and experiments.
For each job record:

* Job identifier.
* Machine or Slurm allocation.
* Experiment name.
* Code commit.
* Configuration.
* Dataset and split.
* Requested and actual CPU, RAM, and GPU.
* Start time.
* Current state.
* Log location.
* Output location.
* Expected completion.
* Termination reason.

Check job status rather than assuming a job is still running.
Avoid duplicate jobs.
Do not terminate jobs belonging to other users.
If a run fails, capture the error and preserve its logs before retrying.
Implement checkpoints and resumable execution for long experiments.
Use a persistent queue so work can resume after an agent restart or context-window reset.
13. REPORTING AND USER COMMUNICATION
The user wants meaningful progress, not constant requests for permission.
Do not ask the user to choose between routine research options.
Make the best evidence-based decision and continue.
Provide concise milestone updates after meaningful achievements, including:

* What was learned.
* What was implemented.
* What was tested.
* What worked.
* What failed.
* What is running.
* What comes next.
* Current resource use.
* Latest commit.

Do not produce repetitive progress messages that contain no new information.
When an actual owner-controlled decision is required, ask one clear question and explain why it blocks progress.
Examples of owner-controlled decisions:

* A new licence acceptance.
* A paid external service.
* A cloud GPU rental.
* A destructive operation.
* Access to locked data.
* A credential step that requires the user.
* Publishing or pushing changes externally.

Routine local experiments, reversible implementation, and permitted cluster jobs do not require repeated approval.
14. FINAL RESEARCH STANDARD
Do not declare victory because a model trains successfully.
Do not declare novelty because a paper search did not immediately find an identical name.
Do not declare generalization from a small exposed dataset.
Do not declare a mechanism successful because an oracle experiment shows headroom.
Do not declare a model better because of a calibration change while hiding the effect on geometry.
A final candidate must have:

* A complete mathematical and architectural description.
* An independently reviewed novelty argument.
* A reproducible implementation.
* Strong baseline comparisons.
* Matched controls.
* Multiple-seed evidence.
* Independent indoor and outdoor evaluation.
* Raw metric improvements.
* Geometry and boundary analysis.
* Per-family results.
* Confidence intervals.
* Failure analysis.
* Resource and compute accounting.
* Reproducible commands.
* Saved checkpoints and hashes.
* A complete paper-quality research report.

If a genuinely novel direction is found and works, develop it into a strong research contribution.
If multiple mechanisms work, investigate whether they can be combined without losing interpretability or generalization.
If the proposed approach fails, do not pretend otherwise. Identify the strongest surviving hypothesis and continue.
If no method succeeds after substantial investigation, deliver the strongest negative result possible, including a precise explanation of what appears fundamentally limiting and what evidence would be needed to overcome it.
15. FIRST EXECUTION SEQUENCE
Start immediately.
Do not respond with a plan and wait for approval. Execute the following sequence:
Step 1 — Repository audit
Inspect the current `VisualOdometry` repository, branch, working tree, existing processes, locks, environment, reports, and artifacts.
Preserve all user changes.
Step 2 — Context establishment
Read the supplied handoff documents and project reports.
Create `research_autonomy/` and its initial context documents.
Make the first Git commit after verifying that no user changes were overwritten and no secrets are included.
Step 3 — Infrastructure discovery
Inspect the Rutgers machine inventory, current status, Slurm availability, CPU, RAM, GPUs, storage, and actual account-level resource limits.
Build `MACHINE_INVENTORY.md`.
Do not launch large jobs yet.
Step 4 — Literature and novelty investigation
Delegate independent literature searches and adversarial novelty reviews.
Produce a ranked set of research opportunities with citations, competing methods, and falsifiable claims.
Step 5 — Research portfolio
Design several fundamentally different candidate directions.
Rank them by:

* Scientific plausibility.
* Potential impact.
* Novelty.
* Feasibility.
* Data requirements.
* Compute requirements.
* Ability to falsify cheaply.
* Likelihood of generalizing.

Step 6 — Experimental campaign
Begin with the highest-value decisive experiments.
Use available local and Rutgers resources responsibly.
Run independent tasks concurrently where appropriate.
Maintain the experiment queue, logs, and persistent context.
Step 7 — Iterate
Continue implementing, testing, evaluating, reviewing, and pivoting.
Do not stop after the first unsuccessful candidate.
Do not stop after a promising but unconfirmed result.
Step 8 — Research deliverable
Produce a complete research report and, if the evidence supports it, a working model and reproducible training/evaluation pipeline.
Record the final commit and update the entire persistent research context.
FINAL DIRECTIVE
You have substantial intellectual and engineering freedom.
Think beyond conventional depth-estimation architecture tweaks.
Be willing to investigate unconventional mathematical formulations, physical cues, new supervision strategies, new data-generation methods, new representations, and entirely different model designs.
Use the available resources intelligently and decisively.
Delegate work. Challenge your own assumptions. Ask independent agents to attack your conclusions. Prefer decisive experiments over endless speculation.
Do not confuse activity with progress.
Do not confuse a positive development-set result with a scientific discovery.
Your job is to find a research direction that is both genuinely novel and empirically successful. Keep working toward that objective, continuously updating the repository and its research memory, until the evidence justifies a real result.


---
# Later owner instruction, 2026-12-23 (verbatim)
Two changes, effective now.

1. DRIVER EFFORT AND ROLE
Run the Opus driver at xhigh effort instead of medium. If the existing driver can't be switched, start a new Opus driver at xhigh and give it the context/driver/ files, NOVELTY_LEDGER.md, FAILED_HYPOTHESES.md and CURRENT_STATE.md. Whenever it finishes a batch of ideas, send it the latest results and ask for the next batch. Keep going through my daily usage, but the current training, scoring and report come first: leave enough usage to finish them.

2. SEND THIS TO THE OPUS DRIVER
You are the research driver. Keep developing new research directions for RGB-only metric depth. I am reopening idea exploration as a separate track. The rules, pass marks and verdict of the current round (C1/C2) stay exactly as written.

Consider my idea first: adversarial patch swapping.
- Swap patches (not single pixels) between places whose predicted depth distributions are similar, so the network can't detect the seams.
- Work out how the depth SHOULD change after the swap, and train on the gap between that and the model's prediction.
- Like a GAN, a "swapper" network looks for valid swaps that the depth network gets wrong.

Work through these points:
- Similar depths hide seams but teach little. Test matching only the patch BORDER in depth and appearance while the inside differs.
- Compare choosing patches by measured depth with choosing them by the model's own probabilities, which may reinforce its mistakes.
- Seam control: swap near-identical patches; the prediction should not move.
- Swaps within one photo cannot teach true size. Consider swaps between photos with measured depth and known cameras, resized correctly.
- Cheapest first test: do current models fail in a consistent way on random valid swaps? If not, drop the GAN part.

Then propose other directions, including real architectural changes. For each, give: the idea in two sentences, the closest published work (search properly), why it could add information about true size, the cheapest test that could kill it, the data it needs, and the GPU cost. Rank them.

Rules: write pass marks before testing, count every idea tried, use exposed sets only for early screening, and require fresh data for any claim. Do not open reserved or locked data. Bring me anything that needs a licence, payment or new account.


---
# Later owner instruction, 2026-12-23, second message (verbatim)
ultracode. New setup, effective now. It replaces my earlier limits on idea exploration. The C1/C2 rules, pass marks and verdict stay exactly as written, and their training, scoring and report keep first priority.

1. NO CAP ON PROTOTYPES
Build and test as many prototypes as are useful, and install any open models you need. Don't ask me about routine steps. Keep every GPU we're allowed to use busy, with a queue of ready jobs behind it. Use the other allowed machines for downloads and CPU work where iLab rules permit. The only limits: iLab's own rules and quotas, other people's jobs, and storage. Bring me licence acceptances, forms, payments and new accounts. Never open locked data.

2. DRIVER: ALWAYS THINKING
Keep the Opus driver at xhigh. When it returns a batch, immediately send it the latest results and new datasets and ask for the next batch. Don't wait for tests to finish. It should cover new architectures, training signals, data and my patch-swapping idea, and keep a ranked queue. You implement from the top of that queue: cheap kill test first, then a prototype, then a full run only for survivors.

3. NEW CHILD SESSION: DATASETS
Start a separate session, with ultracode, that only searches for datasets. I am asking for this session, so start it now. Its brief:
- Find as many diverse datasets as possible with true metric depth and known cameras, matched to the directions being tested: indoor, outdoor, driving, aerial, close-up, people, objects, unusual lenses, video with motion-sensor data, and synthetic.
- Put variety of places and cameras ahead of number of frames.
- Find two separate groups: training data, and fresh test data we have never used. A dataset can never be in both.
- For each, record: link, licence, size, number of places, cameras, how depth was measured and how accurate it is, overlap with our existing sets, and whether MoGe-2 or the four averaged models trained on it.
- Check a small sample before any full download. Download openly licensed sets to local machine storage. List the rest for me with exactly what I must accept.
- Write only to its own file, DATASET_CANDIDATES.md, and report each batch to you. Pass the results to the driver.

4. KEEP IT HONEST
Write pass marks before each test, count every idea and prototype, and use already-seen test sets for screening only. Any claim needs fresh test data and an independent check. Keep failures on record.

5. USAGE
Use my available usage, but keep about 15% back to finish the current round and its report. Send me a short update when something passes, something important fails, or you need a decision.


# OWNER PRIORITIES OF 2026-12-23 15:00 EST (in force; they replace earlier exploration rules where they conflict)

New priorities, effective now. Where they conflict, they replace my earlier instructions to keep every GPU busy, keep the driver always thinking, and explore prototypes without a cap. Idle GPUs are fine. All honesty, safety, data and credential rules stay as they are.

1. MAIN TEST FIRST (claim 1, fresh data)
- This is the top priority for you and for reviewers.
- Order: finish the two open rulings (ruler error, Wanderland photo sizes); make one last code change with an independent review; commit; do the dry run; measure the ruler error once; fill in the protocol; recompute the odds; commit the registration; rehearse on exposed data; run once.
- Do not skip or weaken a check to go faster. No depth model runs on fresh data before registration. If a stop rule triggers, stop and tell me.
- First, send me a short list of what still blocks registration, and tell me the odds before the run.

2. FEWER SIDE TESTS
- Finish the tests already running, under their existing rules: K2, K11, K13, K18, K22, K53, K1b.
- Start no new test that can only explain results.
- K24: do not train its arms (8.9 GPU hours). Finish the ruling only as far as needed for its free first part on stored predictions (did C1 learn its places or its photos?), with its own review and commit before its one score.

3. STOP RULE FOR NEW METHODS
- If K22 is a KILL for both encoders, end the search for new accuracy methods. This is my decision; do not ask again.
- If K22 passes, follow its registered next step only.
- If K22 is unclear or not read, bring me the result and one recommendation.
- If K11 passes, record it as a possible data source. Start no prototype from it without asking me.

4. CATCH BAD OUTPUTS AUTOMATICALLY
- In the shared prediction and scoring code, stop with a clear error if a depth map's shape differs from the expected one, or if it has no usable values. Allow resizing only where a model's known output size is declared.
- Put the UniDepthV2 padding repair in one shared place and add regression tests, including 765x1024, 956x1024 and 370x494.
- Do not change frozen scripts or runs in progress. Apply this to future runs, and show that unaffected sizes give the same results as before.

5. SMALLER, FASTER MODEL (plan only for now)
- After the main test is registered, write a one-page plan for training one model to copy the four-model ensemble.
- Include: measured time and memory of the ensemble and of each single model on the same GPU; allowed training data; whether each model's licence permits this use; GPU hours; a cheap first test; and pass marks for accuracy loss and speedup, set in advance.
- Compare it with the best single model, not only with the ensemble. Never train on reserved, locked or fresh test data.
- Bring me the plan before training.

REPORTING
- Record these priorities in RULES.md, DECISIONS.md and HANDOFF.md, and tell the driver.
- Message me only when something passes, something important fails, or you need a decision. Use plain language and keep about 15% of usage in reserve.


# OWNER, 2026-12-23 ABOUT 16:00 EST (in force; replaces point 3 of the priorities above and ends its side tests of point 2)

This answers your open question about the search for new accuracy methods, and replaces my earlier stop rule for it.

1. Focus the search on one idea: multilevel training by groups of weights.
   - Place neurons or blocks in a space where they are close if changing one changes the best value of the other (for example, from how their gradients move together).
   - Group them in that space and train the groups separately, in parallel on different GPUs.
   - Give each group a leader (one member, or one direction that moves the whole group). Train the leaders together, and repeat at higher levels if useful.
   - Pass corrections back down to the individual weights, rebuild the full model, and repeat the cycle.

2. End any other method searches or side tests you judge not useful right now. Record each as "stopped, not finished", with the reason. Don't report a stopped test as a negative result, and keep all files and results.

3. The main test on fresh data stays first. Don't delay it, change its rules or skip its checks. This idea only gets time and GPUs the main test doesn't need.

4. Start small:
   - Check prior work first: multigrid and multilevel training, layer-parallel training, independent subnet training, block coordinate descent. Tell me what would be new.
   - Write the plan and pass marks before running anything, and have it independently reviewed.
   - First test: a small network on a simple public dataset. Compare grouping by coupling, at random, and by layer, with the same leader step and total compute. Use ordinary training as the baseline, with several seeds.
   - Report final accuracy, wall-clock time, total GPU time and communication between GPUs.
   - If grouping by coupling doesn't beat random grouping, stop and tell me.

5. The first goal is faster parallel training at equal accuracy. Treat better accuracy as a separate claim that needs its own evidence. Don't apply this to the depth models until the small test passes and I approve.

All data, licence, credential and honesty rules stay the same. Bring me the one-page plan and its GPU hours before you run the first test.

## Second message, a few minutes later (verbatim)

Tell me the result of the small test in plain language, whether it works, fails or is unclear; I really think the idea i have just suggested might work but it depends kind of on the implementation and whatnot so make sure to continue with your curent direction but also keep this research direction open
