# Instructions for future sessions

These are persistent repository rules. Read applicable nested AGENTS.md files before editing. Follow the user's current task and any explicitly authorized campaign scope. Campaign-specific objectives belong in the campaign's RULES.md; do not silently relax repository safety, scientific integrity, or resource constraints.

## 1. Python environment and code conventions
On the owner's MacBook, before running Python commands, activate the shared environment:
```sh
source /Users/Shared/Code/Globals/globalEnv/bin/activate
```

Every independent shell invocation that runs Python, pip, tests, training, evaluation, plotting, or preprocessing must activate this environment, for example:
`source /Users/Shared/Code/Globals/globalEnv/bin/activate && python -m pytest ...`.
Use the activated interpreter for subprocesses. Verify the interpreter when uncertain. Do not create another virtual environment, install packages globally, or unnecessarily upgrade existing dependencies. Check compatibility before installing packages into the shared environment. Avoid changes that could break other projects using it.

On remote Linux/GPU machines, discover and reuse the established remote environment; do not assume the MacBook's absolute path exists there.

For new Python main files, use this entry-point template:

```python
def main(argc: int, *argv: str) -> int:
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
```

Follow existing conventions for library modules and existing entry points. Do not rewrite unrelated files merely to enforce style.

## 2. Repository scope and safety
- Discover the repository root and inspect Git status before changes. Preserve user edits and untracked work. Never reset, clean, overwrite, or discard them.
- Keep historical V2, V3 and V4 implementations unchanged unless the user explicitly requests modifications. Read and benchmark them as needed.
- For the V5 campaign, the active implementation is expected under depthModelMax/v5/. Verify this against the actual tree and documentation. Keep the work focused on generic single-image monocular metric depth estimation; do not expand into SLAM, optical flow, tracking, or pose estimation unless requested.
- Repair V5 in place where practical, with a recoverable baseline and isolated experimental configurations. Do not create a new numbered generation simply to avoid fixing V5.
- Treat historical reports, benchmarks, source snapshots, checkpoints, manifests, and exported models under DepthModelMax_Research/, and historical reports elsewhere, as immutable evidence. Write corrections and new results separately. Do not overwrite existing exports.
- Reuse existing research infrastructure rather than creating duplicate implementations. Preserve public interfaces and remote GPU support where practical.
- Local version-control checkpoints are encouraged when they can be made without capturing unrelated user changes. Do not push, rewrite history, or commit large datasets, caches, checkpoints, or secrets without authorization.
- Do not use paid compute, launch remote instances, spawn additional paid agents, or change API providers without explicit authorization. Never expose credentials in logs or commit them.

## 3. MacBook execution policy
Default for ordinary editing sessions: lightweight tests only. Do not initiate model training, dataset processing, model downloads, or large dependency installations without user authorization.

Exception: the user has explicitly authorized the V5 macOS research campaign to run local inference, bounded experiments, lightweight adaptation/fine-tuning, and necessary public research data downloads within the limits below. This exception supersedes the former blanket prohibition on local model execution for this campaign only. No additional confirmation is required for ordinary operations within this scope.
- Detect actual architecture, memory, available storage, installed PyTorch, and supported backends. Use MPS if available, correct, and beneficial; otherwise use CPU. Do not assume CUDA exists.
- Start with synthetic tests, then single-image inference, then small batches and fixed development subsets. Escalate only after correctness and resource checks pass.
- Prefer inference-only investigations, existing pretrained weights, frozen encoders, small trainable modules, and parameter-efficient adaptation. Do not train foundation models from scratch locally.
- Start with batch size 1 for expensive models and one compute-intensive job at a time. Choose explicit step/time limits, checkpoint intervals, and termination conditions before launching a job.
- Monitor memory pressure, swap growth, disk consumption, and runtime. If pressure becomes excessive or the machine is unresponsive, safely stop the workload, preserve partial results, and reduce the workload. Never disable memory safety limits or modify system settings to force an experiment to run.
- Do not blindly execute Lambda-specific scripts on macOS. Read them first and use existing portable entry points where possible.
- Validate CPU/MPS numerical behavior and explicitly log fallbacks. A local smoke test is not evidence that a full Lambda training campaign will succeed. GPU-scale validation remains necessary for GPU-scale readiness claims.

## 4. Mandatory data and storage limits
For the V5 macOS research campaign, the hard limit is 30 GB (30,000,000,000 bytes) of additional temporary data across all locations combined. Use 25 GB as a practical working target. Track cumulative downloaded bytes as well and keep new downloads for the campaign below 30 GB; avoid download/delete/redownload loops.
- Count archives, extracted data, partial downloads, model downloads, dataset and feature caches, teacher outputs, preprocessing intermediates, temporary checkpoints, and extracted/copied portions of the existing Lambda package toward the temporary footprint.
- Existing user data and original Lambda research evidence are excluded. Compact permanent research records and scientifically necessary retained checkpoints are excluded from the temporary-footprint cap, but must not be used to circumvent it. All new model/data downloads still count toward the download budget.
- Use a campaign-owned scratch directory, such as DepthModelMax_Research/.scratch/v5_macos_20261216/. Redirect applicable Hugging Face, Torch, dataset, and temporary caches into campaign-controlled locations. Do not relocate or clear pre-existing shared caches.
- Record existing file provenance and maintain a download/storage ledger listing source, expected and actual sizes, destination, purpose, checksum where available, and cleanup status.
- Before downloading, check existing assets, dataset license/access requirements, projected peak size including simultaneous archive/extraction copies, remaining download budget, and available disk space. Do not begin an operation of unknown or potentially excessive size without a safe byte limit.
- Enforce the limits during downloads and extraction, not only afterwards. Prefer selective public subsets, streaming, and reuse of existing compatible weights. Do not bypass access restrictions.
- After each experiment, flush and verify metrics, sample IDs, configs, logs, figures, and necessary reproducibility artifacts before deleting unused campaign-created data. Retain shared temporary files only while needed for a planned experiment.
- At campaign closeout, remove disposable campaign-created downloads and caches, verify the cleanup, and record retained files and sizes. Never delete original Lambda evidence, user files, or pre-existing data. Only delete ledger-listed campaign-owned paths verified to be inside the scratch root; do not follow symlinks out of it or use broad recursive deletion against the repository.

## 5. Historical research evidence and V5 workflow
For work on V5, begin by reading the existing research archive, not by retraining or redesigning the model. Inspect the following when present:
- DepthModelMax_Research/README.md and manifests/
- DepthModelMax_Research/benchmarks/consolidated/ and relevant raw campaigns
- DepthModelMax_Research/models/v5_continuation/ and models/v4_a1/
- DepthModelMax_Research/paper/analysis/
- reports/v5_followup_closeout/ and reports/v5_recovery/
- Existing V5 recovery, continuation, export, benchmark, and training scripts
The approximately 7 GB Lambda transfer may already be integrated into the research archive. Verify its actual layout, integrity, provenance, and available weights. Do not assume it is a single compressed file. Prefer targeted structured parsing over dumping thousands of files into the model context. Verify checkpoint compatibility before loading. Use safe weight-only loading where supported; do not execute unreviewed archived scripts or deserialize untrusted executable objects.

For an improvement campaign, follow this order:
1. Recover historical findings, protocols, failure records, and model identities.
2. Establish a reproducible baseline, or document precisely why it is blocked.
3. Investigate mathematical and implementation correctness before architecture changes.
4. Form a testable hypothesis, implement a controlled change, test it, evaluate it, and record the result.
5. Retain, revise, or reject the change based on evidence; continue with the next useful hypothesis.
6. Validate the strongest supported variant and preserve a reproducible future GPU campaign configuration.
The original distance-conditioned, probability/compatibility, and geometric research ideas should remain available for experimental comparison. Do not replace them with conventional regression merely for convenience. Architectural changes are allowed when supported by evidence; conventional regression is a valid baseline. Clearly distinguish a probability distribution from a compatibility score.

## 6. Scientific and evaluation integrity
- Never invent metrics, results, citations, successful runs, or novelty claims. Mark unavailable information as unknown or not measured.
- Keep historical Lambda measurements, reproduced results, and new MacBook measurements separate. Do not compare latency across unlike hardware as though it were controlled.
- Use matched sample identities, masks, units, depth conventions, preprocessing, and aggregation for comparisons. Preserve distinctions between common/native evaluation, known/unknown intrinsics, and raw/aligned metrics.
- Never use ground-truth depth or ground-truth-derived scale as a deployment-time input. Oracle scale or affine alignment is permitted only as a clearly labeled diagnostic.
- Establish development, confirmation, and final splits before tuning. Previously evaluated reserved splits are not automatically fresh held-out tests. Check scene/sequence overlap and record unknown exposure honestly.
- Report valid image/pixel counts, prediction failures, exclusions, and coverage. Never silently discard failures or cherry-pick favorable samples.
- Prefer paired comparisons, controlled ablations, and additional seeds when feasible. Account for correlated frames when estimating uncertainty.
- Write regression tests for confirmed correctness defects. Do not weaken existing tests to make changes pass.
- Preserve negative results. Distinguish observed facts, hypotheses, and speculative ideas. A failed improvement is a valid research result.
- Define mathematical variables, units, and assumptions; prefer discrete sums and worked numerical examples when explaining research. Save underlying data with scientific figures.

## 7. Permanent research records and context continuity
Use the existing research archive. For the current campaign, use DepthModelMax_Research/campaigns/v5_macos_20261216/ unless an equivalent campaign directory already exists. Avoid parallel sources of truth.

Maintain at least:
RULES.md
CURRENT_STATE.md
RESEARCH_JOURNAL.md
NEXT_EXPERIMENTS.md
FINAL_REPORT.md
historical_analysis/
experiments/
figures/
logs/
manifests/
results.csv
events.jsonl
- Save the user's full campaign prompt in RULES.md before substantial work.
- Give each experiment a unique ID. Record hypothesis, exact command, source revision/diff identity, configuration, seed, weights/hash, dataset/split/sample IDs, device and precision, training budget, parameter counts, runtime, memory, aggregate/per-image metrics, and conclusions as applicable.
- Stream stdout/stderr and training metrics to persistent files. Flush periodically. Save partial results and errors even if a process fails or is interrupted. Verify actual exit status; file existence alone is not proof of success.
- Maintain a machine-readable master results table with protocol and status fields. Do not replace old results with new ones or count duplicated historical records as independent experiments.
- Write concise state and next-action updates after every experiment and before long-running jobs or context compaction. Use atomic writes for critical state files where practical.
- On resumption, read the campaign rules, current state, journal, and next experiments; inspect active jobs before launching anything. Do not repeat completed experiments unless a new hypothesis or verification requirement justifies it.
- Preserve reproducible scripts, sample manifests, source identities, representative examples where permitted, and useful checkpoints before cleaning data. Retain only scientifically necessary new checkpoints and record their hashes and dependencies.
- Keep large raw logs and directory listings out of the language model context; summarize using local scripts and inspect specific evidence when needed.

## 8. Autonomous operation and communication
Within an explicitly authorized research campaign, ordinary analysis, local code changes, bounded experiments, and downloads within budget may proceed autonomously. Do not repeatedly ask for approval for routine operations.

Do not stop at a plan, a passing unit test, one bug fix, or the first favorable metric. Continue through evidence-driven experiments while useful work is feasible within the campaign's resource and session constraints. Do not pad experiment counts, retry indefinitely, or consume compute without a meaningful question.

Stop or change direction when resource limits, safety, access, or correctness require it. Preserve state and document concrete blockers. Ask the user before exceeding the authorized scope, budget, or destructive-operation permissions.

Keep terminal guidance to the owner to one actionable command at a time when interactive troubleshooting is requested. This does not prevent an authorized agent from executing its own multi-step workflow. Communicate meaningful progress, actual measurements, and failures plainly.

## 9. V4 remote training: session lessons
The user operates the GPU machine over SSH and needs to start work and leave. In a December 2026 session, advice to run a foreground preflight made them wait at the terminal through lengthy dataset downloads and preparation. Do not repeat that mistake.
- Treat an SSH-disconnect-safe, single-command workflow as a core requirement: detach the entire setup, data preparation, preflight, and campaign sequence before long work starts. Start training only after the required preflight passes; a failed preflight must stop and remain visible. Never bypass correctness checks to achieve convenience.
- Provide a separate monitor that clearly shows the current phase, meaningful progress, latest output, and failures. Explain how to reconnect and inspect the result. Reuse existing environments, datasets, and checkpoints; prepare only what's missing and do not silently replace user data or interfere with other GPU workloads.
- When recommending commands, verify their actual behavior. Explicitly distinguish foreground commands from detached ones and warn before suggesting any long-running foreground command. Do not imply an already-running foreground process will survive SSH logout. Do not start a second preflight alongside one already running or interrupt one without authorization.
- The V4 default launcher is intended to detach setup and preflight and start the campaign only on success. The explicit preflight command runs in the foreground. Check the current implementation before making promises or recommending a workflow.
- The MacBook default is editing and lightweight, explicitly selected tests only; local models, training, dataset processing, large installs, and downloads remain off-limits there EXCEPT inside an explicitly authorized campaign (see section 3 for the V5 macOS campaign). Lambda validation is still necessary before claiming GPU-scale campaign readiness. Keep V2 and V3 untouched unless the user explicitly requests changes.
- Keep the solution practical and scoped. Do not prolong deployment with repeated reviews, unrelated features, or unnecessary new gates. Communicate concrete blockers and progress plainly, and take responsibility for recommendations that inconvenience the user.

## 10. Additional rules adopted from the V5 reconnaissance
- Credential files (for example `/Users/Shared/Code/Globals/apikeys.txt` and `github-recovery-codes.txt`) must never be opened, copied, or logged.
- Exposed, diagnostic-only datasets: KITTI, GSO, HAMMER, DDAD, iBims-1, ETH3D, NYU (train and test), DIODE (train and val), Hypersim, Virtual KITTI 2, TartanAir. Any claim of generalization needs a new cohort with group IDs and a pre-registered protocol.
- A confirmation cohort may gate a candidate but must never rank candidates or drive final selection. Ranking uses a development-only split. Final results never influence ranking. See `depthModelMax/v5/selection.py`.
- Exact-RGB hashes do not detect clones. Record documented provenance mappings (for example Virtual KITTI 2 to KITTI) and scene-group identifiers and check them explicitly.
- Record the code digest (`depthModelMax/v5/config.py::code_identity()`) with every run. A campaign must not depend on uncommitted source; commit or snapshot it first.
- Code on any path a MacBook experiment uses must not call `torch.cuda` unconditionally; use the device helpers in `depthModelMax/v5/backend.py`.
- State the protocol (common or native, known or unknown intrinsics, raw or aligned) next to every reported number.

