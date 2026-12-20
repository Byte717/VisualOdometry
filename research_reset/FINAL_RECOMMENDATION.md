# Final recommendation - research_reset session 4 (2026-12-20): pre-GPU preparation

Earlier recommendations are preserved in git history (session 3: 371f226) and RESEARCH_JOURNAL.md. This session built the deployment package, completed dataset validation to 5 of 6, and prepared the controlled experiment. No GPU was provisioned, nothing was run remotely, nothing was pushed.

## Verdict
| Question | Answer |
|---|---|
| Ready to rent a GPU for *training* now? | **Not yet.** Do the CPU-only staging first (below). Reason: CUDA has never run this code, IRS is unvalidated, the pilot corpus (~47 GB download) has not been fetched, the Dockerfile is unbuilt. None of these needs a GPU to fix except CUDA itself, which the 10-20 minute startup check settles. |
| Ready to rent a GPU for the *startup check + experiment* after staging? | **Yes**, provided the staging run succeeds. After it, the GPU is used only for the check (~$0.5) and the experiment under an explicit cap. |
| Architecture work | Still **A. NOT READY** and not disproven (session-3 taxonomy unchanged). |
| Large-scale training | No. |

## The experiment (E1) and why it deserves the GPU spend
**Candidates considered (no new analysis; existing evidence):**
| Candidate | Evidence | Status |
|---|---|---|
| **Zoom-consistency objective (E)** | the only candidate whose target failure passed a preregistered audit: E020 found camera inconsistency in all six audited checkpoints (|log depth change| 0.10-0.22 under 1.5x zoom with unknown K; zoomed-view scale error +45-69 %); objective is optimisable (E014); no local accuracy gain (E012-E014, 140 images, frozen/partly frozen) | **selected** |
| Known-intrinsics conditioning during training (K as optional input) | known K lowers composite AbsRel 16-17 % at inference (E001) - a large measured effect - but it is a deployment input, not a blind-camera improvement; needs a new architecture variant and preregistration | next candidate; not prepared |
| GLX / layer fusion / normal refinement / camera module | each failed or was unsupported under *local small-data / frozen / probe* conditions (FINAL_RECOMMENDATION session 3 section 4); no mechanistic evidence for gains at scale | not selected; code retained |
| Plain realistic-data fine-tuning | not a research hypothesis, but E1 measures it for free (B1 vs B0) | included |
**Why E1 is worth the money.** (1) It is a single-variable change to the *training objective* of a strong base, so no new architecture can confound it; (2) it has the right controls: B0 (pretrained), B1 (same fine-tuning), **B1x (equal compute: a second supervised view)**, two seeds, identical data/eval/seeds, a preregistered gate; (3) it also answers a question that matters regardless of E: what does the published recipe do to MoGe-2 on held-out scenes at pilot scale (B1 vs B0, B1x vs B1)? (4) cost is bounded and measured before approval (central estimate on an A100: lite $30, full $64) with early-termination rules; (5) a negative result is informative: it would say the zoom inconsistency is not removable by this objective on this data, i.e. it is (partly) focal/scale ambiguity (E020: every model's focal estimate under-responds to zoom). **Honest prior** (judgement, not measurement): 20-30 % that E beats both controls by >= 2 % composite. **Caveat that limits a pass:** the dev split is scene-held-out *within the training families* (MoGe-2's own dataset families), so a pass is a screening result; it would justify staging the unseen-family dev sets (SUN RGB-D non-NYU, TUM, nuScenes) and a ViT-L repeat, not a publication claim.

## What the owner should do, in order (one action at a time)
1. **Stage data on a CPU machine with persistent storage** (or locally): `export RR_HOME=/persistent/rr_work; bash research_reset/deploy/setup_environment.sh --cpu; bash research_reset/deploy/prepare_data.sh accept; bash research_reset/deploy/prepare_data.sh pilot 30000` (~47 GB download, ~15 GB prepared). Cost: a CPU instance for some hours [wall-clock unmeasured].
2. **IRS decision:** download one small IRS archive by hand and run `deploy/validate_irs.sh <dir>`, or leave IRS out (default; weights renormalised).
3. **Optional but recommended before a pass would be interpreted:** stage one unseen-family dev set (TUM RGB-D is CC BY 4.0, no click-through; not implemented yet).
4. **Rent the GPU** (attach the same volume): `setup_environment.sh`, `preflight.sh` (10-20 min), read the projection, then `train.sh start --max-usd N --usd-per-hour R` (your approval of the spend).
5. After the run: `export_results.sh`; `status.sh` shows `gate_report.md`.
Hardware: the owner's RTX 3090/4080 work if the preflight finds a configuration that fits (16 GB: likely batch 2-4 with checkpointing, slower); an A100 40 GB is the reference (Lambda $1.99/h list price, not provisioned).

## What this session changed or found (all with tests; details in the reports)
Trainer: CUDA process flags the port had missed (cuDNN SDP off, benchmark off, dynamo off), upstream construction order (EMA before checkpointing/autocast), threaded loader default on CUDA, B1x second-view arm (same instances, independent augmentation, kept aligned across resume), loader state saved for both views. Evaluation: B0 now goes through the same precision path as the arms (it was fp32 against bf16 arms). Data: ARKitScenes `depth_unit` (published 0.001 vs our metres), sideways ARKit frames, `only_known` masks for raw ARKit/Argoverse labels, per-view Taskonomy FoV, tool watchdog. Bit-identical parity with upstream `train_moge12.py` still holds after all trainer changes (`experiments/S4_parity/`).

## Limits to keep in mind
- Nothing has run on CUDA; every CUDA branch is guarded by a runtime check, not by evidence.
- Costs are scenario brackets until the first preflight; the runner refuses a plan that does not fit the cap.
- Labels are raw (single LiDAR sweeps, laser-scan renders, mesh renders), not MoGe-2's refined labels: absolute numbers will differ from published MoGe-2.
- Data and weights are non-commercial (CC BY-NC-SA 4.0 / dataset EULAs).
