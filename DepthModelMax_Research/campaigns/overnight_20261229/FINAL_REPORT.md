# Final report of the 2026-12-31 brief: a smaller depth model against MoGe-2 and Depth Pro

Written 2027-01-01 (23:50), after the last queued run (126 of 126 jobs) finished. Every number here is in `ANALYSIS.md` (the section is named next to it), in a verdict file under `rtx4080/`, or in `ARCHITECTURE.md`, `DEPTHPRO_AUDIT.md`, `PRIOR_ART*.md`. Rules were written in `PREREG.md` before each run. Nothing below was measured on the sealed confirmation photos: they were never opened or scored.

**Protocol for every number unless stated:** single photo in, no depth input; development photos only (ARKit real rooms: 300 photos / 30 rooms; Hypersim rendered: 300 photos / 5 scenes; the two sets count equally); camera guessed ("U") unless "K" (true focal given); last weights; 8,000 steps, batch 8; raw = AbsRel, shape = scale-aligned AbsRel, size = |median log(pred / true)| per photo; three paired seeds per design; intervals resample rooms and scenes (95 %). "Copy" = our reconstruction of MoGe-2, trained on the same photos with the same recipe; it is not the released model.

## 1. The answer in five lines

1. **Our smaller design matches the MoGe-2 copy on raw error, it does not beat it.** Raw difference, ours minus copy: ViT-S −0.0161 [−0.0327, −0.0007] against the plain copy and −0.0176 [−0.0322, −0.0041] against the copy with MoGe-2's finest patch loss; ViT-B −0.0116 [−0.0262, +0.0017]. Registered word in all three: "matches" (within 5 % of the copy's mean raw); "beats" fails because the t-interval over rooms reaches above zero.
2. **What it costs:** ViT-S 22.94 M parameters / 88.85 GFLOP against the copy's 35.10 M / 351.0 (65 % of the parameters, 25 % of the compute); ViT-B 87.76 M / 269.5 against 104.74 M / 541.3 (84 %, 50 %). Training time on the RTX 4080: 50 % (ViT-S) and 71 % (ViT-B) of the copy's.
3. **Where it wins and loses:** our global scale (size) is better by 14–17 %; the copy's shape is better by 3 % (ViT-S) and 6 % (ViT-B). Raw AbsRel mixes the two, which is why it comes out level. The copy's shape lead grows with encoder size.
4. **Depth Pro is not matched.** Our 24–68 M scaled copies of it (75 % of the official 951,991,330 parameters would be 713,993,498; these are far below that) are 45–50 % worse on shape than the MoGe-2 copy and were not trained further. No released Depth Pro or MoGe-2 checkpoint was scored here.
5. **Not claimed:** anything on unseen data (the development photos were used to choose our recipe, the copy's recipe was not tuned), or novelty (every mechanism has a precedent, see section 3).

## 2. Best verified architecture and checkpoint

`detail12_moge5_blur` (ours): DINOv2 with all 12 blocks, four taps (blocks 2, 4, 6, 12) into a Depth Pro-style multi-resolution decoder 64 wide over three levels, learned convex 3×3 upsampling from 1/4 to full resolution, a pixel-unshuffled photo skip into the two finest levels, one output channel (the log of focal-normalised depth with its mean removed), a five-output camera and scene MLP on [class token, mean patch token] (focal x and y, principal point, global scale), metric depth = exp(field + scale) · fx / width. Loss: robust log depth with estimated and with given camera, a camera term, a multi-scale log-gradient edge term on sharp labels, plus five times MoGe-2's global, patch and edge shape terms; blurred training passes (`Soft`). Full component table: `ARCHITECTURE.md` sections 1–2.

| | ViT-S | ViT-B |
|---|---|---|
| name | `detail12_moge5_blur` | `detail12_moge5_blur_vitb` |
| parameters / inference GFLOP at 640 × 480 (Mac counter, ARCHITECTURE.md) | 22,937,974 / 88.85 | 87,758,326 / 269.46 |
| three-seed means (raw / shape / size) | 0.1936 / 0.1021 / 0.1397 | 0.1777 / 0.0870 / 0.1351 |
| MoGe-2 copy, same recipe (raw / shape / size) | 0.2097 (lower of its two read-outs) / 0.0991 / 0.1686 (own read-out) | 0.1893 / 0.0821 / 0.1574 (own read-out) |
| checkpoints (last weights, 4080 only, not copied to the Mac) | `detail12_moge5_blur_all_still_rooms{,_s1,_s2}__long/last.pt`, 367.3 MB, sha256 starts 06dace540f5ccbaa / 1a3d4265ed75c73a / f28bd160a9012991 | `detail12_moge5_blur_vitb_all_still_rooms{,_s1,_s2}__long/last.pt`, 1.40 GB, sha256 starts 0127ec2bbe7e8250 / f53ad1740f956cec / 2f0965046a972938 |

Folder of the checkpoints on the GPU machine: `DepthModelMax_Research/.scratch/depthpro75_20261227/runs/<run>/`. Recipe and code digest of the seed-0 runs: `rtx4080/experiments/<run>/result.json` (code sha256 starts 9fc4862db58e116b; 8,000 steps, batch 8 = 6 ARKit + 2 Hypersim, still 0.5, encoder lr 1e-5, new-part lr 2e-4, warm-up 200, fp32, pretrained DINOv2-S/B). Which one is "best" depends on the aim: the ViT-B run has the best absolute numbers and the larger cost advantage to show; the ViT-S run is the one with the strongest raw result against its copy (and the fuller copy).

## 3. Exact differences from MoGe-2 and Depth Pro

Architecture (from `ARCHITECTURE.md` section 6; effect "not isolated" means no ablation of that item alone exists):
- **Same as MoGe-2 copy:** DINOv2 backbone, 1,200 tokens (30 × 40) at 640 × 480, 480 × 640 output.
- **Ours reads four encoder layers, MoGe-2 two** (probably cosmetic). **Decoder:** ours 0.88 M parameters / 10.7 GFLOP after the ViT, MoGe-2 13.05 M / 272.9: this is nearly all of the saving and it is prior art (the DPT and Depth Pro decoder), not a contribution.
- **Output:** ours one log-depth channel with no shift; MoGe-2 a three-channel affine-invariant point map plus mask and normals. **Camera:** ours regresses fx, fy, cx, cy from [class token, mean token] (0.1 M parameters); MoGe-2 solves focal and shift from its own point map; Depth Pro has a separate field-of-view head (21.7 M in our copy).
- **Focal and scale:** in ours the estimated focal multiplies every depth (as in Depth Pro); in MoGe-2 the scale comes from a class-token head and the focal enters only through the shift. Ours also has a raw-photo skip and no UV input (effect not isolated).
- **Depth Pro:** the official code has three DINOv2-L ViTs (951,991,330 parameters with the focal branch, 647,731,777 without); our copies reproduce Apple's code as code (`DEPTHPRO_AUDIT.md` 2.1) but have 8 × 8 = 64 tokens per crop against 576 officially. Our design uses Depth Pro's canonical-depth idea and decoder, not its three-ViT encoder or its 1,536-pixel input.
- **Losses are not architecture:** the copy uses MoGe-2's full term sets (including normals and mask); ours adds five times MoGe-2's shape terms to its own robust depth, camera and edge terms. Earlier notes found much of MoGe-2's lead was its supervision.
- **Precedent for every piece:** Depth Pro's canonical depth, RAFT's convex upsampling, RGB-guided refinement, DPT decoders (`PRIOR_ART.md`). No novelty is claimed.

## 4. Measured improvements, with uncertainty

Differences are ours minus the copy, so negative raw/size is better for ours; shape positive = the copy is ahead. Files: `rtx4080/verdict_stage11_{all,clean}.json`, `verdict_fullcopy_{all,clean}.json`, `verdict_stage15_{all,clean,ema}.json`; "clean" leaves out the two Hypersim scenes that share a building with training rooms.

| comparison (three paired seeds) | raw [95 % rooms] | shape [95 %] | size [95 %] | word |
|---|---|---|---|---|
| ViT-S vs plain copy, all photos | −0.0161 [−0.0327, −0.0007] | +0.0030 [+0.0008, +0.0051] | −0.0286 [−0.0445, −0.0142] | matches |
| ViT-S vs plain copy, clean | −0.0255 [−0.0410, −0.0070] | +0.0030 [−0.0000, +0.0059] | −0.0384 [−0.0535, −0.0224] | matches |
| ViT-S vs copy with the finest patch loss, all | −0.0176 [−0.0322, −0.0041] | +0.0030 [−0.0002, +0.0058] | −0.0284 [−0.0429, −0.0161] | matches |
| ViT-S vs copy with the finest patch loss, clean | −0.0244 [−0.0399, −0.0068] | +0.0028 [−0.0025, +0.0065] | −0.0346 [−0.0524, −0.0192] | matches |
| ViT-B vs ViT-B copy, all | −0.0116 [−0.0262, +0.0017] | +0.0049 [+0.0033, +0.0066] | −0.0223 [−0.0358, −0.0103] | matches |
| ViT-B vs ViT-B copy, clean | −0.0136 [−0.0345, +0.0033] | +0.0055 [+0.0032, +0.0076] | −0.0259 [−0.0433, −0.0119] | matches |

All seeds agree in sign on raw, shape and size in the ViT-B pair. Seed spread of our raw error is large (ViT-S 0.187–0.202; ViT-B 0.170–0.186), so one-seed differences under about 0.01 are not evidence. The copy's MoGe-2 finest patch loss, restored on the copy, changed nothing measurable (raw mean +0.0016, shape and size unchanged).

Measured effects of our own changes on our design (each with its own section in ANALYSIS):
- ViT-S to ViT-B: shape −15 %, raw −8 % (Stage 13, three seeds).
- 113 to 267 rendered rooms: rendered shape −8.1 %, nothing on real rooms (Stage 11).
- Twice the training steps: shape −5 to −7 %, raw unchanged; under the registered −8 % bar (Stage 12).
- Encoder learning rate 3e-5 instead of 1e-5: clearly worse (raw 0.2052 against 0.1911); 3e-6: no change (Stage 10).

Cost (indicative only: the 4080 was shared with a paused study's processes, so latency and memory rows are flagged contaminated; the ViT-B training-memory row is implausibly below ViT-S and was not investigated): inference latency 7.8 ms (ours ViT-S), 15.8 (ours ViT-B), 20.9 (copy ViT-S), 29.9 (copy ViT-B) at 640 × 480, batch 1, fp32 (`ANALYSIS.md`, "Profile of the four designs").

## 5. Evidence for and against the mechanism

Question: why is our scale better and the copy's shape better? Measured (single seeds unless said; "Stage" numbers as in PREREG):
- **Scale advantage is real and is not the focal guess:** size 0.1397 against 0.1686 (three seeds each); giving the copy the true camera narrows but does not close it (0.033 to 0.012 on real rooms); our size does not change with the true camera (0.1634 to 0.1659).
- **It is not one part.** Stage 24: a richer scale head on the copy's frozen trunk closes about a tenth of the gap. Stage 25: our head form and loss on the copy's frozen trunk: 0.1652 against 0.1730, not enough. Stage 26: the copy's scale term at ten times weight: size 0.1613 (0.155 needed for "helps"), shape 10.6 % worse. Stage 20 (frozen trunks, four decoder × trunk cells, shape identical in all four at 0.1002–0.1010): only our decoder on our trunk reaches size 0.137 with a known camera; the other three 0.155–0.160. The advantage needs our trunk and our decoder together.
- **Where the copy loses scale under a guessed camera:** its decoder loses 0.019 in size to recovering the focal from its own points, against 0.002 for ours (Stage 20; our separate focal estimate is the reason our decoder does not).
- **The shape gap comes from joint training, not from a part:** with frozen trunks the decoders tie on shape; the copy's lead appears when trunk and decoder train together (Stage 20). Its location was not found: in Stage 18 the gap in scale-aligned AbsRel (ours 3.9 % worse on real rooms, 2.3 % on rendered) is not visible as a squared log error in any band (global, coarse, mid, fine), so registered rule 1 was not met and no challenger design was built. Exploratory, labelled so: edges carry 12 % of the real-room gap and 50 % of the rendered one; the true camera does not change our shape error and the copy improves slightly.
- **Hypotheses not tested:** our loss acting on the whole tokens; an L1-like term acting on every pixel's depth (the copy's class-token scalar target cannot imitate it); the copy's recovered focal being inconsistent with the true focal on real rooms (K-protocol size got worse in Stage 25).

## 6. What did not work (recorded, not hidden)

| stage | change | result |
|---|---|---|
| 14 | MoGe-2's finest patch loss, both designs | fails the screen; no effect |
| 16 | distillation from ViT-B; 1,600 tokens | both fail |
| 17 | larger real-room list (783 rooms, 42,596 photos) | both designs no better at this schedule (ours ARKit shape 0.0903 against needed ≤ 0.0877) |
| 18 | geometry diagnostics | rule says stop; no challenger design |
| 21 | position encoding: camera-normalised RoPE, axial RoPE, 2D ALiBi, camera features (six arms) | only ALiBi passed the seed-0 screen; failed the three-seed verification (raw +0.0005) |
| 22 | talking-heads and differential attention | talking-heads failed three-seed verification (two of three pairs positive), differential no pass |
| 23 | second high-resolution encoder (tiles, shared, whole-photo linear) | none passes; shape moves under 2 %; cost +21 to +39 % time |
| 24–26 | scale heads / heavier scale term | none explains the advantage |
| audit | Depth Pro copies (24–68 M) | shape 45–50 % worse than the MoGe-2 copy; focal estimate secondary cost only; audit tests 3–6 not run |

Paused, not run in this campaign: JEPA, transformer looping, generic feature fusion (per the brief).

## 7. Full-scale estimate (arithmetic from measured throughput, plus labelled inference)

- **Measured:** 8,000 steps at batch 8 (64,000 photo-samples) took 6,292–6,350 s for our ViT-B and 8,814–9,087 s for the ViT-B copy on one RTX 4080; ViT-S 3,518 s (ours, seed 0) and 6,986–7,230 s (copy). That is 10.1 samples/s (ours ViT-B) and 7.3 (copy ViT-B).
- **Arithmetic, not a forecast of accuracy:** one million photo-samples (about 16 times our run) would take about 27 h for our ViT-B and 38 h for the ViT-B copy on one such GPU at the same per-sample speed, ignoring larger-data loading costs and any schedule changes.
- **Inference about accuracy (labelled as such):** the measured trends point the same way as our size results: bigger encoders and more steps buy shape, the copy's shape lead grew from 3 % to 6 % with encoder size, more real rooms at this schedule bought nothing. So, if the trend continues, expect our design to keep its cost and scale advantage and remain a few percent behind a MoGe-2-class model on shape. Whether more data closes the gap is **not measured** and could go either way.

## 8. Recommendation

1. **A full-scale run is worth it as an efficiency candidate, not as an accuracy winner.** The measured case: level raw error at 84 % of the parameters and 50 % of the FLOPs (ViT-B), better scale, and 29 % (ViT-B) to 50 % (ViT-S) less training time. The measured risk: shape behind by 6 % and growing with size.
2. **Before spending, fix what the full-scale run must answer:** (a) train ours ViT-B and the ViT-B copy on the same data and schedule, at least two seeds; (b) score on a new cohort with scene-group identifiers (all existing sets are exposed) with the rule written first; (c) report raw, shape and size separately; (d) open the sealed confirmation photos once, only after a "beats" rule is fixed in writing.
3. **Two untested candidates for the shape gap, worth one cheap run each on the 4080 before that:** a UV input and a point-map output in our decoder (differences 5 and 6 in `ARCHITECTURE.md` section 6, both listed there as untested; that they carry the copy's shape lead is a hypothesis).
4. **Do not spend more on:** position encodings, attention variants, a second high-resolution encoder, more real rooms at the 8,000-step schedule, heavier scale terms, more seeds of the finest patch loss. The record says none moved the result.
5. **Depth Pro at 75 % of its size** (713,993,498 parameters) is not a question this campaign could answer: no copy near that size was trained. The scaled copies fall short on shape for reasons the audit points to (tiny token grids and trimmed-MAE-dominated loss), which were not tested.

## 9. Limits and integrity notes

- **Selection:** our recipe was chosen on these development photos; the copy's was not tuned; the copy has MoGe-2's LiDAR term set. The comparison is therefore not equal in effort, and no confirmation was scored.
- **Small sets:** five rendered scenes (intervals wide), 30 real rooms; two of the five Hypersim scenes share a building with training rooms (the "clean" columns leave them out; verdicts did not change).
- **Single seeds:** every diagnostic of sections 5 and 6 except Stages 21–22 verification is one seed; the copy's own seed spread in size error is 0.164–0.172.
- **Exposed sets** (NYU, iBims, DIODE and the dev photos) are diagnostic only; nothing was ranked on them.
- **Not measured:** our models against released MoGe-2 or Depth Pro weights; latency on uncontended hardware; memory for the training step of ViT-B; anything at full scale.
- **Hardware:** all numbers here are RTX 4080; none are compared with Lambda numbers.

## 10. Where everything is

- Rules, results, diagnosis: `PREREG.md` (stages 5–26), `ANALYSIS.md` (results in order), `manifests/jobs.json` (the 126 jobs), `manifests/cleanup_ledger_20270101.json` (deletions), `rtx4080/events.jsonl`, `rtx4080/experiments/<run>/` (per-photo CSVs, training logs, `result.json` for every run), `rtx4080/verdict_*.json`, `figures/` (PNG and the CSV behind each).
- Agent files: `ARCHITECTURE.md`, `DEPTHPRO_AUDIT.md`, `PRIOR_ART.md`, `PRIOR_ART_PE.md`, `PRIOR_ART_ATTENTION.md`, `AUDIT_20261230.md`.
- Code: `research_reset/match/` (models and tests) and `research_reset/match/remote/` (every stage's module, `verdict.py`, `confirm.py`); the last commits of this campaign are the stage 14 addendum and stage 26 ones in `git log`.

## 11. What was kept and what was deleted at the close

- **Kept on the GPU machine (ours):** all checkpoints and results under `.scratch/depthpro75_20261227/runs/` (the six checkpoints named in section 2 among them); `.scratch/merged_train_20261229` and `merged_train_20261230` (the training lists, 29 MB and 42 MB; `confirm.py` and the overlap audit read them); `.scratch/more_data_20261228` (5.5 GB; it holds the sealed ARKit confirmation photos, so it stays and was not touched). The sealed Hypersim photos live in a separate folder that this campaign did not create.
- **Deleted (ledger entries 1-8 in `manifests/cleanup_ledger_20270101.json`):** the fetched rooms and merged list of stage 17, the four frozen-trunk files of stages 20 and 24-25, the tilted-lens Hypersim download `tilt_data_20261230` (3.18 GB), and on the Mac the scene-size working set (3.55 GB; its 84 scripts and logs are kept in `../why_20261228/analysis_mac/size_round_scripts/`).
- **Re-running** anything that trains needs `tilt_data_20261230` again (about 3.6 GB from the public Hypersim archive, `remote/tilt_data.py`), or a run on the ARKit and existing lists only.
