# E030 review: preserve the model that passes the size gate

**Before spending GPU time, verify that the proposed E030 readout can load and score a factorized HYB221 under the full-model cap.** The existing tied-heal reader can score a dense equivalent that would no longer qualify as the smaller model. The saved Mac timings also show why size and speed need separate checks.

This is a read-only review of the live code and the E024, E028, E029 and E031 records. It does not establish what an unmerged E030 implementation does, or register a new experiment.

## The size gate has two different accounting numbers

| Representation | Count | Source and scope |
|---|---:|---|
| Factorized HYB221 backbone | 220,907,008 | Measured by the E024 teacher harness and reproduced in E028 |
| E024 HYB221 with the teacher neck and heads | 247,439,912 | Measured in the harness; its non-backbone count is 26,532,904 |
| HYB221 budgeted with VO-Depth’s non-trunk modules | 248,061,327 | Registered projection with the 27,154,319 non-trunk budget; not a reloaded E030 export |
| Full-model cap | 248,176,158 | Includes all deployed heads; 114,831 parameters of headroom on the registered projection |
| HYB221 linear weights alone **if materialized independently as dense layers** | 256,901,120 | Static count: E024’s `macs_per_token.linear` sums `in × out` once per application; independent dense storage would use one weight per entry, before any bias, embedding or head |
| E031 tied heal after the existing reader’s dense conversion | 304,368,640 | Measured backbone at all recorded E031 reads; this is the tied **control** architecture, not a measurement of E030 |

Sources: [E024 counts](../experiments/VOD-E024_eval/summary.json), [E028 frozen-row identity](../experiments/VOD-E028_logs/hyb_frozen_vs_e024.json), [Amendment 30 and the cap](../experiments/VOD-PREREG.md), and [E031 training log](../experiments/VOD-E031_b1_heal_tied_heads_lr4e6/stdout.txt).

[`TiedLinear`](../../../../research_reset/vodepth/tying.py#L257) uses the same `shared_weight` object in two block applications and holds application-specific factors. [`export_backbone`](../../../../research_reset/vodepth/heal.py#L1206) materializes each application’s effective weight separately, and the [current heal readout](../../../../research_reset/vodepth/heal.py#L3279) scores that materialized backbone. The lower bound in the table applies to that **independently stored dense representation**, not to an export that actually retains shared weights and low-rank factors. Serialization keys, unique model parameters, serialized bytes, and device memory are different measurements.

## The plan is not the built model

E024’s seven composed pairs kept their planned **widths**, but every realized keep-set hash differed from the planning hash. The plan used DINOv2-L statistics; the builder recomputes the kept sets from the target teacher’s inputs. For pair `5–6`, the plan’s ridge setting was `0.1`, while the realized build picked `0.1` and `0.01` for the two applications. The build used 48 training statistics frames, with the recorded 35/13 fit/validation split. E028 subsequently reproduced the frozen E024 backbone and scored row on the Mac. Sources: [plan](../experiments/VOD-E024_composed_cap/composed.json), [built identity and tie log](../experiments/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev/harness_row.json), and [frozen-row equality](../experiments/VOD-E028_logs/hyb_frozen_vs_e024.json).

Treat the exact factorized starting state, alias map, architecture metadata and model identity as the artifact to preserve. If only a training checkpoint is moved between machines, the [current checkpoint format](../../../../research_reset/vodepth/heal.py#L1836) contains trainable tensors and optional optimizer state; the frozen tensors must be rebuilt or supplied separately. Matching the plan name, widths and trainable shapes does not prove that the same model was loaded.

The available reference is reproducible on the Mac: the [E028 build config](../experiments/VOD-E028_spr/config.json) points to the [composed plan](../experiments/VOD-E024_composed_cap/composed.json) and [width-plan fit/validation metadata](../experiments/VOD-E018_wridge_plan/moments_meta.json). The [frozen source snapshot](../experiments/VOD-code_snapshots/vodepth_20261225T1539.tgz) matches its ledger hash `7bb43293f6c7c49996b9609bf5546f2024be344ca9214e65d8e739344f2e2b0d`; the built backbone digest was `13b3f2688ee528382194c60b1d0fd984818c563230b3cb7e07a3df1f9cfddda2`. The E024 and E028 experiment output directories contain read receipts and configuration, not a standalone HYB221 checkpoint. CUDA reproduction from the plan was not tested.

## Saved Mac timing does not show a speedup

Descriptive **Mac MPS fp32**, 1,200 nominal tokens, same fixed dev frame `37735e05ee01fdfe` and input `548×730`, median of 50 synchronized encoder-plus-decoder forwards after 5 warm-ups, with the memory logger detached during timing. No camera scoring or alignment is part of this fixed-input forward timing.

| Run | ViT-L (seconds) | Frozen HYB221 (seconds) |
|---|---:|---:|
| E024 | 0.45651104199998827 | 0.4611125004999508 |
| E028 | 0.4553122915000003 | 0.4756176459999324 |

The E024 analytical encoder count per token was `334806538.6577852` MACs for HYB221 versus `361623050.6577852` for ViT-L, at context length 1,201. That excludes the decoder, and the theoretical savings did not translate to a faster forward in these records. The sampled MPS driver allocation comparison also changed direction between E024 and E028, where the control and subject are read at different points in a shared process. This is not a clean-process peak-memory comparison or evidence about CUDA. Sources: [E024 ViT-L timing](../experiments/VOD-E024_eval/L1200_dev/summary.json), [E024 HYB221 timing](../experiments/VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev/summary.json), [E028 ViT-L timing](../experiments/VOD-E028_spr/reads/L1200_dev/summary.json), and [E028 HYB221 timing](../experiments/VOD-E028_spr/reads/VOD-E028_spr-ST-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev/summary.json).

The faster rows show the unresolved trade-off. HYBiso’s E024 median was `0.4388644169999907` seconds and W-ridge scale-only’s E029 median was `0.39935066649991313` seconds on the same fixed-input benchmark protocol, each faster than its own ViT-L control. Each nevertheless had higher raw U AbsRel than its ViT-L control, with a positive one-sided 95% lower bound. The table uses each run’s **own** controls and common mask: `dev_select`, 104 frames and 26 groups, 1,200 tokens, paired family-mean log ratio in lp with 10,000 group-bootstrap draws. The E029 contrast is descriptive.

| Faster row | U raw, point [one-sided 95% bounds] | K raw point | Kc raw point | U oracle point |
|---|---:|---:|---:|---:|
| E024 HYBiso | 15.531558726105793 [6.574576353271445, 24.907372486785528] | 24.28844872145041 | 25.361547006866614 | 23.706184877172412 |
| E029 W-ridge scale-only | 6.207758178631051 [1.3555019266974524, 11.283703350988593] | 9.580287266191949 | 9.405163089526723 | 9.21220375026256 |

[E024 comparisons](../experiments/VOD-E024_analysis/comparisons.csv) · [E029 comparisons](../experiments/VOD-E029_compose/analysis_h29/comparisons.csv)

## The outdoor regression is not driven by a single group

Retrospective sign check on existing `dev_select` common-mask rows at 1,200 tokens. For each omission, remove the same group from both arms and compare the frame-weighted mean errors on the remaining frames. These are overlapping sensitivity checks, not independent tests or new confidence bounds. On Argoverse2 (36 frames, 9 groups), both interventions increased raw U error in 8 of 9 groups. The signs below describe the family mean **after** each group omission:

| Argoverse2 comparison | U raw | K raw | Kc raw | U oracle |
|---|---|---|---|---|
| E031 small-rate tied heal, final vs start | Higher in 9/9 omissions | Mixed, higher in 2/9 | Lower in 9/9 | Mixed, higher in 7/9 |
| E029 tied dense-only heads vs frozen | Higher in 9/9 omissions | Higher in 9/9 | Higher in 9/9 | Higher in 9/9 |

The scalar-only known-focal correction can turn the E031 regression around on these frames. Under the E029 dense-only intervention, the regression survives even the oracle scalar; improving only scale cannot explain that result. Treat these as different failure modes when debugging an E030 read. They are results on the tied control, not on a healed HYB221.

On ARKitScenes (32 frames, 8 groups), frozen HYB221 and bias-only HYB221 both had higher raw U error than ViT-L after every single-group omission. HYB221 was selected on development-set oracle, K and Kc readouts outside its registered primary. This is not a confirmation result. Exact group sums and source hashes are in the [sensitivity receipt](OPENCODE_GROUP_SENSITIVITY_20261225.json).

## What this changes for E030

1. **Before training:** build and reload the factorized starting artifact. Verify shared parameter identity after reload, hash the exact backbone and non-backbone weights, count the complete model, and reproduce the frozen controls. If also using a dense view to debug training, label it separately and check numerical agreement with the factorized read.
2. **After training:** make the acceptance read and runtime benchmark on the same reloaded, size-compliant graph. Measure speed and peak memory separately from parameter count, with isolated processes and matched inputs. The teacher-harness row is a diagnostic with teacher heads; replacing them with the project’s own heads changes what must be validated.
3. **Read U by family.** E031 Argoverse2’s raw U regression reversed in Kc. [`teacher_eval`](../../../../research_reset/vodepth/teacher_eval.py#L990) changes only a scalar in Kc, keeping U’s spatial shape. This makes global scale a useful diagnostic for that regression; Kc uses recorded focal length and is not a fix for unknown-camera deployment. See the [E031 subgroup update](../CURRENT_STATE.md#update-2026-12-25-1949--0500--subgroups-for-interpreting-e030).
4. **Keep a compute alternative separate.** The W-ridge backbone has a lower recorded analytical MAC count (`278310410.6577852` per token in [E023](../experiments/VOD-E023_wridge_eval/summary.json)), but even E029’s scale-only W-ridge remained above ViT-L in raw U, K and Kc on the exposed development cohort. It is a compute comparison, not an accuracy replacement or a fresh confirmation.

## Authorized follow-up

The [frozen HYB221 factorized export check](hyb221_export_check/README.md) passed. One local rebuild reproduced the E028 backbone and a fresh process reloaded it without the teacher checkpoint, preserved sharing, and gave bit-identical probe outputs. The checked teacher-head diagnostic model has **247,439,912** parameters and fits the cap. An E030 heal or a model with replacement heads still needs its own export check.
