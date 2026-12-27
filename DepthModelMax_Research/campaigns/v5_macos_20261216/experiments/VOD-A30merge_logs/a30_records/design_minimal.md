# VOD-E030 student in heal.py: minimal-change design (`--layout X --student-spec`)

**Two findings from the campaign records decide the design.**
- **b1@u0 (heal-built T0) is not E018's T-ps+wf row.** The max |Δ raw AbsRel| is 3.6e-5. heal's whitening statistics have sha256 5914431f…, while harness's are b08548bb…, on the same 48 frame ids.
  - Cause 1: heal's own preprocessing in `whiten_stats` (L2828).
  - Cause 2: the merged-LoRA export in `export_backbone` (L1206). test_heal L2706 already documents "float32 rounding".
- **b2@u0 (layout W, B = 0) equals the E018 W-ridge row exactly.**
- **Consequence.** HYB and TB0 need harness's statistics and an unmerged tied LoRA.

## 1. CLI
`heal run --trunk-source moge-vitl --layout X --student-spec SPEC --ref ROWDIR (--match-trainable N | --adapter-rank r) --objective heads --mask-weight-max M --lr 2e-5 --updates 250 --reads 0,100,250 --harness-reads --no-probe-reads`

**SPEC**
- HYB221: `tied:$X/VOD-E018_wridge_plan:ps:mlp=$X/VOD-E024_composed_cap/composed.json:wplan=$X/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0`, with ref the E024 row.
- TB0: E028's TB0 spec, with ref the E023 TB0 row.

**Parsing.** SPEC goes through `scalefit.parse_subject` (L250). It must satisfy `needs_admission` (L289). A HYB spec also goes through `preflight_hyb` (L358), before anything is written.

**Refusals** (in `check_new_options`, L2489):
- X without moge-vitl.
- No `--ref`, or a `--ref` row without a digest (`ref_backbone_sha`, L995).
- Any non-default `--rank`, `--init`, `--whiten`, `--stats-images`, `--tie-metric`, `--ps-eps`, `--rank-map`, `--drops`, `--f8-untie` or `--width-plan`.
- Both `--adapter-rank` and `--match-trainable`.
- An N below the fixed count F.

**Records.** `X_DEFAULTS` enter `core_config` (L2132) only when set.

## 2. Frozen base: harness's construction
`load_moge_base` (L2536) keeps the teacher until the build is done. After `trunk_equality` and `keep_teacher_heads`, it calls `scalefit.build_subject` (L614 → `build_hyb` L487 / `build_spliced` L436), with heal's GuardLimits as `guard`. This is E024's sequence:
- tie statistics through the teacher encode path, on the plan's 48 frames, on the device;
- `hyb_split`, checked against moments_meta.json;
- fc2-input moments (3.76 GB float64), released after `build_tied(stats=, hyb=)`;
- `spliced_apps`, the count checks, `hyb_deviations`.

**heal's `--whiten`/`--stats-images` path is unused (no input_stats.pt).** The statistics, moments and split digests go into config and checkpoint meta. The plan dir is VOD-E018_wridge_plan (Amendment 28 §5).

**A1 (admission).** `backbone_digest(sbb)` must equal the reference digest (13b3f268…). `identity_vs_reference` (L1006) is recorded. On failure: Stop `not_admitted`, exit 3, before the head weights, the gradient check or any read.

**Rewrap** (new `x_student`):
- apps = `sbb.blocks`.
- Untied, unspliced positions get heal base's own blocks back (asserted `torch.equal`).
- Each pair's existing Parameter objects are registered, not copied, in a `HeldWeights(.w, .untied)` module, so `param_kinds` (L693) works unchanged.
- New `HybTrunk(T.Trunk).extra_adapted` holds the spliced positions. `tied_positions` (L658) returns the tied positions ∪ `extra_adapted`; nothing changes for classes without that attribute.
- Asserted: `unique_params` = 220,907,008.

## 3. Trainable set
**Rule**
- **(i) b1's rule, unchanged, on every tied application** (`set_trainable`, L727):
  - trainable: the closed-form LoRA (initialised at the PS 2r-split deltas, non-zero), private biases, norms, LayerScale;
  - frozen: every shared W_s.
- **(ii) Adapter sites** = every frozen matrix of a compressed application that has no trainable LoRA:
  - untie'd private matrices;
  - rank-0 tied matrices;
  - the spliced block's four sliced matrices.

  Each site gets a per-application LoRA of one rank r: alpha = r; A ~ U(±1/√in) from the seeded float64 CPU generator (block 0 first, then by position and `T.MATRICES` order); B = 0.
  - Block 0 uses `adapted_application` (L792), as layout W does.
  - Private matrices get `TiedLinear(sameW, bias, A, B)`.
- **(iii) `--match-trainable N`:** the largest r ≥ 0 with F + rP ≤ N, checked at r and r + 1.
- **Count check.** A new `expected_trainable_x` is asserted. `expected_trainable_spec` (L757) is left unchanged: it counts the fc1 bias as h, not κ.

**HYB221 at ViT-L.** Counts come from composed.json and the plan records (a30/counts.py, shared.py).

| group | params | status |
|---|---|---|
| closed-form tied LoRA (qkv 10,076,160; proj 753,664; fc1 6,326,272; fc2 1,116,160) | 18,272,256 | trainable |
| biases, 36 tied applications (composed fc1 bias = κ) | 147,456 | trainable |
| norm1/2; LayerScale | 73,728; 36,864 | trainable |
| block 0 biases, norms, LayerScale (F = 18,542,080) | 11,776 | trainable |
| block 0 adapters, 9,216 r | 746,496 | r = 81 |
| 32 private-matrix adapters, 106,496 r (P = 115,712) | 8,626,176 | r = 81 |
| **total** (b1 27,965,440; r = 82 → 28,030,464) | **27,914,752** | slack 50,688 |
| shared W_s (incl. composed shared fc1, 10,485,760) | 56,623,104 | frozen |
| private matrices (qkv 6.29M, proj 10.49M, fc1 18.87M, fc2 39.85M) | 75,497,472 | frozen + adapter |
| block-0 sliced matrices | 5,242,880 | frozen + adapter |
| blocks 19–23; embedding and final norm | 62,991,360; 2,010,112 | frozen |

**TB0.** F = 27,977,216 (b1 + 11,776) and P = 21,504, so `--match-trainable 27965440` refuses. Run `--adapter-rank 0` and disclose +0.04 %.

**Justification**
- **Tied matrices.** W_u = W_s + B_u A_u reaches any rank-≤ r_u change of each application.
  - W_s is the PS optimum for fixed Δ_u: ∂J/∂W_s = −2 Σ_u E_u C′_u = 0 at build. It is stationary in the construction metric.
- **Composed shared up-projection.** It stays frozen, as b1 froze every W_s. Unfreezing it would cost 10,485,760 parameters (38 % of b1's budget), all in directions shared by both applications. This is an ablation, not E030.
- **Private matrices.** Under b1's rule, 75.5M frozen parameters (34 % of the trunk) would leave 18.5M trainable.
  - Zero-B adapters add moves of rank r.
  - At u0, ∂L/∂A = BᵀG = 0, so the first updates move W_u only within A's random row space (as with b2's r88).
- **No adapter tying.** A tied adapter moves only the pair's common component, which per-application adapters already express.
- **Keep sets K and κ stay fixed.** Pruned units never revive.

## 4. u0 admission
- **A1:** as in §2.
- **A2:** new `export_backbone_x`:
  - tied TiedLinear modules unmerged (E024's forward);
  - adapters folded W + BA, except when `count_nonzero(B) == 0`, which is skipped as an identity with the bytes unchanged;
  - block 0 through `merged_application` (L1193) with the same skip;
  - CPULayerNorm becomes LayerNorm.

  At u0 the state_dict is E024's: its digest equals the reference and `read_backbone`'s student_sha256. Every read asserts 220,907,008, beside the export and W assert in `harness_read` (L3281–3285).
- **A3:** the u0 read must equal the reference row in every scored column (`scalefit.compare_rows`, L936). Otherwise Stop before update 1.

## 5. Checkpoints and --resume
- **Checkpoints.** Trainable-only checkpoints work as today. The meta adds student_spec, ref, base_sha256, adapter rank and seed; `--resume` refuses a change.
- **Base cache.** After A2, write `x_base.pt` = the u0 export state: 883.6 MB, disk-checked, in checkpoints.csv with sha256 and digest.
  - `--resume`, closure and export use a new `x_skeleton`:
    - zero-filled `tied_application`/`ComposedMLP` modules in the spec's shapes;
    - block 0 from `load_width_splice`, which reads plan files only;
    - a strict weights-only load, then digest = recorded = reference.
  - No teacher statistics pass, no 9.5 GB peak, and no dependence on MPS determinism.
- **Fallback.** If the cache is missing, rebuild; a digest that is not the recorded one is refused.

## 6. Memory (Mac)
- **Build (MPS, once):** teacher 1.3 GB + base 1.2 GB + tie statistics 1.43 GB + moments 3.76 GB + temporaries ≈ 9.5 GB RSS.
  - The build releases the moments and statistics and calls guard twice.
  - A pre-build check requires ≥ 12 GB free.
  - Never run it beside another MPS job.
- **Training:** about b1's footprint (~5 GB RSS + ~8.3 GB driver; one more block of activations). The existing guards apply.

## 7. Export
- **Harness reads** use `export_backbone_x`, the deployable form (trunk 220,907,008; total 248,061,327).
- **GPU.** `heal export --ckpt uNNNN.pt` writes the weights-only state and a record of the digests. The GPU loads it with `x_skeleton`: no statistics, no CUDA determinism needed.
- **Tied LoRA is never merged:** merging unties the pairs and grows the trunk.

## 8. Tests
New file tests/test_heal_x.py, on test_scalefit's `sw` world (`_hyb_composed` HYB_LOSSY, `_hyb_eval` rows, the real harness read):
1. Refusals happen before anything is written.
2. A1–A3 pass for HYB and TB0; a wrong reference gives `not_admitted`.
3. Kinds and counts by hand; match at r and r + 1; the draw order.
4. u0 taps equal the reference backbone bit for bit.
5. Export: count, tied LoRA kept, adapters folded, zero-skip keeps the bytes.
6. Resume uses `x_base.pt` (spy: no statistics); 2+2 == 4 updates; tampered and missing caches.
7. Heads gradients touch only the trainable set.
8. The release guards fire.

## 9. What stays bit-identical
- **F9, F8, T24, T22, D and W keep:**
  - build, kinds, counts, merged export and whitening;
  - config.json and config_sha256;
  - checkpoint meta and labels.
- **No other module changes.** heal imports scalefit lazily.
- **Tests.** The existing tests stay untouched, plus new pins on F9's `param_kinds`, `tied_positions` and `expected_trainable_spec`.
