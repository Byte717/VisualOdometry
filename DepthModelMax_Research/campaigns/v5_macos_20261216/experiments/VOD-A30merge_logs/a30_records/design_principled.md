# VOD-E030 design: heal.py students HYB221 and TB0 (first-principles)

Counts: `tying.spec_lora_params` / `spec_trunk_params` on the real composed.json (a30/counts.py).

## 0. Measured facts that decide the design
- **b1@u0 does not reproduce the harness T0 row.** All 312 rows differ: max |Δ raw AbsRel| 3.6e-5, |Δ log_metric_scale| 1.8e-4. Both used the same 48 frames, but heal's `--whiten` stats digest is 5914431f… and harness's is b08548bb… (E018 and E024 agree).
- **b2@u0 equals the E018 W-ridge row** (0/312 differ), and the E023 and E024 TB0 rows are identical.

So heal's export reads bit-identically on MPS; the break is heal's statistics (and possibly the fp32 tie-factor merge, heal.py:1206).

**Rule:** the HYB/TB0 base comes only from harness code via scalefit. Reads never merge tie factors.

## 1. CLI
`heal run … --student-spec <scalefit subject> --student-ref <row dir> [--hyb-adapters mlp|none] [--match-trainable N | --adapter-rank r]`
- **HYB221:** E028 subject 6 verbatim (`tied:$X/VOD-E018_wridge_plan:ps:mlp=…/VOD-E024_composed_cap/composed.json:wplan=…/VOD-E018_wridge_plan:wname=Wobs-global+ridge:wblocks=0`). Ref: `VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev`.
- **TB0:** E028 subject 5. Ref: `VOD-E023_eval/…rma7b4c1693e+wb0_dev`.
- **Parsing:** `SF.parse_subject` (scalefit.py:250) and `preflight_hyb` (:358) in `check_new_options`.
- **Refused before any write:**
  - a subject without `SF.needs_admission` (plain tied stays on b1's path);
  - any heal option the spec owns: layout/rank/init mismatch, `--whiten on`, `--stats-images`, `--tie-metric`, `--rank-map`, `--width-plan`, `--drops`;
  - trunk source ≠ moge-vitl, or `--objective taps`;
  - no `--harness-reads`, or 0 ∉ reads;
  - a ref without backbone_sha256;
  - `--match-trainable` below the fixed count, or with `none`.

## 2. Frozen base: materialize once, assemble always
**(a) `heal materialize`** is a child process that `run` spawns when `<ckpt>/base/base_u0.pt` is absent, so the build peak never shares a process with training.
- It calls `SF.build_subject` → `build_hyb` (:487); TB0 uses `build_spliced` (:436), on MPS as E024 did. This is E024's own sequence:
  - plan and splice loading, then `hyb_checks`;
  - the plan run's 48 firewalled statistics frames;
  - `hyb_split` (VOD-E018_wridge_plan, the only plan recording it: Amendment 28 §5);
  - `collect_tie_stats`, then `hyb_statistics` (14×2×4096²×8 B = 3.76 GB float64);
  - `build_tied(stats=, hyb=)`, then release;
  - `spliced_apps`, then count = 220,907,008.
- **Gate G-A (no dev data):** the backbone sha256 must equal `SF.ref_backbone_sha(ref)` (13b3f268…), and `identity_vs_reference` must be all-equal (stats b08548bb…, moments 1fa47468…). On failure: exit 3.
- It then saves the tied applications and block 0 to `base_u0.pt`:
  - a flat tensor dict, 155,905,536 fp32 values = 0.62 GB; boundary blocks and the embedding are digest-checked only;
  - `base_u0.json` alongside, with spec, per-matrix shared/untied/rank, κ, keep_sha256, splice and digests;
  - sha256 in checkpoints.csv; ledger-listed.

**(b) `run`** follows the same path on the first run and on every `--resume`:
1. `load_moge_base` (unchanged);
2. sha check, then `torch.load(weights_only=True)`;
3. `assemble_hyb`: `T.SharedWeights`, `T.tied_application` and `T.ComposedMLP` on heal's own blocks; block 0 = a deepcopy with sliced Linears; then a strict `load_state_dict`, giving a `HybTrunk`;
4. G-A again, on the digest of `export_structured`.

`whiten_stats` (heal.py:2828) is never called for this path.

## 3. Trainable set
**Notation.** y = Wx, G = ∂L/∂W. A step ΔW = BA lowers L by ⟨G, BA⟩ at first order; with A fixed the reachable descent is ‖GAᵀ‖. The best rank-r direction captures Σ_{j≤r}σ_j(G)² (concave in r) at r(o+i) parameters.

**Where the closed form left error:**
1. **Tied matrices: the PS tail.** The non-zero private factors B_uA_u lie on those residual directions. **Train them (b1).**
2. **Untied attention** (proj ×5 pairs, qkv (17,18)) is the teacher's own matrices, with zero residual. Its gradient only compensates upstream drift, like the exact boundary blocks b1 froze. **Freeze; no adapter.**
3. **Composed MLPs (fc2 untie in all 7 pairs).** Theorem 1 (tying.py docstring):
   - E‖W2_u h − Ŵ_u h_K − b̂‖² = S_u(K) + tr((Ŵ_u−W_eff)Σ_KK(·)ᵀ).
   - With fc2 untied, W_eff = Ŵ_u, so the readout is already block-optimal. fc2 alone cannot lower S_u(K) = tr(W2_P Σ_{P|K} W2_Pᵀ).
   - Only a change in h_K = GELU(W1_K x + b1_K) can lower it, i.e. fc1, with fc2 co-adapting.
   - Ŵ_u was fitted on teacher-stream moments; a student-stream refit is a real direction.
   - ⇒ **zero-init adapters on fc2 (14 apps), on untied fc1 (6 apps; a tied fc1 already has its r1 factors), and on block 0's sliced fc1/fc2 (keep 512).**
4. **Shared matrices, including W1s (10,485,760).** Their gradient is G_a+G_b. Training them in full costs more than the whole adapter budget (9,423,360). **Freeze.** A shared adapter (merges into W1s) is a GPU ablation.
5. **No adapter tying:** the MCKP untied these matrices because the pair shared no affordable low-rank structure.
6. **Deployable at zero cost.** Every trainable tensor is native to HYB221 or merges into a same-shape private matrix. The healed model keeps 248,061,327 parameters.
7. **Sizing.** `--match-trainable N` picks the largest r with fixed + r·80,896 ≤ N. With N = 27,965,440 (b1's count, which b2 also matched), **r_z = 116**; r = 117 gives 28,006,912. A ~ U(±1/√in) from float64 seeded by `--seed`; B = 0; α = r (layout W's init, heal.py:792).

| Class (ViT-L) | Where | Trainable |
|---|---|---|
| Tie factors (non-zero init) | 18 tied apps (map ranks; composed fc1 r1 101/150/206/250) | **18,272,256** |
| Vectors (biases incl. fc1 κ, norms, LS) | 18 tied apps + block 0 | **258,048 + 11,776** |
| Adapters, fc2 ridge targets d×κ | 14 apps, (5,6)–(17,18) | **116×53,248 = 6,176,768** |
| Adapters, untied fc1 rows K | 6 apps, (13,14)–(17,18) | **116×24,576 = 2,850,816** |
| Adapters, block-0 fc1/fc2 | block 0 | **116×3,072 = 356,352** |
| Frozen: shared 56,623,104; untied attention 16,777,216; untied MLP privates 58,720,256; block-0 matrices 5,242,880; B19–23 62,991,360; embed 2,010,112 | — | 0 |
| **Total** | | **27,926,016** (b1 27,965,440; b2 27,771,288) |

**Other arms:**
- **A0** (b1's rule alone, `--hyb-adapters none`): 18,530,304, descriptive.
- **All-untied adapters** (r 86): rejected (point 2).
- **TB0:** b1's set plus block 0 at `--adapter-rank 116`, 28,333,568. `--match-trainable` is refused there, because the fixed count 27,977,216 already exceeds N.

**Latent defect found.** `expected_trainable_spec` (heal.py:757) counts h, not κ, for composed fc1 biases: 18,548,736 instead of 18,530,304. A new `expected_trainable_hyb` is used, and the old function is unchanged.

## 4. u0 admission
- **Exact by construction:**
  - adapters are an `AdapterLinear(T.TiedLinear)` subclass with B = 0, so they add exact zeros;
  - `export_structured` keeps the tie factors unmerged, which is the harness row's own TiedLinear forward;
  - adapters are merged only when B ≢ 0, because −0.0+0.0 would change the digest;
  - CPULayerNorm becomes LayerNorm, and nothing is re-materialised. The u0 export is therefore byte-identical to the E024 backbone.
- **G-B:** the u0 harness read must pass `SF.compare_rows` identical against the ref in every scored column. Otherwise the run stops ('admission') before the first optimiser step. The gradient check and the u0 weight terms run first and change no parameter.
- **G-C:** Amendment 24 control gate (cross-identity with b1/E027).
- **Disclosure:** b1@u0 ≠ T0 row; compare deltas from each run's own u0.

## 5. Checkpoints and --resume
- Checkpoints: trainable tensors only (112 MB; latest.pt with AdamW 0.34 GB).
- Meta adds the base digest and file sha, adapter mode/rank/seed, the stats and moments sha, and the ref. `--resume` refuses any mismatch.
- Resume never rebuilds. It re-assembles from base_u0.pt and re-proves the digest, which avoids the 3.8 GB moments and the MPS moment-pass determinism question left open by Amendment 28 §5. An explicit `--rebuild-base` must reproduce the recorded digest.
- base_u0 is the sha-pinned GPU init (a CUDA rebuild would not reproduce it).

## 6. Memory
- **Materialize:** E024 measured 9.52 GB RSS, 3.4 GB MPS. Needs free ≥ 14 GB and no other MPS job; GuardLimits at `build_hyb`'s two guard points.
- **Training:** no moments held; about 5 GB RSS + 8.3 GB MPS, as b1 (adapters < 0.1 GB). 12 GB abort unchanged; LN fix covers tied apps and block 0.

## 7. Export
- Reads use `export_structured`. The count is asserted at every read (220,907,008; TB0 213,564,928), and the digest is recorded.
- One merge function (float64 accumulate, then cast) serves both the reads and `heal export --ckpt` (healed_uNNNN.pt/json in base format, for the GPU), so the reads score what ships.

## 8. Tests
New file tests/test_heal_hyb.py, CPU. It uses test_headfit's `hw` world and test_scalefit's `_hyb_composed` / `_hyb_eval`.
1. Refusals before any write.
2. Tiny HYB and TB0 with `--updates 0`: digest = the eval row, and the u0 read is identical (`compare_rows`). A perturbed ref → exit 3, nothing trained.
3. Save/load/assemble round trip bit-equal; tampered file refused.
4. Kinds, counts, match rule at r and r+1.
5. Zero-init: forwards are equal, adapter lora_A gradients are 0, and the merge is skipped when B ≡ 0.
6. After 3 updates: export ≈ forward; count unchanged.
7. Resume 2+2 == 4, with `build_hyb` patched to fail.
8. Guards fire; teacher released.
9. Default F9/W/D runs pinned.

## 9. Unchanged
- `TRAINABLE_KINDS`, `set_trainable`, `expected_trainable_spec`, `export_backbone`, `load_moge_base` and the whiten path;
- `param_kinds` / `tied_positions` for the existing classes (a new `HybTrunk` branch comes first);
- existing config keys and checkpoint meta;
- every module except heal.py.

Before E030:
1. the live suite (CPU);
2. a b1@u0 re-read, bit-identical;
3. a new identity and snapshot.
