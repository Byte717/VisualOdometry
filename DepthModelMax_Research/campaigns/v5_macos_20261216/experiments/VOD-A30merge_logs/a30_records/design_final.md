# VOD-E030: HYB221 and TB0 students in heal.py (final design)

**Verdict: Design B wins:** one assembly path (first run, resume, export, GPU), the 9.5 GB build kept out of the training process, and a trainable set that treats every matrix class b1 had as b1 did. From A: explicit `--layout X`, the refusal list, X-only config keys, TB0 sizing, test pins.

**Checked here** (a30/verify_final.py, CPU, tying's own functions; records read-only):
- **HYB221:** trunk 220,907,008; 36 tied applications; no tied matrix at rank 0; 32 private matrices (attention 16,777,216, MLP 58,720,256); shared 56,623,104; block 0 keeps 512 (VOD-E018_wridge_plan/block_keep.csv).
- **Fixed trainable F = 18,542,080.** heal's `expected_trainable_spec` gives 18,548,736 here (h, not κ, for the 14 composed fc1 biases).
- **b1 as recorded:** 'untied' 4,194,304 (proj, blocks 13–16) frozen; 27,965,440 trainable. b2: 27,771,288.
- **b1@u0 vs the E018 T0 row:** 312/312 keys match, values differ (max |Δ log_metric_scale| 1.8e-4).
- **Resume risk in A:** heal's AdamW restores state by parameter position; A's two build paths (in memory, skeleton on resume) can silently move moments between equal-shape tensors.
- `T.variant('X')` raises, so `headfit.build_heal` refuses an X run cleanly.

## 1. CLI
`heal run --trunk-source moge-vitl --layout X --student-spec SPEC --student-ref ROW (--match-trainable N | --adapter-rank r) --objective heads --mask-weight-max M --lr 2e-5 --warmup 50 --accum 4 --updates 250 --reads 0,100,250 --harness-reads --no-probe-reads --seed 0`

- **HYB221:** SPEC = Amendment 28 §5 subject 6 verbatim (plan dir VOD-E018_wridge_plan); ROW = VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev.
- **TB0:** subject 5; ROW = VOD-E023_eval/vitl-F9r101w+ps+rma7b4c1693e+wb0_dev.
- **Parsing:** `LAYOUTS` gains 'X' (`UNTIED_LAYOUTS` unchanged); `--layout X` and `--student-spec` require each other. SPEC goes through `SF.parse_subject` and must satisfy `SF.needs_admission`; HYB also passes `SF.preflight_hyb`. scalefit is imported lazily.
- **Refused before any write:**
  - a source other than moge-vitl, or `--objective taps`;
  - no `--harness-reads`, or 0 not in `--reads`;
  - a spec needing no admission;
  - a ROW without a recorded sha256 (`SF.ref_backbone_sha`);
  - any non-default `--rank`, `--init`, `--whiten`, `--stats-images`, `--tie-metric`, `--ps-eps`, `--rank-map`, `--drops`, `--f8-untie`, `--width-plan` or `--width-plan-name`;
  - both or neither of `--match-trainable` and `--adapter-rank`; r < 0;
  - N < F (F from spec files and plan records, no model).
- X keys enter `core_config` only for layout X: existing config_sha256 values are unchanged.

## 2. Frozen base: `heal materialize`, a child process run once
**Spawn.** Before `load_moge_base`, if `<exp>/base/base_u0.json` is missing, `run` spawns `python -m research_reset.vodepth.heal materialize` (same interpreter, arguments, device; log base/materialize.log). rc 0 continues; rc 3 is `Stop('not_admitted')`, exit 3; anything else fails.

**Steps:**
1. **Preconditions:** ≥ 14 GB available memory, a 0.7 GB disk check, and no other MPS job (Amendment 26 §10).
2. **Build:** `HA.load_teacher(mps)`, then `SF.build_subject(..., guard=heal GuardLimits)`, which calls `build_hyb` (TB0: `build_spliced`). This is E024's exact sequence; heal's `whiten_stats` is never called.
3. **G-A:** the built backbone_sha256 must equal `SF.ref_backbone_sha(ROW)` (13b3f268… for HYB221; scalefit's `hyb_admit` rule). `SF.identity_vs_reference` is recorded; a mismatched field is a labelled deviation, not a criterion. On failure: exit 3, no cache.
4. **Cache:** `base_u0.pt` holds the state of blocks 0–18, each storage once: HYB221 155,905,536 fp32 (0.62 GB); TB0 0.59 GB. `base_u0.json` holds:
   - names, shapes and tie groups;
   - the spec, composed, splice, statistics, moments and split digests, and ROW;
   - the file sha256, the expected full digest and the G-S fingerprint.

   Atomic writes, ledger-listed.

## 3. Assembly: one function, `x_assemble(base, cache)`, for every use
**Skeleton** (tying's own pieces, in the spec's shapes):
- per pair: `SharedWeights(w, untied)`, `tied_application`, `ComposedMLP(κ)`;
- block 0: a deepcopy of the base's block 0 with sliced fc1 and fc2;
- blocks 19–23 and the embedding: heal's base, bit-exact to the teacher (`trunk_equality`).

**Load and wrap.** Refuse a cache whose spec, ROW or digests differ from the run's, or an unequal tie group; load strictly. The result is `HybTrunk(T.Trunk)` with `adapted` = tied positions ∪ {0}. `tied_positions` gains one HybTrunk branch, checked first. `param_kinds` is unchanged: block 0's matrices sit in `SharedWeights.untied`, so their kind is 'untied'.

**Checks:**
- **G-A′** (every run and resume): `HA.backbone_digest(export_x(student))` equals the recorded digest, which equals ROW's.
- **G-S:** `export_x`'s tap outputs on trunk_equality's seeded input, vs materialize's recording.
  - Pass: max |Δ| ≤ 1e-5·max|ref|; bit-equality is recorded.
  - It catches skeleton errors the digest cannot (LoRA scale, eps).

**Then:** adapters, `apply_ln_fix` (now covering block 0), `set_trainable` (unchanged), and asserts on `expected_trainable_x` and `by_kind`.

## 4. Trainable set
**Rule:**
- **Tied applications: b1's rule unchanged.**
  - Train: the closed-form tie LoRA (non-zero PS 2r-split init), all biases (composed fc1 bias of length κ), norms, LayerScale.
  - Freeze: every shared W_s (including the composed shared fc1, 10,485,760) and the untied attention.
- **Zero-B LoRA adapters (rank r, α = r)** go on the refitted or pruned matrices:
  - the fc2 ridge targets of all 14 composed applications;
  - the untied fc1 rows in pairs 13–18 (6 applications);
  - block 0's sliced fc1 and fc2.
- **Block 0's vectors** train (11,776).
- **Module:** `AdapterLinear(T.TiedLinear)` holds the private Parameter (kind 'untied') plus `lora_A`/`lora_B` (kind 'lora'). `TRAINABLE_KINDS` is unchanged.
- **Init:** A ~ U(±1/√in), float64 CPU generator seeded by `--seed`, drawn by position, then fc1, then fc2. B = 0.
- **Sizing:** the largest r with F + r·P ≤ N.

| HYB221 (ViT-L) | params | status |
|---|---|---|
| tie LoRA (qkv 10,076,160; proj 753,664; fc1 6,326,272; fc2 1,116,160) | 18,272,256 | train |
| vectors: 36 tied apps 258,048; block 0 11,776 | 269,824 | train |
| adapters, P = 80,896/rank (fc2 53,248; fc1 24,576; block 0 3,072), r = 116 | 9,383,936 | train |
| **total trainable** | **27,926,016** | b1 −0.14 %; r = 117 → 28,006,912 |
| shared; untied attention; untied MLP; block-0 matrices | 137,363,456 | frozen |
| blocks 19–23; embedding and final norm | 65,001,472 | frozen |
| unique parameters during training | 230,290,944 | |

**Why not A's set** (r = 81 on all 32 private matrices plus block-0 attention):
- **b1's own rule:** b1 froze its untied attention (recorded above).
- **Where the error is:** untied attention is the teacher's own matrix (I3 alignment preserves the function), so its construction error is zero, and training it only compensates upstream drift. The composed MLPs carry the closed form's own error: the pruned units S_u(K), and a ridge readout fitted on the teacher stream. Only fc1 can recover pruned units; fc2 refits the readout to the student.
- **Balance:** matrix-direction trainables, attention/MLP, are b1 9.13M/18.55M, this set 10.83M/16.83M, A 13.65M/14.00M.
- A's set is a GPU ablation, not built. `--adapter-rank 0` is the descriptive b1-rule arm (18,542,080).

**TB0** uses the same rule. F = 27,977,216 > N, so `--match-trainable` refuses; run `--adapter-rank 0` (+0.04 % vs b1, disclosed), not B's rank 116 (+1.3 %). TB0 is supported, not part of E030.

## 5. u0 admission and comparability
- **u0 by construction:** B = 0 and the tie factors stay unmerged, so `export_x` is E024's state byte for byte (G-A′).
- **G-B:** heal's u0 read, taken before any optimiser step, must be identical to ROW in every scored column (`SF.compare_rows`). Otherwise `Stop('not_admitted')` before update 1. The result is persisted in admission.json. Training never starts without a pass; resume does not repeat the check.
- **G-C:** Amendment 24's control-equality gate for every comparison across identities (b1, b2, E027).
- **Matched:** lr, warm-up, accumulation, updates, reads, objective, seed; loss weights from this run's own u0 terms with E027's cap; budget −0.14 % (b2 −0.69 %).
- **Disclosure:** b1@u0 ≠ the T0 row, so cross-run contrasts use each run's change from its own u0.

## 6. Export (`export_x`, the only export for X)
- **Conversions:**
  - CPULayerNorm becomes LayerNorm.
  - Tie TiedLinear stays unmerged; merging would untie the pairs.
  - Adapters fold into their own same-shape matrix: W′ = cast(W64 + s·B64·A64). The fold is skipped while `count_nonzero(B) == 0`, which keeps the bytes and avoids −0.0 → +0.0.
  - Block 0 goes back to nn.Linear.
- **Every read:** unique parameters asserted at 220,907,008 (TB0 213,564,928) and the digest recorded. `harness_read` dispatches X to `export_x`.
- **`heal export --exp-dir E --update U`** writes this state weights-only, on demand.

## 7. Checkpoints and --resume
- **Checkpoints** hold trainable tensors only: ≈112 MB, or ≈335 MB for the latest with AdamW.
- **Meta adds:** spec, ROW, base sha256 and digest, admission status, adapter rank and sites, seed, and the sha256 of the ordered trainable-name list.
- **Resume never rebuilds:** `x_assemble`, G-A′, G-S, the name-hash check, then `load_checkpoint` and the optimiser. A missing cache is refused unless `--rebuild-base` is given; that re-materialises and must reproduce the recorded digest.

## 8. Memory and disk (34 GB Mac)
- **materialize:** E024 measured 9.52 GB process max RSS. Guards run at `build_hyb`'s two points. Never beside another MPS job.
- **Training:** b1 measured 5.3 GB RSS, 8.3 GB driver; add one block of backward activations and ≈0.15 GB adapter state (composed MLPs are narrower). Guards unchanged.
- **Disk:** ≈1.3 GB plus dumps, checked against the 25 GB footprint (Amendment 28 §9 deletions first if needed).

## 9. GPU
- `base_u0.pt` is the sha-pinned start (a CUDA rebuild would not reproduce it); `x_assemble` is device-agnostic (backend helpers, no `torch.cuda`); G-S's tolerance replaces bit checks; the LayerNorm fix is MPS-only.
- Rule plus rank scales with the budget; seeds share one base.
- **Limit:** an SPR refit of E030 needs a later reviewed headfit change (outside this scope).

## 10. Code boundary and tests
**Only heal.py changes;** no helper module.
- **Unchanged:** `TRAINABLE_KINDS`, `set_trainable`, `param_kinds`, `expected_trainable_spec`, `export_backbone`, `merged_application`, `load_moge_base`, whitening, existing `core_config`.
- **Changed:** `LAYOUTS`, `tied_positions`, `check_new_options` (an X branch; existing messages unchanged), the parser (with `materialize` and `export`), and the X dispatch in `setup`, `harness_read` and resume.

**New file tests/test_heal_x.py** (CPU; test_scalefit's `_hyb_composed`/`_hyb_eval`, test_headfit's tiny world):
1. Every refusal fires before any write.
2. materialize for HYB and TB0: G-A passes; a wrong ROW gives exit 3 and no cache.
3. The cache round-trips digest-equal; a tampered sha or an unequal tie group is refused.
4. Hand counts (κ biases), r and r + 1, F > N, draw order.
5. At u0: digest = reference; forward bit-equal; adapter A gradients 0; fold skipped.
6. After 3 updates: count unchanged, export ≈ forward, ties unmerged.
7. G-B through the real harness read; a perturbed ROW gives `not_admitted` before update 1.
8. Resume 2 + 2 == 4 with `build_hyb` patched to raise; a changed name hash is refused.
9. Heads gradients touch only the trainable set.
10. Guards fire; teacher released.
11. Pins for F9, W and D: `param_kinds`, `tied_positions`, `expected_trainable_spec`, `config_sha256`.

**Before E030:**
1. Live suite on CPU with no MPS job.
2. Re-read b1@u0 bit-identically.
3. New identity and snapshot.
4. Register E030 by its own amendment after E027 and E028; w_mask comes from E027.

**Open risk:** whether materialize reproduces E024's digest on MPS is untested (Amendment 28 §5). G-A tests it once; the cache removes it afterwards.
