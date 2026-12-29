# 03:45–23:45 | one RTX 4080, one job at a time

**Single most valuable run: `detail12` on both expanded training sets, seed 0, 8k (31 min), against its original .234.**

Keep D = `detail12` (22.94 M, 88.85 G) as our base. Restoring four blocks cut .035 raw and .029 size-fixed.
Against native M = `moge_s` (35.10 M, 351 G), D's raw gap +.007 [−.017,+.030] leaves parity unresolved;
the size-fixed gap +.016 [+.010,+.021] is real on these scenes. H foreground (<1.5 m) is .611 vs .493 scaled.
On A, D already has lower absolute log size error (.201 vs .216) but positive signed bias (+.069). Test both shape and scale.

## Checkpoint 0 — before the current queue exits

Disable the study's auto-resume now; let the five pending jobs finish. Preserve jobs/results. `queue.py` reads its list once:
stop the waiting launcher, use fresh per-stage JSON lists, unique model/data/steps/seed run IDs, and check completion after each.
Record this as a new RTX-only plan. Preserve the old study's rules and report omitted arms; its formal three-seed test
requires Mac seed 0 under the amendment. Never pair across machines or substitute an RTX audit for that result.

Freeze O = original 6,649 ARKit (A) + 2,400 Hypersim (H). Before any merge, group new H by `scene.rsplit('_',1)[0]`.
Exclude volumes seen in any old split from test eligibility. In SHA256("hold1:"+volume) order, reserve whole eligible
volumes to the cumulative count nearest 20 scenes (publish IDs/count); seal as H-test. Never train, tune or calibrate on them.
A+ = O with all 19,450 new A added; H+ = O with remaining new H added; AH = both (26,099 A; 6,780 H if 20 held).
Write `freeze.py`: verify actual visit/room counts (400/396), unique frame IDs, readable files/K, split and volume disjointness,
save sorted rows with original roots and source, hash each list. Use the machine's merged reader; if absent, pass `--manifest`
from `train.py` into `data.Stream`, replace train pools only, preserve `sharp`, include list hash in config/resume checks.
Verify O reproduces old batches. If a merge fails checks, run stage 2 while repairing; drop unverified pools and affected contrasts.

## Rules fixed before reading pending results

All jobs fresh DINOv2-S, `--steps 8000 --sources arkit,hypersim --batch 8 --micro 2 --no-bench`, explicit seed,
6 A + 2 H, AdamW 1e-5/2e-4, warmup 200 then cosine, original zoom/flip/jitter. Same stream within data/seed.
Rank unrounded U (K=None) raw AbsRel: photos → visits/scenes → equal A/H. K, NYU, iBims, DIODE and tests never choose.
Write `compare.py`: join `bench` CSVs by split/group/id, require complete, 300 finite per split, 30/5 groups, no failures.
Save size, median-scaled AbsRel, signed bias and near-H errors via `diagnose.measure`; reject silent drops. Add H boundary F1
to U scoring: valid adjacent |Δlog Z|>.1, precision/recall within 3 px both ways, pool counts per scene; rescore missing controls.
S = ≥5% lower raw and lower on both splits (D/O/0 threshold ≈.2224). G = scaled error ≤1.02× control per split and
H F1 ≥.98×. For pending diagnostics only, shape signal = ≥5% lower scaled overall, lower on both, raw within +2%.
Pass = S and G on three-seed means plus paired raw 95% CI wholly below zero. Show each seed and each split.
Bootstrap 10k times: resample paired scene IDs within each split, same draws across seeds, then average seeds; report
leave-one-H-scene-out sensitivity and seeds 1–2 separately. Intervals describe scenes; five H scenes and selection limit certainty.

## Ordered dispatch (minutes per job; reuse exact completed matches)

1. **03:45–05:18** D/AH/0 vs D/O/0, then D/A+/0 and D/H+/0 vs D/O/0 (31 each). Report interaction
   `AH − A+ − H+ + O` per split. Log A absolute size and raw on visits averaging <1 m; H scaled and near-bin error.
   CP1: among expansions meeting S+G vs O choose lowest raw X (ties prefer AH, A+, H+). Else use AH if G and neither
   split raw rises >2%; else O. This fallback selects a training pool only. More scenes also means fewer repeats per frame.
2. **By 07:04** Salvage `detail_depth_s1`, `detail12_s1`, then same pair s2, O (22+31 each pair); reuse both RTX s0.
   CP2: apply Pass to D vs eight blocks (M2). If it fails, mark depth gain unconfirmed; keep D for the direct copy test
   but require independent evidence below before scaling. No other original study jobs. No new model code in stages 1–3.
3. **By 09:02** M/X/0 (118; reuse .227 checkpoint if O), native training and native inference. Compare M/X to M/O for
   data response and D/X to M/X for parity. If D only clears the old .227, report that separately. Always retain M as control.
4. **By 12:34** CP3: screen each change separately on D, pool X, seed 0, control D/X/0, ≤212 total. Apply S+G
   to each; reuse exact repeats. Use pending O/0 scores for routing; missing/failed signals count as absent.
   - F (38): if W3 `detail12_affine` vs D shows S or shape signal, transfer unchanged via `variants_scale`; else skip.
   - P (46): if W4 `detail_patches` vs eight blocks shows either signal OR `reference_fit` beats `reference_simple`
     by S, test `DetailPatches` on D; else skip. W5 uses the same fitted readout and changes a loss bundle; it cannot isolate patches.
   - L (38): always port paused `detail_local` to D (whole/120 px, plus 40 on H; moving log-mean tiles). New M1 comparison.
   - R (40): always add .25× long-range log-ratio loss. Check whether H foreground and both scaled errors fall.
   - If W6 `detail_vitb` vs D shows S or shape signal, run `variants_scale.detail12_tokens1600` (50; fixed decoder grid)
     to test higher spatial sampling within budget; else run Q (36), scale supervision for relative error. Track signed A/H bias.
   Code: `variants_next.py` register named `P(DetailPatches,Detail12)`, `L(DetailLocal,Detail12)`, R/Q and scale builders
   in `variants.BUILD` before `train.main`; expose to `diagnose`, `check` and `cost`. For P/L/R/Q assert strict 12-block
   load, D parameter groups and identical initial predictions. For R/Q subclass D; add a zero-default auxiliary hook to
   `_MetricMixin.loss` using field/error/valid. Pass seed and microbatch offset from `train.py` to R for reproducible draws.
   R: sample up to 512 valid pairs/image ≥160 px apart, half uniform, half bottom vs top GT quartile; exclude A jump bands,
   use isolated RNG(seed,step,batch slot), average `_robust(error_i-error_j)` per image (empty=0). Q: a=spatial mean(field);
   add .25×`_masked(_robust(exp(clamp(a+(error-a).detach(),-3,3))-1),valid)`; direct gradient only through scene scale.
   Smoke-test finite backward, empty masks, R scale invariance, Q gradient and peak memory at micro 2. No inference labels.
5. **By 19:12** CP4: freeze C = lowest raw S+G screen winner below 35.1 M and 351 G (`cost.count`, ties cheaper);
   else C=D. For s1 then s2 run D/X (31), C/X if distinct (same minutes as screen, ≤50), M/X (118). Max 398.
   Apply Pass to D/X vs D/O when X differs and distinct C/X vs D/X. If C fails, revert to D; publish both vs M/X.
   CP5: beat = Pass vs M/X. For a practical raw match require the paired 95% upper bound on relative excess ≤2%
   and neither split mean >2% worse. This is a new noninferiority margin; crossing zero alone cannot establish parity.
   Recommend full-scale training on a beat or a match with G vs M. Else report the gap or uncertainty and fund only
   changes that passed their controls. If M2 failed, also require the copy verdict to hold on seeds 1–2 alone.
6. **By 21:16** If 124 min plus final reserve remain, run D/O/0 then D/Y/0 from scratch at 16k (62 each, stretch cosine;
   Y=X unless O, then AH). Compare each to its own 8k and Y vs O at 16k. If Y clears S+G vs O only at 16k, flag
   possible underexposure. If neither 16k run clears S+G vs its 8k, deprioritize more steps. If time is short skip the pair.
   CP6: if D/X at 16k clears S+G vs 8k and skipped jobs saved ≥124 min with ≥214 min left, repeat 16k D/X s1,s2
   (62 each vs matched 8k; apply Pass), else close. Longer runs cannot replace the matched 8k copy verdict.
7. **Finish by 23:45** Lock decisions, then score selected model and M/X s0 once on H-test via a manifest iterator feeding
   `bench.image_metrics`/`summarise` (U, all frames, paired volume bootstrap). Report replication or reversal without reselection.
   Planned ceiling 1,051 + 149 min for setup, scoring, failures and I/O. New times are allowances over measured D=31;
   reforecast at 200 steps. Protect 90 min for final checks; cut stage 6 then unscheduled screens from bottom before losing pairs.

**Do not resume the 48-job sweep.** Shared s1 ≈.270 is unmatched and unpromising; once/untied are costly controls. Replay
discards useful pretrained blocks; wide/narrow, rays and focal branches target a weaker explanation. Defer JEPA and 8700 controls
until supervised scaling is known. Skip pyramid (.001 worse), more ViT-B (88 M), copy redesigns and unconfirmed combinations.
