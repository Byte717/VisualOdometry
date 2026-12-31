"""VO-Depth P1f heal runner (VOD-E005): heal a relaxed-tied DINOv2-L trunk towards the frozen untied DINOv2-L with
L_heal, then read the P1d probe closure (rule 6). Never downloads anything and never calls torch.cuda.

Plan of record: reasonedIdeas/REASONED_IDEAS.md P1 table row P1f (l.4292), L_heal (l.4363-4364), rule 6 (l.4300-4303),
S0 gate (l.4440); DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-PREREG.md VOD-E005 and Amendment 2
(augmentation, warm-up). The tying maths is tying.py; probe, frame selection, folds and bootstrap are p1.py's own
functions (the VOD-E004 P1d protocol).

Student and teacher
  teacher    untied DINOv2-L, tying.variant('L'): eval mode, every parameter frozen, run under torch.no_grad.
  student    tying.TyingBuilder(base).build(variant(--layout, rank=--rank, mode=m)) over the SAME base modules, with
             m from --init: vanilla -> 'vanilla', aligned -> 'i3', aligned+split -> 'i3split'. Its untied applications
             are the teacher's own frozen modules, so the identical prefix (B0 for F9) is computed once, by the teacher,
             on the one input tensor both models see.
  trainable  per TIED application only: lora_A/lora_B of qkv, proj, fc1, fc2; the four matrix biases; norm1/norm2
             (weight, bias); LayerScale ls1/ls2 (gamma). Frozen: the shared pair matrices, every untied (boundary)
             block, patch and position embedding, CLS/mask tokens, final norm (R15 1.2 rows 2-3; S0 table l.4439).
             Count per tied application at rank r and width d (MLP 4d): 16 d r (LoRA) + 15 d (9 d biases, 4 d norm,
             2 d LayerScale). F9 at r = 64, d = 1024: 18 x (1,048,576 + 15,360) = 19,150,848 trainable parameters.

Loss for one sample (f = student, g = teacher, both after the tap normalisation N = tying.tap_norm(--tap-norm), 'ln' by
default exactly as P1c/P1d use it; tokens are (1 + N_p) x d, CLS first, patch tokens j = 1..N_p):
  term(f, g) = (1/N_p) sum_j [1 - cos(f_j, g_j)]  +  (1/N_p) sum_j ||f_j - g_j||^2 / ||g_j||^2
  L_heal     = sum_{k=1..4} term(tap_k)  +  [1 - cos(f_CLS, g_CLS) at tap 4]  +  w_pair (1/P) sum_p term(pair_p)
  tap k      student tap k (tying.default_taps / the variant's taps: applications 6, 12, 18, 24 for 24 applications)
             against the teacher's tap k (applications 6, 12, 18, 24), as in p1.compare.
  pair p     tied pair (a, b): the student's two applications run on the TEACHER's stream entering block a, against the
             teacher's own blocks a then b on that input (the teacher stream after block b when b = a + 1).
  w_pair     1, mean over the P tied pairs (--pair-weight; the plan fixes neither weight nor reduction: REG detail
             fixed here and recorded in config.json). All parts are 0 when the student equals the teacher.
  Worked example (one token, d = 2, no normalisation): f = (1, 0), g = (2, 0) -> 1 - cos = 0, ||f - g||^2/||g||^2 = 0.25.
The loss is evaluated on --loss-device (cpu by default: "losses on CPU", R15 P4); on MPS the trainable norm1/norm2 run
their autograd on the CPU in fp32 (--mps-ln-fix cpu; the S11 MPS LayerNorm weight-gradient defect, l.3821) and a
device-vs-CPU gradient check runs before the first update (gradient_check: the last tied pair plus every application
after it, so the frozen boundary blocks' backward on the device is covered too).
With the 'ln' tap norm every token has ||g_j||^2 = d (up to eps), so the per-token relative term equals p1.compare's
tensor-level rel_k and is close to 2 (1 - cos_j): L_heal is then dominated by direction; per-token magnitude is
removed by the normalisation, exactly as in the P1c/P1d reads it is meant to restore.

Data (VOD-PREREG Amendment 2): train-bucket frames only (role 'train', group_bucket(dataset, group, 'vod1') in 0-79;
groups disjoint from the probe's dev_select groups, checked), RGB only (no GT is read by the heal). Sample index
s = (update - 1) x accum + micro; the frame is position s mod N of a seeded permutation of the N frames for epoch
s div N; the augmentation draws from numpy default_rng([seed, 0xA06, s]). Both are stateless, so a resumed run sees the
same stream. Augmentation: crop of area fraction a ~ U(0.5, 1.0) of the source with the source aspect kept, at a
uniform position; resize exactly as p1.preprocess to the 1200-token grid p1 uses for that image (p1.token_grid: 30 x 40
for the 4:3 frames); horizontal flip with p = 0.5; colour jitter brightness, contrast, saturation factors ~ U(0.9, 1.1)
in that order, clamp to [0, 1]; ImageNet normalisation. With a = 1, no flip and unit factors the tensor equals
p1.preprocess bit for bit (tested). Teacher and student see the identical tensor (one tensor, one embedding).

Optimisation: AdamW (0.9, 0.999, eps 1e-8), weight decay 0, LR 2e-4 after a linear warm-up over 50 updates
(lr_u = 2e-4 min(1, u/50), u = 1, 2, ...), batch 1 x accumulation 4, up to 3,000 updates, seed 0, MPS fp32,
per-application gradient checkpointing (torch.utils.checkpoint, non-reentrant). CPU only when --device cpu is given.

Per-group learning rate (--tie-lr, default off). Why: measured on the Mac, Adam steps on LoRA factors that start at a
large closed-form tie correction move the function about 5x more than fresh zero-init LoRAs at the same lr (a tied
heal at lr 2e-5 degraded; at 4e-6 it stopped degrading), while fresh zero-B adapters, biases, norms and LayerScale want
the larger lr. With --tie-lr X (> 0) membership is decided once, on the student as built (u0, before any optimiser
step): 'tie' = both factors of every trainable LoRA pair whose lora_B has a non-zero entry, 'base' = every other
trainable parameter; an empty tie group is refused (e.g. layouts W and D). AdamW gets two groups [base, tie], each in
named_parameters order with an 'lr_mult' (1, X / lr); every group's lr is lr_u x lr_mult (same warm-up). The trainable
set is unchanged. Recorded: config.json tie_lr and tie_group (sorted tie names, their sha256, tensor and parameter
counts), summary.json and every checkpoint meta. --resume takes the membership from that record and refuses another
tie_lr or membership sha256 (and a tied / untied mix). Without --tie-lr nothing changes (one group, no new key).

Stops (VOD-PREREG E005; status in summary.json, exit code 0 complete/truncated, 3 aborted/stopped/nonfinite, 130
interrupted, 1 failed):
  projection  mean s/update over updates 1-20 x 3000 / 3600 > 5.5 h -> keep going with no recipe change; the run ends
              at the 6 h wall cap (accumulated over resumes; a reserve for the final closure read is kept) and is
              'truncated' if it ends before 3,000 updates.
  peak        MPS driver allocation > 12 GB at any sample during updates 1-10 -> abort.
  memory      system free memory < 20 % or swap growth > 768 MiB since this process started -> stop (p1.mac_memory).
  non-finite  a non-finite loss term or gradient norm -> stop before the optimiser step, recorded.
  signals     SIGTERM (and SIGINT unless ignored, e.g. under nohup) -> 'interrupted' with latest.pt saved; a signal
              that arrives during the optimiser step + update counter + log row, or during a checkpoint write and its
              checkpoints.csv row, is deferred to the end of that section (resume never repeats an update).
train_log.csv gets one fsynced row per update. Checkpoints: trainable tensors only (no frozen weight), torch.save of a
dict, loaded with weights_only=True: u0750.pt / u1500.pt / u3000.pt (and final_uNNNN.pt when truncated) hold the
trainable tensors; latest.pt also holds the AdamW state and is rewritten at milestones, every 30 minutes and at any
stop. Every write is listed in checkpoints.csv with its sha256; --resume continues from latest.pt after checking it.
Checkpoint meta records the DINOv2-L sha256 (resume and the closure subcommand refuse other weights) and the
recursive research_reset/vodepth digest (a change across --resume is recorded in summary.json).

Closure reads (HL-1 at 750 and 1,500, the rule-6 read at 3,000 or at the last update of a truncated run): the P1d probe
of p1.py on the healed trunk, with p1d's frame selection (dev_select, bucket 80-89, hashed subset 'vod1-p1d', 240 or
all), 1200 tokens, labels (patch-mean log depth, >= 1 pixel, >= 8 patches), group folds (5, salt 'vod1-probe',
stratified by family), ridge grid {1e-2..1e4} with inner group CV, G = mean per-image SI-log RMSE, and the group
bootstrap (clustered by (family, group), stratified by family, 10,000 draws, seed 20261224) via p1.probe_summary.
G(L) and G(B) come from --p1d-ref when its protocol matches this run's (BLOCKING_KEYS: tokens, tap normalisation,
lambda grid, penalty, number of folds and fold salt, label thresholds, the exact ordered image list with family, group,
fold and labelled-patch count, and the DINOv2-L digest; differing selection arguments that yield the same image list
are reported, not blocking); otherwise they are recomputed (B needs the DINOv2-B weights). closure = (G(B) - G(healed)) / (G(B) - G(L)). Tap fidelity of the healed trunk against L on the same
images (p1.compare: cos_k = mean patch-token cosine after the tap normalisation) gives the healed tap-4 cosine for the
S0 gate bar min(0.95, cos_4 - 0.01) (l.4440).

Rule 6 (verbatim, l.4300-4303): "Healing kill (the only route kill). It applies to a healed trunk that finished its
planned budget, either P1f at 3,000 updates or GPU S0. That trunk must close at least 70% of the probe gap:
(G(B) - G(healed)) / (G(B) - G(L)) >= 0.7. If it fails, try the next milder variant (T22 -> T24 -> F9) once. If all
fail, the tied route stops; report this and ask the owner about a DINOv2-B-width design. If P1f was truncated, not
authorized, or the probe is uninformative, the result is "not decided; GPU S0 and G1 decide"."

Depth-pruned layout 'D' (VOD-PREREG Amendment 6, for E007, which is registered separately): --layout D --drops k1,k2,...
  student    D_n = the untied trunk without blocks k1, k2, ... (any number of distinct blocks among B1..B{depth-2};
             B0 and the last block are always kept), nothing tied; taps at the original depth positions as the P1b /
             E006 skip variants (tying.variant('S<k1>+<k2>+...'), tying.positional_taps). The drops keep their given
             order in the label (pass the E006a greedy order to match its variant names).
  trainable  every KEPT block of B1..B{depth-2} becomes an adapted application (PrunedTrunk.adapted): a copy of the
             block (own norm1/norm2, ls1/ls2 and matrix biases, trainable) whose four Linears are tying.TiedLinear on
             the block's ORIGINAL frozen matrix (aliased, never copied or trained) plus a LoRA of rank --rank, alpha = r
             (scale 1): A ~ U(-1/sqrt(in), 1/sqrt(in)) from a CPU generator seeded by --seed (nn.Linear / LoRA default),
             B = 0, so the student starts EXACTLY at the pruned trunk (the LoRA adds exact zeros). Same per-application
             trainable kinds and count as a tied application (expected_trainable). B0, the last block, embeddings and
             the final norm are the teacher's own frozen modules.
  loss       L_heal taps + CLS exactly as above (student taps at the positional taps vs the teacher's taps 6, 12, 18,
             24). The per-pair term is not defined for D layouts (no tied pair) and is NOT replaced: the local term is
             0, logged at setup and recorded in summary.json (loss.local_term). REG choice for E007.
  checks     the device-vs-CPU gradient check runs the last adapted application and every application after it on the
             student's own stream (gradient_check_pruned). Before update 1, B = 0 makes every lora_A gradient exactly
             0 on both devices, so that check compares lora_B, biases, norms and LayerScale only (lora_A's backward
             uses the same F.linear weight-gradient kernel as lora_B's). Rule 6 judges tied trunks only: for D it is
             recorded as 'not applicable' (the E007 registration decides how the closure is used).
  Example (ViT-L, D17, r = 64): 15 adapted applications x (16 d r + 15 d) = 15 x 1,063,936 = 15,959,040 trainable.

Activation-whitened initialisation (--whiten on; tied layouts F9 / F8 / T24 / T22 only, refused for D):
  statistics C_u = E[x x^T] (uncentred, over every token, CLS included) of the input of qkv, proj, fc1 and fc2 of every
             tied block u, by tying.collect_input_stats on the untied DINOv2-L (per-image Gram on the model device,
             accumulated in fp32 on the CPU). The value for one block does not depend on which other blocks are listed.
  frames     TRAIN-role frames only: role 'train' and group_bucket(dataset, group, 'vod1') in 0-79. select_stats_frames
             refuses anything else (dev_select, final, other buckets). --stats-images N (default 48, -1 = all) frames
             split equally over the families by p1.balanced_subset with salt 'vod1-fid120' (STATS_SALT): for 48, the
             same 48 train frames E006a scores (VOD-PREREG Amendment 6, 16 per family). RGB only (load_rgb), no
             augmentation, resized and normalised by p1.preprocess to the --tokens grid. No label is read.
  build      tying.TyingBuilder(base, stats=C, max_cached=max(128, 2r)).build(variant(..., whiten=True)), exactly as
             p1c / p1d build their '+w' rows. The label gets '+w' (e.g. F9|svd64|i3split+w). Only the initialisation
             changes (shared matrices and LoRA factors from the whitened SVD; tying.py docstring "whitened"); the
             trainable set, loss, data stream and optimiser are unchanged.
  records    the statistics are saved once to <ckpt-dir>/input_stats.pt (fp32, ~80 MB per ViT-L block: 1.43 GB for the
             18 tied blocks of F9; campaign scratch, counted by the disk check), listed in checkpoints.csv (kind
             'input_stats'), and reloaded (sha256 checked) by --resume and the closure subcommand, so the rebuilt shared
             matrices are bit for bit the ones the LoRA was trained against. stats_sha256 (sha256 over block, matrix,
             shape, dtype and fp32 bytes) is in every checkpoint meta (resume and closure refuse another value) and,
             with the frame ids and their family counts, in whiten_stats.json (written at setup) and
             summary.json['whiten']; frames.csv lists the frames with role 'stats'.
  zero-shot  the --p1d-ref '+w' row is NOT used as this run's zero-shot row: p1d took its statistics from its own probe
             images (dev_select), so it is a different trunk. Use --reads 0 (below).
  --whiten off (default) builds exactly what this runner built before the option existed (pinned by a test).

Tie metric and per-matrix rank maps (ALG-2 / ALG-3 of the 2026-12-24 algorithm synthesis; tied layouts only):
  --tie-metric meanC (default) is the whitened split above. ps / psc build every tied (pair, matrix) by tying.ps_tie
             (tying.py docstring "Tie metric"): the parallel-sum metric P = C_a'(C_a' + C_b')^-1 C_b' on the train-frame
             statistics ridged by --ps-eps (C_u' = C_u + eps tr(C_u)/d I, default 1e-4), G = trunc_2r(D P^1/2) P^-1/2
             split into the two rank-r deltas as the 2r split does, and the optimal shared matrix. psc uses the
             centred Sigma_u = C_u - mu_u mu_u^T and refits each application's private bias b_u' = b_u + E_u mu_u (mean
             output preserved). Both need --whiten on and --init aligned+split (refused otherwise); psc collects the
             per-block input means with the statistics (input_stats.pt format vod-heal-stats-v2, which adds 'means'
             and token 'counts'; their digest means_sha256 is in the file meta, summary.json['whiten'] and every
             checkpoint meta). A v1 statistics file (no means) is refused for psc and still loads for meanC / ps.
             The metric changes only the initialisation: the parameter count, trainable set, loss and optimiser are
             unchanged. Label suffix '+ps@<eps>' / '+psc@<eps>' (e.g. F9|svd101|i3split+w+ps@0.0001).
  --rank-map FILE (JSON {"default_rank": int (optional), "pairs": {"a-b": {"qkv": 64, "fc2": "untie"}}, "note": str
             (optional)}): per (pair, matrix) LoRA rank 0..r* (r* = out in / (2 (out + in)): qkv 384, proj 256, fc1 /
             fc2 409 for ViT-L) or "untie" (that matrix keeps both blocks' own frozen full matrices, parameter kind
             'untied'; no LoRA; its bias stays trainable). Unlisted matrices use default_rank, which must equal --rank
             when given (else --rank is the default). The trainable count is asserted against
             expected_trainable_spec and the student's unique parameters against tying.spec_trunk_params. The label
             gets '|rm<10 hex of the canonical map digest>'; the file sha256 is in config.json (rank_map_sha256) and
             summary.json['model']['tie'].
  records    summary.json['model']['tie'] (metric, ps_eps, rank map, planned and built unique parameters, and one row
             per PS / PSc (pair, matrix): ridges, rank, J on the ridged construction statistics); config.json holds
             tie_metric / ps_eps / rank_map (+ rank_map_sha256) only when one of them differs from its default, so a
             run that uses none of them has the same config, config_sha256 and resume identity as before they existed.

Zero-shot read (0 in --reads): a closure read at update 0, after the gradient check and before any optimiser step (no
AdamW state exists yet), of the student exactly as built: label healed_u0000, milestone u0000.pt, same probe protocol
as every other read. --updates 0 runs only that read: the gradient check is skipped, rule 6 is 'not applicable' and no
S0 bar is derived from it. With --updates > 0 the update-0 read is never the final read: a run truncated before update
1 has no final read (rule 6 'not decided', no S0 bar), exactly as without the update-0 read.

Trunk source (--trunk-source; VOD-E017, VOD-PREREG Amendment 15):
  dinov2     (default) the DINOv2-L .pth (--weights-l), exactly as before the option existed.
  moge-vitl  the MoGe-2 ViT-L teacher's encoder backbone. harness.load_teacher(device) loads the teacher (sha-pinned,
             weights-only; never downloads) and harness.teacher_backbone(teacher) returns its backbone (a vendored
             DINOv2 DinoVisionTransformer); the checkpoint record (path, sha256 against the pin) is
             teacher_eval.resolve_weights('vitl', None, 'pinned'). The backbone's state dict is loaded STRICTLY into
             heal's own ViT-L module (tying.build_vit('vit_large'), hub kwargs; the architecture attributes patch size,
             width, heads, depth, registers, interpolate offset / antialias are compared first, fp32 required), and
             setup proves on a synthetic input (seeded, non-square 6 x 8 patch grid, so the position embedding is
             interpolated) that every block output and the final-norm outputs of the two modules are bit for bit equal
             on the model device (model.trunk_source.equality; a mismatch fails the run). That module is the frozen
             teacher trunk of L_heal AND the base every student is built from; the teacher model itself is released
             after setup. Identity: weights_l_sha256 (checkpoint meta, probe protocol) is the teacher checkpoint's
             sha256 and trunk_sha256 the sha256 over the mapped state (names, shapes, dtypes, bytes;
             = harness.backbone_digest of the teacher backbone). The teacher's tapped layers
             (encoder.intermediate_layers) must be the L_heal taps minus 1 ([5, 11, 17, 23] for ViT-L), else refused.
  Preprocessing. heal's own (p1.preprocess / augment) equals moge_adapter.encode_layers's lines (bilinear antialiased
             resize, align_corners False, to 14 x the token grid round(sqrt(N/a)) x round(sqrt(N a)), ImageNet mean /
             std; tested bit for bit on an image under the cap) EXCEPT that the teacher harness first caps the RGB to
             <= teacher_eval.MAX_AREA = 400,000 pixels (harness.rgb_input: interface._resize_rgb, uint8 rounding),
             which heal's DINOv2 path never does. So moge-vitl uses its own path for the teacher and the student alike
             (training stream, whitening statistics, fidelity reads): harness.rgb_input, then encode_layers's lines on
             the capped image (moge_preprocess; tested bit for bit against the backbone input encode_layers builds).
             The augmentation draws the same random numbers in the same order as the DINOv2 path (crop, flip, jitter
             on the capped image). The P1d probe G (when read) keeps the P1d protocol's own tensors. Resizing runs on
             the CPU; the harness's own reads resize on the model device (MPS rounding may differ there).
  Recorded in config.json (trunk_source, only when not the default), environment.json, every checkpoint meta
  (trunk_source, trunk_sha256: resume and closure refuse another trunk), the whitening statistics meta and
  summary.json['trunk_source'].

Layout W (--layout W --width-plan DIR [--width-plan-name NAME] [--match-trainable N]; VOD-E017 width arm):
  plan       a harness plan run (summary result.phase 'harness-plan': the teacher identity must be this run's teacher,
             'sha256:<checkpoint sha256>' or 'injected:<trunk_sha256>'; needs --trunk-source moge-vitl) or a
             widthprune plan run (DINOv2-L; its environment.json weights sha256 must equal --weights-l; needs
             --trunk-source dinov2), read by widthprune.load_plan_run (plan.npz sha256 against the run's summary, every
             plan digest recomputed, shapes against the base). NAME defaults to the run's selected plan. Ridge plans
             (+ridge / +ridgeu) take their compensated fc2 arrays from widthprune.plan_comp (scratch file sha256 and
             content digest checked); +bc plans the compensated fc2 bias; for a harness plan the built fc2 biases (any
             kind) must equal plan.npz fc2_bias bit for bit. MLP width only (head-pruned plans are refused).
  student    every block k becomes an adapted application: widthprune.pruned_block (fc1 rows / fc2 columns of the kept
             units physically sliced; compensated fc2 as the plan says; the block itself when nothing is pruned) whose
             four Linears are tying.TiedLinear on the sliced (or original, aliased) frozen matrices plus a LoRA of
             rank r
             initialised as layout D's (A ~ U(-1/sqrt(in), 1/sqrt(in)) from a float64 CPU generator seeded by --seed,
             B = 0, alpha = r), with private trainable matrix biases, norm1/norm2 and LayerScale. So the student starts
             EXACTLY at the width-pruned trunk. Embedding and final norm are the teacher's own frozen modules.
  trainable  per block k with h_k kept units: LoRA r (8d + 2 h_k) + biases (5d + h_k) + norms 4d + LayerScale 2d, i.e.
             expected_trainable(d, h_k, r, 1) summed over the 24 blocks (width_trainable; asserted against the build).
             Unique parameters (asserted): widthprune.predicted_trunk(plan) + the LoRA factors; the merged (deployable)
             backbone has exactly predicted_trunk parameters (asserted on every harness export).
  --match-trainable N: r = the largest rank >= 1 with width_trainable(r) <= N (replaces --rank; recorded in
             summary.json model.width.match_trainable with the counts at r and r + 1; summary.json 'rank' is then r and
             'rank_argument' the --rank value it replaced). Worked example (ViT-L, uniform
             keep 2,401, N = 30,062,592 = F9 r101: 18 x (16 x 1024 x 101 + 15 x 1024)): width_trainable(r) =
             311,856 r + 327,960, so r = 95 (29,954,280 trainable; r = 96 gives 30,266,136 > N).
  loss       taps + CLS as for layout D (taps 6, 12, 18, 24 = the teacher's); no pair term (local term 0). The gradient
             check is layout D's (last adapted application). Rule 6 is not applicable (W_RULE6).
  label      'W|<plan name>|<10 hex of the plan digest>|r<rank>'; checkpoint meta width_plan_digest (resume / closure
             refuse another plan); config.json width_plan, width_plan_name, match_trainable and width_plan_sha256 (the
             plan.npz sha256) when given; summary.json model.width (plan record, checks, counts).

Teacher-harness reads (--harness-reads; needs --trunk-source moge-vitl; VOD-E017 registered reads):
  At every read point (the --reads schedule, 0 included, and the final read), after the closure / fidelity read: the
  student is exported as a DINOv2-style backbone (export_backbone: a copy of the base module whose blocks are the
  student's applications with every LoRA merged, W' = W_s + (alpha/r) B A in the model dtype, into plain nn.Linear;
  unadapted applications are the base's own blocks; get_intermediate_layers has the teacher's semantics because the
  student's applications and taps equal the teacher's (layouts with fewer applications or other taps are refused)), the
  teacher is (re)loaded by harness.load_teacher, and harness.read_backbone(backbone, teacher=..., label=
  '<exp name>@u<update:04d>', out_dir=<exp-dir>/harness_reads, manifest=--manifest, device, tokens=--tokens, identity=
  {checkpoint path and sha256, spec, trunk and teacher weights digests, code digest, plan / statistics digests}) is
  called; once per run (at the first read) harness.controls(teacher, out_dir, manifest, device, tokens) runs first
  (rows controls:vitl and controls:vitb). Both calls also pass dump_root=<teacher_eval DUMP_ROOT>/heal/<exp name>
  (a harness row option): teacher_eval names a row's dump folder '<out_dir name>__<row folder>', which would be
  'harness_reads__L1200_dev' for the controls of every heal run (the second arm's controls would then refuse the
  first arm's non-empty dump folder). Each result is a row of harness_reads.csv (update, label, row_dir, n_ok,
  seconds, status, ckpt_sha256, error, time); a read already complete for the same label and checkpoint sha256 is not
  repeated on --resume (the harness itself also skips or resumes a row folder of the same row identity). Status
  'complete' continues; 'interrupted' (or KeyboardInterrupt) interrupts the run (130); a memory or disk stop
  (p1.GuardError) stops it ('stopped'); anything else (or an exception) fails it (exit 1); the read is then not marked
  done, so --resume repeats it from the milestone checkpoint (same weights, same merged export). The teacher, the
  export and every forward
  hook the read left on the export's modules are released after each read. With an untouched student (keep = all,
  B = 0) the export reproduces the teacher backbone's outputs bit for bit (tested).
--no-probe-reads: every read skips the P1d probe G and its references; the tap-fidelity rows on the probe images are
  still written (closure.csv rows with G / closure empty); rule 6 is 'not applicable' (Amendment 15: not read for E017).
New options are recorded in config.json only when they differ from their defaults (NEW_DEFAULTS), so a run without
them keeps its config, config_sha256 and resume identity.

Objective (--objective; VOD-E022b, VOD-PREREG Amendment 21):
  taps       (default) L_heal above, exactly as before the option existed (pinned by the tests).
  heads      output-level distillation through the FROZEN MoGe-2 neck and heads (needs --trunk-source moge-vitl and a
             student with the teacher's applications and taps, as --harness-reads does; D and T22 are refused). At
             setup the teacher's modules outside the backbone (encoder.output_projections, neck, points / normal / mask
             heads, scale head: headfit.Heads, a deep copy checked equal to the teacher's parameters by
             headfit.check_heads, 26,532,904 parameters for ViT-L, remap_output 'exp' required) are kept on the model
             device in eval mode with requires_grad False; nothing of them is trained and no optimiser sees them.
             Per micro-sample (the SAME augmented input tensor x the tap loss sees; TrainStream is unchanged):
               teacher  raw outputs of the unpruned teacher trunk (the frozen untied trunk of L_heal) + the frozen
                        neck / heads, under no_grad;
               student  raw outputs of the student trunk as built (LoRA / tying / width, per-application gradient
                        checkpointing as for taps) -> the SAME frozen neck / heads; the gradient flows through them
                        into the student's trainable set only.
             What the neck receives is exactly what MoGe-2's DINOv2Encoder hands it (heads_inputs): the trunk stream at
             the tapped applications (= get_intermediate_layers(n = intermediate_layers) blocks), the frozen final norm
             (norm=True), class token = token 0 of the LAST tap (scale head), patch tokens = tokens 1 + registers.., as
             (B, d, bh, bw) with (bh, bw) the token grid of x (encode_layers: permute(0, 2, 1).unflatten(2, grid)).
             Then headfit.head_forward (output projections summed, uv planes, neck, heads, scale head) at the heads'
             native grid, before the resize and the remap. The uv aspect is the sample's crop (w / h, the image MoGe
             sees; with no augmentation the capped frame, i.e. encode_layers's image_hw). Tested: a keep-all, LoRA B = 0
             student gives student raw outputs == teacher raw outputs bit for bit on the CPU, loss exactly 0 and every
             gradient exactly 0; the teacher's raw outputs equal headfit's targets pipeline (encode_layers +
             head_forward) on the same frame bit for bit.
  loss       headfit.frame_losses / headfit.weighted (VOD-E021, Amendment 20 section 1; headfit.LOSS_VERSION): points L1
             on the raw (x/z, y/z, log z), mask Bernoulli KL(p_T || p_S), scale L1 on log metric scale, normal 1 - cos;
             no loss code here. Evaluated on --loss-device (cpu by default, as the tap loss). An update's loss is the
             mean over its --accum micro-samples (as for taps).
  weights    the Amendment 20 rule (headfit.weights_rule, mode 'auto', R = 100) on THIS run's u0 first-batch terms: the
             mean per-term loss over the samples of update 1 (s = 0..accum-1, same stream) with the student as built
             and the teacher heads, under no_grad, computed once before the gradient check and any optimiser step.
             Written to <exp-dir>/weights.json (terms, weights, rule, reference samples / frames, loss version, config
             sha256); its sha256 is in every checkpoint meta, the harness read identity and summary.json['loss'].
             --resume restores it (never recomputes), checks it against the rule, the loss version and the config,
             and refuses a checkpoint written with another weights file.
  --mask-weight-max M (VOD-PREREG Amendment 26 section 5 / VOD-E027; needs --objective heads, refused otherwise; M
             finite and > 0; default none = the rule above, bit for bit): after the rule, w_mask = min(w_mask, M)
             (headfit.weights_rule(terms_u0, 'auto', mask_max=M)); weights.json then holds mask_weight_max and the rule
             text extended by the cap. Only when given: config.json holds mask_weight_max (A26_DEFAULTS, so a run
             without it keeps its config, config_sha256 and resume identity), summary.json['loss'] holds it, and
             config.json['registered'] names Amendment 26. --resume refuses another value (config.json) and re-checks
             weights.json with its recorded cap (headfit.weights_rule(terms_u0, 'auto', mask_max=<recorded>)), which
             must also be this run's value.
  --head-checkpoint off (default) | on: activation checkpointing of the neck and the conv heads in the student path
             (headfit's; memory only, gradients bit-identical on CPU, tested). Needs --objective heads.
  memory     estimate printed at setup (heads_memory_estimate; ViT-L, 1,200 tokens, MPS): the E017 tied arm's measured
             MPS driver peak 5.87 GB (tap loss) + heads activations saved for backward ~2.0 GB per micro-sample (off;
             ~0.7 GB on; VOD-E021 build / review: 1.92-2.0 GB measured on the real config, scaled) + frozen heads
             0.11 GB + the no-grad teacher heads forward ~0.3 GB transient: ~8.3 GB (off) / ~7.0 GB (on), up to ~1.5 x
             the added part as driver heap, under the 12 GB early abort. Not measured: replace by the smoke run.
  check      the device-vs-CPU gradient check also runs the heads path (gradient_check_heads): the last tied pair's
             first application (W / D: the last adapted one) and every application after it up to the last tap, the
             final norm, the frozen neck / heads and the weighted heads loss against the teacher's raw outputs; the
             earlier taps are the student's own (no-grad) stream; per-kind relative L2 <= tol. The tap check runs too.
  logging    train_log.csv holds points / mask / scale / normal (unweighted means over the update's micro-samples) and
             loss (the weighted total) in place of tap1..pair_max; every other column, the fidelity reads and
             --harness-reads are unchanged. A milestone checks that the frozen heads are bit-identical to setup's
             (digest) and hold no gradient.
  Everything else (trainable classes and counts, LoRA, whitening / PS init, rank maps, W layout, --match-trainable,
  data stream, augmentation, optimiser, schedule, checkpoints, resume, reads) is unchanged. objective and
  head_checkpoint are in config.json only when they differ from the defaults (E022_DEFAULTS), so a default run keeps
  its config identity; --resume refuses any change of either.

Layout X (VOD-E030 design, a30/design_final.md; its own amendment registers a run): the admitted HYB221 / TB0 student
  student    --student-spec SPEC (scalefit grammar; must need admission: HYB tied:<plan>:ps:mlp=<composed.json>[:wplan=
             <dir>:wname=<name>:wblocks=<b>] or width-spliced TB0 tied:<plan>:ps:map=<rank map>:wplan=...:wblocks=...)
             and --student-ref ROW (its harness eval row). Needs --trunk-source moge-vitl, --objective heads,
             --harness-reads and 0 in --reads; refuses every option the spec fixes (X_FIXED) and takes exactly one of
             --adapter-rank r / --match-trainable N. Refusals come before anything is written (check_x_args in main).
  base       `heal materialize` (a child process spawned once, before the parent loads any model; log and record in
             <exp>/base/): harness.load_teacher, scalefit.resolve_subject / build_subject (VOD-E024's sequence, heal's
             memory guard at build_hyb's two points; preconditions: >= X_MIN_AVAIL_GB available memory, the disk check,
             no other MPS job). G-A: the built backbone sha256 must equal the ROW's (else exit 3, not_admitted, nothing
             cached). Cache: <ckpt-dir>/base_u0.pt (the tied applications' and spliced blocks' state, each storage once,
             + the G-S fingerprint) and <exp>/base/base_u0.json (structure, tie groups, digests, file sha256);
             checkpoints.csv kind 'base_u0'. A recorded base is reused; a missing cache is refused unless --rebuild-base
             (which must reproduce the recorded digests).
  assembly   x_assemble, the only path (run, resume, export): tying's own pieces (SharedWeights, tied_application,
             ComposedMLP) in the recorded shapes over heal's base, a strict load, the tie groups checked; HybTrunk
             (adapted = tied applications + spliced blocks). G-A': harness.backbone_digest(export_x(student)) = the
             recorded = the ROW's sha256 (every run and resume, and again with the adapters); G-S: export_x's
             fingerprint outputs vs materialize's, max |diff| <= X_GS_TOL x max |recorded| (bit-equality recorded).
  trainable  b1's rule on the tied applications (tie LoRA, all biases incl. a composed fc1 bias of length kappa, norms,
             LayerScale; shared and untied matrices frozen) + the spliced blocks' vectors = F (x_counts; ViT-L HYB221
             18,542,080), + zero-B LoRA adapters (AdapterLinear, rank r, alpha r) on the private fc1 / fc2 of composed
             MLPs (HYB221: the 14 composed fc2 ridge targets, the 6 untied fc1 of pairs 13-18; a rank-map 'untie' of a
             non-composed pair is the teacher's own matrix: frozen, no adapter) and the spliced blocks' fc1 / fc2: P =
             80,896 per rank; A ~ U(-1/sqrt(in), 1/sqrt(in)) float64 CPU generator (--seed) by
             position then fc1, fc2; B = 0. --match-trainable N: the largest r with F + r P <= N (N < F refused; TB0:
             F 27,977,216 > b1's 27,965,440, so --adapter-rank 0). Asserted: total, LoRA and vector counts.
  admission  G-B: the u0 harness read (before update 1) must equal ROW in every scored column (scalefit.compare_rows),
             else Stop('not_admitted') (exit 3); <exp>/admission.json; a recorded pass is reused, never repeated.
  export     export_x (every harness read; `heal export --exp-dir E --update U`): tie factors unmerged, adapters folded
             W' = cast(W64 + s B64 A64) while B != 0, spliced blocks nn.Linear, CPULayerNorm -> LayerNorm; the count
             asserted at every read. Checkpoints add the X meta (spec, ROW, base sha256 / digest, adapter rank and
             sites, seed, sha256 of the ORDERED trainable names: AdamW restores by position), checked on --resume
             before the optimiser state is loaded. Every other layout is unchanged (X keys only in X configs).

CLI (repository root, shared env active):
  python -m research_reset.vodepth.heal run --exp-dir DIR --manifest M [--layout F9] [--rank 64] \
      [--init aligned+split] [--updates 3000] [--max-hours 6] [--p1d-ref DIR] [--device mps] [--resume] \
      [--whiten on [--stats-images 48] [--tie-metric meanC|ps|psc [--ps-eps 1e-4]]] [--rank-map FILE.json] \
      [--reads 0,750,1500,3000]
  python -m research_reset.vodepth.heal run --exp-dir DIR --manifest M --layout D --drops K1,K2,...,K7 --rank 64 ...
      (K1..K7 = the first 7 entries of the E006a summary.json result.order, in that order: train-frame selection.
      Never an order read from dev_select data such as the E004 P1b skip ranking; Amendment 6)
  python -m research_reset.vodepth.heal run --exp-dir DIR --manifest M --trunk-source moge-vitl --layout W \
      --width-plan PLAN_DIR --match-trainable 30062592 --updates 250 --reads 0,100,250 --harness-reads --no-probe-reads
  python -m research_reset.vodepth.heal run ... --trunk-source moge-vitl ... --objective heads [--head-checkpoint on]
      [--mask-weight-max 1]
  python -m research_reset.vodepth.heal run ... --trunk-source moge-vitl --layout X --student-spec SPEC --student-ref ROW \
      (--match-trainable N | --adapter-rank r) --objective heads --harness-reads --reads 0,100,250 [--rebuild-base]
  python -m research_reset.vodepth.heal export --exp-dir DIR --update U [--device mps]
  python -m research_reset.vodepth.heal closure --exp-dir DIR --ckpt PATH [--p1d-ref DIR] [--device mps]
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import gc
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.data.interface import group_bucket, group_kfold  # noqa: E402
from depthModelMax.v5 import backend  # noqa: E402

USE_ASSETS = True                       # assets.setup() + its environment(); tests switch the setup() call off
SCRATCH = REPO / 'DepthModelMax_Research' / '.scratch' / 'v5_macos_20261216'
CKPT_ROOT = SCRATCH / 'vod' / 'checkpoints' / 'heal'
INIT_MODES = {'vanilla': 'vanilla', 'aligned': 'i3', 'aligned+split': 'i3split'}
LAYOUTS = ('F9', 'F8', 'T24', 'T22', 'D', 'W', 'X')     # 'D': depth-pruned, 'W': width-sliced; nothing tied; 'X':
#                                                         an admitted HYB / TB0 student (module docstring "Layout X")
UNTIED_LAYOUTS = ('D', 'W')                     # LoRA-adapted copies of kept blocks (PrunedTrunk), no tied pair
TRUNK_SOURCES = ('dinov2', 'moge-vitl')         # module docstring "Trunk source"
MOGE_MODEL = 'vitl'                             # teacher_eval.MODELS key of the MoGe-2 ViT-L teacher
MOGE_WEIGHTS_KEY = 'moge2_vitl'                 # environment.json weights key of the teacher checkpoint
MOGE_MEAN = (0.485, 0.456, 0.406)               # DINOv2Encoder image_mean / image_std (checked on the loaded encoder)
MOGE_STD = (0.229, 0.224, 0.225)
MOGE_PREPROCESS = ('moge-vitl: heal.load_rgb (RGB only) capped to <= teacher_eval.MAX_AREA pixels by harness.rgb_input '
                   '(the teacher harness input), then moge_adapter.encode_layers\'s lines: grid moge_adapter.token_grid'
                   '(tokens, h, w), bilinear antialiased resize (align_corners False) to 14 x grid, (x - mean) / std; '
                   'CPU; training augmentation crops / flips / jitters the capped image')
TRUNK_CONFIG_KEYS = ('patch_size', 'embed_dim', 'num_heads', 'n_blocks', 'num_register_tokens', 'interpolate_offset',
                     'interpolate_antialias', 'chunked_blocks', 'onnx_compatible_mode')
TRUNK_CHECK_GRID = (6, 8)                       # patch grid of the mapping self-check (non-square: pos-embed interp)
# options added for VOD-E017: recorded in config.json only when they differ from these values, so a run without them
# keeps its config, config_sha256 and resume identity (module docstring)
NEW_DEFAULTS = dict(trunk_source='dinov2', width_plan=None, width_plan_name=None, match_trainable=None,
                    harness_reads=False, no_probe_reads=False)
# options added for VOD-E022b (module docstring "Objective"): same convention as NEW_DEFAULTS
E022_DEFAULTS = dict(objective='taps', head_checkpoint='off')
# options added for VOD-PREREG Amendment 26 section 5 (VOD-E027; module docstring "--mask-weight-max"): same convention
A26_DEFAULTS = dict(mask_weight_max=None)
OBJECTIVES = ('taps', 'heads')
HEAD_CHECKPOINT_MODES = ('off', 'on')
HEAD_TERMS = ('points', 'mask', 'scale', 'normal')     # == headfit.LOSS_TERMS (asserted at setup; names only)
HEAD_WEIGHTS_FILE = 'weights.json'
HEAD_WEIGHT_MODE = 'auto'                               # the Amendment 20 rule (headfit.weights_rule)
HEADS_LOCAL_TERM = ('none: --objective heads distils the raw outputs of the frozen MoGe-2 neck / heads (VOD-PREREG '
                    'Amendment 21 / E022b); no tap, CLS or pair term')
HEADS_TARGET = ('raw outputs (points (x/z, y/z, log z), mask logits, normal, log scale; native head grid) of the '
                'unpruned teacher trunk + frozen teacher neck / heads on the same augmented input tensor, no_grad')
# Memory estimate for --objective heads (ViT-L, 1,200 tokens, MPS fp32; not measured: the smoke run replaces it)
HEADS_MEM = dict(
    e017_tied_driver_gb=5.87,           # VOD-E017_heal_tied summary.json memory_max.mps_driver = 5,869,518,848 B
    heads_activations_gb={'off': 2.0, 'on': 0.7},   # headfit / track HF: saved-for-backward per frame (1.92 measured)
    heads_weights_gb=0.106,             # 26,532,904 fp32 parameters, frozen (no gradient, no AdamW state)
    teacher_heads_forward_gb=0.3,       # no-grad target forward, transient (largest neck level at 16 x the grid)
    driver_heap_factor=1.5)             # MPS driver vs current allocation on the added part (upper reading)
W_LOCAL_TERM = ('none: layout W (width-sliced, nothing tied) has no tied pair; local term = 0, L_heal = taps + CLS '
                '(VOD-PREREG Amendment 15 / E017)')
W_RULE6 = ('not applicable: rule 6 judges tied trunks; a width-sliced W student is read through the teacher harness '
           '(VOD-PREREG Amendment 15 / E017)')
NO_PROBE_RULE6 = ('not applicable: --no-probe-reads (no P1d probe G; VOD-PREREG Amendment 15: rule 6 is not read for '
                  'E017, the probe was declared too lenient for route ranking)')
HARNESS_DIR = 'harness_reads'
HARNESS_CSV = 'harness_reads.csv'
HARNESS_FIELDS = ['update', 'label', 'row_dir', 'n_ok', 'seconds', 'status', 'ckpt_sha256', 'error', 'time']
HARNESS_OK = ('complete',)
HARNESS_STOPS = ('stopped_memory', 'stopped_disk', 'stopped', 'aborted')
D_LOCAL_TERM = ('none: the per-pair term is not defined for a depth-pruned D layout (no tied pair); local term = 0, '
                'L_heal = taps + CLS (VOD-PREREG Amendment 6 / E007)')
D_RULE6 = ('not applicable: rule 6 judges tied trunks (T22 -> T24 -> F9); a depth-pruned D layout is read as its own '
           'registration (E007, VOD-PREREG Amendment 6 "Use") decides')
ZERO_SHOT_RULE6 = ('not applicable: --updates 0 reads the student as built (zero-shot); rule 6 judges a healed trunk '
                   'that finished its planned budget')
WHITEN_MODES = ('off', 'on')
STATS_SALT = P.FID_SALT                 # 'vod1-fid120': with 48 frames, the E006a train frames (Amendment 6)
STATS_FILE = 'input_stats.pt'
STATS_FORMAT = 'vod-heal-stats-v1'
STATS_FORMAT_V2 = 'vod-heal-stats-v2'   # v1 + per-block input means ('means') and token counts ('counts'), for psc
STATS_DEFAULT_IMAGES = 48
# options added after the whiten options: recorded in config.json only when one of them differs from its default, so a
# run without them keeps its config, config_sha256 and resume identity (module docstring "Tie metric")
TIE_DEFAULTS = dict(tie_metric='meanC', ps_eps=T.PS_EPS, rank_map=None)
# options added after runs were already recorded: a config.json without them was written with these values (resume)
RESUME_DEFAULTS = dict(whiten='off', stats_images=STATS_DEFAULT_IMAGES)
# layout X (VOD-E030; module docstring "Layout X"): its options, recorded in config.json only when they differ from
# these values (a run of any other layout keeps its config, config_sha256 and resume identity) ...
X_DEFAULTS = dict(student_spec=None, student_ref=None, adapter_rank=None)
# ... and the options whose construction the student spec fixes: refused for X unless they keep these defaults
X_FIXED = dict(rank='64', init='aligned+split', whiten='off', stats_images=STATS_DEFAULT_IMAGES, tie_metric='meanC',
               ps_eps=T.PS_EPS, rank_map=None, drops=None, f8_untie=None, width_plan=None, width_plan_name=None)
X_BASE_DIR = 'base'                     # <exp>/base/: base_u0.json, materialize.json, materialize.log
X_BASE_JSON = 'base_u0.json'
X_BASE_FILE = 'base_u0.pt'              # <ckpt-dir>/base_u0.pt (campaign scratch; checkpoints.csv kind 'base_u0')
X_BASE_FORMAT = 'vod-heal-x-base-v1'
X_EXPORT_FORMAT = 'vod-heal-x-export-v1'
X_ADMISSION_FILE = 'admission.json'
X_MIN_AVAIL_GB = 14.0                   # materialize precondition: available memory (E024 measured 9.52 GB max RSS)
X_CACHE_DISK_BYTES = 700_000_000        # materialize disk check (ViT-L HYB221 base_u0.pt 0.62 GB + its G-S outputs)
X_GS_TOL = 1e-5                         # G-S: max |export - recorded| <= X_GS_TOL x max |recorded|
X_CHILD_EXIT = dict(complete=0, not_admitted=3, stopped=4, interrupted=130, failed=1)
# --tie-lr (module docstring "Per-group learning rate"): recorded in config.json only when given, so a run without it
# keeps its config, config_sha256 and resume identity
TIE_LR_DEFAULTS = dict(tie_lr=None)
TRAIN_BUCKETS = (0, 79)                 # R15 P0.4 / VOD-PREREG §5 train buckets (salt 'vod1')
TRAINABLE_KINDS = ('lora', 'bias', 'norm', 'layerscale')
RULE6_BAR = 0.7
S0_BAR_CAP = 0.95                       # l.4440: tap-4 cosine >= min(0.95, healed value - 0.01)
NEXT_MILDER = {'T22': 'T24', 'T24': 'F9', 'F9': 'F8'}   # rule 6 order; F9 -> F8 is the REG step (VOD-PREREG E005)
GRAD_CHECK_TOL = 1e-2                   # one-pair MPS vs CPU gradient check: relative L2 error per parameter kind
RULE6_TEXT = ('Healing kill (the only route kill). It applies to a healed trunk that finished its planned budget, '
              'either P1f at 3,000 updates or GPU S0. That trunk must close at least 70% of the probe gap: '
              '(G(B) - G(healed)) / (G(B) - G(L)) >= 0.7. If it fails, try the next milder variant (T22 -> T24 -> F9) '
              'once. If all fail, the tied route stops; report this and ask the owner about a DINOv2-B-width design. '
              'If P1f was truncated, not authorized, or the probe is uninformative, the result is "not decided; GPU S0 '
              'and G1 decide".')
NOT_DECIDED = 'not decided; GPU S0 and G1 decide'
EXIT = {'complete': 0, 'truncated': 0, 'aborted': 3, 'stopped': 3, 'nonfinite': 3, 'interrupted': 130, 'failed': 1,
        'not_admitted': 3}              # layout X: G-A (materialize) or G-B (the u0 read) failed (module docstring)
LOG_FIELDS = ['update', 'samples', 'frames', 'loss', 'tap1', 'tap2', 'tap3', 'tap4', 'cos1', 'cos2', 'cos3', 'cos4',
              'rel1', 'rel2', 'rel3', 'rel4', 'cls', 'pair', 'pair_max', 'lr', 'grad_norm', 's_update', 'elapsed_s',
              'mps_current_bytes', 'mps_driver_bytes', 'mps_driver_max_bytes', 'rss_max_bytes', 'phys_footprint_bytes',
              'free_pct', 'swap_used_mib', 'swap_growth_mib']
# --objective heads: the heads loss terms in place of the tap terms (tap1 .. pair_max); every other column unchanged
HEADS_LOG_FIELDS = LOG_FIELDS[:4] + list(HEAD_TERMS) + LOG_FIELDS[LOG_FIELDS.index('lr'):]
PROBE_FIELDS = ['config', 'update', 'image', 'dataset', 'group', 'fold', 'lambda', 'g', 'n_patches', 'label_pixels',
                'source']
FID_FIELDS = ['config', 'update', 'image', 'dataset', 'group'] + [f'{m}{k}' for m in ('rel', 'cos', 'cls')
                                                                   for k in range(1, 5)] + ['rel_mean']
CKPT_FIELDS = ['time', 'kind', 'update', 'path', 'bytes', 'sha256', 'with_optimizer', 'elapsed_s']
CLOSURE_FIELDS = ['config', 'update', 'final', 'truncated', 'source', 'n_images', 'G', 'G_ci', 'G_L', 'G_B', 'gap',
                  'gap_ci', 'informative', 'closure', 'closure_ci', 'diff_vs_L', 'diff_vs_L_ci', 'cos1', 'cos2',
                  'cos3', 'cos4', 'rel1', 'rel2', 'rel3', 'rel4', 'cls4', 'ckpt', 'ckpt_sha256', 'seconds', 'time']


class Stop(Exception):
    """A registered stop: kind in {'aborted', 'stopped', 'nonfinite'}."""

    def __init__(self, kind: str, message: str, record: Optional[dict] = None):
        super().__init__(message)
        self.kind, self.record = kind, record or {}


def _now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def sha256_file(path: Path) -> str:
    return T.sha256_file(path)


# --------------------------------------------------------------------------------------------------------------------
# Student, teacher, trainable set
# --------------------------------------------------------------------------------------------------------------------
def make_spec(layout: str, depth: int, rank, init: str, drops: Optional[Sequence[int]] = None,
              f8_untie: Optional[Tuple[int, int]] = None, whiten: bool = False, tie_metric: str = 'meanC',
              ps_eps: float = T.PS_EPS, rank_map=()) -> T.TieSpec:
    """whiten: the activation-whitened initialisation (TieSpec.whiten, label '+w'); the builder then needs input
    statistics of every tied block (Healer.whiten_stats). tie_metric / ps_eps / rank_map: TieSpec fields (module
    docstring "Tie metric and per-matrix rank maps")."""
    if init not in INIT_MODES:
        raise ValueError(f'--init {init!r} not in {sorted(INIT_MODES)}')
    name = {'T24': f'T{depth}', 'T22': f'T{depth - 2}'}.get(layout, layout)
    spec = T.variant(name, depth, drops=drops or (), f8_untie=f8_untie, rank=rank, mode=INIT_MODES[init],
                     whiten=bool(whiten), tie_metric=tie_metric, ps_eps=ps_eps, rank_map=rank_map)
    if not spec.pairs:
        raise ValueError(f'layout {layout} has no tied pair: nothing to heal')
    return spec


def tied_blocks(spec: T.TieSpec) -> List[int]:
    """Original block indices of every tied application (the blocks whose input statistics whitening needs)."""
    return sorted({int(k) for p in spec.pairs for k in p})


def select_stats_frames(frames: Sequence[P.Frame], n: Optional[int], salt: str = STATS_SALT) -> List[P.Frame]:
    """The frames for the whitening statistics: n of `frames` split equally over the families by p1.balanced_subset
    (salt `salt`), ordered by that hash; n = None or < 0 takes all. Every candidate must be a TRAIN frame: role 'train'
    and group_bucket(dataset, group, 'vod1') in TRAIN_BUCKETS, recomputed here. Any other frame (dev_select, final,
    another bucket, unknown role) is refused, not skipped: a caller passing one has a selection bug."""
    if n is not None and n == 0:
        raise ValueError('--stats-images must be >= 1 (or -1 for every train frame)')
    bad = []
    for f in frames:
        b = group_bucket(f.dataset, f.group, P.SALT) if f.dataset and f.group else None
        if f.role != 'train' or b is None or not TRAIN_BUCKETS[0] <= b <= TRAIN_BUCKETS[1] or \
                (f.bucket is not None and f.bucket != b):
            bad.append(f'{f.id} (role {f.role!r}, bucket {b})')
    if bad:
        raise ValueError(f'whitening statistics take train frames (role train, buckets {TRAIN_BUCKETS[0]}-'
                         f'{TRAIN_BUCKETS[1]}) only; refused {len(bad)}: {bad[:5]}')
    if not frames:
        raise ValueError('no train frames for the whitening statistics')
    return P.balanced_subset(frames, None if n is None or n < 0 else int(n), salt)


def stats_sha256(stats: Dict[int, Dict[str, torch.Tensor]]) -> str:
    """sha256 over (block, matrix, shape, dtype, bytes) of every statistic, blocks ascending, matrices in T.MATRICES
    order. Equal statistics give equal digests on any device (the tensors are hashed from the CPU)."""
    h = hashlib.sha256()
    for k in sorted(int(b) for b in stats):
        for m in T.MATRICES:
            if m not in stats[k]:
                continue
            t = stats[k][m].detach().cpu().contiguous()
            h.update(f'{k}:{m}:{list(t.shape)}:{t.dtype}\n'.encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def means_sha256(means: Dict[int, Dict[str, torch.Tensor]]) -> str:
    """stats_sha256 of the per-block input means (same layout: block, matrix, shape, dtype, bytes)."""
    return stats_sha256(means)


def stats_input(frame: P.Frame, tokens: int, source: str = 'dinov2') -> torch.Tensor:
    """The un-augmented input of one statistics frame: p1.preprocess of its RGB (load_rgb reads nothing else); with
    source 'moge-vitl' the teacher-harness path (moge_input)."""
    if source == 'moge-vitl':
        return moge_input(frame.path, tokens)
    return P.preprocess(load_rgb(frame.path), tokens)[0]


@torch.no_grad()
def collect_train_stats(base, frames: Sequence[P.Frame], tokens: int, blocks: Sequence[int], device,
                        with_means: bool = False, source: str = 'dinov2'):
    """tying.collect_input_stats on the untied base over the statistics frames (RGB only, no augmentation).
    with_means=True returns (C, mu, counts) (tie metric psc); C is the same either way."""
    if with_means:
        return T.collect_input_stats(base, (stats_input(f, tokens, source).to(device) for f in frames), blocks,
                                     with_means=True)
    return T.collect_input_stats(base, (stats_input(f, tokens, source).to(device) for f in frames), blocks)


def save_stats(path: Path, stats: Dict[int, Dict[str, torch.Tensor]], meta: dict,
               means: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
               counts: Optional[Dict[int, Dict[str, int]]] = None) -> Tuple[int, str]:
    """Atomic torch.save of {'format', 'stats': {block: {matrix: fp32 tensor}}, 'meta'}; returns (bytes, sha256).
    Without means this is exactly the v1 file; with means (psc) the v2 file adds 'means' {block: {matrix: float64 mu}}
    and 'counts' {block: {matrix: tokens}} (meta must then carry means_sha256)."""
    obj = dict(format=STATS_FORMAT, stats={int(k): {m: t.detach().cpu().contiguous() for m, t in v.items()}
                                           for k, v in stats.items()}, meta=meta)
    if means is not None:
        obj['format'] = STATS_FORMAT_V2
        obj['means'] = {int(k): {m: t.detach().cpu().contiguous() for m, t in v.items()} for k, v in means.items()}
        obj['counts'] = {int(k): {m: int(n) for m, n in v.items()} for k, v in (counts or {}).items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    torch.save(obj, part)
    with open(part, 'rb') as f:
        os.fsync(f.fileno())
    os.replace(part, path)
    return path.stat().st_size, sha256_file(path)


def load_stats_moments(path: Path) -> dict:
    """Weights-only load of a save_stats file of either format: dict(format, stats, means (None for v1), counts (None
    for v1), meta). The content digests (statistics, and means for v2) must equal the ones recorded in its meta."""
    obj = torch.load(str(path), map_location='cpu', weights_only=True)
    if not isinstance(obj, dict) or obj.get('format') not in (STATS_FORMAT, STATS_FORMAT_V2):
        raise ValueError(f'{path}: not a heal input-statistics file')
    stats = {int(k): dict(v) for k, v in obj['stats'].items()}
    meta = obj.get('meta', {})
    if stats_sha256(stats) != meta.get('stats_sha256'):
        raise ValueError(f'{path}: statistics digest differs from the one recorded in the file')
    means = counts = None
    if obj['format'] == STATS_FORMAT_V2:
        means = {int(k): dict(v) for k, v in obj['means'].items()}
        counts = {int(k): dict(v) for k, v in obj.get('counts', {}).items()}
        if means_sha256(means) != meta.get('means_sha256'):
            raise ValueError(f'{path}: input-means digest differs from the one recorded in the file')
    return dict(format=obj['format'], stats=stats, means=means, counts=counts, meta=meta)


def load_stats(path: Path) -> Tuple[Dict[int, Dict[str, torch.Tensor]], dict]:
    """Weights-only load of a save_stats file (v1 or v2); the content digest must equal the one recorded in its meta."""
    got = load_stats_moments(path)
    return got['stats'], got['meta']


def parse_drops(text) -> List[int]:
    """'7,3,15' -> [7, 3, 15]: order kept (the label follows it), duplicates refused."""
    drops = [int(v) for v in str(text).split(',') if str(v).strip()]
    if len(set(drops)) != len(drops):
        raise ValueError(f'--drops {text!r} repeats a block')
    return drops


def make_pruned_spec(depth: int, drops: Sequence[int], rank) -> T.TieSpec:
    """Layout D: tying.variant('S<k1>+<k2>+...') (positional taps, nothing tied) carrying the LoRA rank."""
    drops = [int(k) for k in drops]
    mid = set(range(1, depth - 1))
    if not drops:
        raise ValueError('layout D needs --drops (blocks of B1..B{depth-2} to remove)')
    if len(set(drops)) != len(drops) or not set(drops) <= mid:
        raise ValueError(f'layout D drops {drops} must be distinct blocks among B1..B{depth - 2}')
    if len(drops) >= len(mid):
        raise ValueError(f'layout D drops every block of B1..B{depth - 2}: nothing to heal')
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise ValueError(f'layout D needs an integer LoRA rank >= 1, got {rank!r}')
    spec = T.variant('S' + '+'.join(str(k) for k in drops), depth)
    return dataclasses.replace(spec, rank=rank)


class PrunedTrunk(T.Trunk):
    """A layout-D student: tying.Trunk whose applications at positions `adapted` are LoRA-adapted copies of kept blocks
    (build_pruned_student); every other application is the base model's own frozen block."""

    def __init__(self, base, apps, taps, spec, shared, adapted: Sequence[int]):
        super().__init__(base, apps, taps, spec, shared)
        self.adapted = tuple(int(i) for i in adapted)


class CPULayerNorm(nn.LayerNorm):
    """LayerNorm whose autograd runs on the CPU in fp32 when its affine parameters are trained (the S11 MPS LayerNorm
    weight-gradient defect, research_reset/architecture_v1/s11/train.py MPSDinoLayerNorm). Without gradients it is the
    ordinary module on its own device."""

    def forward(self, x):
        if not torch.is_grad_enabled() or not self.weight.requires_grad or x.device.type == 'cpu':
            return super().forward(x)
        out = F.layer_norm(x.float().cpu(), self.normalized_shape, self.weight.float().cpu(), self.bias.float().cpu(),
                           self.eps)
        return out.to(device=x.device, dtype=x.dtype)


def tied_positions(trunk: T.Trunk) -> List[int]:
    """0-based application indices of the tied applications (blocks named in spec.pairs); for a layout-D PrunedTrunk,
    its adapted (LoRA) applications, which take the tied applications' place everywhere (trainable set, LN fix)."""
    if isinstance(trunk, HybTrunk):     # layout X: tied applications and spliced blocks (module docstring "Layout X")
        return list(trunk.adapted)
    if isinstance(trunk, PrunedTrunk):
        return list(trunk.adapted)
    tied = {k for p in trunk.spec.pairs for k in p}
    return [i for i, k in enumerate(trunk.spec.blocks) if k in tied]


def pair_positions(trunk: T.Trunk) -> List[Tuple[int, int, int, int]]:
    """(a, b, i_a, i_b): original block indices and the student's 0-based application indices of each tied pair."""
    blocks = list(trunk.spec.blocks)
    return [(a, b, blocks.index(a), blocks.index(b)) for a, b in trunk.spec.pairs]


def apply_ln_fix(student: T.Trunk) -> int:
    """Replace norm1/norm2 of every tied application by CPULayerNorm (same values, new Parameters). Returns count."""
    n = 0
    for i in tied_positions(student):
        app = student.apps[i]
        for name in ('norm1', 'norm2'):
            old = getattr(app, name)
            if isinstance(old, CPULayerNorm):
                continue
            new = CPULayerNorm(old.normalized_shape, eps=old.eps, elementwise_affine=True,
                               device=old.weight.device, dtype=old.weight.dtype)
            with torch.no_grad():
                new.weight.copy_(old.weight)
                new.bias.copy_(old.bias)
            new.train(old.training)
            setattr(app, name, new)
            n += 1
    return n


def param_kinds(student: T.Trunk) -> Dict[str, str]:
    """name -> kind for every student parameter: lora | bias | norm | layerscale (tied applications), shared (pair
    matrices), boundary (untied blocks) or embed (patch/position embedding, tokens, final norm). Layout D: the adapted
    applications take the tied ones' place and their frozen original matrices are 'base_matrix'."""
    untied_ids = {id(p) for sw in student.shared for p in getattr(sw, 'untied', {}).values()}
    shared_ids = {id(p) for sw in student.shared for p in sw.parameters()} - untied_ids
    tied = set(tied_positions(student))
    pruned = isinstance(student, PrunedTrunk)
    kinds = {}
    for name, p in student.named_parameters():
        parts = name.split('.')
        if id(p) in untied_ids:             # rank map 'untie': a tied application's own full matrix, frozen
            kinds[name] = 'untied'
        elif id(p) in shared_ids:
            kinds[name] = 'base_matrix' if pruned else 'shared'
        elif parts[0] == 'apps' and int(parts[1]) in tied:
            leaf, owner = parts[-1], parts[-2]
            if leaf in ('lora_A', 'lora_B'):
                kinds[name] = 'lora'
            elif leaf == 'bias' and owner in T.MATRICES:
                kinds[name] = 'bias'
            elif owner in ('norm1', 'norm2') and leaf in ('weight', 'bias'):
                kinds[name] = 'norm'
            elif owner in ('ls1', 'ls2') and leaf == 'gamma':
                kinds[name] = 'layerscale'
            else:
                raise ValueError(f'unexpected parameter in a tied application: {name}')
        elif parts[0] == 'apps':
            kinds[name] = 'boundary'
        else:
            kinds[name] = 'embed'
    return kinds


def set_trainable(student: T.Trunk, teacher: T.Trunk) -> Dict[str, object]:
    """Freeze everything, then train exactly the TRAINABLE_KINDS. Asserts the split and returns counts."""
    student.requires_grad_(False)
    teacher.requires_grad_(False)
    kinds = param_kinds(student)
    params = dict(student.named_parameters())
    for name, kind in kinds.items():
        params[name].requires_grad_(kind in TRAINABLE_KINDS)
    teacher_ids = {id(p) for p in teacher.parameters()}
    counts: Dict[str, int] = {}
    for name, p in params.items():
        kind = kinds[name]
        counts[kind] = counts.get(kind, 0) + p.numel()
        assert p.requires_grad == (kind in TRAINABLE_KINDS), name
        if p.requires_grad:
            assert id(p) not in teacher_ids, f'trainable {name} is shared with the teacher'
    assert not any(p.requires_grad for p in teacher.parameters()), 'teacher has a trainable parameter'
    trainable = sum(v for k, v in counts.items() if k in TRAINABLE_KINDS)
    return dict(by_kind=counts, trainable=trainable, frozen=sum(counts.values()) - trainable,
                trainable_names=[n for n, k in kinds.items() if k in TRAINABLE_KINDS],
                student_unique_params=student.unique_params(), teacher_unique_params=teacher.unique_params())


def expected_trainable(d: int, hidden: int, rank: int, n_tied_apps: int) -> int:
    """Per tied application: LoRA r (in + out) on qkv (d -> 3d), proj (d -> d), fc1 (d -> h), fc2 (h -> d); biases
    3d + d + h + d; norms 4d; LayerScale 2d."""
    lora = rank * ((d + 3 * d) + (d + d) + (d + hidden) + (hidden + d))
    return n_tied_apps * (lora + (3 * d + d + hidden + d) + 4 * d + 2 * d)


def expected_trainable_spec(spec: T.TieSpec, d: int, hidden: int) -> int:
    """expected_trainable for any TieSpec (per-matrix ranks of a rank map; an untied matrix has no LoRA and keeps its
    trainable bias): the LoRA counts of tying.spec_lora_params plus, per tied application, biases 3d + d + h + d,
    norms 4d and LayerScale 2d. Equals
    expected_trainable(d, hidden, r, n) for a uniform rank r <= min(out, in)/2."""
    lora = T.spec_lora_params(spec, d, hidden)
    return sum(lora.values()) + len(lora) * ((3 * d + d + hidden + d) + 4 * d + 2 * d)


def spec_max_rank(spec: T.TieSpec) -> int:
    """Largest integer LoRA rank a spec asks for (rank map included): the builder's SVD cache size hint."""
    ranks = [spec.rank] + [v for _, _, v in spec.rank_map]
    return max([0] + [int(r) for r in ranks if isinstance(r, int) and not isinstance(r, bool)])


def build_models(base, spec: T.TieSpec, device, ln_fix: bool = False, builder: Optional[T.TyingBuilder] = None):
    """(student, teacher, info) on the base's device; both in eval mode; trainable set applied and asserted."""
    rank = spec_max_rank(spec) if spec.rank_map else (spec.rank if isinstance(spec.rank, int) else 0)
    builder = builder or T.TyingBuilder(base, max_cached=max(128, 2 * rank))
    depth = len(base.blocks)
    teacher = builder.build(T.variant('L', depth)).eval()
    student = builder.build(spec).eval()
    n_fix = apply_ln_fix(student) if ln_fix else 0
    info = set_trainable(student, teacher)
    info['ln_fix_modules'] = n_fix
    info['spec'] = T.describe(student)
    info['common_prefix'] = T.common_prefix(student, teacher)
    return student, teacher, info


LORA_INIT_D = dict(A='U(-1/sqrt(in), 1/sqrt(in)), float64 CPU generator seeded by --seed, cast to the model dtype',
                   B='zeros (the student starts exactly at the pruned trunk)', alpha='r (scale 1)')


@torch.no_grad()
def adapted_application(blk, rank: int, g: torch.Generator) -> Tuple[nn.Module, T.SharedWeights]:
    """tying.tied_application(blk, SharedWeights(blk's four matrices, aliased: frozen, same storage), cloned biases,
    LoRA (A ~ U(-1/sqrt(in), 1/sqrt(in)) drawn in float64 from `g` in T.MATRICES order, B = 0)): layout D's and W's
    adapted application. Its forward equals blk's exactly (B = 0 adds exact zeros)."""
    weights, biases, lora = {}, {}, {}
    for m in T.MATRICES:
        lin = T._linear(blk, m)
        w = lin.weight
        weights[m] = w.detach()                                   # frozen original matrix, same storage
        biases[m] = None if lin.bias is None else lin.bias.detach().clone()
        n_out, n_in = w.shape
        A = (torch.rand(rank, n_in, generator=g, dtype=torch.float64) * 2 - 1) / math.sqrt(n_in)
        lora[m] = (A.to(w.dtype).to(w.device), torch.zeros(n_out, rank, dtype=w.dtype, device=w.device))
    sw = T.SharedWeights(weights)
    return T.tied_application(blk, sw, biases, lora), sw


@torch.no_grad()
def build_pruned_student(base, spec: T.TieSpec, rank: int, seed: int = 0) -> PrunedTrunk:
    """Layout D student over the SAME base modules: B0, the last block and the embedding are the base's own; every kept
    block of B1..B{depth-2} becomes tying.tied_application(block, SharedWeights(original matrices, aliased), cloned
    biases, LoRA (A, B = 0)). Its forward equals the pruned trunk's exactly (B = 0 adds exact zeros)."""
    blocks = T._blocks(base)
    depth = len(blocks)
    g = torch.Generator().manual_seed(int(seed))
    apps, shared, adapted = [], [], []
    for i, k in enumerate(spec.blocks):
        blk = blocks[k]
        if k in (0, depth - 1):
            apps.append(blk)
            continue
        app, sw = adapted_application(blk, rank, g)
        apps.append(app)
        shared.append(sw)
        adapted.append(i)
    return PrunedTrunk(base, apps, spec.taps, spec, shared, adapted).requires_grad_(False)


def build_pruned_models(base, spec: T.TieSpec, device, ln_fix: bool = False, seed: int = 0):
    """(student, teacher, info) for layout D; trainable set applied and asserted exactly as build_models does."""
    depth = len(base.blocks)
    teacher = T.TyingBuilder(base).build(T.variant('L', depth)).eval()
    student = build_pruned_student(base, spec, int(spec.rank), seed).eval()
    n_fix = apply_ln_fix(student) if ln_fix else 0
    info = set_trainable(student, teacher)
    info['ln_fix_modules'] = n_fix
    info['spec'] = T.describe(student)
    info['common_prefix'] = T.common_prefix(student, teacher)
    drops = [k for k in range(depth) if k not in spec.blocks]
    info['pruned'] = dict(layout='D', drops=[int(v) for v in spec.name[1:].split('+')], drops_sorted=drops,
                          n_blocks=len(spec.blocks), adapted_positions=list(student.adapted),
                          adapted_blocks=[spec.blocks[i] for i in student.adapted],
                          pruned_trunk_params=T.TyingBuilder(base).build(T.variant(spec.name, depth)).unique_params(),
                          lora_rank=int(spec.rank), lora_init=LORA_INIT_D, local_term=D_LOCAL_TERM)
    return student, teacher, info


# --------------------------------------------------------------------------------------------------------------------
# Layout W: width-sliced trunk from a width plan, LoRA on every block (module docstring "Layout W")
# --------------------------------------------------------------------------------------------------------------------
class WidthTrunk(PrunedTrunk):
    """A layout-W student: every application is a LoRA-adapted copy of a (width-sliced) block (PrunedTrunk.adapted =
    all positions), so trainable set, LN fix, gradient check and parameter kinds follow layout D."""


def width_hidden(plan) -> List[int]:
    """Kept MLP units h_k of every block of a widthprune.Plan."""
    return [int(v) for v in np.asarray(plan.mlp_keep).sum(1)]


def width_lora_params(d: int, hidden: Sequence[int], rank: int) -> int:
    """LoRA parameters of a W student: r (in + out) of qkv (d -> 3d), proj (d -> d), fc1 (d -> h_k), fc2 (h_k -> d)."""
    return sum(int(rank) * ((d + 3 * d) + (d + d) + (d + h) + (h + d)) for h in hidden)


def width_trainable(d: int, hidden: Sequence[int], rank: int) -> int:
    """Trainable parameters of a W student: expected_trainable(d, h_k, r, 1) summed over the blocks (LoRA + biases
    5d + h_k + norms 4d + LayerScale 2d per block)."""
    return sum(expected_trainable(d, int(h), int(rank), 1) for h in hidden)


def match_rank(d: int, hidden: Sequence[int], target: int) -> dict:
    """--match-trainable: the largest rank r >= 1 with width_trainable(r) <= target (linear in r, so solved directly and
    checked at r and r + 1). Refused if even r = 1 exceeds the target."""
    target = int(target)
    fixed = width_trainable(d, hidden, 0)
    per = width_trainable(d, hidden, 1) - fixed
    r = (target - fixed) // per if target >= fixed else 0
    if r < 1:
        raise ValueError(f'--match-trainable {target:,}: even rank 1 trains {fixed + per:,} parameters')
    at, nxt = width_trainable(d, hidden, r), width_trainable(d, hidden, r + 1)
    assert at <= target < nxt, (r, at, nxt, target)
    return dict(target=target, rank=int(r), trainable=at, slack=target - at, next_rank=int(r + 1), next_trainable=nxt,
                per_rank=per, fixed=fixed, rule='largest rank r >= 1 with width_trainable(r) <= target')


def width_spec(plan, depth: int, rank: int) -> T.TieSpec:
    """Nothing tied; every block kept in order; the teacher's taps (6, 12, 18, 24); label W|plan|digest10|r<rank>."""
    return T.TieSpec(f'W|{plan.name}|{plan.digest()[:10]}|r{int(rank)}', tuple(range(depth)), (),
                     T.default_taps(depth), rank=int(rank))


def full_params(base) -> int:
    return sum(p.numel() for p in base.parameters())


def load_width_plan(plan_dir, base, name: Optional[str], source: str, identities: Sequence[str],
                    weights_sha: Optional[str]):
    """(plan, means, record, plan.npz fc2_bias row or None) of a width-plan run (module docstring "Layout W"). Every
    check that can refuse runs here, before a student is built."""
    from research_reset.vodepth import widthprune as WP
    plan_dir = Path(plan_dir)
    s = json.loads((plan_dir / 'summary.json').read_text())
    res = s.get('result') or {}
    harness = res.get('phase') == 'harness-plan'
    if s.get('status') != 'complete':
        raise ValueError(f'--width-plan {plan_dir}: plan run status {s.get("status")!r}, not complete')
    if harness and source != 'moge-vitl':
        raise ValueError(f'--width-plan {plan_dir} is a teacher-harness plan (MoGe-2 backbone): pass --trunk-source '
                         'moge-vitl')
    if not harness and source != 'dinov2':
        raise ValueError(f'--width-plan {plan_dir} is a widthprune (DINOv2-L) plan, not a teacher-harness plan: it '
                         'does not apply to --trunk-source moge-vitl')
    checks: Dict[str, object] = {}
    if harness:
        ident = (res.get('teacher') or {}).get('identity')
        if ident not in set(identities):
            raise ValueError(f'--width-plan {plan_dir}: plan teacher {ident} is not this run\'s teacher '
                             f'{list(identities)}')
        checks['teacher_identity'] = ident
    else:
        try:
            env = json.loads((plan_dir / 'environment.json').read_text())
        except (OSError, ValueError):
            env = {}
        got = ((env.get('weights') or {}).get('dinov2_vitl14') or {}).get('sha256')
        if not got or got != weights_sha:
            raise ValueError(f'--width-plan {plan_dir}: plan DINOv2-L sha256 {str(got)[:12]} != this run\'s '
                             f'{str(weights_sha)[:12]} (or not recorded)')
        checks['weights_l_sha256'] = got
    plans, means, info = WP.load_plan_run(plan_dir, base)     # plan.npz sha256, every plan digest, shapes
    chosen = name or info.get('selected')
    if not chosen:
        raise ValueError(f'--width-plan {plan_dir}: the plan run selected no plan; pass --width-plan-name')
    if chosen not in plans:
        raise ValueError(f'--width-plan-name {chosen!r} not in the plan run ({sorted(plans)})')
    plan = plans[chosen]
    if not np.asarray(plan.head_keep).all():
        raise ValueError(f'{chosen}: head-pruned plans are not supported by layout W (MLP width only)')
    if (~np.asarray(plan.mlp_keep)).sum() == 0:
        checks['keep_all'] = True
    full = full_params(base)
    dm = WP.dims(base)
    planned = WP.predicted_trunk(full, dm, plan)
    if harness and res.get('expected_backbone') is not None and int(res['expected_backbone']) != planned:
        raise ValueError(f'{chosen}: predicted backbone {planned:,} != plan run expected_backbone '
                         f'{int(res["expected_backbone"]):,}')
    plan_fc2 = None
    if harness:     # every kind (plain, +bc, ridge): the built fc2 biases must equal plan.npz fc2_bias bit for bit
        with np.load(plan_dir / WP.PLAN_FILE, allow_pickle=False) as z:
            fc2 = z['fc2_bias'][info['names'].index(chosen)].copy() if 'fc2_bias' in z.files else None
        if fc2 is None:
            raise ValueError(f'{plan_dir}: {WP.PLAN_FILE} has no fc2_bias array')
        checks['fc2_bias_array'] = 'equal to the built student (checked by build_width_models)'
        plan_fc2 = fc2
    rec = dict(dir=str(plan_dir), kind='harness' if harness else 'widthprune', name=chosen,
               selected=info.get('selected'), name_is_selected=chosen == info.get('selected'), digest=plan.digest(),
               criterion=plan.criterion, allocation=plan.allocation, bias_comp=bool(plan.bias_comp),
               comp=plan.comp or None, comp_digest=plan.comp_digest or None, plan_npz_sha256=info['sha256'],
               keep_min=int(np.asarray(plan.mlp_keep).sum(1).min()),
               keep_max=int(np.asarray(plan.mlp_keep).sum(1).max()),
               pruned_units=int((~np.asarray(plan.mlp_keep)).sum()),
               full_params=full, planned_backbone=planned, plan_tokens=(res.get('protocol') or {}).get('tokens'),
               plan_max_area=(res.get('protocol') or {}).get('max_area'), checks=checks,
               plan_row=(info.get('plans') or {}).get(chosen))
    return plan, means, rec, plan_fc2


@torch.no_grad()
def build_width_student(base, plan, means: Dict[str, Optional[np.ndarray]], rank: int, seed: int = 0) -> WidthTrunk:
    """Layout W student over the SAME base: block k -> widthprune.pruned_block (sliced, compensated as the plan says)
    or the block itself when nothing is pruned there, then adapted_application (LoRA rank r, B = 0) on it. With B = 0
    the student computes exactly widthprune.build_trunk(base, plan, means)."""
    from research_reset.vodepth import widthprune as WP
    blocks = T._blocks(base)
    depth = len(blocks)
    if np.asarray(plan.mlp_keep).shape[0] != depth:
        raise ValueError(f'{plan.name}: plan depth {np.asarray(plan.mlp_keep).shape[0]} != model depth {depth}')
    comp = WP.plan_comp(plan)
    g = torch.Generator().manual_seed(int(seed))
    apps, shared = [], []
    for k, blk in enumerate(blocks):
        keep = np.asarray(plan.mlp_keep[k])
        if keep.all():
            src = blk
        else:
            ck = None
            if comp is not None:
                if k not in comp:
                    raise ValueError(f'{plan.name}: no compensated fc2 arrays for block {k}')
                ck = comp[k]
            src = WP.pruned_block(blk, keep, np.asarray(plan.head_keep[k]),
                                  None if means.get('mlp_mean') is None else means['mlp_mean'][k], None,
                                  plan.bias_comp, ck)
        app, sw = adapted_application(src, rank, g)
        apps.append(app)
        shared.append(sw)
    spec = width_spec(plan, depth, rank)
    return WidthTrunk(base, apps, spec.taps, spec, shared, list(range(depth))).requires_grad_(False)


def build_width_models(base, plan, means, rank: int, ln_fix: bool = False, seed: int = 0,
                       plan_fc2: Optional[np.ndarray] = None):
    """(student, teacher, info) for layout W; trainable set applied and asserted exactly as build_models does, plus the
    exact parameter accounting (module docstring)."""
    from research_reset.vodepth import widthprune as WP
    depth = len(base.blocks)
    teacher = T.TyingBuilder(base).build(T.variant('L', depth)).eval()
    student = build_width_student(base, plan, means, rank, seed).eval()
    if plan_fc2 is not None:            # harness plan: fc2 biases bit for bit as plan.npz records them
        built = np.stack([student.apps[k].mlp.fc2.bias.detach().cpu().to(torch.float32).numpy()
                          for k in range(depth)])
        if not np.array_equal(built, plan_fc2):
            raise ValueError(f'{plan.name}: built fc2 biases differ from plan.npz fc2_bias')
    n_fix = apply_ln_fix(student) if ln_fix else 0
    info = set_trainable(student, teacher)
    info['ln_fix_modules'] = n_fix
    info['spec'] = T.describe(student)
    info['common_prefix'] = T.common_prefix(student, teacher)
    d = int(base.embed_dim)
    hidden = width_hidden(plan)
    full = full_params(base)
    planned = WP.predicted_trunk(full, WP.dims(base), plan)
    lora = width_lora_params(d, hidden, rank)
    assert info['trainable'] == width_trainable(d, hidden, rank), (info['trainable'], width_trainable(d, hidden, rank))
    assert info['student_unique_params'] == planned + lora, (info['student_unique_params'], planned, lora)
    info['width'] = dict(rank=int(rank), hidden_per_block=hidden, kept_units=int(sum(hidden)), full_params=full,
                         planned_backbone=planned, merged_backbone=planned, lora_params=lora,
                         trainable=info['trainable'], student_unique_params=info['student_unique_params'],
                         fc2_bias_checked=plan_fc2 is not None, lora_init=LORA_INIT_D, local_term=W_LOCAL_TERM)
    return student, teacher, info


# --------------------------------------------------------------------------------------------------------------------
# Trunk source moge-vitl: the MoGe-2 ViT-L teacher backbone as heal's ViT-L (module docstring "Trunk source")
# --------------------------------------------------------------------------------------------------------------------
def moge_input(path, tokens: int, max_area: Optional[int] = None) -> torch.Tensor:
    """The un-augmented moge-vitl input of one frame: moge_preprocess(moge_rgb01(path)) (RGB only)."""
    return moge_preprocess(moge_rgb01(path, max_area), tokens)[0]


def moge_rgb01(path, max_area: Optional[int] = None) -> torch.Tensor:
    """(1, 3, h, w) float32 in [0, 1]: the RGB exactly as the teacher harness feeds the MoGe-2 teacher
    (harness.rgb_input: heal.load_rgb, capped to <= max_area pixels, default teacher_eval.MAX_AREA). No label is
    read."""
    from research_reset.vodepth import harness as HA
    from research_reset.vodepth import teacher_eval as TE
    return HA.rgb_input(Path(path), TE.MAX_AREA if max_area is None else int(max_area))


def moge_grid(h: int, w: int, tokens: int) -> Tuple[int, int]:
    from research_reset.models import moge_adapter as ma
    return ma.token_grid(tokens, h, w)


def moge_normalise(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MOGE_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(MOGE_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def moge_preprocess(x01: torch.Tensor, tokens: int, patch: int = 14) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """moge_adapter.encode_layers's input lines on an RGB tensor in [0, 1] (B, 3, h, w): grid token_grid(tokens, h, w),
    bilinear antialiased resize (align_corners False) to patch x grid, (x - image_mean) / image_std."""
    bh, bw = moge_grid(x01.shape[-2], x01.shape[-1], tokens)
    y = F.interpolate(x01, (bh * patch, bw * patch), mode='bilinear', align_corners=False, antialias=True)
    return moge_normalise(y), (bh, bw)


def augment_moge(x01: torch.Tensor, tokens: int, rng: np.random.Generator, aug: AugConfig = None,
                 patch: int = 14) -> Tuple[torch.Tensor, dict]:
    """augment() for moge-vitl: the same random draws in the same order (area, crop position, flip, brightness,
    contrast, saturation) on the capped [0, 1] image, the grid of moge_grid(h, w) of the full capped image, and
    moge_normalise. With IDENTITY_AUG it equals moge_preprocess(x01) bit for bit."""
    aug = AugConfig() if aug is None else aug
    H, W = int(x01.shape[-2]), int(x01.shape[-1])
    hp, wp = moge_grid(H, W, tokens)
    if aug.enabled:
        a = float(rng.uniform(aug.area[0], aug.area[1]))
        s = math.sqrt(a)
        ch, cw = max(1, min(H, int(round(H * s)))), max(1, min(W, int(round(W * s))))
        y0 = int(rng.integers(0, H - ch + 1))
        x0 = int(rng.integers(0, W - cw + 1))
        flip = bool(rng.random() < aug.flip_p)
        fb = float(rng.uniform(1 - aug.brightness, 1 + aug.brightness))
        fc = float(rng.uniform(1 - aug.contrast, 1 + aug.contrast))
        fs = float(rng.uniform(1 - aug.saturation, 1 + aug.saturation))
    else:
        a, ch, cw, y0, x0, flip, fb, fc, fs = 1.0, H, W, 0, 0, False, 1.0, 1.0, 1.0
    crop = x01[..., y0:y0 + ch, x0:x0 + cw].to(torch.float32)
    x = F.interpolate(crop, (hp * patch, wp * patch), mode='bilinear', align_corners=False, antialias=True)
    if flip:
        x = x.flip(-1)
    if (fb, fc, fs) != (1.0, 1.0, 1.0):
        lum = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        x = x * fb
        x = x * fc + (x * lum).sum(1, keepdim=True).mean() * (1 - fc)
        x = x * fs + (x * lum).sum(1, keepdim=True) * (1 - fs)
        x = x.clamp(0.0, 1.0)
    params = dict(area=a, crop=[y0, x0, ch, cw], flip=flip, brightness=fb, contrast=fc, saturation=fs, grid=[hp, wp],
                  capped_hw=[H, W])
    return moge_normalise(x), params


def trunk_config(bb) -> dict:
    """The DinoVisionTransformer attributes that, with the state dict, fix its function (TRUNK_CONFIG_KEYS)."""
    out = {}
    for k in TRUNK_CONFIG_KEYS:
        v = getattr(bb, k, None)
        out[k] = v if v is None or isinstance(v, (bool, int, float, str)) else str(v)
    out['depth'] = len(bb.blocks)
    return out


def trunk_digest(module: nn.Module) -> str:
    """sha256 over the state (names sorted, shapes, dtypes, bytes on the CPU) = harness.backbone_digest."""
    h = hashlib.sha256()
    for name, t in sorted(module.state_dict().items()):
        t = t.detach().cpu().contiguous()
        h.update(f'{name}:{list(t.shape)}:{t.dtype}\n'.encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def map_teacher_backbone(bb: nn.Module, arch: Optional[dict] = None) -> nn.Module:
    """heal's own DINOv2 module (tying.build_vit: the hub ViT-L, or the custom `arch` of the tiny tests) with the
    teacher backbone's state dict loaded strictly (architecture attributes compared first; fp32 only). On the CPU."""
    base = T.build_vit('custom', **arch) if arch else T.build_vit('vit_large')
    mine, theirs = trunk_config(base), trunk_config(bb)
    if mine != theirs:
        diff = {k: (theirs.get(k), mine.get(k)) for k in sorted(set(mine) | set(theirs))
                if mine.get(k) != theirs.get(k)}
        raise ValueError(f'teacher backbone architecture differs from heal\'s ViT module (teacher, heal): {diff}')
    state = bb.state_dict()
    bad = sorted(k for k, v in state.items() if v.dtype != torch.float32)
    if bad:
        raise TypeError(f'teacher backbone is not fp32: {bad[:5]}')
    base.load_state_dict({k: v.detach().to('cpu') for k, v in state.items()}, strict=True)
    return base.to(torch.float32).eval().requires_grad_(False)


@torch.no_grad()
def trunk_equality(bb: nn.Module, base: nn.Module, device, grid: Tuple[int, int] = TRUNK_CHECK_GRID,
                   seed: int = 0) -> dict:
    """Bit-exact check of the mapping on one synthetic input (seeded N(0, 1), patch x grid pixels, on `device`): every
    block output (get_intermediate_layers n = all blocks, norm False) and every final-norm output (norm True), patch
    and class tokens, of the teacher backbone and of heal's module."""
    ps = int(base.patch_size)
    x = torch.randn(1, 3, grid[0] * ps, grid[1] * ps, generator=torch.Generator().manual_seed(int(seed))).to(device)
    n = list(range(len(base.blocks)))
    same, worst = True, 0.0
    for norm in (False, True):
        a = bb.get_intermediate_layers(x, n=n, return_class_token=True, norm=norm)
        b = base.get_intermediate_layers(x, n=n, return_class_token=True, norm=norm)
        for (pa, ca), (pb, cb) in zip(a, b):
            same = same and torch.equal(pa, pb) and torch.equal(ca, cb)
            worst = max(worst, float((pa - pb).abs().max()), float((ca - cb).abs().max()))
    return dict(passed=bool(same), max_abs_diff=worst, layers=len(n), outputs='block outputs (norm False) and '
                'final-norm outputs (norm True), patch and class tokens', input=list(x.shape), seed=int(seed),
                device=str(device))


def encoder_of(teacher):
    """The DINOv2Encoder of a harness teacher (teacher.m.encoder, or teacher.encoder), or None."""
    model = getattr(teacher, 'm', teacher)
    return getattr(model, 'encoder', None)


# --------------------------------------------------------------------------------------------------------------------
# Teacher-harness export: the student as a DINOv2-style backbone with every LoRA merged (module docstring)
# --------------------------------------------------------------------------------------------------------------------
def _merged_linear(tl: T.TiedLinear) -> nn.Linear:
    w = tl.effective_weight().detach()
    lin = nn.Linear(w.shape[1], w.shape[0], bias=tl.bias is not None, device='meta', dtype=w.dtype)
    lin.weight = nn.Parameter(w.clone().contiguous(), requires_grad=False)
    if tl.bias is not None:
        lin.bias = nn.Parameter(tl.bias.detach().clone().contiguous(), requires_grad=False)
    return lin


def _plain_layernorm(ln: nn.LayerNorm) -> nn.LayerNorm:
    new = nn.LayerNorm(ln.normalized_shape, eps=ln.eps, elementwise_affine=True, device=ln.weight.device,
                       dtype=ln.weight.dtype)
    with torch.no_grad():
        new.weight.copy_(ln.weight)
        new.bias.copy_(ln.bias)
    return new.requires_grad_(False)


@torch.no_grad()
def merged_application(app: nn.Module) -> nn.Module:
    """A copy of one student application with every TiedLinear replaced by an nn.Linear of its effective weight
    W_s + (alpha/r) B A (model dtype) and its bias, and every CPULayerNorm by an nn.LayerNorm (same values)."""
    memo = {}
    for mod in app.modules():
        if isinstance(mod, T.TiedLinear):
            memo[id(mod)] = _merged_linear(mod)
        elif isinstance(mod, CPULayerNorm):
            memo[id(mod)] = _plain_layernorm(mod)
    return copy.deepcopy(app, memo).requires_grad_(False).eval()


@torch.no_grad()
def export_backbone(student: T.Trunk, teacher: T.Trunk) -> nn.Module:
    """The student as a backbone of the base's own class (DinoVisionTransformer: get_intermediate_layers etc.
    unchanged): a copy of the base module sharing its embedding, final norm and every unadapted block, whose blocks are
    the student's applications in order, LoRA merged (merged_application). Refused unless the student has the teacher's
    number of applications and taps (then the teacher heads read the layers they were trained on)."""
    if len(student.apps) != len(teacher.apps) or tuple(student.taps) != tuple(teacher.taps):
        raise ValueError(f'harness reads need the teacher\'s {len(teacher.apps)} applications and taps '
                         f'{tuple(teacher.taps)}; this student has {len(student.apps)} and taps {tuple(student.taps)}')
    base = student.base
    blocks = []
    for app in student.apps:
        if any(isinstance(m, (T.TiedLinear, CPULayerNorm)) for m in app.modules()):
            blocks.append(merged_application(app))
        else:
            blocks.append(app)                  # the base's own frozen block (untied boundary block)
    memo = {id(m): m for m in base.children()}
    memo.update({id(p): p for p in base._parameters.values() if p is not None})
    memo.update({id(b): b for b in base._buffers.values() if b is not None})
    memo[id(base.blocks)] = nn.ModuleList(blocks)
    bb = copy.deepcopy(base, memo)
    return bb.eval()


def hook_state(module: nn.Module) -> Dict[int, Tuple[set, set]]:
    """{id(submodule): (forward hook ids, forward pre-hook ids)} of `module` and its submodules."""
    return {id(m): (set(m._forward_hooks), set(m._forward_pre_hooks)) for m in module.modules()}


def remove_new_hooks(before: Dict[int, Tuple[set, set]], module: nn.Module) -> int:
    """Remove the forward (pre-)hooks added to `module`'s submodules since hook_state (a safety net: teacher_eval's
    memory probe attaches hooks, the harness removes the ones it added; the export shares the base's embedding, final
    norm and unadapted blocks with the student). Hooks that were there before are kept. Returns the count."""
    n = 0
    for m in module.modules():
        fk, pk = before.get(id(m), (set(), set()))
        for k in [k for k in m._forward_hooks if k not in fk]:
            m._forward_hooks.pop(k)
            getattr(m, '_forward_hooks_with_kwargs', {}).pop(k, None)
            getattr(m, '_forward_hooks_always_called', {}).pop(k, None)
            n += 1
        for k in [k for k in m._forward_pre_hooks if k not in pk]:
            m._forward_pre_hooks.pop(k)
            getattr(m, '_forward_pre_hooks_with_kwargs', {}).pop(k, None)
            n += 1
    return n


# --------------------------------------------------------------------------------------------------------------------
# Layout X (VOD-E030): an admitted HYB / TB0 student assembled from its frozen base (module docstring "Layout X")
# --------------------------------------------------------------------------------------------------------------------
def _scalefit():
    """scalefit (the subject grammar, HYB preflight and admission rules); imported lazily (scalefit imports heal)."""
    from research_reset.vodepth import scalefit as SF
    return SF


def _harness():
    from research_reset.vodepth import harness as HA
    return HA


def _widthprune():
    from research_reset.vodepth import widthprune as WP     # widthprune imports heal
    return WP


class HybTrunk(T.Trunk):
    """A layout-X student: tying.Trunk whose applications at `adapted` (the tied applications and the width-spliced
    blocks, ascending) are assembled from the admitted frozen base (x_assemble); every other application is the base
    model's own frozen block. `spliced`: the spliced positions (block 0 of HYB221 / TB0), whose four matrices are
    private TiedLinear in a SharedWeights.untied (kind 'untied', frozen) and go back to nn.Linear in export_x."""

    def __init__(self, base, apps, taps, spec, shared, adapted: Sequence[int], spliced: Sequence[int]):
        super().__init__(base, apps, taps, spec, shared)
        self.adapted = tuple(int(i) for i in adapted)
        self.spliced = tuple(int(i) for i in spliced)


class AdapterLinear(T.TiedLinear):
    """A frozen private matrix W (the SharedWeights.untied Parameter itself: kind 'untied') with the application's own
    bias and a zero-B LoRA adapter: y = F.linear(x, W, b) + (alpha / r) (x A^T) B^T (TiedLinear.forward). Parameters
    in TiedLinear's order: shared_weight, bias, lora_A, lora_B."""

    def __init__(self, weight: nn.Parameter, bias: Optional[nn.Parameter], A: torch.Tensor, B: torch.Tensor,
                 alpha: Optional[float] = None):
        nn.Module.__init__(self)
        self.shared_weight = weight
        self.bias = bias
        self.lora_A, self.lora_B = nn.Parameter(A), nn.Parameter(B)
        self.rank = int(A.shape[0])
        self.scale = float(alpha if alpha is not None else self.rank) / self.rank


def x_counts(spec: T.TieSpec, d: int, hidden: int, keep: Dict[int, int]) -> dict:
    """The layout-X trainable arithmetic of a TieSpec (rank map, composed MLPs) with width-spliced blocks {block: kept
    MLP width}, from the spec alone (no model). F (fixed) = the tie LoRA (tying.spec_lora_params) + per tied
    application biases 3d + d + h_u + d (h_u = kappa for a composed MLP, else the MLP width) + norms 4d + LayerScale 2d
    + per spliced block the same vectors with h = keep. Adapter sites (the refitted or pruned matrices only,
    design_final section 4): both applications' private fc1 / fc2 of a composed pair whose r1 / fc2 is 'untie' (fc1:
    the kappa kept rows; fc2: the ridge targets) and the spliced blocks' fc1 / fc2, ordered by position then fc1, fc2;
    a rank-map 'untie' of a NON-composed pair's fc1 / fc2 is the teacher's own (aligned) matrix, no closed-form error:
    frozen without an adapter, like untied attention (review A30-RA-1). P = sum over sites of (in + out) per adapter
    rank. ViT-L HYB221: F = 18,542,080, P = 80,896 (module docstring "Layout X")."""
    d, hidden = int(d), int(hidden)
    tie_lora = sum(T.spec_lora_params(spec, d, hidden).values())
    vec: Dict[int, int] = {}
    sites = []
    for a, b in spec.pairs:
        e = spec.mlp_entry(a, b)
        h = int(e.kappa) if e is not None else hidden
        for k in (a, b):
            vec[k] = 3 * d + d + h + d + 4 * d + 2 * d
        for m in ('fc1', 'fc2'):
            r = (e.r1 if m == 'fc1' else e.fc2) if e is not None else None     # non-composed pair: no adapter site
            if r == T.UNTIE:
                out_f, in_f = (h, d) if m == 'fc1' else (d, h)
                sites += [dict(block=int(k), matrix=m, out=out_f, inp=in_f, kind='untied ' + m) for k in (a, b)]
    for k, kp in sorted(keep.items()):
        vec[int(k)] = 3 * d + d + int(kp) + d + 4 * d + 2 * d
        sites += [dict(block=int(k), matrix='fc1', out=int(kp), inp=d, kind='spliced fc1'),
                  dict(block=int(k), matrix='fc2', out=d, inp=int(kp), kind='spliced fc2')]
    sites.sort(key=lambda s: (s['block'], s['matrix']))
    P_ = sum(s['out'] + s['inp'] for s in sites)
    vectors = sum(vec.values())
    tied = sorted({int(k) for p in spec.pairs for k in p})
    return dict(F=tie_lora + vectors, P=P_, tie_lora=tie_lora, vectors=vectors, sites=sites,
                positions=sorted(set(tied) | {int(k) for k in keep}), spliced=sorted(int(k) for k in keep),
                tied_applications=len(tied))


def x_adapter_rank(counts: dict, adapter_rank: Optional[int], match_trainable: Optional[int]) -> dict:
    """--adapter-rank r, or --match-trainable N: the largest r >= 0 with F + r P <= N (refused when N < F)."""
    F_, P_ = int(counts['F']), int(counts['P'])
    if match_trainable is not None:
        n = int(match_trainable)
        if n < F_:
            raise ValueError(f'--match-trainable {n:,} < F = {F_:,}, the fixed trainable set of this student (tie '
                             'LoRA, biases, norms and LayerScale of the tied applications and the spliced blocks): '
                             'use --adapter-rank 0 (F trainable, disclosed against the budget) or a larger N')
        r = (n - F_) // P_ if P_ > 0 else 0
        out = dict(rule='--match-trainable N: the largest r with F + r P <= N', target=n)
    else:
        r = int(adapter_rank)
        if r < 0:
            raise ValueError(f'--adapter-rank must be >= 0, got {r}')
        out = dict(rule='--adapter-rank r', target=None)
    out.update(rank=r, F=F_, P=P_, trainable=F_ + r * P_, next_rank=r + 1,
               next_trainable=F_ + (r + 1) * P_ if P_ else None)
    return out


def x_spec_info(spec_text: str, tokens: int, manifest, device: str) -> dict:
    """Everything of a layout-X student spec that needs no model: scalefit's subject grammar (parse_subject; it must
    need admission: a HYB or a width-spliced tied subject), the HYB preflight (scalefit.preflight_hyb) or the TB0 tied
    spec (harness's own tied_spec / tied_rank_map on headfit's namespace), the plan run's recorded geometry, the spliced
    blocks' kept MLP widths (the width plan's plan.npz) and x_counts."""
    SF, HA, WP = _scalefit(), _harness(), _widthprune()
    from research_reset.vodepth import headfit as HF
    s = SF.parse_subject(spec_text)
    if s.get('kind') != 'tied' or not SF.needs_admission(s):
        raise ValueError(f'--student-spec {spec_text!r}: layout X takes a subject that needs admission (HYB tied:...:'
                         'mlp=<composed.json>[:wplan=...] or width-spliced tied:...:wplan=...:wblocks=...; '
                         'scalefit.needs_admission)')
    composed = None
    try:
        if SF.is_hyb(s):
            pre = SF.preflight_hyb(s, int(tokens), manifest, device)
            spec, dims, role, label = pre['spec'], pre['dims'], 'HYB', pre['label']
            splice = [int(k) for k in (pre['blocks'] or [])]
            hp = pre['hp']
            composed = dict(path=str(hp['path']), sha256=hp['file_sha256'], planned_trunk=hp['planned_trunk'],
                            planned_trunk_net=hp['planned_trunk_net'], width_credit=hp['width_credit'])
        else:
            ns = HF._tied_namespace(SF._base_subject(s), int(tokens), manifest, device)
            dims = SF.plan_dims(s['plan_dir'])
            spec = HA.tied_spec(ns, int(dims['depth']), s['metric'], HA.tied_rank_map(ns))
            splice = [int(k) for k in WP._blocks_arg(s['splice']['blocks_text'], int(dims['depth']))]
            role, label = 'TB0', None
    except (OSError, KeyError, TypeError) as e:
        raise ValueError(f'--student-spec {spec_text!r}: {type(e).__name__}: {e}') from None
    if not all(dims.get(k) for k in ('depth', 'd', 'hidden')):
        raise ValueError(f'{s["plan_dir"]}: the plan run records no depth / d / hidden (summary.json result.dims): F '
                         'cannot be computed before the build')
    depth, d, hidden = int(dims['depth']), int(dims['d']), int(dims['hidden'])
    if tuple(spec.blocks) != tuple(range(depth)) or tuple(spec.taps) != tuple(T.default_taps(depth)):
        raise ValueError(f'{spec.label}: layout X needs a full-depth student with the teacher\'s taps (the harness '
                         'reads and the heads read them)')
    tied = {k for p in spec.pairs for k in p}
    if set(splice) & tied:
        raise ValueError(f'spliced blocks {sorted(set(splice) & tied)} are tied in {spec.label}')
    keep, plan = {}, None
    if splice:
        wdir = Path(s['splice']['dir'])
        name = s['splice']['name']
        try:
            if name == 'selected':
                name = (json.loads((wdir / 'summary.json').read_text()).get('result') or {}).get('selected')
            npz = width_plan_npz(wdir)
            plans, _, _ = WP.read_plan_npz(npz)
        except (OSError, ValueError, KeyError) as e:
            raise ValueError(f'--student-spec: width plan {wdir}: {type(e).__name__}: {e}') from None
        if name not in plans:
            raise ValueError(f'--student-spec: width plan {wdir}: plan {s["splice"]["name"]!r} -> {name!r} not in '
                             f'{sorted(plans)}')
        mk = plans[name].mlp_keep
        if tuple(mk.shape) != (depth, hidden):
            raise ValueError(f'{npz}: plan shape {tuple(mk.shape)} != ({depth}, {hidden})')
        keep = {int(k): int(mk[k].sum()) for k in splice}
        plan = dict(dir=str(wdir), name=name, plan_npz_sha256=T.sha256_file(npz),
                    keep={str(k): v for k, v in keep.items()})
    return dict(s=s, spec=spec, role=role, label=label, dims=dims, splice=sorted(splice), keep=keep, plan=plan,
                composed=composed, counts=x_counts(spec, d, hidden, keep))


def check_x_args(args) -> Optional[dict]:
    """Layout X's refusals, before anything is written or loaded (main; Healer.check_new_options repeats them):
    the X options outside --layout X; --layout X without --student-spec / --student-ref, with a trunk source other
    than moge-vitl, --objective taps, without --harness-reads or a read at update 0, with any non-default option the
    spec fixes (X_FIXED), with both or neither of --match-trainable / --adapter-rank, r < 0, a spec that needs no
    admission, a reference row without a recorded backbone sha256, or N < F. Returns x_spec_info + the reference sha256
    and the adapter sizing (None for the other layouts)."""
    a = args
    if a.layout != 'X':
        for k, opt in (('student_spec', '--student-spec'), ('student_ref', '--student-ref'),
                       ('adapter_rank', '--adapter-rank')):
            if getattr(a, k, None) is not None:
                raise ValueError(f'{opt} applies to --layout X only')
        if getattr(a, 'rebuild_base', False):
            raise ValueError('--rebuild-base applies to --layout X only')
        return None
    if not getattr(a, 'student_spec', None):
        raise ValueError('--layout X needs --student-spec (a HYB or width-spliced tied subject, scalefit grammar)')
    if not getattr(a, 'student_ref', None):
        raise ValueError('--layout X needs --student-ref (the harness eval row the student must reproduce: G-A, G-B)')
    if getattr(a, 'trunk_source', 'dinov2') != 'moge-vitl':
        raise ValueError('--layout X needs --trunk-source moge-vitl (the student is a MoGe-2 ViT-L teacher subject)')
    if getattr(a, 'objective', 'taps') != 'heads':
        raise ValueError('--layout X trains with --objective heads only')
    if not getattr(a, 'harness_reads', False) or 0 not in _parse_ints(a.reads):
        raise ValueError('--layout X needs --harness-reads and a read at update 0 (--reads 0,...): the u0 read is the '
                         'admission gate G-B')
    for k, v in X_FIXED.items():
        if getattr(a, k, v) != v:
            raise ValueError(f'--{k.replace("_", "-")} does not apply to --layout X (the student spec fixes the '
                             'construction)')
    mt, ar = getattr(a, 'match_trainable', None), getattr(a, 'adapter_rank', None)
    if (mt is None) == (ar is None):
        raise ValueError('--layout X needs exactly one of --match-trainable N and --adapter-rank r')
    if ar is not None and int(ar) < 0:
        raise ValueError(f'--adapter-rank must be >= 0, got {ar}')
    info = x_spec_info(a.student_spec, int(a.tokens), a.manifest, a.device)
    ref = Path(a.student_ref)
    if not (ref / 'per_image.csv').is_file():
        raise ValueError(f'--student-ref {ref}: not a row directory (no per_image.csv)')
    rsha = _scalefit().ref_backbone_sha(ref)
    if not rsha:
        raise ValueError(f'--student-ref {ref}: the row records no backbone sha256 (harness_row.json / identity.json)')
    info['ref_backbone_sha256'] = rsha
    info['sizing'] = x_adapter_rank(info['counts'], ar, mt)
    return info


def x_available_gb() -> Optional[float]:
    """Available memory (GB): macOS free % (p1.mac_memory) x physical memory; elsewhere SC_AVPHYS_PAGES; None if
    unreadable."""
    try:
        page = os.sysconf('SC_PAGE_SIZE')
        free = P.mac_memory()[1]
        if free is not None:
            return float(free) / 100.0 * page * os.sysconf('SC_PHYS_PAGES') / 1e9
        return page * os.sysconf('SC_AVPHYS_PAGES') / 1e9
    except (ValueError, OSError, AttributeError, TypeError):
        return None


def x_other_mps_jobs() -> List[str]:
    """Other research_reset module processes that may use MPS (command without --device cpu), excluding this process
    and its ancestors (Amendment 26 section 10: never beside another MPS job)."""
    try:
        out = subprocess.run(['ps', '-Ao', 'pid=,ppid=,command='], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError) as e:
        return [f'unknown: ps failed ({type(e).__name__})']
    rows, parent = [], {}
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
            continue
        pid, ppid, cmd = int(parts[0]), int(parts[1]), parts[2]
        parent[pid] = ppid
        rows.append((pid, cmd))
    mine, p = set(), os.getpid()
    while p and p not in mine:
        mine.add(p)
        p = parent.get(p, 0)
    return [cmd[:240] for pid, cmd in rows if pid not in mine and '-m research_reset.' in cmd
            and '--device cpu' not in cmd and '--device=cpu' not in cmd]


def x_preconditions(args, device: torch.device, ckpt_dir: Path) -> dict:
    """materialize's preconditions: >= X_MIN_AVAIL_GB available memory, the disk check for the cache (the campaign
    footprint cap inside the campaign scratch, and --min-disk-free-gb after it), no other MPS job (device mps)."""
    failed = []
    avail = x_available_gb()
    rec = dict(min_available_gb=X_MIN_AVAIL_GB, available_gb=avail)
    if avail is None:
        rec['available_note'] = 'not readable: not checked'
    elif avail < X_MIN_AVAIL_GB:
        failed.append(f'available memory {avail:.1f} GB < {X_MIN_AVAIL_GB} GB')
    p = Path(ckpt_dir)
    while not p.exists() and p != p.parent:
        p = p.parent
    free = shutil.disk_usage(p).free
    rec.update(disk_free_bytes=free, cache_bytes_estimate=X_CACHE_DISK_BYTES,
               min_disk_free_gb=float(args.min_disk_free_gb))
    if free - X_CACHE_DISK_BYTES < float(args.min_disk_free_gb) * 1e9:
        failed.append(f'disk: {free} B free, {X_CACHE_DISK_BYTES} B cache, keep >= {args.min_disk_free_gb} GB')
    if Path(os.path.realpath(ckpt_dir)).is_relative_to(Path(os.path.realpath(SCRATCH))):
        from research_reset.vodepth import assets as A
        try:
            A.footprint(A.SCRATCH, A.DISK_CAP, extra=X_CACHE_DISK_BYTES, min_free=A.MIN_FREE)
            rec['footprint'] = 'within the campaign cap'
        except A.CapExceeded as e:
            failed.append(f'disk cap: {e}')
    if device.type == 'mps':
        jobs = x_other_mps_jobs()
        rec['other_mps_jobs'] = jobs
        if jobs:
            failed.append(f'{len(jobs)} other MPS job(s) running: {jobs[:2]}')
    else:
        rec['other_mps_jobs'] = f'not checked: --device {device.type}'
    rec.update(failed=failed, passed=not failed)
    return rec


def materialize_child(argv: Sequence[str], log: Path) -> int:
    """`python -m research_reset.vodepth.heal materialize ...` in a child process (this interpreter, the repository
    root as working directory), stdout and stderr appended to `log`. Returns its exit code. (Tests replace it by an
    in-process call.)"""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'ab') as fh:
        fh.write(f'# {_now()} {sys.executable} -m research_reset.vodepth.heal {" ".join(argv)}\n'.encode())
        fh.flush()
        p = subprocess.run([sys.executable, '-m', 'research_reset.vodepth.heal', *argv], stdout=fh,
                           stderr=subprocess.STDOUT, cwd=str(REPO), env=dict(os.environ))
    return int(p.returncode)


def _x_mat_name(i: int, m: str, what: str) -> str:
    return f'blocks.{i}.{"attn" if m in ("qkv", "proj") else "mlp"}.{m}.{what}'


def _x_cache_name(i: int, name: str, spliced: bool) -> str:
    """The base_u0 name of parameter `name` of application i: the built backbone's own naming, where a spliced block's
    matrices are nn.Linear '.weight' (the student holds them as private TiedLinear '.shared_weight')."""
    parts = name.split('.')
    if spliced and len(parts) == 3 and parts[1] in T.MATRICES and parts[2] == 'shared_weight':
        name = '.'.join(parts[:2] + ['weight'])
    return f'blocks.{i}.{name}'


@torch.no_grad()
def x_cache_from_backbone(bb: nn.Module, positions: Sequence[int], spliced: Sequence[int]) -> dict:
    """The state of the built backbone's blocks at `positions`, each storage once (the first name of its tie group),
    with the module structure x_assemble rebuilds (per matrix TiedLinear / Linear, shapes, bias, LoRA rank and scale;
    the MLP class, kappa and keep digest of a composed MLP) and the tie groups (names of one Parameter)."""
    blocks = T._blocks(bb)
    spliced = {int(i) for i in spliced}
    structure, groups, tensors = {}, {}, {}
    for i in positions:
        blk = blocks[int(i)]
        if list(blk.named_buffers()):
            raise ValueError(f'block {i} holds buffers: not supported by the base cache')
        mats = {}
        for m in T.MATRICES:
            mod = T._linear(blk, m)
            if isinstance(mod, T.TiedLinear):
                if int(i) in spliced:
                    raise ValueError(f'spliced block {i} {m} is a TiedLinear')
                mats[m] = dict(cls='TiedLinear', weight=list(mod.shared_weight.shape), bias=mod.bias is not None,
                               rank=int(mod.rank), scale=float(mod.scale))
            elif isinstance(mod, nn.Linear):
                if int(i) not in spliced:
                    raise ValueError(f'tied application {i} {m} is an nn.Linear')
                mats[m] = dict(cls='Linear', weight=list(mod.weight.shape), bias=mod.bias is not None, rank=0,
                               scale=0.0)
            else:
                raise TypeError(f'block {i} {m}: {type(mod).__name__}')
        mlp = blk.mlp
        structure[str(int(i))] = dict(
            matrices=mats, spliced=int(i) in spliced, block_class=type(blk).__name__,
            mlp=(dict(cls='ComposedMLP', kappa=int(mlp.kappa), keep_sha256=str(mlp.keep_sha256))
                 if isinstance(mlp, T.ComposedMLP) else dict(cls=type(mlp).__name__)))
        for n, p in blk.named_parameters(remove_duplicate=False):
            name = f'blocks.{int(i)}.{n}'
            groups.setdefault(id(p), []).append(name)
            tensors.setdefault(id(p), p)
    cached = set(groups)
    for j, blk in enumerate(blocks):
        if j not in {int(i) for i in positions} and any(id(p) in cached for p in blk.parameters()):
            raise ValueError(f'block {j} (not cached) shares a parameter with a cached block')
    state = {names[0]: tensors[pid].detach().to('cpu').clone().contiguous() for pid, names in groups.items()}
    return dict(state=state, structure=structure, tie_groups=[names for names in groups.values() if len(names) > 1],
                names=sorted(n for names in groups.values() for n in names))


@torch.no_grad()
def x_reference_outputs(bb: nn.Module, device) -> Tuple[Dict[str, torch.Tensor], dict]:
    """The G-S fingerprint: get_intermediate_layers(n = every block, return_class_token=True) with norm False (block
    outputs) and True (final norm), patch and class tokens, on trunk_equality's seeded input (N(0, 1), seed 0, patch x
    TRUNK_CHECK_GRID pixels) on `device`; CPU copies + record (state_digest)."""
    ps = int(bb.patch_size)
    x = torch.randn(1, 3, TRUNK_CHECK_GRID[0] * ps, TRUNK_CHECK_GRID[1] * ps,
                    generator=torch.Generator().manual_seed(0)).to(device)
    n = list(range(len(T._blocks(bb))))
    out = {}
    for norm in (False, True):
        res = bb.get_intermediate_layers(x, n=n, return_class_token=True, norm=norm)
        for k, (pt, ct) in enumerate(res):
            tag = f'{"norm" if norm else "block"}{k:02d}'
            out[tag + '.patch'] = pt.detach().cpu().clone()
            out[tag + '.cls'] = ct.detach().cpu().clone()
    rec = dict(input=list(x.shape), seed=0, grid=list(TRUNK_CHECK_GRID), device=str(device), outputs=len(out),
               digest=_harness().state_digest(out),
               max_abs=max(float(t.abs().max()) for t in out.values()),
               what='get_intermediate_layers(n = every block, return_class_token=True), norm False and True')
    return out, rec


def x_gs_check(bb: nn.Module, gs: Dict[str, torch.Tensor], device) -> dict:
    """G-S: the export's fingerprint outputs vs the ones materialize recorded: pass iff the same outputs and max |diff|
    <= X_GS_TOL x max |recorded| (finite); bit-equality recorded."""
    out, rec = x_reference_outputs(bb, device)
    if set(out) != set(gs) or any(tuple(out[k].shape) != tuple(gs[k].shape) for k in gs):
        return dict(gate='G-S', passed=False, reason='the outputs differ in names or shapes', digest=rec['digest'])
    worst = max(float((out[k].double() - gs[k].double()).abs().max()) for k in gs)
    ref = max(float(gs[k].double().abs().max()) for k in gs)
    same = all(torch.equal(out[k], gs[k]) for k in gs)
    ok = math.isfinite(worst) and worst <= X_GS_TOL * ref
    return dict(gate='G-S', passed=bool(ok), bit_equal=bool(same), max_abs_diff=worst, max_abs_recorded=ref,
                tol=X_GS_TOL, rule='max |export - recorded| <= X_GS_TOL x max |recorded|', digest=rec['digest'],
                outputs=len(gs), device=str(device))


def x_save_base(path: Path, state: Dict[str, torch.Tensor], gs: Dict[str, torch.Tensor], meta: dict) -> Tuple[int, str]:
    """Atomic weights-only torch.save of {'format', 'state', 'gs', 'meta'}. Returns (bytes, sha256)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    torch.save(dict(format=X_BASE_FORMAT, state=state, gs=gs, meta=meta), part)
    with open(part, 'rb') as f:
        os.fsync(f.fileno())
    os.replace(part, path)
    return path.stat().st_size, sha256_file(path)


def x_load_base(json_path: Path, pt_path: Path, expect: dict) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor],
                                                                        dict]:
    """base_u0.json checked against this run (`expect`: spec, ROW, digests, teacher, tokens), base_u0.pt against its
    recorded sha256, weights-only load, the state and G-S content digests against the record."""
    HA = _harness()
    rec = json.loads(Path(json_path).read_text())
    diff = [k for k, v in expect.items() if rec.get(k) != v]
    if diff:
        raise ValueError(f'{json_path}: the recorded base differs from this run in {diff} (' + '; '.join(
            f'{k}: {str(rec.get(k))[:40]!r} != {str(expect[k])[:40]!r}' for k in diff[:3]) + ')')
    pt_path = Path(pt_path)
    if str(pt_path) != (rec.get('file') or {}).get('path'):
        raise ValueError(f'{json_path}: records the base at {(rec.get("file") or {}).get("path")}, this run reads '
                         f'{pt_path}')
    sha = sha256_file(pt_path)
    if sha != rec['file']['sha256']:
        raise ValueError(f'{pt_path}: sha256 {sha[:12]} != recorded {rec["file"]["sha256"][:12]}')
    obj = torch.load(str(pt_path), map_location='cpu', weights_only=True)
    if obj.get('format') != X_BASE_FORMAT:
        raise ValueError(f'{pt_path}: not a layout-X base ({obj.get("format")!r})')
    state, gs = obj['state'], obj['gs']
    if HA.state_digest(state) != rec['content_digest'] or HA.state_digest(gs) != rec['gs']['digest']:
        raise ValueError(f'{pt_path}: content digests differ from {json_path}')
    return state, gs, rec


@torch.no_grad()
def x_assemble(base, state: Dict[str, torch.Tensor], rec: dict, spec: T.TieSpec) -> HybTrunk:
    """The only assembly of a layout-X student (first run, resume, export): tying's own pieces in the recorded shapes
    over heal's base (per tied pair SharedWeights(shared, untied), tied_application of the base block, ComposedMLP(kappa)
    for a composed MLP; per spliced block a tied_application whose four matrices are private), the base's embedding,
    final norm and every other block; then a strict load of the cached state (every recorded tensor used once, names
    and shapes equal) and the tie groups checked equal to the recorded ones. Returns HybTrunk (frozen, eval) on the
    base's device."""
    positions = [int(i) for i in rec['positions']]
    spliced = {int(i) for i in rec['spliced']}
    struct = rec['structure']
    alias = {n: g[0] for g in rec['tie_groups'] for n in g}
    blocks = T._blocks(base)
    if tuple(spec.blocks) != tuple(range(len(blocks))):
        raise ValueError(f'{spec.label}: layout X needs a full-depth spec on the base\'s {len(blocks)} blocks')
    tied_pos = {spec.blocks.index(k) for p in spec.pairs for k in p}
    if set(positions) != tied_pos | spliced or tied_pos & spliced:
        raise ValueError(f'base positions {positions} != tied {sorted(tied_pos)} + spliced {sorted(spliced)}')

    def get(name):
        c = alias.get(name, name)
        if c not in state:
            raise ValueError(f'{X_BASE_FILE}: no tensor {name}')
        return state[c]

    apps, shared = {}, []
    for a, b in spec.pairs:
        ia, ib = spec.blocks.index(a), spec.blocks.index(b)
        sh, untied = {}, {}
        biases, lora = {'a': {}, 'b': {}}, {'a': {}, 'b': {}}
        for m in T.MATRICES:
            ra, rb = struct[str(ia)]['matrices'][m], struct[str(ib)]['matrices'][m]
            if ra['cls'] != 'TiedLinear' or rb['cls'] != 'TiedLinear':
                raise ValueError(f'pair ({a}, {b}) {m}: the base records {ra["cls"]} / {rb["cls"]}')
            na, nb = _x_mat_name(ia, m, 'shared_weight'), _x_mat_name(ib, m, 'shared_weight')
            if alias.get(na, na) == alias.get(nb, nb):
                sh[m] = get(na)
            else:
                untied[m + '_a'], untied[m + '_b'] = get(na), get(nb)
            for u, i, r in (('a', ia, ra), ('b', ib, rb)):
                biases[u][m] = get(_x_mat_name(i, m, 'bias')) if r['bias'] else None
                if int(r['rank']) > 0:
                    if float(r['scale']) != 1.0:
                        raise ValueError(f'application {i} {m}: LoRA scale {r["scale"]} (tying builds alpha = r)')
                    lora[u][m] = (get(_x_mat_name(i, m, 'lora_A')), get(_x_mat_name(i, m, 'lora_B')))
                else:
                    lora[u][m] = None
        sw = T.SharedWeights(sh, untied)
        priv = ((lambda u: {m: sw.untied[m + '_' + u] for m in T.MATRICES if m + '_' + u in sw.untied}) if untied
                else (lambda u: None))
        for u, i, k in (('a', ia, a), ('b', ib, b)):
            app = T.tied_application(blocks[k], sw, biases[u], lora[u], priv(u))
            mr = struct[str(i)]['mlp']
            if mr['cls'] == 'ComposedMLP':
                app.mlp = T.ComposedMLP(app.mlp.fc1, app.mlp.act, app.mlp.fc2, app.mlp.drop, int(mr['kappa']),
                                        str(mr['keep_sha256']))
            apps[i] = app
        shared.append(sw)
    for i in sorted(spliced):
        mats = struct[str(i)]['matrices']
        if any(mats[m]['cls'] != 'Linear' for m in T.MATRICES):
            raise ValueError(f'spliced block {i}: the base records {[mats[m]["cls"] for m in T.MATRICES]}')
        sw = T.SharedWeights({}, {m + '_s': get(_x_mat_name(i, m, 'weight')) for m in T.MATRICES})
        bias = {m: get(_x_mat_name(i, m, 'bias')) if mats[m]['bias'] else None for m in T.MATRICES}
        apps[i] = T.tied_application(blocks[spec.blocks[i]], sw, bias, {},
                                     {m: sw.untied[m + '_s'] for m in T.MATRICES})
        shared.append(sw)
    # strict load: every parameter of every assembled application from the cache, every cached tensor used
    used, groups = set(), {}
    for i, app in apps.items():
        for n, p in app.named_parameters(remove_duplicate=False):
            cn = _x_cache_name(i, n, i in spliced)
            t = get(cn)
            if tuple(t.shape) != tuple(p.shape) or t.dtype != p.dtype:
                raise ValueError(f'{cn}: base {tuple(t.shape)} {t.dtype} != assembled {tuple(p.shape)} {p.dtype}')
            if p.data_ptr() != t.data_ptr():
                p.copy_(t.to(p.device))
            used.add(cn)
            groups.setdefault(id(p), []).append(cn)
        if list(app.named_buffers()):
            raise ValueError(f'assembled application {i} holds buffers')
    names = set(rec['names'])
    if used != names:
        raise ValueError(f'strict load: {sorted(names - used)[:3]} recorded but not assembled, {sorted(used - names)[:3]} '
                         'assembled but not recorded')
    stored = {alias.get(n, n) for n in used}
    if set(state) != stored:
        raise ValueError(f'strict load: cached tensors {sorted(set(state) - stored)[:3]} unused, '
                         f'{sorted(stored - set(state))[:3]} missing')
    got = sorted(sorted(g) for g in groups.values() if len(g) > 1)
    if got != sorted(sorted(g) for g in rec['tie_groups']):
        raise ValueError('the assembled tie groups differ from the recorded ones')
    dev = next(base.parameters()).device
    for sw in shared:
        sw.to(dev)
    for app in apps.values():
        app.to(dev)
    trunk = HybTrunk(base, [apps.get(i, blocks[k]) for i, k in enumerate(spec.blocks)], spec.taps, spec, shared,
                     positions, sorted(spliced))
    return trunk.requires_grad_(False).eval()


@torch.no_grad()
def _x_weight(mod: T.TiedLinear) -> torch.Tensor:
    """The matrix a module exports: an adapter folded into its own same-shape matrix, W' = cast(W64 + s B64 A64), only
    while B has a non-zero entry (B = 0 keeps W's bytes: no -0.0 -> +0.0); otherwise a copy of W."""
    w = mod.shared_weight.detach()
    if isinstance(mod, AdapterLinear) and int(torch.count_nonzero(mod.lora_B.detach())) > 0:
        w64 = w.cpu().double() + mod.scale * (mod.lora_B.detach().cpu().double() @ mod.lora_A.detach().cpu().double())
        return w64.to(w.dtype).to(w.device).contiguous()
    return w.clone().contiguous()


def _x_linear(mod: T.TiedLinear) -> nn.Linear:
    w = _x_weight(mod)
    lin = nn.Linear(w.shape[1], w.shape[0], bias=mod.bias is not None, device='meta', dtype=w.dtype)
    lin.weight = nn.Parameter(w, requires_grad=False)
    if mod.bias is not None:
        lin.bias = nn.Parameter(mod.bias.detach().clone().contiguous(), requires_grad=False)
    return lin


def _x_private(mod: AdapterLinear) -> T.TiedLinear:
    return T.TiedLinear(nn.Parameter(_x_weight(mod), requires_grad=False),
                        None if mod.bias is None else mod.bias.detach().clone().contiguous())


@torch.no_grad()
def export_x(student: HybTrunk) -> nn.Module:
    """The layout-X student as a backbone of the base's class (the harness reads, `heal export`): the adapted
    applications copied together (one deepcopy, so a pair's shared matrix stays one tensor: the tie factors are NOT
    merged, merging would untie the pair), with every AdapterLinear folded into a plain private TiedLinear (_x_weight),
    every module of a spliced block's matrices back to nn.Linear, every CPULayerNorm an nn.LayerNorm; the embedding,
    final norm and every other block the base's own. At u0 (B = 0) its state is the admitted base's byte for byte."""
    if not isinstance(student, HybTrunk):
        raise TypeError('export_x exports layout-X students only')
    base = student.base
    pos = list(student.adapted)
    spliced = set(student.spliced)
    memo = {}
    for i in pos:
        for mod in student.apps[i].modules():
            if isinstance(mod, T.TiedLinear) and i in spliced:
                memo[id(mod)] = _x_linear(mod)
            elif isinstance(mod, AdapterLinear):
                memo[id(mod)] = _x_private(mod)
            elif isinstance(mod, CPULayerNorm):
                memo[id(mod)] = _plain_layernorm(mod)
    copied = copy.deepcopy(nn.ModuleList([student.apps[i] for i in pos]), memo).requires_grad_(False).eval()
    blocks = list(student.apps)
    for j, i in enumerate(pos):
        blocks[i] = copied[j]
    memo2 = {id(m): m for m in base.children()}
    memo2.update({id(p): p for p in base._parameters.values() if p is not None})
    memo2.update({id(b): b for b in base._buffers.values() if b is not None})
    memo2[id(base.blocks)] = nn.ModuleList(blocks)
    return copy.deepcopy(base, memo2).eval()


@torch.no_grad()
def x_add_adapters(student: HybTrunk, sites: Sequence[dict], rank: int, seed: int) -> List[dict]:
    """Zero-B LoRA adapters (rank r, alpha = r) on the x_counts sites: A ~ U(-1/sqrt(in), 1/sqrt(in)) drawn in float64
    from one CPU generator seeded by `seed`, site by site in x_counts order (position, then fc1, fc2), cast to the model
    dtype; B = 0. Each site must be a private, LoRA-free TiedLinear (a SharedWeights.untied matrix). r = 0: none."""
    if int(rank) <= 0:
        return []
    untied_ids = {id(p) for sw in student.shared for p in getattr(sw, 'untied', {}).values()}
    g = torch.Generator().manual_seed(int(seed))
    out = []
    for s in sites:
        app = student.apps[student.spec.blocks.index(int(s['block']))]
        m = s['matrix']
        mod = T._linear(app, m)
        if type(mod) is not T.TiedLinear or mod.lora_A is not None or id(mod.shared_weight) not in untied_ids:
            raise ValueError(f'adapter site {s["block"]}.{m}: not a private LoRA-free TiedLinear')
        w = mod.shared_weight
        if (int(w.shape[0]), int(w.shape[1])) != (int(s['out']), int(s['inp'])):
            raise ValueError(f'adapter site {s["block"]}.{m}: {tuple(w.shape)} != planned ({s["out"]}, {s["inp"]})')
        n_in = int(w.shape[1])
        A = ((torch.rand(int(rank), n_in, generator=g, dtype=torch.float64) * 2 - 1) / math.sqrt(n_in))
        A = A.to(w.dtype).to(w.device)
        B = torch.zeros(int(w.shape[0]), int(rank), dtype=w.dtype, device=w.device)
        setattr(app.mlp, m, AdapterLinear(w, mod.bias, A, B, alpha=float(rank)))
        out.append(dict(s, rank=int(rank)))
    return out


def cmd_materialize(args) -> int:
    """`heal materialize` (the child process `heal run --layout X` spawns once): build the subject exactly as VOD-E024
    / scalefit did (harness.load_teacher, scalefit.resolve_subject / build_subject with heal's memory guard), gate G-A
    (the built backbone sha256 = the reference row's), and cache the admitted base: <ckpt-dir>/base_u0.pt (the cached
    blocks' state, each storage once, and the G-S fingerprint) and <exp>/base/base_u0.json (structure, tie groups,
    digests, file sha256). Writes <exp>/base/materialize.json in every case. Exit 0 cached, 3 not admitted (no cache),
    4 stopped (preconditions or the memory guard), 130 interrupted, 1 failed."""
    SF, HA = _scalefit(), _harness()
    exp = Path(args.exp_dir)
    bdir = exp / X_BASE_DIR
    bdir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else CKPT_ROOT / exp.name
    rec = dict(command='materialize', time=_now(), pid=os.getpid(), student_spec=args.student_spec,
               student_ref=str(args.student_ref), device=args.device, tokens=int(args.tokens), status='running')
    t0 = time.time()
    status, device = 'failed', None
    teacher = sbb = None
    try:
        info = x_spec_info(args.student_spec, int(args.tokens), args.manifest, args.device)
        ref = Path(args.student_ref)
        rsha = SF.ref_backbone_sha(ref)
        if not rsha:
            raise ValueError(f'--student-ref {ref}: the row records no backbone sha256')
        device = backend.select_device(args.device)
        limits = GuardLimits(
            abort_driver_bytes=None if args.abort_gb is None or args.abort_gb < 0 else args.abort_gb * 1e9,
            max_mem_bytes=None if args.max_mem_gb is None or args.max_mem_gb < 0 else args.max_mem_gb * 1e9,
            min_free_pct=None if args.min_free_pct < 0 else args.min_free_pct,
            max_swap_growth_mib=None if args.max_swap_growth_mib < 0 else args.max_swap_growth_mib,
            swap0_mib=P.mac_memory()[0])
        rec['preconditions'] = pre = x_preconditions(args, device, ckpt_dir)
        if not pre['passed']:
            raise Stop('stopped', 'materialize preconditions: ' + '; '.join(pre['failed']), dict(preconditions=pre))
        guards = []

        def guard(where: str) -> None:
            rep = memory_reading(device)
            guards.append(dict(where=where, rss=rep.get('process_max_rss_bytes'),
                               driver=rep.get('mps_driver_allocated_bytes'), free_pct=rep.get('free_pct')))
            hit = guard_decision(rep, limits, 0)
            if hit:
                raise Stop(hit[0], f'{where}: {hit[1]}', dict(where=where, reading=rep))

        rec['guards'] = guards
        teacher = HA.load_teacher(args.device)
        bb = HA.teacher_backbone(teacher)
        teacher_sha = HA.backbone_digest(bb)
        guard('teacher loaded')
        s = SF.resolve_subject(info['s'], teacher, int(args.tokens), Path(args.manifest), args.device)
        sbb, ident = SF.build_subject(s, teacher, int(args.tokens), Path(args.manifest), device, bdir, guard=guard)
        guard('subject built')
        lab = ident.get('tie_spec')
        if lab is not None and lab != info['spec'].label:
            raise AssertionError(f'built spec {lab} != the spec read from the records {info["spec"].label}')
        ga = dict(gate='G-A', rule='the built backbone sha256 must equal the reference row\'s (scalefit hyb_admit)',
                  reference=str(ref), reference_backbone_sha256=rsha, built_backbone_sha256=ident['backbone_sha256'],
                  passed=bool(rsha == ident['backbone_sha256']))
        rec.update(identity=SF._jsonable(ident), ga=ga, identity_vs_reference=SF.identity_vs_reference(ident, ref),
                   teacher_backbone_sha256=teacher_sha)
        if not ga['passed']:
            status = 'not_admitted'
            print(f'G-A failed: built {ident["backbone_sha256"][:12]} != reference {rsha[:12]} ({ref}): not admitted, '
                  'nothing cached', flush=True)
            return X_CHILD_EXIT[status]
        positions, spliced = info['counts']['positions'], info['counts']['spliced']
        cache = x_cache_from_backbone(sbb, positions, spliced)
        gs, gs_rec = x_reference_outputs(sbb, device)
        HA_digest = HA.state_digest(cache['state'])
        path = ckpt_dir / X_BASE_FILE
        nbytes, fsha = x_save_base(path, cache['state'], gs, dict(student_spec=args.student_spec, student_ref=str(ref),
                                                                    backbone_sha256=ident['backbone_sha256'],
                                                                    content_digest=HA_digest))
        keys = ('composed_sha256', 'mlp_plan_digest', 'rank_map_digest', 'stats_sha256', 'stats_ids_sha256',
                'means_sha256', 'hyb_moments_sha256', 'plan_sha256')
        digests = {k: ident.get(k) for k in keys if ident.get(k) is not None}
        if ident.get('hyb_split'):
            digests['hyb_split_sha256'] = (ident['hyb_split'] or {}).get('split_sha256')
        if ident.get('width_splice'):
            digests['width_splice'] = {k: ident['width_splice'].get(k) for k in
                                       ('dir', 'name', 'plan_sha256', 'plan_digest', 'blocks', 'keep',
                                        'block_comp_digest', 'removed_params')}
        out = dict(format=X_BASE_FORMAT, time=_now(), student_spec=args.student_spec, student_ref=str(ref),
                   spec_label=info['spec'].label, role=info['role'], harness_label=ident.get('harness_label'),
                   tokens=int(args.tokens), device=str(device), teacher_identity=(
                       getattr(teacher, 'harness_record', None) or {}).get('identity'),
                   teacher_backbone_sha256=teacher_sha, ref_backbone_sha256=rsha,
                   backbone_sha256=ident['backbone_sha256'], backbone_params=int(ident['backbone_params']),
                   positions=positions, spliced=spliced, structure=cache['structure'], tie_groups=cache['tie_groups'],
                   names=cache['names'], content_digest=HA_digest,
                   unique_params=int(sum(t.numel() for t in cache['state'].values())),
                   file=dict(path=str(path), sha256=fsha, bytes=int(nbytes)), gs=gs_rec, ga=ga,
                   identity_vs_reference=rec['identity_vs_reference'], digests=digests,
                   deviations=list(ident.get('deviations') or []), counts={k: v for k, v in info['counts'].items()
                                                                           if k != 'sites'},
                   code=HA.code_identity())
        P.atomic_json(bdir / X_BASE_JSON, out)
        rec.update(base=dict(json=str(bdir / X_BASE_JSON), file=out['file'], content_digest=HA_digest,
                             unique_params=out['unique_params']))
        status = 'complete'
        print(f'materialize: {info["spec"].label} admitted (G-A {rsha[:12]}); base cached -> {path} '
              f'({nbytes / 1e6:.1f} MB, sha256 {fsha[:12]})', flush=True)
        return X_CHILD_EXIT[status]
    except Stop as e:
        status = 'stopped'
        rec['stop'] = dict(kind=e.kind, message=str(e), **e.record)
        print(f'STOP ({e.kind}): {e}', file=sys.stderr, flush=True)
        return X_CHILD_EXIT[status]
    except KeyboardInterrupt as e:
        status = 'interrupted'
        rec['stop'] = dict(kind='interrupted', message=str(e) or 'KeyboardInterrupt')
        return X_CHILD_EXIT[status]
    except Exception as e:      # noqa: BLE001  (recorded; exit 1)
        status = 'failed'
        rec.update(error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc())
        traceback.print_exc()
        return X_CHILD_EXIT[status]
    finally:
        teacher = sbb = None    # noqa: F841
        gc.collect()
        if device is not None:
            P.free(device)
        rec.update(status=status, exit_code=X_CHILD_EXIT[status], seconds=time.time() - t0,
                   memory=memory_reading(device) if device is not None else None, time_end=_now())
        P.atomic_json(bdir / 'materialize.json', rec)


# --------------------------------------------------------------------------------------------------------------------
# Loss
# --------------------------------------------------------------------------------------------------------------------
def _norm(h: torch.Tensor, kind: str, final_norm, loss_device) -> torch.Tensor:
    if kind == 'final':                       # the frozen final norm stays on its own device
        return T.tap_norm(h, kind, final_norm).to(loss_device)
    return T.tap_norm(h.to(loss_device), kind)


def token_terms(f: torch.Tensor, g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Patch tokens of (B, 1 + N, d) tensors: mean over tokens of 1 - cos and of ||f - g||^2 / ||g||^2."""
    fp, gp = f[:, 1:], g[:, 1:]
    one_minus_cos = (1 - F.cosine_similarity(fp, gp, dim=-1)).mean()
    rel = (((fp - gp) ** 2).sum(-1) / (gp ** 2).sum(-1).clamp_min(1e-30)).mean()
    return one_minus_cos, rel


@torch.no_grad()
def teacher_states(teacher: T.Trunk, x: torch.Tensor) -> List[torch.Tensor]:
    """states[i] = teacher stream after i applications (states[0] = embedding)."""
    h = teacher.embed(x)
    states = [h]
    for app in teacher.apps:
        h = app(h)
        states.append(h)
    return states


def _apply(app, h, ckpt: bool):
    if ckpt and torch.is_grad_enabled():
        return grad_checkpoint(app, h, use_reentrant=False, preserve_rng_state=False)   # no stochastic layer (eval)
    return app(h)


def student_taps(student: T.Trunk, teacher: T.Trunk, states: Sequence[torch.Tensor], x: torch.Tensor, ckpt: bool,
                 reuse_prefix: bool = True) -> List[torch.Tensor]:
    """Student taps. With reuse_prefix the identical leading applications (same module objects) are taken from the
    teacher's states; otherwise the student embeds the same tensor x itself and runs every application."""
    start = T.common_prefix(student, teacher) if reuse_prefix else 0
    out = {t: states[t] for t in student.taps if t <= start}
    h = states[start] if reuse_prefix else student.embed(x)
    for i in range(start, max(student.taps)):
        h = _apply(student.apps[i], h, ckpt)
        if i + 1 in student.taps:
            out[i + 1] = h
    return [out[t] for t in student.taps]


def heal_loss(student: T.Trunk, teacher: T.Trunk, x: torch.Tensor, norm: str = 'ln', pair_weight: float = 1.0,
              ckpt: bool = True, loss_device=None, reuse_prefix: bool = True) -> Tuple[torch.Tensor, Dict[str, float]]:
    """L_heal for one input tensor x (1, 3, H, W) already on the model device (module docstring). Returns the loss
    (on loss_device) and its terms as floats."""
    loss_device = torch.device(loss_device) if loss_device is not None else x.device
    final = teacher.norm
    states = teacher_states(teacher, x)
    ref = [_norm(states[t], norm, final, loss_device) for t in teacher.taps]
    taps = student_taps(student, teacher, states, x, ckpt, reuse_prefix)
    if len(taps) != len(ref):
        raise ValueError(f'student has {len(taps)} taps, teacher {len(ref)}')
    terms: Dict[str, float] = {}
    total = None
    f_last = None
    for k, (t, g) in enumerate(zip(taps, ref), 1):
        f = _norm(t, norm, final, loss_device)
        omc, rel = token_terms(f, g)
        part = omc + rel
        total = part if total is None else total + part
        terms[f'tap{k}'] = float(part.detach())
        terms[f'cos{k}'] = 1.0 - float(omc.detach())
        terms[f'rel{k}'] = float(rel.detach())
        f_last = f
    cls = 1 - F.cosine_similarity(f_last[:, 0], ref[-1][:, 0], dim=-1).mean()
    total = total + cls
    terms['cls'] = float(cls.detach())
    pairs = pair_positions(student)
    if pair_weight and pairs:
        parts = []
        for a, b, ia, ib in pairs:
            h_in = states[a]                                  # teacher stream entering original block a
            if b == a + 1:
                target = states[b + 1]
            else:                                             # a dropped block sits between a and b (T22)
                with torch.no_grad():
                    target = teacher.apps[b](teacher.apps[a](h_in))
            out = _apply(student.apps[ib], _apply(student.apps[ia], h_in, ckpt), ckpt)
            omc, rel = token_terms(_norm(out, norm, final, loss_device), _norm(target, norm, final, loss_device))
            parts.append(omc + rel)
        stacked = torch.stack(parts)
        pair = stacked.mean()
        total = total + pair_weight * pair
        terms['pair'] = float(pair.detach())
        terms['pair_max'] = float(stacked.detach().max())
    else:
        terms['pair'] = terms['pair_max'] = 0.0
    terms['loss'] = float(total.detach())
    return total, terms


def gradient_check(student: T.Trunk, teacher: T.Trunk, x: torch.Tensor, norm: str = 'ln',
                   tol: float = GRAD_CHECK_TOL) -> dict:
    """Device-vs-CPU gradient check on one sample, run before the first update.

    Segment: the LAST tied pair (a, b) at student applications ia, ib = ia + 1, fed with the teacher's stream entering
    block a, followed by every remaining application up to the last tap (for F9: B17, B18, then the frozen boundary
    blocks B19..B23). Loss = pair term (as in heal_loss) + term(tap k) for every student tap produced inside the
    segment + (1 - cos) of CLS at the last tap, against the teacher's taps. The gradients of the segment's trainable
    parameters on the model device are compared with a CPU fp32 copy of the same applications: relative L2 error
    sqrt(sum (g_dev - g_cpu)^2 / sum g_cpu^2) per parameter kind must be <= tol.
    Review fix: the original check covered one pair's own term only, so a device backward defect in the INPUT gradient
    of the frozen boundary blocks (their LayerNorms keep running on MPS; the S11 defect was only characterised for
    trainable weights) would have gone unnoticed although every tap-4 gradient flows through them.
    Layout D (no tied pair): gradient_check_pruned."""
    if isinstance(student, PrunedTrunk):
        return gradient_check_pruned(student, teacher, x, norm, tol)
    a, b, ia, ib = pair_positions(student)[-1]
    last = max(student.taps)
    seg = list(range(ia, last))
    taps = [(k, t) for k, t in enumerate(student.taps) if t - 1 >= ia]   # tap t = output of application t - 1
    final = teacher.norm
    with torch.no_grad():
        states = teacher_states(teacher, x)
        h_in = states[a]
        target = states[b + 1] if b == a + 1 else teacher.apps[b](teacher.apps[a](h_in))
        tgt_n = _norm(target, norm, final, 'cpu').detach()
        refs = {k: _norm(states[teacher.taps[k]], norm, final, 'cpu').detach() for k, _ in taps}
    del states

    def grads(apps, h, fnorm):
        for app in apps:
            for p in app.parameters():
                p.grad = None
        outs = {}
        for i, app in zip(seg, apps):
            h = app(h)
            outs[i] = h
        omc, rel = token_terms(_norm(outs[ib], norm, fnorm, 'cpu'), tgt_n)
        total = omc + rel
        f_last = None
        for k, t in taps:
            f = _norm(outs[t - 1], norm, fnorm, 'cpu')
            omc, rel = token_terms(f, refs[k])
            total = total + omc + rel
            f_last = f
        total = total + (1 - F.cosine_similarity(f_last[:, 0], refs[taps[-1][0]][:, 0], dim=-1).mean())
        total.backward()
        res = {}
        for i, app in zip(seg, apps):
            for n, p in app.named_parameters():
                if p.requires_grad:
                    res[f'apps.{i}.{n}'] = p.grad.detach().cpu().double().clone()
                    p.grad = None
        return res, float(total.detach())

    dev_apps = [student.apps[i] for i in seg]
    g_dev, l_dev = grads(dev_apps, h_in, final)
    cpu_apps = [copy.deepcopy(app).cpu().float() for app in dev_apps]     # one at a time: bounded device memory
    g_cpu, l_cpu = grads(cpu_apps, h_in.detach().cpu().float(), copy.deepcopy(final).cpu().float())
    del cpu_apps
    kinds = param_kinds(student)
    by: Dict[str, List[float]] = {}
    for k in g_cpu:
        kind = kinds.get(k, 'other')
        num, den = by.get(kind, [0.0, 0.0])
        by[kind] = [num + float(((g_dev[k] - g_cpu[k]) ** 2).sum()), den + float((g_cpu[k] ** 2).sum())]
    rel = {k: math.sqrt(n / d) if d > 0 else (0.0 if n == 0 else float('inf')) for k, (n, d) in by.items()}
    ok = bool(rel) and set(g_dev) == set(g_cpu) and all(v <= tol for v in rel.values())
    return dict(pair=[a, b], applications=[seg[0] + 1, seg[-1] + 1], taps=[t for _, t in taps],
                device=str(x.device), loss_device=l_dev, loss_cpu=l_cpu, n_params=len(g_cpu), rel_l2_by_kind=rel,
                tolerance=tol, passed=ok)


def gradient_check_pruned(student: 'PrunedTrunk', teacher: T.Trunk, x: torch.Tensor, norm: str = 'ln',
                          tol: float = GRAD_CHECK_TOL) -> dict:
    """gradient_check for layout D: segment = the LAST adapted application and every application after it up to the
    last tap (e.g. B22 and the frozen B23), fed with the student's own stream entering it (computed without gradients).
    Loss = term(tap k) for every student tap produced inside the segment + (1 - cos) of CLS at the last tap (no pair
    term: layout D has none). Device gradients vs a CPU fp32 copy, relative L2 per parameter kind <= tol."""
    ia = student.adapted[-1]
    last = max(student.taps)
    seg = list(range(ia, last))
    taps = [(k, t) for k, t in enumerate(student.taps) if t - 1 >= ia]
    final = teacher.norm
    with torch.no_grad():
        states = teacher_states(teacher, x)
        refs = {k: _norm(states[teacher.taps[k]], norm, final, 'cpu').detach() for k, _ in taps}
        start = T.common_prefix(student, teacher)
        h_in = states[min(start, ia)]
        for i in range(min(start, ia), ia):
            h_in = student.apps[i](h_in)
    del states

    def grads(apps, h, fnorm):
        for app in apps:
            for p in app.parameters():
                p.grad = None
        outs = {}
        for i, app in zip(seg, apps):
            h = app(h)
            outs[i] = h
        total, f_last = None, None
        for k, t in taps:
            f = _norm(outs[t - 1], norm, fnorm, 'cpu')
            omc, rel = token_terms(f, refs[k])
            total = omc + rel if total is None else total + omc + rel
            f_last = f
        total = total + (1 - F.cosine_similarity(f_last[:, 0], refs[taps[-1][0]][:, 0], dim=-1).mean())
        total.backward()
        res = {}
        for i, app in zip(seg, apps):
            for n, p in app.named_parameters():
                if p.requires_grad:
                    res[f'apps.{i}.{n}'] = p.grad.detach().cpu().double().clone()
                    p.grad = None
        return res, float(total.detach())

    dev_apps = [student.apps[i] for i in seg]
    g_dev, l_dev = grads(dev_apps, h_in, final)
    cpu_apps = [copy.deepcopy(app).cpu().float() for app in dev_apps]
    g_cpu, l_cpu = grads(cpu_apps, h_in.detach().cpu().float(), copy.deepcopy(final).cpu().float())
    del cpu_apps
    kinds = param_kinds(student)
    by: Dict[str, List[float]] = {}
    for k in g_cpu:
        kind = kinds.get(k, 'other')
        num, den = by.get(kind, [0.0, 0.0])
        by[kind] = [num + float(((g_dev[k] - g_cpu[k]) ** 2).sum()), den + float((g_cpu[k] ** 2).sum())]
    rel = {k: math.sqrt(n / d) if d > 0 else (0.0 if n == 0 else float('inf')) for k, (n, d) in by.items()}
    ok = bool(rel) and set(g_dev) == set(g_cpu) and all(v <= tol for v in rel.values())
    return dict(pair=None, adapted_block=student.spec.blocks[ia], applications=[seg[0] + 1, seg[-1] + 1],
                taps=[t for _, t in taps], device=str(x.device), loss_device=l_dev, loss_cpu=l_cpu,
                n_params=len(g_cpu), rel_l2_by_kind=rel, tolerance=tol, passed=ok)


# --------------------------------------------------------------------------------------------------------------------
# --objective heads: output-level distillation through the frozen MoGe-2 neck and heads (module docstring "Objective")
# --------------------------------------------------------------------------------------------------------------------
def _headfit():
    """headfit (VOD-E021) holds the heads module, its forward and the loss; imported lazily (headfit imports heal)."""
    from research_reset.vodepth import headfit as HF
    return HF


def token_grid_of(x: torch.Tensor, patch: int) -> Tuple[int, int]:
    """(bh, bw) of a backbone input (1, 3, 14 bh, 14 bw)."""
    h, w = int(x.shape[-2]), int(x.shape[-1])
    if h % patch or w % patch:
        raise ValueError(f'input {h} x {w} is not a multiple of the patch {patch}')
    return h // patch, w // patch


def sample_image_hw(params: Optional[dict], x: torch.Tensor) -> Tuple[int, int]:
    """The image size whose aspect the heads' uv planes use: the sample's crop (h, w) in the capped frame (the image
    MoGe would see; = the capped frame, encode_layers's image_hw, without augmentation); else the input's own size."""
    crop = (params or {}).get('crop')
    if crop:
        return int(crop[2]), int(crop[3])
    return int(x.shape[-2]), int(x.shape[-1])


def heads_inputs(taps: Sequence[torch.Tensor], final_norm: nn.Module, n_reg: int,
                 grid: Tuple[int, int]) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """What MoGe-2's DINOv2Encoder hands its output projections and the scale head, from the trunk stream at the tapped
    applications (B, 1 + n_reg + N, d): DinoVisionTransformer.get_intermediate_layers(norm=True, return_class_token=
    True) -> per tap the final norm, class token = token 0, patch tokens = tokens 1 + n_reg.. (registers dropped);
    encode_layers -> (B, N, d).permute(0, 2, 1).unflatten(2, (bh, bw)).contiguous(); the LAST tap's class token feeds
    the scale head. Returns (maps, cls)."""
    maps, cls = [], None
    for h in taps:
        hn = final_norm(h)
        cls = hn[:, 0]
        maps.append(hn[:, 1 + int(n_reg):].permute(0, 2, 1).unflatten(2, (int(grid[0]), int(grid[1]))).contiguous())
    return maps, cls


def heads_raw(heads: nn.Module, taps: Sequence[torch.Tensor], final_norm: nn.Module, n_reg: int,
              grid: Tuple[int, int], image_hw: Tuple[int, int], checkpoint: bool = False) -> dict:
    """Raw MoGe-2 outputs (headfit.head_forward: native head grid, before resize and remap) of a trunk's tap stream."""
    maps, cls = heads_inputs(taps, final_norm, n_reg, grid)
    return _headfit().head_forward(heads, maps, cls, image_hw, checkpoint=checkpoint)


def _outputs_to(out: dict, device) -> dict:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in out.items()}


def teacher_raw(teacher: T.Trunk, heads: nn.Module, states: Sequence[torch.Tensor], x: torch.Tensor,
                image_hw: Tuple[int, int]) -> dict:
    """The distillation target: the unpruned teacher trunk's taps (states) through the frozen neck / heads, no_grad."""
    base = teacher.base
    grid = token_grid_of(x, int(base.patch_size))
    with torch.no_grad():
        return heads_raw(heads, [states[t] for t in teacher.taps], teacher.norm,
                         int(getattr(base, 'num_register_tokens', 0)), grid, image_hw)


def heads_loss(student: T.Trunk, teacher: T.Trunk, heads: nn.Module, x: torch.Tensor, image_hw: Tuple[int, int],
               weights: Dict[str, float], ckpt: bool = True, head_ckpt: bool = False, loss_device=None,
               reuse_prefix: bool = True, return_outputs: bool = False):
    """The --objective heads loss for one input tensor x (1, 3, H, W) on the model device: teacher raw outputs (no
    grad) vs the student's (its taps through the SAME frozen final norm, neck and heads), headfit.frame_losses on
    loss_device, total = headfit.weighted(terms, weights). Returns (loss, terms as floats incl. 'loss')
    [+ (student outputs, teacher outputs) with return_outputs]."""
    HF = _headfit()
    loss_device = torch.device(loss_device) if loss_device is not None else x.device
    if len(student.apps) != len(teacher.apps) or tuple(student.taps) != tuple(teacher.taps):
        raise ValueError(f'--objective heads: the heads read the teacher\'s {len(teacher.apps)} applications and taps '
                         f'{tuple(teacher.taps)}; this student has {len(student.apps)} and taps {tuple(student.taps)}')
    base = teacher.base
    grid = token_grid_of(x, int(base.patch_size))
    n_reg = int(getattr(base, 'num_register_tokens', 0))
    states = teacher_states(teacher, x)
    tgt = teacher_raw(teacher, heads, states, x, image_hw)
    taps = student_taps(student, teacher, states, x, ckpt, reuse_prefix)
    del states
    out = heads_raw(heads, taps, teacher.norm, n_reg, grid, image_hw, checkpoint=head_ckpt)
    terms = HF.frame_losses(_outputs_to(out, loss_device), _outputs_to(tgt, loss_device))
    total = HF.weighted(terms, weights)
    rec = {k: float(v.detach()) for k, v in terms.items()}
    rec['loss'] = float(total.detach())
    if return_outputs:
        return total, rec, out, tgt
    return total, rec


def heads_memory_estimate(head_checkpoint: str = 'off') -> dict:
    """MPS driver estimate of an --objective heads update at ViT-L / 1,200 tokens (HEADS_MEM; module docstring)."""
    m = HEADS_MEM
    added = m['heads_activations_gb'][head_checkpoint] + m['heads_weights_gb'] + m['teacher_heads_forward_gb']
    low = m['e017_tied_driver_gb'] + added
    return dict(tokens=1200, model='MoGe-2 ViT-L', device='mps', head_checkpoint=head_checkpoint,
                basis_e017_tied_driver_gb=m['e017_tied_driver_gb'],
                heads_activations_gb=m['heads_activations_gb'][head_checkpoint], heads_weights_gb=m['heads_weights_gb'],
                teacher_heads_forward_gb=m['teacher_heads_forward_gb'], added_gb=round(added, 3),
                driver_gb=round(low, 2), driver_gb_upper=round(m['e017_tied_driver_gb'] + m['driver_heap_factor'] *
                                                                added, 2),
                abort_gb=12.0, status='estimate (not measured); the MPS smoke run replaces it',
                note=('E017 tied arm measured driver peak (tap loss, gradient checkpointing) + the heads path: '
                      'activations saved for backward per micro-sample (headfit VOD-E021 build / review), the frozen '
                      'heads, the no-grad teacher heads forward; up to driver_heap_factor x the added part as driver '
                      'heap'))


def gradient_check_heads(student: T.Trunk, teacher: T.Trunk, heads: nn.Module, x: torch.Tensor,
                         image_hw: Tuple[int, int], weights: Dict[str, float], tol: float = GRAD_CHECK_TOL) -> dict:
    """Device-vs-CPU gradient check of the --objective heads path on one sample, before the first update.

    Segment: the last tied pair's first application (W / D: the last adapted application) and every application after
    it up to the last tap, fed with the student's own stream entering it (no grad); the taps before the segment are
    that stream's (constants). Loss = headfit.weighted(headfit.frame_losses(student raw outputs, teacher raw outputs))
    on the CPU, the student's outputs through the frozen final norm, neck and heads. The gradients of the segment's
    trainable parameters on the model device are compared with a CPU fp32 copy of the applications, the final norm and
    the heads: relative L2 per parameter kind <= tol. The heads must receive no gradient on either side."""
    HF = _headfit()
    base = teacher.base
    grid = token_grid_of(x, int(base.patch_size))
    n_reg = int(getattr(base, 'num_register_tokens', 0))
    ia = student.adapted[-1] if isinstance(student, PrunedTrunk) else pair_positions(student)[-1][2]
    last = max(student.taps)
    seg = list(range(ia, last))
    final = teacher.norm
    with torch.no_grad():
        states = teacher_states(teacher, x)
        tgt = {k: (None if v is None else v.detach().cpu().float())
               for k, v in teacher_raw(teacher, heads, states, x, image_hw).items()}
        start = min(T.common_prefix(student, teacher), ia)
        pre = {t: states[t] for t in student.taps if t <= start}
        h_in = states[start]
        for i in range(start, ia):
            h_in = student.apps[i](h_in)
            if i + 1 in student.taps:
                pre[i + 1] = h_in
    del states

    def grads(apps, h, fnorm, hd, pre_taps):
        for app in apps:
            for p in app.parameters():
                p.grad = None
        outs = dict(pre_taps)
        for i, app in zip(seg, apps):
            h = app(h)
            if i + 1 in student.taps:
                outs[i + 1] = h
        out = heads_raw(hd, [outs[t] for t in student.taps], fnorm, n_reg, grid, image_hw)
        total = HF.weighted(HF.frame_losses(_outputs_to(out, 'cpu'), tgt), weights)
        total.backward()
        res = {}
        for i, app in zip(seg, apps):
            for n, p in app.named_parameters():
                if p.requires_grad:
                    res[f'apps.{i}.{n}'] = p.grad.detach().cpu().double().clone()
                    p.grad = None
        head_grads = sum(p.grad is not None for p in hd.parameters()) + sum(p.grad is not None
                                                                            for p in fnorm.parameters())
        return res, float(total.detach()), int(head_grads)

    dev_apps = [student.apps[i] for i in seg]
    g_dev, l_dev, hg_dev = grads(dev_apps, h_in, final, heads, pre)
    cpu_apps = [copy.deepcopy(app).cpu().float() for app in dev_apps]
    cpu_heads = copy.deepcopy(heads).cpu().float()
    g_cpu, l_cpu, hg_cpu = grads(cpu_apps, h_in.detach().cpu().float(), copy.deepcopy(final).cpu().float(), cpu_heads,
                                 {t: v.detach().cpu().float() for t, v in pre.items()})
    del cpu_apps, cpu_heads
    kinds = param_kinds(student)
    by: Dict[str, List[float]] = {}
    for k in g_cpu:
        kind = kinds.get(k, 'other')
        num, den = by.get(kind, [0.0, 0.0])
        by[kind] = [num + float(((g_dev[k] - g_cpu[k]) ** 2).sum()), den + float((g_cpu[k] ** 2).sum())]
    rel = {k: math.sqrt(n / d) if d > 0 else (0.0 if n == 0 else float('inf')) for k, (n, d) in by.items()}
    ok = bool(rel) and set(g_dev) == set(g_cpu) and all(v <= tol for v in rel.values()) and hg_dev == hg_cpu == 0
    return dict(objective='heads', start_application=ia + 1, applications=[seg[0] + 1, seg[-1] + 1],
                taps_in_segment=[t for t in student.taps if t - 1 >= ia], taps_before=sorted(pre),
                device=str(x.device), loss_device=l_dev, loss_cpu=l_cpu, n_params=len(g_cpu), rel_l2_by_kind=rel,
                head_or_final_norm_grads=dict(device=hg_dev, cpu=hg_cpu), tolerance=tol, passed=ok)


def check_tie_lr(args) -> None:
    """--tie-lr's argument refusal, before anything is written (main; Healer.check_new_options repeats it)."""
    tie_lr = getattr(args, 'tie_lr', None)
    if tie_lr is None:
        return
    if not (math.isfinite(tie_lr) and tie_lr > 0):
        raise ValueError(f'--tie-lr must be a finite number > 0, got {tie_lr}')
    if not (math.isfinite(args.lr) and args.lr > 0):
        raise ValueError(f'--tie-lr is applied as a multiple of --lr: --lr must be > 0, got {args.lr}')


def tie_group_names(student: nn.Module) -> List[str]:
    """Sorted names of the --tie-lr 'tie' group of the student AS BUILT: lora_A and lora_B of every trainable pair
    whose lora_B has a non-zero entry (closed-form tie init). Call before any optimiser step only."""
    params = dict(student.named_parameters())
    names = []
    for name, p in params.items():
        if name.rsplit('.', 1)[-1] == 'lora_B' and p.requires_grad and bool((p.detach() != 0).any()):
            a = name[:-len('lora_B')] + 'lora_A'
            if a not in params or not params[a].requires_grad:
                raise ValueError(f'--tie-lr: {name} has no trainable {a}')
            names += [a, name]
    return sorted(names)


def tie_group_record(student: nn.Module, names: Sequence[str]) -> dict:
    """The recorded membership: the sorted tie names, their sha256, per-group tensor and parameter counts."""
    names = sorted(names)
    trainable = {n: p.numel() for n, p in student.named_parameters() if p.requires_grad}
    missing = [n for n in names if n not in trainable]
    if missing:
        raise ValueError(f'--tie-lr: recorded tie parameters that are not trainable here: {missing[:4]}')
    if not names:
        raise ValueError('--tie-lr: the tie group is empty: no trainable LoRA pair of this student has a non-zero '
                         'lora_B at update 0 (no closed-form tie initialisation, e.g. layout W or D); drop --tie-lr')
    tie = sum(trainable[n] for n in names)
    return dict(names=names, sha256=hashlib.sha256('\n'.join(names).encode()).hexdigest(),
                tensors=dict(base=len(trainable) - len(names), tie=len(names)),
                params=dict(base=sum(trainable.values()) - tie, tie=tie))


def tie_param_groups(student: nn.Module, names: Sequence[str], lr: float, mult: float) -> List[dict]:
    """AdamW's two groups [base, tie] from the RECORDED tie names (current values are never looked at), each in
    named_parameters order; 'lr' is the first update's lr times the group's 'lr_mult'."""
    names = set(names)
    trainable = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    return [dict(params=[p for n, p in trainable if (n in names) == tie], lr=lr * m, lr_mult=m)
            for tie, m in ((False, 1.0), (True, mult))]


def lr_at(update: int, base_lr: float, warmup: int) -> float:
    """1-based update u: base * min(1, u / warmup) (linear warm-up, then constant)."""
    return base_lr * min(1.0, update / warmup) if warmup > 0 else base_lr


# --------------------------------------------------------------------------------------------------------------------
# Data and augmentation
# --------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AugConfig:
    area: Tuple[float, float] = (0.5, 1.0)
    flip_p: float = 0.5
    brightness: float = 0.1
    contrast: float = 0.1
    saturation: float = 0.1
    enabled: bool = True


IDENTITY_AUG = AugConfig(area=(1.0, 1.0), flip_p=0.0, brightness=0.0, contrast=0.0, saturation=0.0)


def load_rgb(path: Path) -> np.ndarray:
    """The rgb array exactly as p1.load_npz returns it (HxWx3), without reading depth or any other label."""
    with np.load(path, allow_pickle=False) as z:
        rgb = np.asarray(z['rgb'])
    if rgb.ndim == 3 and rgb.shape[0] == 3 and rgb.shape[-1] != 3:
        rgb = rgb.transpose(1, 2, 0)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f'{path}: rgb shape {rgb.shape}')
    return rgb


def augment(rgb: np.ndarray, tokens: int, rng: np.random.Generator, aug: AugConfig = AugConfig(),
            patch: int = 14) -> Tuple[torch.Tensor, dict]:
    """Seeded random resized crop (aspect kept) + flip + mild colour jitter, then p1's resize and normalisation to the
    token grid p1.token_grid(H, W, tokens) of the full image. Returns (x (1, 3, 14 h_p, 14 w_p), parameters)."""
    H, W = rgb.shape[:2]
    hp, wp = P.token_grid(H, W, tokens)
    if aug.enabled:
        a = float(rng.uniform(aug.area[0], aug.area[1]))
        s = math.sqrt(a)
        ch, cw = max(1, min(H, int(round(H * s)))), max(1, min(W, int(round(W * s))))
        y0 = int(rng.integers(0, H - ch + 1))
        x0 = int(rng.integers(0, W - cw + 1))
        flip = bool(rng.random() < aug.flip_p)
        fb = float(rng.uniform(1 - aug.brightness, 1 + aug.brightness))
        fc = float(rng.uniform(1 - aug.contrast, 1 + aug.contrast))
        fs = float(rng.uniform(1 - aug.saturation, 1 + aug.saturation))
    else:
        a, ch, cw, y0, x0, flip, fb, fc, fs = 1.0, H, W, 0, 0, False, 1.0, 1.0, 1.0
    crop = rgb[y0:y0 + ch, x0:x0 + cw]
    x = torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1)[None].to(torch.float32)
    if rgb.dtype == np.uint8:
        x = x / 255.0
    x = F.interpolate(x, size=(hp * patch, wp * patch), mode='bilinear', align_corners=False, antialias=True)
    if flip:
        x = x.flip(-1)
    if (fb, fc, fs) != (1.0, 1.0, 1.0):
        lum = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        x = x * fb
        x = x * fc + (x * lum).sum(1, keepdim=True).mean() * (1 - fc)
        x = x * fs + (x * lum).sum(1, keepdim=True) * (1 - fs)
        x = x.clamp(0.0, 1.0)
    mean = torch.tensor(P.MEAN).view(1, 3, 1, 1)
    std = torch.tensor(P.STD).view(1, 3, 1, 1)
    params = dict(area=a, crop=[y0, x0, ch, cw], flip=flip, brightness=fb, contrast=fc, saturation=fs, grid=[hp, wp])
    return (x - mean) / std, params


class TrainStream:
    """Stateless seeded sample stream over the train frames (module docstring)."""

    def __init__(self, frames: Sequence[P.Frame], tokens: int, seed: int, aug: AugConfig = AugConfig(),
                 source: str = 'dinov2'):
        if not frames:
            raise ValueError('no train frames')
        if source not in TRUNK_SOURCES:
            raise ValueError(f'trunk source {source!r} not in {TRUNK_SOURCES}')
        self.frames = sorted(frames, key=lambda f: f.id)
        self.tokens, self.seed, self.aug = tokens, int(seed), aug
        self.source = source            # 'moge-vitl': the teacher-harness input path (augment_moge)
        self._epoch, self._perm = None, None

    def frame_at(self, s: int) -> P.Frame:
        e, pos = divmod(int(s), len(self.frames))
        if e != self._epoch:
            self._perm = np.random.default_rng([self.seed, 0x5EED, e]).permutation(len(self.frames))
            self._epoch = e
        return self.frames[int(self._perm[pos])]

    def sample(self, s: int) -> Tuple[P.Frame, torch.Tensor, dict]:
        f = self.frame_at(s)
        if self.source == 'moge-vitl':
            x, params = augment_moge(moge_rgb01(f.path), self.tokens,
                                     np.random.default_rng([self.seed, 0xA06, int(s)]), self.aug)
            return f, x, params
        x, params = augment(load_rgb(f.path), self.tokens, np.random.default_rng([self.seed, 0xA06, int(s)]), self.aug)
        return f, x, params


# --------------------------------------------------------------------------------------------------------------------
# Memory guards
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class GuardLimits:
    abort_driver_bytes: Optional[float] = 12e9     # VOD-PREREG E005 / l.4292: abort above 12 GB before update 10
    abort_before_update: int = 10                  # updates 1..10 are checked against abort_driver_bytes
    max_mem_bytes: Optional[float] = 24e9          # p1 --max-rss-gb default: whole-run cap on max RSS and MPS driver
    min_free_pct: Optional[float] = 20.0           # l.4142
    max_swap_growth_mib: Optional[float] = 768.0   # l.4142
    swap0_mib: Optional[float] = None


def memory_reading(device, with_system: bool = True) -> dict:
    """backend.memory_report (max RSS; MPS current and driver allocation) + physical footprint (macOS task_info via
    memprofile.process_memory) + p1.mac_memory (swap used MiB, system free %)."""
    rep = backend.memory_report(device)
    try:
        from research_reset.vodepth import memprofile
        rep['phys_footprint_bytes'] = memprofile.process_memory().get('footprint')
    except Exception:           # noqa: BLE001  (unreadable is recorded as missing, never fatal)
        rep['phys_footprint_bytes'] = None
    if with_system:
        rep['swap_used_mib'], rep['free_pct'] = P.mac_memory()
    return rep


def guard_decision(reading: dict, limits: GuardLimits, update: int) -> Optional[Tuple[str, str]]:
    """(status kind, message) when a registered stop fires for a reading taken during `update` (1-based), else None.
    Missing readings never fire."""
    drv = reading.get('mps_driver_allocated_bytes')
    if (limits.abort_driver_bytes is not None and drv is not None and update <= limits.abort_before_update
            and drv > limits.abort_driver_bytes):
        return 'aborted', (f'MPS driver allocation {drv / 1e9:.2f} GB > {limits.abort_driver_bytes / 1e9:.1f} GB at '
                           f'update {update} (<= {limits.abort_before_update})')
    if limits.max_mem_bytes is not None:
        for key in ('process_max_rss_bytes', 'mps_driver_allocated_bytes'):
            v = reading.get(key)
            if v is not None and v > limits.max_mem_bytes:
                return 'aborted', f'{key} {v / 1e9:.2f} GB > {limits.max_mem_bytes / 1e9:.1f} GB'
    free = reading.get('free_pct')
    if limits.min_free_pct is not None and free is not None and free < limits.min_free_pct:
        return 'stopped', f'system free memory {free}% < {limits.min_free_pct}%'
    swap = reading.get('swap_used_mib')
    if (limits.max_swap_growth_mib is not None and swap is not None and limits.swap0_mib is not None
            and swap - limits.swap0_mib > limits.max_swap_growth_mib):
        return 'stopped', f'swap grew {swap - limits.swap0_mib:.0f} MiB > {limits.max_swap_growth_mib:.0f} MiB'
    return None


# --------------------------------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------------------------------
def trainable_state(student: T.Trunk) -> Dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in student.named_parameters() if p.requires_grad}


def _to_cpu(o):
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().clone()
    if isinstance(o, dict):
        return {k: _to_cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(_to_cpu(v) for v in o)
    return o


def save_checkpoint(path: Path, student: T.Trunk, meta: dict, optimizer=None) -> Tuple[int, str]:
    """Atomic torch.save of {'format', 'trainable': {name: tensor}, 'optimizer': AdamW state_dict or None, 'meta'}.
    Returns (bytes, sha256)."""
    obj = dict(format='vod-heal-ckpt-v1', trainable=trainable_state(student),
               optimizer=None if optimizer is None else _to_cpu(optimizer.state_dict()), meta=meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    torch.save(obj, part)
    with open(part, 'rb') as f:
        os.fsync(f.fileno())
    os.replace(part, path)
    return path.stat().st_size, sha256_file(path)


def load_checkpoint(path: Path, student: T.Trunk, optimizer=None) -> dict:
    """Weights-only load; the trainable names and shapes must match exactly. Returns meta."""
    obj = torch.load(str(path), map_location='cpu', weights_only=True)
    if obj.get('format') != 'vod-heal-ckpt-v1':
        raise ValueError(f'{path}: not a heal checkpoint')
    params = {n: p for n, p in student.named_parameters() if p.requires_grad}
    state = obj['trainable']
    if set(state) != set(params):
        raise ValueError(f'{path}: trainable names differ ({len(set(state) ^ set(params))} mismatches)')
    with torch.no_grad():
        for n, p in params.items():
            if tuple(state[n].shape) != tuple(p.shape):
                raise ValueError(f'{path}: shape of {n} {tuple(state[n].shape)} != {tuple(p.shape)}')
            p.copy_(state[n].to(device=p.device, dtype=p.dtype))
    if optimizer is not None:
        if obj.get('optimizer') is None:
            raise ValueError(f'{path} holds no optimiser state; resume needs latest.pt')
        optimizer.load_state_dict(obj['optimizer'])
    return obj.get('meta', {})


def check_weights_meta(meta: dict, weights_l_sha: Optional[str], path) -> None:
    """The trainable tensors are deltas on top of one DINOv2-L (the shared matrices are built from it), so a checkpoint
    is only meaningful on the base it was trained from. Checkpoints written before this field existed pass."""
    got = meta.get('weights_l_sha256')
    if got and weights_l_sha and got != weights_l_sha:
        raise ValueError(f'{path}: trained on DINOv2-L sha256 {got[:12]}, this run loads {weights_l_sha[:12]}')


# --------------------------------------------------------------------------------------------------------------------
# Probe protocol (VOD-E004 P1d) and closure
# --------------------------------------------------------------------------------------------------------------------
PROTOCOL_KEYS = ('tokens', 'tap_norm', 'lambdas', 'ridge_penalty', 'folds', 'fold_salt', 'min_pixels', 'min_patches',
                 'draws', 'boot_seed', 'subset_salt', 'n_images', 'pool', 'balance', 'roles', 'bucket_range',
                 'no_bucket_filter', 'ids_file', 'group_field')


def _lambdas(text) -> List[float]:
    return [float(v) for v in str(text).split(',') if str(v).strip()]


def protocol_params(cfg: dict) -> dict:
    """Canonical probe parameters from a p1d config.json (vars(args)) or from this runner's own args (same names)."""
    out = {}
    for k in PROTOCOL_KEYS:
        v = cfg.get(k)
        if k == 'lambdas':
            v = _lambdas(v)
        elif k == 'roles':
            v = [r for r in str(v or '').split(',') if r]
        elif k in ('pool', 'ids_file', 'group_field'):
            v = None if v in (None, '') else str(v)
        elif k in ('balance', 'no_bucket_filter'):
            v = bool(v)
        out[k] = v
    return out


# What determines a per-image G given the trunk: these must match for --p1d-ref values to be reused. The selection
# arguments (salt, n_images, pool, roles, buckets, ...) act only through the resulting image list, which is compared
# exactly (ids in order, family, group, fold, labelled-patch count); their differences are reported, not blocking
# (e.g. E004 run with --n-images 104 when exactly 104 dev_select frames exist).
BLOCKING_KEYS = ('tokens', 'tap_norm', 'lambdas', 'ridge_penalty', 'folds', 'fold_salt', 'min_pixels', 'min_patches',
                 'images', 'weights_l_sha256')


def protocol_hash(proto: dict) -> str:
    """sha256 of the blocking part of a probe protocol."""
    core = {k: proto.get(k) for k in BLOCKING_KEYS}
    return hashlib.sha256(json.dumps(core, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class ProbeSet:
    items: List[P.Item]                 # prepared (with targets), in p1d order
    keep: List[P.Item]                  # >= min_patches labelled patches
    folds: List[int]
    groups: List[str]
    fams: List[str]
    excluded: List[dict]
    failures: List[dict]
    skipped: List[dict]
    frames_eligible: int

    @property
    def ids(self) -> List[str]:
        return [it.frame.id for it in self.keep]

    def image_rows(self) -> List[list]:
        return [[it.frame.id, it.frame.dataset, it.frame.group, int(f), int(len(it.y))]
                for it, f in zip(self.keep, self.folds)]


def probe_args(args) -> dict:
    """This run's probe settings under p1d's argument names (the E004 protocol; defaults equal p1d's)."""
    return dict(tokens=args.tokens, tap_norm=args.tap_norm, lambdas=args.lambdas, ridge_penalty=args.ridge_penalty,
                folds=args.folds, fold_salt=args.fold_salt, min_pixels=args.min_pixels, min_patches=args.min_patches,
                draws=args.draws, boot_seed=args.boot_seed, subset_salt=args.probe_salt, n_images=args.probe_n_images,
                pool=None, balance=False, roles='dev_select', bucket_range=f'{P.DEV_SELECT[0]}-{P.DEV_SELECT[1]}',
                no_bucket_filter=False, ids_file=None, group_field=None)


def select_probe(manifest: Path, pa: dict) -> ProbeSet:
    """p1.main's p1d frame selection and preparation, then run_p1d's keep / folds."""
    skipped: List[dict] = []
    lo, hi = (int(v) for v in pa['bucket_range'].split('-'))
    frames = P.load_frames(manifest, None, (lo, hi), [r for r in pa['roles'].split(',') if r], None, P.SALT, None,
                           skipped)
    eligible = len(frames)
    pool = (P.balanced_subset if pa['balance'] else P.hashed_subset)(frames, pa['pool'] or pa['n_images'],
                                                                     pa['subset_salt'])
    frames = pool[:pa['n_images']] if pa['n_images'] else pool
    items, failures = P.prepare(frames, pa['tokens'], True, pa['min_pixels'])
    keep = [it for it in items if it.y is not None and len(it.y) >= pa['min_patches']]
    kept = {it.frame.id for it in keep}
    excluded = [dict(id=it.frame.id, labelled_patches=0 if it.y is None else int(len(it.y)))
                for it in items if it.frame.id not in kept]
    groups = [it.frame.group for it in keep]
    fams = [it.frame.dataset for it in keep]
    n_groups = len(set(zip(fams, groups)))
    if n_groups < pa['folds']:
        raise ValueError(f'probe: {n_groups} groups < {pa["folds"]} folds')
    folds = group_kfold(groups, pa['folds'], salt=pa['fold_salt'], strata=fams)
    return ProbeSet(items, keep, folds, groups, fams, excluded, failures, skipped, eligible)


def my_protocol(pa: dict, probe: ProbeSet, weights_sha: Dict[str, Optional[str]]) -> dict:
    proto = protocol_params(pa)
    proto['images'] = probe.image_rows()
    proto['weights_l_sha256'] = weights_sha.get('l')
    return proto


def load_p1d_ref(ref: Optional[Path], mine: dict, weights_b_sha: Optional[str] = None) -> dict:
    """Per-image G(L) and G(B) (and every other config) from an E004 p1d run directory, if its protocol matches this
    run's exactly. Returns dict(status 'match' | 'mismatch' | 'none' | 'error', reason, per {config: {id: g}},
    differences, hashes)."""
    out = dict(status='none', reason='no --p1d-ref', per={}, differences=[], dir=None if ref is None else str(ref))
    if ref is None:
        return out
    try:
        ref = Path(ref)
        cfg = json.loads((ref / 'config.json').read_text())
        env = json.loads((ref / 'environment.json').read_text()) if (ref / 'environment.json').exists() else {}
        summ = json.loads((ref / 'summary.json').read_text()) if (ref / 'summary.json').exists() else {}
        rows = P.read_csv(ref / 'per_image.csv')
    except Exception as e:      # noqa: BLE001  (recorded; the references are then recomputed)
        out.update(status='error', reason=f'{type(e).__name__}: {e}')
        return out
    per: Dict[str, Dict[str, float]] = {}
    order: Dict[str, List[str]] = {}
    meta: Dict[str, Dict[str, list]] = {}
    for r in rows:              # later rows win (p1d --resume re-runs), first position kept (p1d keep order)
        c, i = r['config'], r['image']
        if i not in per.setdefault(c, {}):
            order.setdefault(c, []).append(i)
        per[c][i] = float(r['g'])
        meta.setdefault(c, {})[i] = [i, r.get('dataset', ''), r.get('group', ''), int(r['fold']),
                                     int(r['n_patches'])]
    theirs = protocol_params(cfg)
    theirs['images'] = [meta['L'][i] for i in order.get('L', [])]
    theirs['weights_l_sha256'] = (env.get('weights', {}).get('dinov2_vitl14') or {}).get('sha256')
    diffs = [k for k in BLOCKING_KEYS if mine.get(k) != theirs.get(k)]
    info = [k for k in sorted(set(mine) | set(theirs)) if k not in BLOCKING_KEYS and mine.get(k) != theirs.get(k)]
    if cfg.get('cmd') not in (None, 'p1d'):
        diffs.insert(0, f'cmd={cfg.get("cmd")}')
    b_sha = (env.get('weights', {}).get('dinov2_vitb14') or {}).get('sha256')
    if weights_b_sha and b_sha and weights_b_sha != b_sha:
        diffs.append('weights_b_sha256')
    out.update(differences=diffs, selection_differences=info, hash_mine=protocol_hash(mine),
               hash_ref=protocol_hash(theirs),
               ref_status=summ.get('status'), weights_b_sha256=b_sha,
               configs=sorted(per))
    if diffs:
        out.update(status='mismatch', reason=f'protocol differs in {diffs}')
        return out
    ids = [row[0] for row in mine['images']]
    out['per'] = {c: v for c, v in per.items() if all(i in v for i in ids)}
    out.update(status='match', reason='protocol hash equal')
    return out


@torch.no_grad()
def fidelity_rows(trunk: T.Trunk, teacher: T.Trunk, probe: ProbeSet, device, norm: str, x_of=None) -> List[dict]:
    """p1.compare of the trunk's normalised taps against untied L on each probe image. x_of(item) -> input tensor
    (default the probe item's own p1 tensor; moge-vitl: the teacher-harness input of the same frame)."""
    rows = []
    for it in probe.keep:
        x = (it.x if x_of is None else x_of(it)).to(device)
        states = teacher_states(teacher, x)
        refs = [P.norm_tap(states[t], norm, teacher.norm) for t in teacher.taps]
        taps = student_taps(trunk, teacher, states, x, ckpt=False)
        rows.append(dict(image=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                         **P.compare([P.norm_tap(t, norm, teacher.norm) for t in taps], refs)))
    return rows


def probe_g(trunk: T.Trunk, probe: ProbeSet, pa: dict, device) -> dict:
    """p1d's per-image probe for one trunk: p1.extract_features + p1.RidgeProbe.fit_predict on the same folds."""
    ridge = P.RidgeProbe(_lambdas(pa['lambdas']), penalty=pa['ridge_penalty'])
    t0 = time.time()
    X = [P.extract_features(trunk, it, device, pa['tap_norm']) for it in probe.keep]
    fx = time.time() - t0
    res = ridge.fit_predict(X, [it.y for it in probe.keep], probe.folds)
    del X
    gc.collect()
    res['features_seconds'], res['probe_seconds'] = fx, time.time() - t0 - fx
    return res


def closure_table(per: Dict[str, Dict[str, float]], probe: ProbeSet, pa: dict) -> dict:
    """p1.probe_summary (same G, bootstrap, CIs and closure as p1d) over L, B and every healed read."""
    s = P.probe_summary(per, probe.ids, probe.groups, pa['draws'], pa['boot_seed'], None, {}, (0,),
                        strata=probe.fams)
    for k in ('rule4', 'rule4_primary', 'notes'):
        s.pop(k, None)
    return s


def rule6(final_read: Optional[dict], truncated: bool, layout: str, target: int, no_probe: bool = False) -> dict:
    """Rule 6 applied verbatim to the read of the trunk that finished its budget (module docstring). Not applicable to
    layouts D and W, to a zero-shot-only run, and with no_probe (--no-probe-reads: no probe G is read)."""
    out = dict(rule=RULE6_TEXT, bar=RULE6_BAR, planned_updates=target, truncated=bool(truncated))
    if layout in UNTIED_LAYOUTS or target <= 0 or no_probe:   # not a rule-6 read (module docstring)
        out.update(decision='not applicable', reason=D_RULE6 if layout == 'D' else W_RULE6 if layout == 'W' else
                   NO_PROBE_RULE6 if no_probe else ZERO_SHOT_RULE6)
        if final_read is not None:
            out.update(update=final_read.get('update'), closure=final_read.get('closure'), gap=final_read.get('gap'))
        return out
    if final_read is None:
        out.update(decision=NOT_DECIDED, reason='no final closure read (run stopped or probe not available)')
        return out
    cl, gap = final_read.get('closure'), final_read.get('gap') or {}
    out.update(update=final_read.get('update'), closure=cl, gap=gap)
    if truncated:
        out.update(decision=NOT_DECIDED, reason=f'P1f truncated at update {final_read.get("update")} of {target}')
    elif not gap or gap.get('point') is None:
        out.update(decision=NOT_DECIDED, reason='probe gap G(B) - G(L) not available')
    elif not gap.get('informative'):
        out.update(decision=NOT_DECIDED, reason='probe uninformative: the 95% CI of G(B) - G(L) includes 0')
    elif gap['point'] <= 0:
        out.update(decision=NOT_DECIDED, reason='anomalous probe: G(B) < G(L) with a CI excluding 0; closure undefined')
    elif cl is None or cl.get('point') is None or not math.isfinite(cl['point']):
        out.update(decision=NOT_DECIDED, reason='closure not computable')
    elif cl['point'] >= RULE6_BAR:
        out.update(decision='pass', reason=f'closure {cl["point"]:.4f} >= {RULE6_BAR}')
    else:
        nxt = NEXT_MILDER.get(layout)
        route = 'not decided until the next milder variant runs (VOD-PREREG E005)'
        if layout == 'F9':
            text = 'F9 failed; F8 not run (cap; owner ruling 6)'
        elif nxt is None:           # review fix: F8 has no successor ("next milder variant None not run here")
            text = f'{layout} failed; no milder variant follows {layout} in the registered order'
            route = ('rule 6: if all variants fail, the tied route stops; report this and ask the owner about a '
                     'DINOv2-B-width design')
        else:
            text = f'{layout} failed; next milder variant {nxt} not run here'
        out.update(decision='fail', reason=f'closure {cl["point"]:.4f} < {RULE6_BAR}', record=text, route=route)
    return out


# --------------------------------------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------------------------------------
def _parse_cell(v):
    """A CsvSink cell back to a value: '' -> None, JSON numbers/lists, else the string."""
    if v is None or v == '':
        return None
    try:
        return json.loads(v)
    except ValueError:
        return v


def _parse_ints(text) -> List[int]:
    return sorted({int(v) for v in str(text).split(',') if str(v).strip()})


def width_plan_npz(plan_dir) -> Path:
    return Path(plan_dir) / 'plan.npz'          # widthprune.PLAN_FILE (no import: widthprune imports heal)


def core_config(args, rank_map_sha256: Optional[str] = None, width_plan_sha256: Optional[str] = None) -> dict:
    """Settings that must not change across --resume. The tie options (TIE_DEFAULTS) are included only when one of them
    differs from its default (then all of them, plus rank_map_sha256, the sha256 of the rank-map file's bytes).
    rank_map_sha256: the digest of the map a run was built with (Healer.save passes the one setup read), so a running
    job's records never depend on the file's later state; None reads the file now (main: config.json, --resume).
    The VOD-E017 options (NEW_DEFAULTS), the VOD-E022b options (E022_DEFAULTS: objective, head_checkpoint) and the
    Amendment 26 option (A26_DEFAULTS: mask_weight_max) are included one by one, only when they differ from their
    default; with --width-plan, width_plan_sha256 (the plan.npz sha256; same convention as rank_map_sha256) is added.
    Layout X's options (X_DEFAULTS: student_spec, student_ref, adapter_rank) follow the same convention; --rebuild-base
    is never part of the identity."""
    skip = {'resume', 'stop_after_updates', 'cmd', 'func', 'rebuild_base'}     # rebuild_base: layout X, not identity
    out = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k not in skip}
    if all(out.get(k, v) == v for k, v in TIE_DEFAULTS.items()):
        for k in TIE_DEFAULTS:
            out.pop(k, None)
    elif out.get('rank_map'):               # missing file: None here; setup then fails with FileNotFoundError
        if rank_map_sha256 is not None:
            out['rank_map_sha256'] = rank_map_sha256
        else:
            out['rank_map_sha256'] = T.sha256_file(out['rank_map']) if Path(out['rank_map']).is_file() else None
    for k, v in (list(NEW_DEFAULTS.items()) + list(E022_DEFAULTS.items()) + list(A26_DEFAULTS.items())
                 + list(X_DEFAULTS.items()) + list(TIE_LR_DEFAULTS.items())):
        if out.get(k, v) == v:
            out.pop(k, None)
    if out.get('width_plan'):
        if width_plan_sha256 is not None:
            out['width_plan_sha256'] = width_plan_sha256
        else:
            npz = width_plan_npz(out['width_plan'])
            out['width_plan_sha256'] = T.sha256_file(npz) if npz.is_file() else None
    return out


class Healer:
    # --objective (VOD-E022b) class defaults: a Healer that never ran __init__'s objective lines behaves as taps
    objective = E022_DEFAULTS['objective']
    head_ckpt = False
    heads = None
    heads_info = None
    head_w = None
    head_w_sha = None
    x_info = None                       # layout X: the student's record (build_x); None for every other layout
    x_pre = None                        # layout X: check_x_args (spec, counts, sizing) before any model
    tie_group = None                    # --tie-lr: the membership record (tie_group_record); None without it

    def __init__(self, args, exp_dir: Path, base_env: Optional[dict] = None, record_dir: Optional[Path] = None):
        """exp_dir holds the result tables (train_log, checkpoints, closure, per_image); record_dir (default exp_dir)
        holds this invocation's environment.json, frames.csv, probe_protocol.json and progress.json, so a later
        `closure` invocation never rewrites the run's own records."""
        self.args = args
        self.out = Path(exp_dir)
        self.rec = Path(record_dir) if record_dir is not None else self.out
        self.base_env = base_env or {}
        self.t_process = time.time()
        self.state = dict(update=0, elapsed_before=0.0, s_updates=[], projection=None, reads_done=[],
                          truncated=False, stops=[])
        self.status = 'failed'
        self.result: Dict[str, object] = {}
        self.ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else CKPT_ROOT / self.out.name
        self.sinks: Dict[str, P.CsvSink] = {}
        self.read_reserve_s = float(args.read_reserve_min) * 60.0
        self.mem_max = dict(mps_driver=0, mps_current=0, phys_footprint=0)
        self.code_digest: Optional[str] = None
        self.whiten_info: Optional[dict] = None     # --whiten on: statistics frames, digest, file (whiten_stats)
        self.whiten_means: Optional[dict] = None    # --tie-metric psc: per-block input means (whiten_stats)
        self.rank_map_info: Optional[dict] = None   # --rank-map: path, file sha256, default rank
        self.source = getattr(args, 'trunk_source', 'dinov2')   # --trunk-source
        self.trunk_info: Optional[dict] = None      # moge-vitl: teacher record, mapping checks, trunk_sha256
        self.width_info: Optional[dict] = None      # layout W: the plan record (load_width_plan)
        self.no_probe = bool(getattr(args, 'no_probe_reads', False))
        self.harness = bool(getattr(args, 'harness_reads', False))
        self.objective = getattr(args, 'objective', E022_DEFAULTS['objective'])     # --objective (VOD-E022b)
        self.head_ckpt = getattr(args, 'head_checkpoint', E022_DEFAULTS['head_checkpoint']) == 'on'
        self.heads = None                           # --objective heads: the frozen teacher neck / heads (setup)
        self.heads_info: Optional[dict] = None      # their record (headfit.check_heads, digest, remap, taps)
        self.head_w: Optional[dict] = None          # weights.json (the Amendment 20 rule on this run's u0 terms)
        self.head_w_sha: Optional[str] = None       # sha256 of weights.json
        self.x_info: Optional[dict] = None          # layout X (build_x); x_pre: check_x_args
        self.x_pre: Optional[dict] = None
        self.x_materialize_record: Optional[dict] = None
        # SIGTERM / SIGINT: raised as KeyboardInterrupt, but deferred inside critical sections (optimiser step + state
        # and log update; checkpoint writes), so a stop never leaves stepped weights recorded at the previous update
        self._defer = 0
        self._pending_signal: Optional[str] = None
        self._closing = False

    @contextlib.contextmanager
    def critical(self):
        """Signals arriving inside are raised (as KeyboardInterrupt) when the outermost critical section ends."""
        self._defer += 1
        try:
            yield
        finally:
            self._defer -= 1
        if self._pending_signal and not self._defer and not self._closing:
            sig, self._pending_signal = self._pending_signal, None
            raise KeyboardInterrupt(sig)

    def on_signal(self, signum, frame):
        """No printing here: a handler that writes while the interrupted code is writing to the same buffered stream
        raises 'reentrant call'."""
        name = signal.Signals(signum).name
        if self._defer or self._closing:
            self._pending_signal = self._pending_signal or f'{name} (deferred to the end of a critical section)'
            return
        raise KeyboardInterrupt(name)

    # -- records ------------------------------------------------------------------------------------------------
    def log(self, msg: str):
        print(f'[{_now()} u={self.state["update"]}] {msg}', flush=True)

    def sink(self, name: str, fields: Sequence[str]) -> P.CsvSink:
        if name not in self.sinks:
            self.sinks[name] = P.CsvSink(self.out / name, fields)
        return self.sinks[name]

    def elapsed(self) -> float:
        return self.state['elapsed_before'] + (time.time() - self.t_process)

    def progress(self, **kw):
        P.atomic_json(self.rec / 'progress.json', dict(time=_now(), update=self.state['update'],
                                                       elapsed_s=self.elapsed(), status=self.status, **kw))

    # -- setup --------------------------------------------------------------------------------------------------
    def setup(self):
        a = self.args
        if a.device not in ('mps', 'cpu'):
            raise ValueError('--device must be mps or cpu (never cuda)')
        self.check_new_options()
        whiten = getattr(a, 'whiten', 'off')
        if whiten not in WHITEN_MODES:
            raise ValueError(f'--whiten {whiten!r} not in {WHITEN_MODES}')
        if whiten == 'on' and a.layout == 'D':
            raise ValueError('--whiten on initialises tied pairs (F9/F8/T24/T22); layout D has no tied pair')
        tie_metric = getattr(a, 'tie_metric', 'meanC')
        ps_eps = float(getattr(a, 'ps_eps', T.PS_EPS))
        rank_map_path = getattr(a, 'rank_map', None)
        if tie_metric not in T.TIE_METRICS:
            raise ValueError(f'--tie-metric {tie_metric!r} not in {T.TIE_METRICS}')
        if not (math.isfinite(ps_eps) and ps_eps > 0):
            raise ValueError(f'--ps-eps must be a finite number > 0, got {ps_eps}')
        if tie_metric != 'meanC':
            if a.layout == 'D':
                raise ValueError(f'--tie-metric {tie_metric} ties pairs; layout D has no tied pair')
            if whiten != 'on':
                raise ValueError(f'--tie-metric {tie_metric} needs the train-frame input statistics: pass --whiten on')
            if a.init != 'aligned+split':
                raise ValueError(f'--tie-metric {tie_metric} is defined for the 2r split: pass --init aligned+split '
                                 f'(got {a.init})')
        elif ps_eps != T.PS_EPS:
            raise ValueError('--ps-eps applies to --tie-metric ps / psc only')
        if rank_map_path and a.layout == 'D':
            raise ValueError('--rank-map sets per-matrix ranks of tied pairs; layout D has no tied pair')
        if int(a.updates) < 0 or any(r < 0 for r in _parse_ints(a.reads)):
            raise ValueError(f'--updates {a.updates} / --reads {a.reads}: updates must be >= 0 (0 = the zero-shot read)')
        self.device = backend.select_device(a.device)          # raises if MPS is unavailable: no silent fallback
        if self.device.type == 'cpu':
            self.log('device cpu: requested explicitly with --device cpu (not a fallback)')
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        self.loss_device = torch.device('cpu') if a.loss_device == 'cpu' else self.device
        self.limits = GuardLimits(
            abort_driver_bytes=None if a.abort_gb is None or a.abort_gb < 0 else a.abort_gb * 1e9,
            abort_before_update=a.abort_before,
            max_mem_bytes=None if a.max_mem_gb is None or a.max_mem_gb < 0 else a.max_mem_gb * 1e9,
            min_free_pct=None if a.min_free_pct < 0 else a.min_free_pct,
            max_swap_growth_mib=None if a.max_swap_growth_mib < 0 else a.max_swap_growth_mib,
            swap0_mib=P.mac_memory()[0])
        # weights (never downloaded)
        if self.source == 'moge-vitl':      # the teacher checkpoint record (sha256 against the pin); loaded below
            from research_reset.vodepth import teacher_eval as TE
            self.moge_record = {k: (str(v) if isinstance(v, Path) else v)
                                for k, v in dict(TE.resolve_weights(MOGE_MODEL, None, 'pinned')).items()}
            self.weights_l = Path(self.moge_record['path'])
        else:
            self.weights_l = P.find_weights(a.weights_l, P.DEFAULT_L, 'VOD_DINOV2_L')
        if self.weights_l is None:
            raise FileNotFoundError(f'DINOv2-L weights not found (--weights-l {a.weights_l}, $VOD_DINOV2_L, '
                                    f'{[str(d) for d in P.DEFAULT_L]}); this tool never downloads')
        self.weights_b = P.find_weights(a.weights_b, P.DEFAULT_B, 'VOD_DINOV2_B')
        if self.weights_b is None and a.weights_b:
            raise FileNotFoundError(f'--weights-b {a.weights_b} does not exist')
        # frames: train (heal) and dev_select (probe); disjoint groups
        skipped: List[dict] = []
        self.train_frames = P.load_frames(Path(a.manifest), None, TRAIN_BUCKETS, ['train'], None, P.SALT, None,
                                          skipped)
        self.pa = probe_args(a)
        self.probe = select_probe(Path(a.manifest), self.pa)
        tg = {(f.dataset, f.group) for f in self.train_frames}
        pg = {(it.frame.dataset, it.frame.group) for it in self.probe.items}
        if tg & pg:
            raise ValueError(f'train and probe frames share groups: {sorted(tg & pg)[:5]}')
        ok, failed = [], []
        for f in self.train_frames:         # every train frame must load (RGB only); failures are recorded
            try:
                load_rgb(f.path)
                ok.append(f)
            except Exception as e:  # noqa: BLE001
                failed.append(dict(id=f.id, path=str(f.path), error=f'{type(e).__name__}: {e}'))
        if not ok:
            raise RuntimeError('no loadable train frames')
        self.train_info = dict(n=len(ok), by_family=P.subset_counts(ok), load_failures=failed,
                               manifest_records_not_ok=skipped, ids_sha256=hashlib.sha256(
                                   '\n'.join(sorted(f.id for f in ok)).encode()).hexdigest())
        aug = AugConfig(area=(a.aug_area_min, a.aug_area_max), flip_p=a.aug_flip, brightness=a.aug_jitter,
                        contrast=a.aug_jitter, saturation=a.aug_jitter, enabled=not a.no_augment)
        self.stream = (TrainStream(ok, a.tokens, a.seed, aug) if self.source == 'dinov2' else
                       TrainStream(ok, a.tokens, a.seed, aug, source=self.source))
        # --whiten on: the statistics frames (train role only; select_stats_frames refuses anything else)
        self.stats_frames = (select_stats_frames(self.stream.frames, getattr(a, 'stats_images', STATS_DEFAULT_IMAGES))
                             if whiten == 'on' else [])
        P._write_table(self.rec / 'frames.csv',
                       [dict(role='train', id=f.id, dataset=f.dataset, group=f.group, bucket=f.bucket, path=str(f.path))
                        for f in self.stream.frames] +
                       [dict(role='probe', id=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                             bucket=it.frame.bucket, path=str(it.frame.path), grid=list(it.grid),
                             kept=int(it.frame.id in set(self.probe.ids))) for it in self.probe.items] +
                       [dict(role='stats', id=f.id, dataset=f.dataset, group=f.group, bucket=f.bucket, path=str(f.path))
                        for f in self.stats_frames])
        self.log(f'train frames {self.train_info["n"]} {self.train_info["by_family"]} ({len(failed)} failed); probe '
                 f'{len(self.probe.keep)} kept of {len(self.probe.items)} prepared ({self.probe.frames_eligible} '
                 f'eligible dev_select)')
        if self.stats_frames:
            self.log(f'whitening statistics frames: {len(self.stats_frames)} train frames '
                     f'{P.subset_counts(self.stats_frames)} (salt {STATS_SALT!r})')
        # environment record (assets.Experiment wrote the base; add weights, frames, code digests)
        wkey = MOGE_WEIGHTS_KEY if self.source == 'moge-vitl' else 'dinov2_vitl14'
        weights = {wkey: self.weights_l}
        if self.weights_b is not None:
            weights['dinov2_vitb14'] = self.weights_b
        from research_reset.vodepth import teacher_eval as TE
        extra = dict(dtype='float32', precision='fp32', seed=a.seed, loss_device=str(self.loss_device),
                     vodepth_sha256_recursive=TE.vodepth_digest(), reasoned_ideas_sha256=TE.reasoned_ideas_sha256(),
                     torch_mps_available=bool(torch.backends.mps.is_available()),
                     git_status_research_reset_depthModelMax=P._git('status', '--porcelain', '--', 'research_reset',
                                                                    'depthModelMax'),
                     train_frames=self.train_info, probe_frames=dict(n=len(self.probe.keep), ids_sha256=hashlib.sha256(
                         '\n'.join(self.probe.ids).encode()).hexdigest()))
        if self.stats_frames:
            extra['whiten_stats_frames'] = dict(n=len(self.stats_frames), by_family=P.subset_counts(self.stats_frames),
                                                salt=STATS_SALT, ids_sha256=hashlib.sha256('\n'.join(
                                                    f.id for f in self.stats_frames).encode()).hexdigest())
        if self.source != 'dinov2':
            extra['trunk_source'] = dict(source=self.source, teacher_weights=self.moge_record,
                                         preprocessing=MOGE_PREPROCESS)
        env = P.environment(self.device, weights, list(self.stream.frames) + [it.frame for it in self.probe.items],
                            extra, self.base_env)
        P.atomic_json(self.rec / 'environment.json', env)
        self.weights_sha = {'l': env['weights'][wkey]['sha256'],
                            'b': (env['weights'].get('dinov2_vitb14') or {}).get('sha256')}
        if self.source == 'moge-vitl' and self.weights_sha['l'] != self.moge_record.get('sha256'):
            raise ValueError(f'{self.weights_l}: sha256 {self.weights_sha["l"][:12]} != resolved teacher record '
                             f'{str(self.moge_record.get("sha256"))[:12]}')
        self.code_digest = (extra['vodepth_sha256_recursive'] or {}).get('combined')
        # models
        t0 = time.time()
        arch = json.loads(a.arch_l) if a.arch_l else None
        if a.layout == 'X':     # the frozen base is built (once) in a child process, before this process loads a model
            self.x_materialize()
        if self.source == 'moge-vitl':
            self.base = self.load_moge_base(arch)
        else:
            self.base = T.load_dinov2(self.weights_l, 'vit_large', torch.float32, arch).to(self.device)
        depth = len(self.base.blocks)
        rank = 'full' if str(a.rank) == 'full' else int(a.rank)
        ln_fix = self.device.type == 'mps' and a.mps_ln_fix == 'cpu'
        if a.layout == 'W':
            rank = self.build_width(rank, ln_fix)
        elif a.layout == 'X':
            self.build_x(ln_fix)
        elif a.layout == 'D':
            self.spec = make_pruned_spec(depth, parse_drops(a.drops or ''), rank)
            self.student, self.teacher, self.model_info = build_pruned_models(self.base, self.spec, self.device,
                                                                              ln_fix, a.seed)
            self.log(f'layout D: drops {self.model_info["pruned"]["drops"]}, adapted blocks '
                     f'{self.model_info["pruned"]["adapted_blocks"]}; --init {a.init} and --pair-weight '
                     f'{a.pair_weight} unused; local term: {D_LOCAL_TERM}')
        else:
            drops = _parse_ints(a.drops) if a.drops else None
            f8 = T.parse_pairs(a.f8_untie)[0] if a.f8_untie else None
            rank_map, self.rank_map_info = (), None
            if rank_map_path:
                if not isinstance(rank, int):
                    raise ValueError('--rank-map needs an integer --rank (the default rank of unlisted matrices)')
                default, rank_map, file_sha = T.load_rank_map(rank_map_path)
                cfg_path = self.out / 'config.json'
                if self.rec == self.out and cfg_path.is_file():    # a run: config.json was written before setup
                    cfg = json.loads(cfg_path.read_text())
                    if 'rank_map_sha256' in cfg and cfg['rank_map_sha256'] != file_sha:
                        raise ValueError(f'{rank_map_path}: the rank-map file changed after config.json was written '
                                         f'(sha256 {str(cfg["rank_map_sha256"])[:12]} recorded, {file_sha[:12]} '
                                         f'now): refusing to build a student config.json does not describe')
                if default is not None and default != rank:
                    raise ValueError(f'--rank {rank} differs from the rank map default_rank {default}: pass --rank '
                                     f'{default} (--rank is the rank of every matrix the map does not list)')
                self.rank_map_info = dict(path=str(rank_map_path), file_sha256=file_sha, default_rank=rank,
                                          default_rank_in_file=default)
            self.spec = make_spec(a.layout, depth, rank, a.init, drops, f8, whiten=whiten == 'on',
                                  tie_metric=tie_metric, ps_eps=ps_eps, rank_map=rank_map)
            # a rank outside 0..r* is refused before the statistics pass records anything (the builder checks again)
            T.check_rank_map_caps(self.spec, self.base.embed_dim, self.base.blocks[0].mlp.fc1.out_features)
            cache = spec_max_rank(self.spec) if self.spec.rank_map else (rank if isinstance(rank, int) else 0)
            tie_log: List[dict] = []
            if self.spec.whiten:        # p1c / p1d '+w': the builder carries the input statistics of the tied blocks
                stats = self.whiten_stats()
                builder = T.TyingBuilder(self.base, stats=stats, max_cached=max(128, 2 * cache),
                                         means=self.whiten_means)
                self.student, self.teacher, self.model_info = build_models(self.base, self.spec, self.device, ln_fix,
                                                                           builder)
                tie_log = builder.tie_log
                del builder, stats      # drops the statistics (1.4 GB for ViT-L F9) and the SVD cache
                self.whiten_means = None
                gc.collect()
            else:
                self.student, self.teacher, self.model_info = build_models(self.base, self.spec, self.device, ln_fix)
        d = self.base.embed_dim
        hidden = self.base.blocks[0].mlp.fc1.out_features
        if isinstance(rank, int) and a.layout != 'X':      # layout X: asserted against x_counts in build_x
            if a.layout == 'W':         # per-block kept widths (build_width_models asserts the same against the build)
                exp = width_trainable(d, self.model_info['width']['hidden_per_block'], rank)
            elif a.layout != 'D' and self.spec.rank_map:
                exp = expected_trainable_spec(self.spec, d, hidden)
            else:
                exp = expected_trainable(d, hidden, rank, len(tied_positions(self.student)))
            assert self.model_info['trainable'] == exp, (self.model_info['trainable'], exp)
        if a.layout not in UNTIED_LAYOUTS and a.layout != 'X':
            self.model_info['tie'] = self.tie_record(d, hidden, tie_log)
        if self.trunk_info is not None:
            self.model_info['trunk_source'] = self.trunk_info
        if self.harness:                # the export needs the teacher's applications and taps (export_backbone)
            if len(self.student.apps) != len(self.teacher.apps) or tuple(self.student.taps) != tuple(self.teacher.taps):
                raise ValueError(f'--harness-reads: the teacher heads read the backbone layers of taps '
                                 f'{tuple(self.teacher.taps)} of {len(self.teacher.apps)} blocks; layout {a.layout} '
                                 f'has {len(self.student.apps)} applications and taps {tuple(self.student.taps)}')
        if self.objective == 'heads':   # the frozen heads read the teacher's tapped layers (module docstring)
            if len(self.student.apps) != len(self.teacher.apps) or tuple(self.student.taps) != tuple(self.teacher.taps):
                raise ValueError(f'--objective heads: the teacher heads read the backbone layers of taps '
                                 f'{tuple(self.teacher.taps)} of {len(self.teacher.apps)} blocks; layout {a.layout} '
                                 f'has {len(self.student.apps)} applications and taps {tuple(self.student.taps)}')
            if self.heads is None:
                raise RuntimeError('--objective heads: the teacher heads were not kept at setup')
            self.mem_estimate = heads_memory_estimate('on' if self.head_ckpt else 'off')
            self.log(f'--objective heads: MPS memory ESTIMATE at ViT-L / 1200 tokens, --head-checkpoint '
                     f'{self.mem_estimate["head_checkpoint"]}: ~{self.mem_estimate["driver_gb"]:.1f} GB driver '
                     f'(up to {self.mem_estimate["driver_gb_upper"]:.1f} GB; E017 tied measured '
                     f'{self.mem_estimate["basis_e017_tied_driver_gb"]} GB + heads activations '
                     f'{self.mem_estimate["heads_activations_gb"]} GB + frozen heads '
                     f'{self.mem_estimate["heads_weights_gb"]} GB + teacher heads forward '
                     f'{self.mem_estimate["teacher_heads_forward_gb"]} GB; early abort {self.mem_estimate["abort_gb"]} '
                     f'GB); {self.mem_estimate["status"]}')
        self.model_info['build_seconds'] = time.time() - t0
        self.log(f'student {self.spec.label}: {self.model_info["trainable"]:,} trainable '
                 f'{ {k: v for k, v in self.model_info["by_kind"].items()} }, unique '
                 f'{self.model_info["student_unique_params"]:,}; teacher {self.model_info["teacher_unique_params"]:,}; '
                 f'LN fix modules {self.model_info["ln_fix_modules"]}; built in {self.model_info["build_seconds"]:.0f}s')
        self.params = [p for n, p in self.student.named_parameters() if p.requires_grad]
        opt_params = self.params if getattr(a, 'tie_lr', None) is None else self.setup_tie_groups()
        self.opt = torch.optim.AdamW(opt_params, lr=lr_at(1, a.lr, a.warmup), betas=(0.9, 0.999), eps=1e-8,
                                     weight_decay=0.0)
        rep = memory_reading(self.device)
        self.log(f'memory after build: {rep}')
        # probe references
        self.my_proto = my_protocol(self.pa, self.probe, self.weights_sha)
        self.ref = load_p1d_ref(Path(a.p1d_ref) if a.p1d_ref else None, self.my_proto, self.weights_sha.get('b'))
        self.log(f'p1d reference: {self.ref["status"]} ({self.ref["reason"]})')
        P.atomic_json(self.rec / 'probe_protocol.json', dict(protocol=self.my_proto, hash=protocol_hash(self.my_proto),
                                                             ref={k: v for k, v in self.ref.items() if k != 'per'},
                                                             excluded=self.probe.excluded,
                                                             load_failures=self.probe.failures,
                                                             manifest_records_not_ok=self.probe.skipped))

    def setup_tie_groups(self) -> List[dict]:
        """--tie-lr: the two AdamW groups. The membership is the one config.json already records (--resume), else the
        student-as-built's (tie_group_names), which is then added to config.json before any optimiser step. A record
        that differs from this build's membership is refused."""
        a = self.args
        mine = tie_group_record(self.student, tie_group_names(self.student))
        cfg_path = self.out / 'config.json'
        cfg = json.loads(cfg_path.read_text()) if self.rec == self.out and cfg_path.is_file() else None
        rec = None if cfg is None else cfg.get('tie_group')
        if rec is not None:
            self.check_tie_record(cfg.get('tie_lr'), rec, mine, cfg_path)
        self.tie_group = rec or mine
        if cfg is not None and rec is None:
            P.atomic_json(cfg_path, dict(cfg, tie_group=self.tie_group))
        mult = a.tie_lr / a.lr
        n = self.tie_group['params']
        self.log(f'param groups: base {n["base"]} params lr x1, tie {n["tie"]} params lr x{mult:g}')
        return tie_param_groups(self.student, self.tie_group['names'], lr_at(1, a.lr, a.warmup), mult)

    def check_tie_record(self, tie_lr, rec: Optional[dict], mine: Optional[dict], path) -> None:
        """Refuse a recorded (tie_lr, membership) that is not this run's: another tie_lr, another or inconsistent
        membership sha256, or --tie-lr on one side only."""
        want = getattr(self.args, 'tie_lr', None)
        if tie_lr != want:
            raise ValueError(f'{path}: recorded tie_lr {tie_lr}, this run has --tie-lr {want}')
        if want is None:
            return
        sha = None if not rec else hashlib.sha256('\n'.join(rec.get('names') or []).encode()).hexdigest()
        if sha is None or sha != rec.get('sha256') or sha != mine['sha256']:
            raise ValueError(f'{path}: recorded tie group membership (sha256 {str((rec or {}).get("sha256"))[:12]}) '
                             f'is not this run\'s (sha256 {mine["sha256"][:12]})')

    def check_new_options(self) -> None:
        """Refuse VOD-E017 option combinations that are undefined, before anything is loaded or written."""
        a = self.args
        g = lambda k: getattr(a, k, NEW_DEFAULTS.get(k))     # noqa: E731
        if self.source not in TRUNK_SOURCES:
            raise ValueError(f'--trunk-source {self.source!r} not in {TRUNK_SOURCES}')
        if self.source != 'dinov2' and a.weights_l:
            raise ValueError('--weights-l is the DINOv2-L file of --trunk-source dinov2; moge-vitl loads the pinned '
                             'MoGe-2 ViT-L teacher (harness.load_teacher)')
        if a.layout == 'W':
            if not g('width_plan'):
                raise ValueError('--layout W needs --width-plan (a harness or widthprune plan run directory)')
            if getattr(a, 'whiten', 'off') != 'off' or getattr(a, 'tie_metric', 'meanC') != 'meanC' or \
                    getattr(a, 'rank_map', None) or a.drops or a.f8_untie:
                raise ValueError('--layout W has no tied pair and no drop: --whiten, --tie-metric, --rank-map, --drops '
                                 'and --f8-untie do not apply')
            if g('match_trainable') is None and str(a.rank) == 'full':
                raise ValueError('--layout W needs an integer --rank (or --match-trainable)')
        else:
            for k, opt in (('width_plan', '--width-plan'), ('width_plan_name', '--width-plan-name'),
                           ('match_trainable', '--match-trainable')):
                if g(k) is not None and not (k == 'match_trainable' and a.layout == 'X'):   # X: its adapter rank
                    raise ValueError(f'{opt} applies to --layout W only')
        if g('width_plan_name') is not None and not g('width_plan'):
            raise ValueError('--width-plan-name needs --width-plan')
        if g('match_trainable') is not None and int(g('match_trainable')) < 1:
            raise ValueError(f'--match-trainable must be >= 1, got {g("match_trainable")}')
        if g('harness_reads') and self.source != 'moge-vitl':
            raise ValueError('--harness-reads reads the student through the MoGe-2 teacher heads: it needs '
                             '--trunk-source moge-vitl')
        if self.objective not in OBJECTIVES:
            raise ValueError(f'--objective {self.objective!r} not in {OBJECTIVES}')
        hc = getattr(a, 'head_checkpoint', E022_DEFAULTS['head_checkpoint'])
        if hc not in HEAD_CHECKPOINT_MODES:
            raise ValueError(f'--head-checkpoint {hc!r} not in {HEAD_CHECKPOINT_MODES}')
        if self.objective == 'heads' and self.source != 'moge-vitl':
            raise ValueError('--objective heads distils through the MoGe-2 teacher neck and heads: it needs '
                             '--trunk-source moge-vitl')
        if hc != 'off' and self.objective != 'heads':
            raise ValueError('--head-checkpoint applies to --objective heads only')
        mwm = getattr(a, 'mask_weight_max', A26_DEFAULTS['mask_weight_max'])
        if mwm is not None:                 # --mask-weight-max (VOD-PREREG Amendment 26 section 5)
            if self.objective != 'heads':
                raise ValueError('--mask-weight-max caps the heads-loss mask weight: it applies to --objective heads '
                                 'only')
            _headfit().check_mask_weight_max(mwm)
        check_tie_lr(a)
        self.x_pre = check_x_args(a)        # layout X (main already refused before writing; None otherwise)

    def load_moge_base(self, arch: Optional[dict]) -> nn.Module:
        """--trunk-source moge-vitl: harness.load_teacher / teacher_backbone, the strict state-dict mapping into heal's
        ViT module, the bit-exact self-check on the device, the trunk digest; the teacher is released afterwards."""
        from research_reset.vodepth import harness as HA
        t0 = time.time()
        teacher = HA.load_teacher(self.device)
        bb = HA.teacher_backbone(teacher)
        enc = encoder_of(teacher)
        depth = len(bb.blocks)
        taps = [t - 1 for t in T.default_taps(depth)]
        tapped = None if enc is None else enc.intermediate_layers
        tapped = (list(range(depth - tapped, depth)) if isinstance(tapped, int) else
                  None if tapped is None else [int(v) for v in tapped])
        if tapped != taps:
            raise ValueError(f'teacher encoder taps {tapped} (0-based) != the L_heal taps {taps} (tying.default_taps '
                             f'- 1): the heal taps must be the layers the teacher heads read')
        mean_std = None
        if enc is not None and hasattr(enc, 'image_mean'):
            mean_std = dict(mean=[float(v) for v in enc.image_mean.detach().cpu().flatten()],
                            std=[float(v) for v in enc.image_std.detach().cpu().flatten()])
            same = (torch.equal(enc.image_mean.detach().cpu().float(), torch.tensor(MOGE_MEAN).view(1, 3, 1, 1)) and
                    torch.equal(enc.image_std.detach().cpu().float(), torch.tensor(MOGE_STD).view(1, 3, 1, 1)))
            if not same:
                raise ValueError(f'teacher encoder normalisation {mean_std} != heal moge path {MOGE_MEAN} / {MOGE_STD}')
        base = map_teacher_backbone(bb, arch).to(self.device)
        check = trunk_equality(bb, base, self.device)
        if not check['passed']:
            raise RuntimeError(f'the mapped trunk is not bit-exact against the teacher backbone: {check}')
        digest = trunk_digest(base)
        self.trunk_info = dict(
            source='moge-vitl', teacher_weights={k: self.moge_record.get(k) for k in ('path', 'sha256',
                                                                                      'expected_sha256', 'source')},
            loader='harness.load_teacher(device); harness.teacher_backbone(teacher)',
            mapping=('strict load_state_dict of the teacher backbone state into tying.build_vit(' +
                     ('custom arch' if arch else "'vit_large'") + '), fp32'),
            config=trunk_config(base), teacher_class=f'{type(bb).__module__}.{type(bb).__name__}',
            heal_class=f'{type(base).__module__}.{type(base).__name__}', params=full_params(base),
            trunk_sha256=digest, equality=check, teacher_tapped_layers=tapped, encoder_normalisation=mean_std,
            preprocessing=MOGE_PREPROCESS, seconds=time.time() - t0)
        self.trunk_sha = digest
        if self.objective == 'heads':       # --objective heads: the frozen neck / heads, kept on the model device
            self.keep_teacher_heads(teacher, taps)
        self.log(f'trunk source moge-vitl: teacher backbone {type(bb).__name__} ({full_params(base):,} params, sha256 '
                 f'{digest[:12]}) mapped bit-exactly ({check["layers"]} blocks, max |diff| {check["max_abs_diff"]}); '
                 f'teacher released ({time.time() - t0:.0f}s)')
        del teacher, bb, enc
        gc.collect()
        P.free(self.device)
        return base

    def keep_teacher_heads(self, teacher, taps: Sequence[int]) -> None:
        """--objective heads: a deep copy of the teacher's modules outside the backbone (headfit.Heads), checked equal
        to the teacher's own parameters (headfit.check_heads: names, shapes, values, count), eval mode, frozen."""
        HF = _headfit()
        if tuple(HF.LOSS_TERMS) != HEAD_TERMS:
            raise AssertionError(f'headfit.LOSS_TERMS {HF.LOSS_TERMS} != heal HEAD_TERMS {HEAD_TERMS}')
        model = getattr(teacher, 'm', teacher)
        heads = HF.Heads(model, copy_modules=True).eval().requires_grad_(False)
        info = HF.check_heads(heads, model)
        if heads.remap_output != 'exp':
            raise ValueError(f'--objective heads: the points loss is L1 on the raw (x/z, y/z, log z) output of remap '
                             f"'exp'; this teacher remaps {heads.remap_output!r}")
        if list(heads.tapped) != list(taps):
            raise ValueError(f'teacher heads read layers {heads.tapped}, the heal taps are {list(taps)}')
        self.heads = heads.to(self.device)
        self.heads_info = dict(info, sha256=HF.heads_digest(self.heads), loss_version=HF.LOSS_VERSION,
                               source='headfit.Heads(teacher model): deep copy of encoder.output_projections, neck, '
                                      'points / normal / mask heads, scale head; eval, requires_grad False',
                               trainable=0, target=HEADS_TARGET)
        self.log(f'--objective heads: frozen teacher neck / heads kept ({info["params"]:,} params, modules '
                 f'{info["modules"]}, sha256 {self.heads_info["sha256"][:12]})')

    def check_heads_frozen(self, where: str) -> None:
        """The frozen neck / heads are bit-identical to setup's and hold no gradient (a milestone guard)."""
        HF = _headfit()
        bad = [n for n, p in self.heads.named_parameters() if p.requires_grad or p.grad is not None]
        sha = HF.heads_digest(self.heads)
        if bad or sha != self.heads_info['sha256']:
            raise RuntimeError(f'{where}: the frozen teacher neck / heads changed (sha256 {sha[:12]} != '
                               f'{self.heads_info["sha256"][:12]}) or hold gradients {bad[:3]}')

    def config_sha256(self) -> str:
        """sha256 of the core configuration (core_config with the file digests setup read), as checkpoints record it."""
        return hashlib.sha256(json.dumps(
            core_config(self.args, (self.rank_map_info or {}).get('file_sha256'),
                        (self.width_info or {}).get('plan_npz_sha256')), sort_keys=True,
            default=str).encode()).hexdigest()

    def u0_head_terms(self) -> Tuple[Dict[str, float], List[str]]:
        """Mean per-term heads loss over update 1's samples (s = 0..accum-1) with the student as built, no_grad."""
        a = self.args
        accum = int(a.accum)
        unit = {k: 1.0 for k in HEAD_TERMS}
        acc: Dict[str, float] = {}
        frames = []
        with torch.no_grad():
            for s in range(accum):
                frame, x, prm = self.stream.sample(s)
                frames.append(frame.id)
                _, terms = heads_loss(self.student, self.teacher, self.heads, x.to(self.device),
                                      sample_image_hw(prm, x), unit, False, False, self.loss_device)
                for k in HEAD_TERMS:
                    if k in terms:
                        acc[k] = acc.get(k, 0.0) + terms[k] / accum
        P.free(self.device)
        return acc, frames

    def head_weights(self) -> dict:
        """--objective heads: weights.json (module docstring "weights"). Computed once, before any optimiser step, on
        this run's u0 first-batch terms; afterwards restored (rule, loss version and config checked), never recomputed."""
        HF = _headfit()
        path = self.out / HEAD_WEIGHTS_FILE
        cfg_sha = self.config_sha256()
        mwm = getattr(self.args, 'mask_weight_max', A26_DEFAULTS['mask_weight_max'])    # Amendment 26 section 5
        if path.is_file():
            w = json.loads(path.read_text())
            problems = []
            if w.get('loss_version') != HF.LOSS_VERSION:
                problems.append('loss_version')
            if w.get('config_sha256') != cfg_sha:
                problems.append('config_sha256')
            if w.get('mode') != HEAD_WEIGHT_MODE or HF.weights_rule(
                    w.get('terms_u0'), HEAD_WEIGHT_MODE, mask_max=w.get('mask_weight_max')).get('weights') != \
                    w.get('weights'):
                problems.append('weights (not the rule on the recorded u0 terms)')
            if w.get('mask_weight_max') != mwm:
                problems.append(f'mask_weight_max (recorded {w.get("mask_weight_max")!r}, this run {mwm!r})')
            if problems:
                raise ValueError(f'{path}: recorded weights differ from this run in {problems}: refusing to train with '
                                 'weights this run did not compute')
            source = 'restored'
        else:
            started = (any(r['path'].endswith('latest.pt') for r in P.read_csv(self.out / 'checkpoints.csv'))
                       or bool(P.read_csv(self.out / 'train_log.csv')))
            if started:
                raise ValueError(f'{path} is missing but the run has trained: the loss weights cannot be recomputed '
                                 'after update 0 (refused)')
            t0 = time.time()
            terms0, frames = self.u0_head_terms()
            w = HF.weights_rule(terms0, HEAD_WEIGHT_MODE, mask_max=mwm)
            w.update(reference='this run: the student as built (u0) and the frozen teacher heads, update 1\'s samples',
                     reference_samples=list(range(int(self.args.accum))), reference_frames=frames,
                     loss_version=HF.LOSS_VERSION, ratio_limit=HF.WEIGHT_RATIO, config_sha256=cfg_sha,
                     registration='VOD-PREREG Amendment 20 section 1 / Amendment 21 (E022b)' + (
                         '' if mwm is None else ' / Amendment 26 section 5 (mask weight cap)'), time=_now(),
                     seconds=time.time() - t0)
            P.atomic_json(path, w)
            source = 'computed'
        self.head_w = w
        self.head_w_sha = sha256_file(path)
        self.log(f'loss weights ({source}; {w["applied"]}, u0 terms {w["terms_u0"]}, ratio {w["ratio"]}): '
                 f'{w["weights"]} (sha256 {self.head_w_sha[:12]})' +
                 ('' if mwm is None else f'; mask weight capped at --mask-weight-max {mwm!r}'))
        return w

    def objective_meta(self) -> dict:
        """Checkpoint meta of --objective heads (absent for taps, so a default checkpoint keeps its keys)."""
        if self.objective != 'heads':
            return {}
        return dict(objective='heads', loss_version=_headfit().LOSS_VERSION, head_weights_sha256=self.head_w_sha,
                    heads_sha256=(self.heads_info or {}).get('sha256'),
                    head_checkpoint='on' if self.head_ckpt else 'off')

    def check_objective_meta(self, meta: dict, path) -> None:
        """Refuse a checkpoint trained with another objective, loss version, weights file or teacher heads."""
        mine = self.objective_meta()
        if meta.get('objective', 'taps') != self.objective:
            raise ValueError(f'{path}: trained with --objective {meta.get("objective", "taps")}, this run is '
                             f'--objective {self.objective}')
        for k in ('loss_version', 'head_weights_sha256', 'heads_sha256'):
            if meta.get(k) != mine.get(k):
                raise ValueError(f'{path}: trained with {k} {str(meta.get(k))[:16]}, this run has '
                                 f'{str(mine.get(k))[:16]} (weights.json / heads changed?)')

    def trunk_identities(self) -> List[str]:
        """The identities a teacher-harness plan may carry for this run's trunk."""
        out = [f'sha256:{self.weights_sha.get("l")}']
        if getattr(self, 'trunk_sha', None):
            out.append(f'injected:{self.trunk_sha}')
        return out

    def build_width(self, rank, ln_fix: bool):
        """Layout W: plan, rank (--match-trainable), student, teacher and model info. Returns the rank used."""
        a = self.args
        depth = len(self.base.blocks)
        d = int(self.base.embed_dim)
        plan, means, rec, plan_fc2 = load_width_plan(a.width_plan, self.base, getattr(a, 'width_plan_name', None),
                                                     self.source, self.trunk_identities(), self.weights_sha.get('l'))
        hidden = width_hidden(plan)
        mt = None
        if getattr(a, 'match_trainable', None) is not None:
            mt = match_rank(d, hidden, int(a.match_trainable))
            mt['rank_argument_ignored'] = str(a.rank)
            rank = mt['rank']
        if not isinstance(rank, int):
            raise ValueError('--layout W needs an integer --rank')
        self.width_info = rec
        self.spec = width_spec(plan, depth, rank)
        self.student, self.teacher, self.model_info = build_width_models(self.base, plan, means, rank, ln_fix, a.seed,
                                                                         plan_fc2)
        self.model_info['width'].update(plan=rec, match_trainable=mt)
        if mt is not None:
            assert self.model_info['trainable'] == mt['trainable'] <= mt['target'], (self.model_info['trainable'], mt)
        self.log(f'layout W: plan {rec["name"]} ({rec["kind"]}, digest {rec["digest"][:12]}, keep {rec["keep_min"]}-'
                 f'{rec["keep_max"]}), rank {rank}' + (f' (--match-trainable {mt["target"]:,}: {mt["trainable"]:,} '
                                                       f'trainable; rank {mt["next_rank"]} would train '
                                                       f'{mt["next_trainable"]:,})' if mt else '') +
                 f'; merged backbone {self.model_info["width"]["planned_backbone"]:,}; local term: {W_LOCAL_TERM}')
        return rank

    def tie_record(self, d: int, hidden: int, tie_log: Sequence[dict]) -> dict:
        """summary.json['model']['tie']: the tie metric, its ridge, the rank map and the exact parameter accounting
        (tying.spec_trunk_params, asserted equal to the built student's unique parameters when a rank map is used)."""
        spec = self.spec
        planned = T.spec_trunk_params(spec, d, hidden, n_pos=int(self.base.pos_embed.shape[1]),
                                      patch=int(self.base.patch_size))
        built = int(self.model_info['student_unique_params'])
        if spec.rank_map:
            assert planned == built, (planned, built)
        rec = dict(metric=spec.tie_metric, ps_eps=None if spec.tie_metric == 'meanC' else spec.ps_eps,
                   ridge=(None if spec.tie_metric == 'meanC' else
                          'C_u + ps_eps tr(C_u)/d I' + (' on Sigma_u = C_u - mu_u mu_u^T' if spec.tie_metric == 'psc'
                                                        else '')),
                   bias_refit=spec.tie_metric == 'psc', planned_unique_params=planned, student_unique_params=built,
                   rank_map=None)
        if spec.rank_map:
            entries = [dict(pair=f'{a}-{b}', matrix=m, rank=v) for (a, b), m, v in spec.rank_map]
            rec['rank_map'] = dict(self.rank_map_info or {}, digest=spec.rank_map_digest, entries=entries,
                                   n_untied=sum(e['rank'] == T.UNTIE for e in entries),
                                   lora_params_per_application=T.spec_lora_params(spec, d, hidden))
        if tie_log:
            keys = ('pair', 'matrix', 'metric', 'rank', 'components', 'eps', 'ridge_a', 'ridge_b', 'psd_projected_a',
                    'psd_projected_b', 'J', 'J_total')
            rec['per_matrix'] = [{k: r.get(k) for k in keys} for r in tie_log]
        return rec

    # -- layout X (VOD-E030; module docstring "Layout X") ----------------------------------------------------------
    def x_child_argv(self) -> List[str]:
        a = self.args
        return ['materialize', '--exp-dir', str(self.out), '--manifest', str(a.manifest), '--student-spec',
                str(a.student_spec), '--student-ref', str(a.student_ref), '--tokens', str(int(a.tokens)), '--device',
                str(a.device), '--ckpt-dir', str(self.ckpt_dir), '--abort-gb', str(a.abort_gb), '--max-mem-gb',
                str(a.max_mem_gb), '--min-free-pct', str(a.min_free_pct), '--max-swap-growth-mib',
                str(a.max_swap_growth_mib), '--min-disk-free-gb', str(a.min_disk_free_gb)]

    def x_materialize(self) -> str:
        """Before load_moge_base: the admitted frozen base (<exp>/base/base_u0.json + <ckpt-dir>/base_u0.pt). Recorded
        and present: reused. Missing: `heal materialize` in a child process (materialize_child), once; a base that was
        recorded (or a run that trained) but whose cache is gone is refused unless --rebuild-base, which re-materialises
        and must reproduce the recorded digests. The parent lists the file in checkpoints.csv (kind 'base_u0')."""
        a = self.args
        bdir = self.out / X_BASE_DIR
        jpath, pt = bdir / X_BASE_JSON, self.ckpt_dir / X_BASE_FILE
        rebuild = bool(getattr(a, 'rebuild_base', False))
        old = json.loads(jpath.read_text()) if jpath.is_file() else None
        if old is not None and pt.is_file() and not rebuild:
            self.log(f'layout X: recorded base {pt.name} (sha256 {old["file"]["sha256"][:12]}, backbone '
                     f'{old["backbone_sha256"][:12]}) reused')
            return 'recorded'
        started = bool(P.read_csv(self.out / 'train_log.csv')) or any(
            r.get('kind') != 'base_u0' for r in P.read_csv(self.out / 'checkpoints.csv'))
        if (old is not None or started) and not rebuild:
            raise ValueError(f'layout X: the admitted base {pt} is missing (' + ('recorded in ' + str(jpath) if old
                             else 'the run has checkpoints') + '): refused; pass --rebuild-base to re-materialise it '
                             '(it must reproduce the recorded digest)')
        if old is not None:
            jpath.rename(bdir / f'base_u0.before_rebuild_{time.strftime("%Y%m%dT%H%M%S")}.json')
        log = bdir / 'materialize.log'
        self.log(f'layout X: materialising the frozen base in a child process (log {log})')
        self.progress(phase='materialize')
        t0 = time.time()
        rc = materialize_child(self.x_child_argv(), log)
        mpath = bdir / 'materialize.json'
        mrec = json.loads(mpath.read_text()) if mpath.is_file() else {}
        self.x_materialize_record = {k: mrec.get(k) for k in ('status', 'exit_code', 'seconds', 'ga', 'preconditions',
                                                               'memory', 'guards', 'error', 'stop')}
        if rc == X_CHILD_EXIT['not_admitted']:
            ga = mrec.get('ga') or {}
            raise Stop('not_admitted', f'G-A: the built backbone sha256 {str(ga.get("built_backbone_sha256"))[:12]} '
                       f'!= the reference row\'s {str(ga.get("reference_backbone_sha256"))[:12]} ({a.student_ref}); '
                       'nothing cached', dict(materialize=self.x_materialize_record))
        if rc == X_CHILD_EXIT['stopped']:
            raise Stop('stopped', f'materialize stopped: {(mrec.get("stop") or {}).get("message")}',
                       dict(materialize=self.x_materialize_record))
        if rc == X_CHILD_EXIT['interrupted']:
            raise KeyboardInterrupt('materialize interrupted')
        if rc != 0 or not jpath.is_file():
            raise RuntimeError(f'heal materialize failed (exit {rc}): {mrec.get("error")} (log {log})')
        new = json.loads(jpath.read_text())
        if old is not None and (new['backbone_sha256'], new['content_digest']) != (old['backbone_sha256'],
                                                                                   old['content_digest']):
            raise ValueError(f'--rebuild-base: the re-materialised base (backbone {new["backbone_sha256"][:12]}, '
                             f'content {new["content_digest"][:12]}) differs from the recorded one (backbone '
                             f'{old["backbone_sha256"][:12]}, content {old["content_digest"][:12]})')
        row = dict(time=_now(), kind='base_u0', update=self.state['update'], path=new['file']['path'],
                   bytes=new['file']['bytes'], sha256=new['file']['sha256'], with_optimizer=0, elapsed_s=self.elapsed())
        self.sink('checkpoints.csv', CKPT_FIELDS).write(row)
        self.log(f'layout X: base materialised in {time.time() - t0:.0f}s -> {pt.name} ({new["file"]["bytes"] / 1e6:.1f}'
                 f' MB, sha256 {new["file"]["sha256"][:12]}; G-A passed, backbone {new["backbone_sha256"][:12]})')
        return 'materialised' if old is None else 'rebuilt'

    def x_checks(self, student: HybTrunk, rec: dict, gs: Optional[Dict[str, torch.Tensor]], where: str) -> dict:
        """G-A': export_x(student) has the recorded backbone sha256 (= the reference row's) and parameter count; G-S
        (when gs is given): its fingerprint outputs equal materialize's within X_GS_TOL. Raises on failure."""
        HA = _harness()
        bb = export_x(student)
        n = sum(p.numel() for p in bb.parameters())
        digest = HA.backbone_digest(bb)
        out = dict(where=where, gate="G-A'", digest=digest, recorded=rec['backbone_sha256'],
                   reference=rec['ref_backbone_sha256'], export_params=int(n),
                   expected_params=int(rec['backbone_params']),
                   passed=bool(digest == rec['backbone_sha256'] == rec['ref_backbone_sha256']
                               and n == int(rec['backbone_params'])))
        if gs is not None:
            out['gs'] = x_gs_check(bb, gs, self.device)
        del bb
        if not out['passed'] or (gs is not None and not out['gs']['passed']):
            raise RuntimeError(f"layout X ({where}): G-A' / G-S failed: {out}")
        return out

    def build_x(self, ln_fix: bool) -> None:
        """Layout X: the recorded base checked and loaded (x_load_base), x_assemble, G-A' and G-S, the adapters
        (x_add_adapters at the --adapter-rank / --match-trainable rank), the LayerNorm fix, set_trainable, the
        trainable set asserted against x_counts (total, LoRA, vectors) and G-A' again with the adapters (B = 0)."""
        a = self.args
        SF = _scalefit()
        xi = self.x_pre
        self.spec = xi['spec']
        depth, d = len(self.base.blocks), int(self.base.embed_dim)
        hidden = int(self.base.blocks[0].mlp.fc1.out_features)
        dm = xi['dims']
        if (depth, d, hidden) != (int(dm['depth']), int(dm['d']), int(dm['hidden'])):
            raise ValueError(f'layout X: the base is depth {depth} d {d} MLP {hidden}; the plan run records {dm}')
        rsha = SF.ref_backbone_sha(Path(a.student_ref))
        expect = dict(format=X_BASE_FORMAT, student_spec=str(a.student_spec), student_ref=str(Path(a.student_ref)),
                      spec_label=self.spec.label, ref_backbone_sha256=rsha, backbone_sha256=rsha,
                      teacher_backbone_sha256=self.trunk_sha, tokens=int(a.tokens),
                      positions=xi['counts']['positions'], spliced=xi['counts']['spliced'])
        t0 = time.time()
        jpath = self.out / X_BASE_DIR / X_BASE_JSON
        state, gs, rec = x_load_base(jpath, self.ckpt_dir / X_BASE_FILE, expect)
        student = x_assemble(self.base, state, rec, self.spec)
        del state
        teacher = T.TyingBuilder(self.base, max_cached=128).build(T.variant('L', depth)).eval()
        checks = dict(assembled=self.x_checks(student, rec, gs, 'assembled'))
        sizing = x_adapter_rank(xi['counts'], getattr(a, 'adapter_rank', None), getattr(a, 'match_trainable', None))
        r = int(sizing['rank'])
        sites = x_add_adapters(student, xi['counts']['sites'], r, int(a.seed))
        n_fix = apply_ln_fix(student) if ln_fix else 0
        info = set_trainable(student, teacher)
        c = xi['counts']
        want = dict(trainable=int(sizing['trainable']), lora=int(c['tie_lora']) + r * int(c['P']),
                    vectors=int(c['vectors']))
        got = dict(trainable=int(info['trainable']), lora=int(info['by_kind'].get('lora', 0)),
                   vectors=int(sum(info['by_kind'].get(k, 0) for k in ('bias', 'norm', 'layerscale'))))
        if got != want:
            raise AssertionError(f'layout X trainable set {got} != x_counts {want}')
        checks['with_adapters'] = self.x_checks(student, rec, None, 'u0 with adapters (B = 0)')
        names_sha = hashlib.sha256('\n'.join(info['trainable_names']).encode()).hexdigest()
        info.update(ln_fix_modules=n_fix, common_prefix=T.common_prefix(student, teacher),
                    spec=dict(label=self.spec.label, blocks=list(self.spec.blocks), pairs=[list(p) for p in
                                                                                         self.spec.pairs],
                              taps=list(self.spec.taps), adapted=list(student.adapted), spliced=list(student.spliced)))
        self.x_info = dict(
            layout='X', role=xi['role'], student_spec=str(a.student_spec), student_ref=str(a.student_ref),
            spec_label=self.spec.label, harness_label=rec.get('harness_label'),
            base=dict(json=str(jpath), file=rec['file']['path'], file_sha256=rec['file']['sha256'],
                      bytes=rec['file']['bytes'], backbone_sha256=rec['backbone_sha256'],
                      backbone_params=rec['backbone_params'], content_digest=rec['content_digest'],
                      digests=rec.get('digests'), deviations=rec.get('deviations'),
                      materialize=getattr(self, 'x_materialize_record', None) or 'recorded (reused)'),
            counts={k: v for k, v in c.items() if k != 'sites'}, sizing=sizing,
            adapter=dict(rank=r, alpha=r, sites=[{k: s[k] for k in ('block', 'matrix', 'out', 'inp', 'kind')}
                                                 for s in c['sites']] if r > 0 else [],
                         init=LORA_INIT_D['A'], init_B='zeros', order='position, then fc1, fc2 (x_counts)'),
            plan=xi['plan'], composed=xi['composed'], checks=checks, trainable_names_sha256=names_sha,
            admission=None, seconds=time.time() - t0)
        apath = self.out / X_ADMISSION_FILE      # a recorded G-B pass (resume: every later checkpoint carries it)
        if apath.is_file():
            adm = json.loads(apath.read_text())
            if adm.get('passed') is True and adm.get('reference') == str(a.student_ref):
                self.x_info['admission'] = adm
        self.student, self.teacher, self.model_info = student, teacher, info
        info['x'] = self.x_info
        self.log(f'layout X: {self.spec.label} ({xi["role"]}) assembled from the admitted base (G-A\' '
                 f'{rec["backbone_sha256"][:12]}, G-S max |diff| {checks["assembled"]["gs"]["max_abs_diff"]:.3g}, '
                 f'bit-equal {checks["assembled"]["gs"]["bit_equal"]}); adapters rank {r} on {len(sites)} sites '
                 f'({sizing["rule"]}): {info["trainable"]:,} trainable (F {c["F"]:,} + {r} x {c["P"]:,})')

    def x_admit(self, ckpt_row: Optional[dict]) -> dict:
        """G-B (before update 1): this run's u0 harness read must equal the reference row in every scored column
        (scalefit.compare_rows); recorded in admission.json; a recorded pass for the same reference and u0 checkpoint
        is reused (never repeated). Otherwise Stop('not_admitted')."""
        SF = _scalefit()
        a = self.args
        label = f'{self.out.name}@u0000'
        sha = '' if ckpt_row is None else str(ckpt_row.get('sha256') or '')
        path = self.out / X_ADMISSION_FILE
        if path.is_file():
            adm = json.loads(path.read_text())
            if adm.get('passed') is True and adm.get('reference') == str(a.student_ref) and \
                    adm.get('u0_ckpt_sha256') == sha:
                self.x_info['admission'] = adm
                self.log(f'G-B: recorded admission ({path.name}) reused')
                return adm
        rows = [r for r in self.harness_rows() if r['label'] == label and r['status'] in HARNESS_OK]
        if not rows:
            raise RuntimeError(f'G-B: no complete u0 harness read ({label})')
        row_dir = Path(rows[-1]['row_dir'])
        cmp = SF.compare_rows(row_dir, Path(a.student_ref))
        ident = {}
        if (row_dir / 'identity.json').is_file():
            ident = json.loads((row_dir / 'identity.json').read_text())
        adm = dict(gate='G-B', rule='the u0 harness read equals the reference row in every scored column '
                                    '(scalefit.compare_rows: per_image.csv minus VOLATILE, by frame and mode)',
                   reference=str(a.student_ref), u0_row=str(row_dir), u0_ckpt_sha256=sha,
                   u0_student_sha256=ident.get('student_sha256'), compare=cmp, passed=bool(cmp['identical']),
                   time=_now())
        P.atomic_json(path, adm)
        self.x_info['admission'] = adm
        if not adm['passed']:
            raise Stop('not_admitted', f'G-B: the u0 read {row_dir.name} differs from {a.student_ref} '
                       f'(keys equal {cmp["keys_equal"]}, columns equal {cmp["columns_equal"]}, mismatched '
                       f'{cmp["mismatched_columns"]}); training not started', dict(admission=adm))
        self.log(f'G-B passed: the u0 read equals {Path(a.student_ref).name} in every scored column '
                 f'({cmp["n_a"]} rows)')
        return adm

    def x_meta(self) -> dict:
        """Checkpoint meta keys of layout X (absent for every other layout). The base is identified by its content
        digest (harness.state_digest of the cached state), which a --rebuild-base must reproduce."""
        if self.x_info is None:
            return {}
        x = self.x_info
        return dict(x_student_spec=x['student_spec'], x_student_ref=x['student_ref'],
                    x_base_digest=x['base']['content_digest'], x_base_backbone_sha256=x['base']['backbone_sha256'],
                    x_adapter_rank=x['adapter']['rank'],
                    x_adapter_sites=[f'{s["block"]}.{s["matrix"]}' for s in x['adapter']['sites']],
                    x_seed=int(self.args.seed), x_trainable_names_sha256=x['trainable_names_sha256'],
                    x_admission=(x.get('admission') or {}).get('passed'))

    def x_check_meta(self, meta: dict, path) -> None:
        """Refuse a checkpoint of another X student, base, adapter set, seed or trainable-name ORDER (AdamW restores
        its state by position), or one written after update 0 without a recorded G-B pass."""
        mine = self.x_meta()
        for k in mine:
            if k != 'x_admission' and meta.get(k) != mine[k]:
                raise ValueError(f'{path}: built with {k} {str(meta.get(k))[:40]}, this run builds {str(mine[k])[:40]}')
        if int(meta.get('update') or 0) > 0 and meta.get('x_admission') is not True:
            raise ValueError(f'{path}: trained past update 0 without a recorded G-B admission')

    # -- checkpoints ----------------------------------------------------------------------------------------------
    def _disk_check(self, extra: int):
        """Before a checkpoint write: the campaign footprint cap (assets.footprint over the campaign scratch, when the
        checkpoint folder is inside it) and the free-space floor."""
        if extra <= 0:
            return
        if Path(os.path.realpath(self.ckpt_dir)).is_relative_to(Path(os.path.realpath(SCRATCH))):
            from research_reset.vodepth import assets as A
            try:
                A.footprint(A.SCRATCH, A.DISK_CAP, extra=extra, min_free=A.MIN_FREE)
            except A.CapExceeded as e:  # review fix: only the cap is a registered stop; any other error is a failure
                raise Stop('stopped', f'disk cap: {e}')
        p = self.ckpt_dir
        while not p.exists() and p != p.parent:
            p = p.parent
        free = shutil.disk_usage(p).free
        if free - extra < self.args.min_disk_free_gb * 1e9:
            raise Stop('stopped', f'disk: {free} B free, {extra} B checkpoint, keep >= {self.args.min_disk_free_gb} GB')

    def save(self, kind: str, path: Path, with_opt: bool) -> dict:
        n_train = sum(p.numel() for p in self.params)
        self._disk_check(int(n_train * 4 * (3 if with_opt else 1) * 1.05))
        meta = dict(update=self.state['update'], elapsed_s=self.elapsed(), spec_label=self.spec.label,
                    s_updates=list(self.state['s_updates']), projection=self.state['projection'],
                    reads_done=list(self.state['reads_done']), truncated=self.state['truncated'],
                    stops=list(self.state['stops']),
                    weights_l_sha256=self.weights_sha.get('l'), vodepth_sha256=self.code_digest,
                    config_sha256=self.config_sha256())
        meta.update(self.source_meta())     # moge-vitl / layout W only (check_source_meta)
        meta.update(self.objective_meta())  # --objective heads only (check_objective_meta)
        meta.update(self.x_meta())          # layout X only (x_check_meta)
        if self.tie_group is not None:      # --tie-lr only (check_tie_record)
            meta.update(tie_lr=self.args.tie_lr, tie_group=self.tie_group)
        if self.objective == 'heads' and kind == 'milestone':
            self.check_heads_frozen(f'checkpoint {path.name}')
        if self.whiten_info is not None:    # the shared matrices depend on these statistics (check_stats_meta)
            meta['stats_sha256'] = self.whiten_info['stats_sha256']
            if self.whiten_info.get('means_sha256'):    # psc: the private biases depend on the input means too
                meta['means_sha256'] = self.whiten_info['means_sha256']
        with self.critical():       # the file and its checkpoints.csv row (sha256) are written together
            nbytes, sha = save_checkpoint(path, self.student, meta, self.opt if with_opt else None)
            row = dict(time=_now(), kind=kind, update=self.state['update'], path=str(path), bytes=nbytes, sha256=sha,
                       with_optimizer=int(with_opt), elapsed_s=self.elapsed())
            self.sink('checkpoints.csv', CKPT_FIELDS).write(row)
        self.last_save = time.time()
        self.log(f'checkpoint {kind} -> {path.name} ({nbytes / 1e6:.1f} MB, sha256 {sha[:12]})')
        return row

    def save_latest(self, kind: str) -> dict:
        return self.save(kind, self.ckpt_dir / 'latest.pt', True)

    def _recorded(self, path: Path) -> Optional[dict]:
        """The last checkpoints.csv row of `path` if the file exists and still has that sha256, else None."""
        rows = [r for r in P.read_csv(self.out / 'checkpoints.csv') if r['path'] == str(path)]
        if rows and path.exists() and sha256_file(path) == rows[-1]['sha256']:
            return rows[-1]
        return None

    # -- whitening statistics (--whiten on) -----------------------------------------------------------------------
    def whiten_stats(self) -> Dict[int, Dict[str, torch.Tensor]]:
        """{block: {matrix: C_u}} for every tied block on self.stats_frames (module docstring). A run records them once
        in <ckpt-dir>/input_stats.pt (checkpoints.csv kind 'input_stats'); --resume and the closure subcommand reload
        that file (file sha256 against checkpoints.csv, content digest against the file meta, frames / blocks / tokens /
        weights against this run) instead of recomputing, so the shared matrices are rebuilt bit for bit. Without a
        recorded file they are recomputed, and resume / closure then compare the digest with the checkpoint meta."""
        a = self.args
        t0 = time.time()
        frames = list(self.stats_frames)
        if not frames:
            raise ValueError('--whiten on: no statistics frames selected')
        blocks = tied_blocks(self.spec)
        ids = [f.id for f in frames]
        need_means = self.spec.tie_metric == 'psc'
        want = dict(frame_ids=ids, blocks=blocks, tokens=int(a.tokens), salt=STATS_SALT,
                    weights_l_sha256=self.weights_sha.get('l'))
        if self.source != 'dinov2':     # moge-vitl only, so a DINOv2 statistics file keeps its meta keys
            want.update(trunk_source=self.source, trunk_sha256=getattr(self, 'trunk_sha', None),
                        preprocessing=MOGE_PREPROCESS)
        path = self.ckpt_dir / STATS_FILE
        row = self._recorded(path)
        means = counts = None
        fmt = STATS_FORMAT
        if row is not None:
            got = load_stats_moments(path)
            stats, meta, fmt = got['stats'], got['meta'], got['format']
            diff = [k for k in want if meta.get(k) != want[k]]
            if diff:
                raise ValueError(f'{path}: the recorded statistics differ from this run in {diff}')
            if need_means and got['means'] is None:
                raise ValueError(f'{path}: --tie-metric psc needs per-block input means, but this statistics file is '
                                 f'format {fmt!r} without means (written before psc existed or by a meanC / ps run); '
                                 f'use a new --exp-dir and --ckpt-dir to collect format {STATS_FORMAT_V2!r}')
            if need_means:
                means, counts = got['means'], got['counts']
            sha, source = meta['stats_sha256'], 'loaded: recorded input_stats.pt'
        else:
            if need_means:
                stats, means, counts = collect_train_stats(self.base, frames, a.tokens, blocks, self.device,
                                                           with_means=True, source=self.source)
                fmt = STATS_FORMAT_V2
            else:
                stats = collect_train_stats(self.base, frames, a.tokens, blocks, self.device, source=self.source)
            sha, source = stats_sha256(stats), 'computed'
            if self.rec == self.out:    # a run records them; the closure subcommand never writes the run's records
                meta = dict(want, stats_sha256=sha, device=str(self.device), time=_now())
                if means is not None:
                    meta['means_sha256'] = means_sha256(means)
                row = self.save_stats_file(path, stats, meta, means, counts)
        if set(stats) != set(blocks) or any(set(stats[k]) != set(T.MATRICES) for k in blocks):
            raise ValueError(f'whitening statistics cover blocks {sorted(stats)}, the tied blocks are {blocks}')
        if means is not None and (set(means) != set(blocks) or any(set(means[k]) != set(T.MATRICES) for k in blocks)):
            raise ValueError(f'input means cover blocks {sorted(means)}, the tied blocks are {blocks}')
        self.whiten_means = means
        self.whiten_info = dict(
            mode='on', source=source, stats_sha256=sha, blocks=blocks, matrices=list(T.MATRICES),
            statistic=('C_u = E[x x^T], uncentred, over every token (CLS included), of the qkv / proj / fc1 / fc2 '
                       'input of each tied block u on the untied model (tying.collect_input_stats, fp32)'),
            frames_rule=(f'role train, group buckets {TRAIN_BUCKETS[0]}-{TRAIN_BUCKETS[1]} (salt {P.SALT!r}); '
                         f'p1.balanced_subset salt {STATS_SALT!r}'),
            preprocessing=(f'p1.preprocess(load_rgb(frame)) at {a.tokens} tokens: RGB only, no augmentation, no label'
                           if self.source == 'dinov2' else
                           f'moge_input(frame) at {a.tokens} tokens ({MOGE_PREPROCESS}): RGB only, no augmentation, '
                           'no label'),
            stats_images_requested=getattr(a, 'stats_images', STATS_DEFAULT_IMAGES), n_frames=len(ids),
            by_family=P.subset_counts(frames), frame_ids=ids,
            ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(), device=str(self.device),
            seconds=time.time() - t0, file=None if row is None else row['path'],
            file_sha256=None if row is None else row['sha256'], file_bytes=None if row is None else int(row['bytes']))
        if self.source != 'dinov2':     # moge-vitl only (a DINOv2 record keeps its keys)
            self.whiten_info.update(trunk_source=self.source, trunk_sha256=getattr(self, 'trunk_sha', None))
        if need_means:                  # psc only, so a meanC / ps record is exactly what it was before
            self.whiten_info.update(
                stats_format=fmt, means_sha256=means_sha256(means),
                means=('mu_u = E[x] of the same inputs and tokens as C_u (tying.collect_input_stats with_means; '
                       'per-image token sums accumulated in float64)'),
                tokens_per_block={str(k): int(next(iter(counts[k].values()))) for k in sorted(counts)} if counts
                else None)
        P.atomic_json(self.rec / 'whiten_stats.json', self.whiten_info)    # on record from setup on (summary at end)
        self.log(f'whitening statistics ({source}) for blocks {blocks[0]}..{blocks[-1]} ({len(blocks)}) on '
                 f'{len(ids)} train frames {self.whiten_info["by_family"]}: sha256 {sha[:12]} '
                 f'({self.whiten_info["seconds"]:.0f}s)')
        return stats

    def save_stats_file(self, path: Path, stats: Dict[int, Dict[str, torch.Tensor]], meta: dict,
                        means: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
                        counts: Optional[Dict[int, Dict[str, int]]] = None) -> dict:
        size = sum(t.numel() * t.element_size() for v in stats.values() for t in v.values())
        if means is not None:
            size += sum(t.numel() * t.element_size() for v in means.values() for t in v.values())
        self._disk_check(int(size * 1.05))
        with self.critical():       # the file and its checkpoints.csv row (sha256) are written together
            nbytes, sha = (save_stats(path, stats, meta) if means is None else
                           save_stats(path, stats, meta, means, counts))
            row = dict(time=_now(), kind='input_stats', update=self.state['update'], path=str(path), bytes=nbytes,
                       sha256=sha, with_optimizer=0, elapsed_s=self.elapsed())
            self.sink('checkpoints.csv', CKPT_FIELDS).write(row)
        self.log(f'whitening statistics -> {path.name} ({nbytes / 1e6:.1f} MB, sha256 {sha[:12]})')
        return row

    def source_meta(self) -> dict:
        """Checkpoint meta keys of the VOD-E017 options, present only when used: the trunk the deltas apply to
        (moge-vitl) and the width plan the sliced matrices come from (layout W)."""
        out = {}
        if self.source != 'dinov2':
            out.update(trunk_source=self.source, trunk_sha256=getattr(self, 'trunk_sha', None))
        if self.width_info is not None:
            out.update(width_plan_digest=self.width_info['digest'], width_plan_name=self.width_info['name'])
        return out

    def check_source_meta(self, meta: dict, path) -> None:
        """Refuse a checkpoint trained on another trunk source / trunk / width plan than this build (both absent for a
        DINOv2 tied or D run)."""
        mine = self.source_meta()
        for k in ('trunk_source', 'trunk_sha256', 'width_plan_digest'):
            if meta.get(k) != mine.get(k):
                raise ValueError(f'{path}: built with {k} {str(meta.get(k))[:16]}, this run builds '
                                 f'{str(mine.get(k))[:16]}')

    def check_stats_meta(self, meta: dict, path) -> None:
        """The trainable tensors are deltas on shared matrices built from the whitening statistics: refuse a checkpoint
        whose statistics digest differs from this build's (both absent when the run is not whitened)."""
        mine = (self.whiten_info or {}).get('stats_sha256')
        got = meta.get('stats_sha256')
        if got != mine:
            raise ValueError(f'{path}: built with whitening statistics sha256 {str(got)[:12]}, this run builds with '
                             f'{str(mine)[:12]}')
        mine_mu, got_mu = (self.whiten_info or {}).get('means_sha256'), meta.get('means_sha256')
        if got_mu != mine_mu:           # psc: the refit private biases depend on the input means
            raise ValueError(f'{path}: built with input means sha256 {str(got_mu)[:12]}, this run builds with '
                             f'{str(mine_mu)[:12]}')

    def _check_initial_state(self, path: Path) -> None:
        """A run restarted at update 0 reuses its recorded u0000.pt: the rebuilt initial trainable state must equal it."""
        rec = torch.load(str(path), map_location='cpu', weights_only=True)['trainable']
        now = trainable_state(self.student)
        if set(rec) != set(now) or any(not torch.equal(rec[n], now[n]) for n in now):
            raise ValueError(f'{path}: the rebuilt initial state differs from the recorded update-0 checkpoint')

    def resume(self):
        rows = [r for r in P.read_csv(self.out / 'checkpoints.csv') if r['path'].endswith('latest.pt')]
        path = self.ckpt_dir / 'latest.pt'
        if not rows and not P.read_csv(self.out / 'train_log.csv'):
            # stopped before any latest.pt and before update 1 (e.g. during the statistics, the gradient check or the
            # update-0 read): nothing was trained, so the run restarts at update 0 from the rebuilt initial state
            self.log('--resume: no latest.pt and no logged update: restarting at update 0 (recorded input statistics '
                     'and u0000.pt are reused and checked)')
            # Review fix: keep what a checkpoint would have carried (resume below): the earlier invocations' stop
            # records and wall time (--max-hours accumulates over resumes), from the summary.json they wrote
            try:
                prev = json.loads((self.out / 'summary.json').read_text())
            except (OSError, ValueError):
                prev = {}
            self.state['stops'] = list(prev.get('stops') or [])
            self.state['elapsed_before'] = float(prev.get('elapsed_s') or 0.0)
            self.result['restarted_at_update_0'] = list(prev.get('restarted_at_update_0') or []) + [_now()]
            return
        if not rows or not path.exists():
            raise FileNotFoundError(f'--resume: no latest.pt recorded in {self.out / "checkpoints.csv"}')
        sha = sha256_file(path)
        if sha != rows[-1]['sha256']:
            raise ValueError(f'--resume: {path} sha256 {sha[:12]} != recorded {rows[-1]["sha256"][:12]}')
        if self.x_info is not None:     # layout X: before AdamW's state is restored by position (x_check_meta)
            self.x_check_meta(torch.load(str(path), map_location='cpu', weights_only=True).get('meta') or {}, path)
        # --tie-lr: before AdamW's state is restored by position (both directions: tied <-> untied is refused)
        saved = torch.load(str(path), map_location='cpu', weights_only=True).get('meta') or {}
        self.check_tie_record(saved.get('tie_lr'), saved.get('tie_group'), self.tie_group, path)
        meta = load_checkpoint(path, self.student, self.opt)
        if meta.get('spec_label') != self.spec.label:
            raise ValueError(f'--resume: checkpoint is {meta.get("spec_label")}, this run builds {self.spec.label}')
        check_weights_meta(meta, self.weights_sha.get('l'), path)
        self.check_stats_meta(meta, path)
        self.check_source_meta(meta, path)
        self.check_objective_meta(meta, path)   # --objective / heads loss weights (no keys for taps)
        if meta.get('vodepth_sha256') and meta['vodepth_sha256'] != self.code_digest:
            change = dict(at_update=meta.get('update'), before=meta['vodepth_sha256'], now=self.code_digest,
                          time=_now())
            self.result.setdefault('code_changed_on_resume', []).append(change)
            self.log(f'WARNING: research_reset/vodepth changed since the checkpoint (recursive digest '
                     f'{meta["vodepth_sha256"][:12]} -> {str(self.code_digest)[:12]}); recorded in summary.json')
        for k in ('update', 'elapsed_s', 's_updates', 'projection', 'reads_done', 'truncated', 'stops'):
            if k in meta:
                self.state['elapsed_before' if k == 'elapsed_s' else k] = meta[k]
        self.log(f'resumed from latest.pt at update {self.state["update"]} (elapsed {self.state["elapsed_before"]:.0f}s)')

    # -- MPS gradient check -------------------------------------------------------------------------------------
    def grad_check(self) -> dict:
        """gradient_check on the first training sample (last tied pair + the applications after it)."""
        _, x, prm = self.stream.sample(0)
        res = gradient_check(self.student, self.teacher, x.to(self.device), self.args.tap_norm)
        for p in self.params:
            p.grad = None
        P.free(self.device)
        if self.objective == 'heads':   # module docstring "check": the heads path too (both must pass)
            rh = gradient_check_heads(self.student, self.teacher, self.heads, x.to(self.device),
                                      sample_image_hw(prm, x), self.head_w['weights'])
            for p in self.params:
                p.grad = None
            P.free(self.device)
            self.log(f'gradient check (heads path) {self.device} vs cpu on applications {rh["applications"][0]}..'
                     f'{rh["applications"][1]} (taps {rh["taps_in_segment"]} in the segment, {rh["taps_before"]} '
                     f'before) + final norm + frozen neck / heads: {rh["rel_l2_by_kind"]}, head grads '
                     f'{rh["head_or_final_norm_grads"]} -> {"PASS" if rh["passed"] else "FAIL"}')
            res = dict(res, trunk_passed=res['passed'], heads=rh, passed=bool(res['passed'] and rh['passed']))
        if res['pair'] is None:     # layout D: last adapted application + the applications after it
            self.log(f'gradient check {self.device} vs cpu on adapted B{res["adapted_block"]} + applications '
                     f'{res["applications"][0]}..{res["applications"][1]} (taps {res["taps"]}): '
                     f'{res["rel_l2_by_kind"]} -> {"PASS" if res["passed"] else "FAIL"}')
            return res
        self.log(f'gradient check {self.device} vs cpu on pair {res["pair"][0]}-{res["pair"][1]} + applications '
                 f'{res["applications"][0]}..{res["applications"][1]} (taps {res["taps"]}): {res["rel_l2_by_kind"]} '
                 f'-> {"PASS" if res["passed"] else "FAIL"}')
        return res

    # -- probe reads ----------------------------------------------------------------------------------------------
    def _per_from_csv(self) -> Dict[str, Dict[str, float]]:
        per: Dict[str, Dict[str, float]] = {}
        for r in P.read_csv(self.out / 'per_image.csv'):
            per.setdefault(r['config'], {})[r['image']] = float(r['g'])
        return per

    def _write_probe(self, label: str, update, res: dict, source: str):
        sink = self.sink('per_image.csv', PROBE_FIELDS)
        for it, f, gi in zip(self.probe.keep, self.probe.folds, res['g']):
            sink.write(dict(config=label, update=update, image=it.frame.id, dataset=it.frame.dataset,
                            group=it.frame.group, fold=f, **{'lambda': res['lam'][f]}, g=float(gi),
                            n_patches=len(it.y), label_pixels=it.label_pixels, source=source))

    def references(self) -> Tuple[Dict[str, Dict[str, float]], Dict[str, str]]:
        """Per-image G of L and B: from the matching p1d reference, else from this run's earlier computation, else
        computed now (B only if DINOv2-B weights are available)."""
        ids = set(self.probe.ids)
        per, src = {}, {}
        mine = self._per_from_csv()
        for c in ('L', 'B'):
            if c in self.ref.get('per', {}):
                per[c], src[c] = self.ref['per'][c], f'p1d_ref:{self.ref["dir"]}'
            elif c in mine and set(mine[c]) >= ids:
                per[c], src[c] = mine[c], 'computed (earlier in this run)'
        if 'L' not in per:
            t0 = time.time()
            res = probe_g(self.teacher, self.probe, self.pa, self.device)
            self._write_probe('L', '', res, 'computed')
            per['L'] = {i: float(g) for i, g in zip(self.probe.ids, res['g'])}
            src['L'] = 'computed'
            self.log(f'G(L) = {np.mean(res["g"]):.5f} computed ({time.time() - t0:.0f}s)')
        if 'B' not in per:
            if self.weights_b is None:
                src['B'] = 'not available (no matching --p1d-ref and no DINOv2-B weights)'
            else:
                t0 = time.time()
                arch_b = json.loads(self.args.arch_b) if self.args.arch_b else None
                base_b = T.load_dinov2(self.weights_b, 'vit_base', torch.float32, arch_b).to(self.device)
                trunk_b = T.TyingBuilder(base_b).build(T.variant('B', len(base_b.blocks))).eval()
                res = probe_g(trunk_b, self.probe, self.pa, self.device)
                del trunk_b, base_b
                P.free(self.device)
                self._write_probe('B', '', res, 'computed')
                per['B'] = {i: float(g) for i, g in zip(self.probe.ids, res['g'])}
                src['B'] = 'computed'
                self.log(f'G(B) = {np.mean(res["g"]):.5f} computed ({time.time() - t0:.0f}s)')
        return per, src

    def closure_read(self, update: int, final: bool, ckpt_row: Optional[dict] = None, source: str = 'run') -> dict:
        t0 = time.time()
        label = f'healed_u{update:04d}'
        self.student.eval()
        what = ('zero-shot: the student as built, before any optimiser step' if update == 0 else
                'final' if final else 'HL-1 diagnostic')
        self.log(f'closure read at update {update} ({what})')
        if self.no_probe:
            return self.fidelity_read(update, final, ckpt_row, source, label, t0)
        res = probe_g(self.student, self.probe, self.pa, self.device)
        self._write_probe(label, update, res, source)
        fid = fidelity_rows(self.student, self.teacher, self.probe, self.device, self.pa['tap_norm'], self.fid_input())
        fsink = self.sink('fidelity_per_image.csv', FID_FIELDS)
        for r in fid:
            fsink.write(dict(config=label, update=update, **r))
        fmean = {k: float(np.mean([r[k] for r in fid])) for k in fid[0] if k not in ('image', 'dataset', 'group')}
        refs, src = self.references()
        per = dict(refs)
        mine = self._per_from_csv()
        for c, v in mine.items():           # every healed read so far (paired bootstrap over the same draws)
            if c.startswith('healed_u'):
                per[c] = v
        zs = self.spec.label
        if zs in self.ref.get('per', {}) and self.spec.whiten:
            # p1d's '+w' rows took their statistics from its own probe images (dev_select): another trunk
            self.result['zero_shot_ref_skipped'] = (
                f'--p1d-ref row {zs!r} not used as the zero-shot row: p1d computed its whitening statistics on its '
                f'probe images (dev_select), this run on train frames (stats sha256 '
                f'{(self.whiten_info or {}).get("stats_sha256", "")[:12]}); 0 in --reads measures this run\'s own')
        elif zs in self.ref.get('per', {}):   # the zero-shot (update 0) read of the same spec, from E004 p1d
            per[f'zeroshot:{zs}'] = self.ref['per'][zs]
        table = closure_table(per, self.probe, self.pa)
        n = len(self.probe.keep)
        rec = self._closure_record(label, update, final, table, fmean, ckpt_row, time.time() - t0, source, n,
                                   truncated=bool(self.state['truncated']))
        self.sink('closure.csv', CLOSURE_FIELDS).write(rec)
        if f'zeroshot:{zs}' in per:
            z = self._closure_record(f'zeroshot:{zs}', 0, False, table, {}, None, 0.0, 'p1d_ref', n)
            if not any(r['config'] == z['config'] for r in P.read_csv(self.out / 'closure.csv')):
                self.sink('closure.csv', CLOSURE_FIELDS).write(z)
            self.result['zero_shot'] = z
        read = dict(update=update, label=label, final=final, G=rec['G'], closure=table.get('closure', {}).get(label),
                    gap=table.get('gap_B_minus_L'), informative=(table.get('gap_B_minus_L') or {}).get('informative'),
                    fidelity=fmean, tap4_cos=fmean.get('cos4'), reference_sources=src, seconds=rec['seconds'],
                    lambda_at_grid_edge=res['lam_at_grid_edge'], lambdas=res['lam'],
                    ckpt=None if ckpt_row is None else dict(path=ckpt_row['path'], sha256=ckpt_row['sha256']))
        self.result.setdefault('reads', []).append(read)
        self.result['closure_table'] = table
        self.read_reserve_s = max(self.read_reserve_s, 1.25 * (time.time() - t0))
        cl = read['closure'] or {}
        self.log(f'closure u{update}: G = {rec["G"]}, closure = {cl.get("point")} CI {cl.get("ci")}, tap-4 cos '
                 f'{fmean.get("cos4"):.5f} ({time.time() - t0:.0f}s; refs {src})')
        return read

    def fid_input(self):
        """x_of for fidelity_rows: None (the probe item's p1 tensor) for dinov2; the teacher-harness input of the same
        frame for moge-vitl (computed per read: RGB only)."""
        if self.source == 'dinov2':
            return None
        tokens = int(self.args.tokens)
        return lambda it: moge_input(it.frame.path, tokens)

    def fidelity_read(self, update: int, final: bool, ckpt_row: Optional[dict], source: str, label: str,
                      t0: float) -> dict:
        """--no-probe-reads: the tap-fidelity rows on the probe images only (no probe G, no references); the closure.csv
        row carries the fidelity means with G / closure empty."""
        fid = fidelity_rows(self.student, self.teacher, self.probe, self.device, self.pa['tap_norm'], self.fid_input())
        fsink = self.sink('fidelity_per_image.csv', FID_FIELDS)
        for r in fid:
            fsink.write(dict(config=label, update=update, **r))
        fmean = {k: float(np.mean([r[k] for r in fid])) for k in fid[0] if k not in ('image', 'dataset', 'group')}
        n = len(self.probe.keep)
        rec = self._closure_record(label, update, final, {}, fmean, ckpt_row, time.time() - t0, source, n,
                                   truncated=bool(self.state['truncated']))
        self.sink('closure.csv', CLOSURE_FIELDS).write(rec)
        read = dict(update=update, label=label, final=final, G=None, closure=None, gap=None, informative=None,
                    fidelity=fmean, tap4_cos=fmean.get('cos4'), reference_sources=None, seconds=rec['seconds'],
                    lambda_at_grid_edge=None, lambdas=None, probe='not read (--no-probe-reads)',
                    ckpt=None if ckpt_row is None else dict(path=ckpt_row['path'], sha256=ckpt_row['sha256']))
        self.result.setdefault('reads', []).append(read)
        self.read_reserve_s = max(self.read_reserve_s, 1.25 * (time.time() - t0))
        cos = [round(fmean.get(f'cos{k}'), 5) for k in (1, 2, 3, 4)]
        self.log(f'fidelity read u{update} (--no-probe-reads): tap cos {cos}, rel_mean {fmean.get("rel_mean"):.5f} '
                 f'({time.time() - t0:.0f}s)')
        return read

    # -- teacher-harness reads (--harness-reads) -------------------------------------------------------------------
    def harness_rows(self) -> List[dict]:
        return P.read_csv(self.out / HARNESS_CSV)

    def harness_identity(self, update: int, ckpt_row: Optional[dict], n_params: int) -> dict:
        """identity= of a harness read: what the exported backbone is (checkpoint, spec, trunk, plan / statistics)."""
        out = dict(experiment=self.out.name, spec=self.spec.label, update=int(update),
                   ckpt=None if ckpt_row is None else ckpt_row.get('path'),
                   ckpt_sha256=None if ckpt_row is None else ckpt_row.get('sha256'),
                   trunk_source=self.source, trunk_sha256=getattr(self, 'trunk_sha', None),
                   teacher_weights_sha256=self.weights_sha.get('l'), vodepth_sha256=self.code_digest,
                   width_plan_digest=(self.width_info or {}).get('digest'),
                   stats_sha256=(self.whiten_info or {}).get('stats_sha256'), backbone_params=int(n_params),
                   export='heal.export_backbone: LoRA merged W_s + (alpha/r) B A (model dtype) into nn.Linear')
        if self.objective == 'heads':   # keys absent for taps (a default read keeps its identity)
            out.update(self.objective_meta(), head_weights=(self.head_w or {}).get('weights'))
        if self.x_info is not None:     # layout X only
            out.update(self.x_meta(), export='heal.export_x: tie factors unmerged, adapters folded W + (alpha/r) B A '
                                             '(float64, cast; skipped while B = 0), spliced blocks nn.Linear')
            out.pop('x_admission', None)
        return out

    def _harness_row(self, **row) -> dict:
        row = dict(dict.fromkeys(HARNESS_FIELDS), time=_now(), **row)
        self.sink(HARNESS_CSV, HARNESS_FIELDS).write(row)
        self.result.setdefault('harness_reads', []).append(row)
        return row

    def _harness_outcome(self, row: dict) -> None:
        """complete: continue; interrupted: KeyboardInterrupt (exit 130); memory / disk stop: Stop('stopped'); anything
        else: RuntimeError (status failed, exit 1). The read is not marked done, so --resume repeats it."""
        st = str(row.get('status'))
        if st in HARNESS_OK:
            return
        if st == 'interrupted':
            raise KeyboardInterrupt(f'harness read {row["label"]} interrupted')
        if st in HARNESS_STOPS:
            raise Stop('stopped', f'harness read {row["label"]}: {st} ({row.get("error")})', dict(harness=row))
        raise RuntimeError(f'harness read {row["label"]}: status {st} ({row.get("error")}); --resume repeats it')

    def _harness_call(self, fn, label: str, update, sha: str):
        """fn() with the harness's raised outcomes recorded as harness_reads.csv rows first."""
        t1 = time.time()
        try:
            return fn()
        except KeyboardInterrupt as e:
            self._harness_row(update=update, label=label, status='interrupted', seconds=time.time() - t1,
                              ckpt_sha256=sha, error=f'{type(e).__name__}: {e}')
            raise
        except P.GuardError as e:   # teacher_eval's memory or disk stop
            row = self._harness_row(update=update, label=label, status='stopped', seconds=time.time() - t1,
                                    ckpt_sha256=sha, error=f'{type(e).__name__}: {e}')
            raise Stop('stopped', f'harness read {label}: {e}', dict(harness=row)) from e
        except Exception as e:  # noqa: BLE001  (recorded, then the run fails: --resume repeats it)
            self._harness_row(update=update, label=label, status='failed', seconds=time.time() - t1,
                              ckpt_sha256=sha, error=f'{type(e).__name__}: {e}')
            raise

    def harness_opts(self, fn) -> dict:
        """Row options heal passes besides the contract arguments: dump_root = <teacher_eval DUMP_ROOT>/heal/<exp name>,
        when `fn` accepts it (harness ROW_OPTIONS). Without it teacher_eval names a row's dump folder
        '<out_dir name>__<row folder>', i.e. 'harness_reads__L1200_dev' for the controls of EVERY heal run, and the
        second run's controls would find the first run's dumps (FileExistsError)."""
        import inspect
        from research_reset.vodepth import teacher_eval as TE
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return {}
        if 'dump_root' in params or any(v.kind == v.VAR_KEYWORD for v in params.values()):
            return dict(dump_root=str(Path(TE.DUMP_ROOT) / 'heal' / self.out.name))
        return {}

    def harness_opts_record(self, name: str) -> dict:
        from research_reset.vodepth import harness as HA
        fn = getattr(HA, name, None)
        return {} if fn is None else self.harness_opts(fn)

    def harness_read(self, update: int, ckpt_row: Optional[dict]) -> None:
        """The registered teacher-harness read of the student at `update` (module docstring "Teacher-harness reads"):
        harness.controls once per run (rows controls:vitl / controls:vitb), then harness.read_backbone of the exported
        student (LoRA merged). Skipped when harness_reads.csv already holds a complete row of the same label and
        checkpoint sha256. The teacher, the export and any hook the read added are released afterwards."""
        from research_reset.vodepth import harness as HA
        a = self.args
        label = f'{self.out.name}@u{update:04d}'
        sha = '' if ckpt_row is None else str(ckpt_row.get('sha256') or '')
        rows = self.harness_rows()
        done = any(r['label'] == label and r['status'] in HARNESS_OK and r['ckpt_sha256'] == sha for r in rows)
        ctl_done = all(any(r['label'] == f'controls:{k}' and r['status'] in HARNESS_OK for r in rows)
                       for k in ('vitl', 'vitb'))
        if done and ctl_done:
            self.log(f'harness read {label}: already complete for checkpoint sha256 {sha[:12]} (skipped)')
            return
        out_dir = self.out / HARNESS_DIR
        manifest = str(a.manifest)
        t0 = time.time()
        teacher, bb, before = None, None, None
        try:
            teacher = self._harness_call(lambda: HA.load_teacher(a.device), 'load_teacher', update, sha)
            if not ctl_done:
                t1 = time.time()
                res = self._harness_call(lambda: HA.controls(teacher, out_dir, manifest, a.device, tokens=int(a.tokens),
                                                             **self.harness_opts(HA.controls)), 'controls', '', '')
                for k in sorted(res):
                    r = dict(res[k] or {})
                    row = self._harness_row(update='', label=f'controls:{k}', row_dir=r.get('row_dir'),
                                            n_ok=r.get('n_ok'), seconds=r.get('seconds'), status=r.get('status'),
                                            ckpt_sha256='', error=r.get('error') or r.get('detail'))
                    self._harness_outcome(row)
                self.log(f'harness controls: {sorted(res)} ({time.time() - t1:.0f}s)')
            if not done:
                self.student.eval()
                bb = export_x(self.student) if self.x_info is not None else export_backbone(self.student, self.teacher)
                before = hook_state(bb)
                n_params = sum(p.numel() for p in bb.parameters())
                if self.x_info is not None:     # layout X: the admitted trunk's count at every read
                    assert n_params == int(self.x_info['base']['backbone_params']), (n_params, self.x_info['base'])
                if self.width_info is not None:
                    assert n_params == self.model_info['width']['merged_backbone'], (n_params,
                                                                                     self.model_info['width'])
                identity = self.harness_identity(update, ckpt_row, n_params)
                res = dict(self._harness_call(
                    lambda: HA.read_backbone(bb, teacher=teacher, label=label, out_dir=out_dir, manifest=manifest,
                                             device=a.device, tokens=int(a.tokens), identity=identity,
                                             **self.harness_opts(HA.read_backbone)),
                    label, update, sha) or {})
                row = self._harness_row(update=update, label=label, row_dir=res.get('row_dir'), n_ok=res.get('n_ok'),
                                        seconds=res.get('seconds'), status=res.get('status'), ckpt_sha256=sha,
                                        error=res.get('error') or res.get('detail'))
                self.log(f'harness read {label}: {row["status"]} (n_ok {row["n_ok"]}, {time.time() - t0:.0f}s; '
                         f'backbone {n_params:,} params, student sha256 {str(res.get("student_sha256"))[:12]})')
                self._harness_outcome(row)
        finally:
            if bb is not None and before is not None:
                n = remove_new_hooks(before, bb)
                if n:
                    self.log(f'harness read: removed {n} forward hooks the read left on the exported backbone')
            bb = teacher = None     # noqa: F841  (released before the next training step)
            gc.collect()
            P.free(self.device)

    @staticmethod
    def _closure_record(label, update, final, table, fmean, ckpt_row, seconds, source, n_images,
                        truncated: Optional[bool] = None) -> dict:
        G, Gci = table.get('G', {}), table.get('G_ci', {})
        gap = table.get('gap_B_minus_L') or {}
        cl = (table.get('closure') or {}).get(label) or {}
        dv = (table.get('diff_vs_L') or {}).get(label) or {}
        inf = gap.get('informative')
        return dict(config=label, update=update, final=int(bool(final)),
                    truncated='' if truncated is None else int(bool(truncated)), source=source,
                    n_images=n_images, G=G.get(label), G_ci=Gci.get(label),
                    G_L=G.get('L'), G_B=G.get('B'), gap=gap.get('point'), gap_ci=gap.get('ci'),
                    informative=None if inf is None else int(bool(inf)), closure=cl.get('point'),
                    closure_ci=cl.get('ci'),
                    diff_vs_L=dv.get('point'), diff_vs_L_ci=dv.get('ci'),
                    **{k: fmean.get(k) for k in ('cos1', 'cos2', 'cos3', 'cos4', 'rel1', 'rel2', 'rel3', 'rel4',
                                                 'cls4')},
                    ckpt=None if ckpt_row is None else ckpt_row['path'],
                    ckpt_sha256=None if ckpt_row is None else ckpt_row['sha256'], seconds=seconds, time=_now())

    # -- training -----------------------------------------------------------------------------------------------
    def train(self):
        a = self.args
        target = int(a.updates)
        reads = sorted({r for r in _parse_ints(a.reads) if r <= target} | {target})
        ckpt_at = set(reads)
        accum = int(a.accum)
        cap_s = float(a.max_hours) * 3600.0
        self.last_save = time.time()
        heads = self.objective == 'heads'
        log = self.sink('train_log.csv', HEADS_LOG_FIELDS if heads else LOG_FIELDS)
        # reads that were reached before an interruption but never completed: read their milestone checkpoints
        for r in reads:
            if r <= self.state['update'] and r not in self.state['reads_done'] and r != self.state['update']:
                path = self.ckpt_dir / f'u{r:04d}.pt'
                if path.exists():
                    self._read_from_ckpt(path, r, final=False)
        if self.state['update'] in reads and self.state['update'] not in self.state['reads_done']:
            # interrupted during this milestone's read: the milestone file already holds exactly this state. Review
            # fix: it used to be rewritten (new meta, new sha256), leaving the first checkpoints.csv row stale.
            # The same branch runs the zero-shot read (0 in --reads) of a fresh run: update 0, before any optimiser step.
            u0 = self.state['update']
            path = self.ckpt_dir / f'u{u0:04d}.pt'
            row = self._recorded(path)
            if row is not None and u0 == 0:     # restarted at update 0 (resume): the rebuilt student must be u0000.pt
                self._check_initial_state(path)
            if row is None:
                row = self.save('milestone', path, False)
            self._read_and_mark(u0, u0 == target, row)
            self.save_latest('latest@read')
        stop_after = a.stop_after_updates
        n_this_process = 0
        while self.state['update'] < target:
            if self.elapsed() + self.read_reserve_s > cap_s:
                self.state['truncated'] = True
                self.log(f'wall cap: elapsed {self.elapsed() / 3600:.2f} h + reserve {self.read_reserve_s / 60:.0f} '
                         f'min > {a.max_hours} h; stopping at update {self.state["update"]} (truncated)')
                break
            if stop_after is not None and n_this_process >= stop_after:
                raise KeyboardInterrupt(f'--stop-after-updates {stop_after}')
            u = self.state['update'] + 1
            t0 = time.time()
            lr = lr_at(u, a.lr, a.warmup)
            for g in self.opt.param_groups:
                g['lr'] = lr * g.get('lr_mult', 1.0)        # lr_mult: --tie-lr's groups only
            self.opt.zero_grad(set_to_none=True)
            acc: Dict[str, float] = {}
            frames, drv_max = [], 0
            for m in range(accum):
                s = (u - 1) * accum + m
                frame, x, prm = self.stream.sample(s)
                frames.append(frame.id)
                if heads:               # --objective heads (module docstring "Objective")
                    loss, terms = heads_loss(self.student, self.teacher, self.heads, x.to(self.device),
                                             sample_image_hw(prm, x), self.head_w['weights'], not a.no_grad_ckpt,
                                             self.head_ckpt, self.loss_device)
                else:
                    loss, terms = heal_loss(self.student, self.teacher, x.to(self.device), a.tap_norm, a.pair_weight,
                                            not a.no_grad_ckpt, self.loss_device)
                if not all(math.isfinite(v) for v in terms.values()):
                    raise Stop('nonfinite', f'non-finite loss at update {u}, sample {s} ({frame.id})',
                               dict(update=u, sample=s, frame=frame.id, terms=terms))
                (loss / accum).backward()
                del loss
                for k, v in terms.items():
                    acc[k] = acc.get(k, 0.0) + v / accum
                if u <= self.limits.abort_before_update:
                    rep = memory_reading(self.device, with_system=False)
                    drv_max = max(drv_max, rep.get('mps_driver_allocated_bytes') or 0)
                    hit = guard_decision(rep, self.limits, u)
                    if hit:
                        raise Stop(hit[0], hit[1], dict(update=u, reading=rep))
            gn = torch.sqrt(sum((p.grad.detach().float() ** 2).sum() for p in self.params if p.grad is not None))
            gn = float(gn)
            if not math.isfinite(gn):
                raise Stop('nonfinite', f'non-finite gradient norm at update {u}', dict(update=u, terms=acc))
            # Review fix: the stepped weights, the update counter and the update's log row change together. A SIGTERM
            # (or Ctrl-C) between opt.step() and the counter used to save stepped weights as the previous update, so
            # --resume applied that update twice.
            with self.critical():
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
                backend.synchronize(self.device)
                dt = time.time() - t0
                self.state['update'] = u
                n_this_process += 1
                if len(self.state['s_updates']) < a.project_updates:
                    self.state['s_updates'].append(dt)
                rep = memory_reading(self.device)
                drv = rep.get('mps_driver_allocated_bytes') or 0
                self.mem_max['mps_driver'] = max(self.mem_max['mps_driver'], drv, drv_max)
                self.mem_max['mps_current'] = max(self.mem_max['mps_current'],
                                                  rep.get('mps_current_allocated_bytes') or 0)
                self.mem_max['phys_footprint'] = max(self.mem_max['phys_footprint'],
                                                     rep.get('phys_footprint_bytes') or 0)
                swap = rep.get('swap_used_mib')
                log.write(dict(update=u, samples=u * accum, frames=';'.join(frames), **acc, lr=lr, grad_norm=gn,
                               s_update=dt, elapsed_s=self.elapsed(),
                               mps_current_bytes=rep.get('mps_current_allocated_bytes'),
                               mps_driver_bytes=rep.get('mps_driver_allocated_bytes'),
                               mps_driver_max_bytes=max(drv, drv_max), rss_max_bytes=rep.get('process_max_rss_bytes'),
                               phys_footprint_bytes=rep.get('phys_footprint_bytes'), free_pct=rep.get('free_pct'),
                               swap_used_mib=swap, swap_growth_mib=None if swap is None or self.limits.swap0_mib is None
                               else swap - self.limits.swap0_mib))
            hit = guard_decision(rep, self.limits, u)
            if hit:
                raise Stop(hit[0], hit[1], dict(update=u, reading=rep))
            if self.state['projection'] is None and len(self.state['s_updates']) >= a.project_updates:
                s_mean = float(np.mean(self.state['s_updates'][:a.project_updates]))
                hours = s_mean * target / 3600.0
                over = hours > a.project_hours
                self.state['projection'] = dict(updates=a.project_updates, s_per_update=s_mean, projected_hours=hours,
                                                limit_hours=a.project_hours, over=over,
                                                action=('continue to the wall cap with no recipe change; the run is '
                                                        'truncated if it ends before the planned updates') if over
                                                else 'continue')
                self.log(f'projection: {s_mean:.2f} s/update x {target} = {hours:.2f} h '
                         f'({"> " if over else "<= "}{a.project_hours} h) -> {self.state["projection"]["action"]}')
            if (u % max(1, a.log_every) == 0 or u <= 10) and heads:
                self.log(f'loss {acc["loss"]:.6g} (' + ', '.join(f'{k} {acc[k]:.5g}' for k in HEAD_TERMS if k in acc) +
                         f') lr {lr:.2e} |g| {gn:.3e} {dt:.2f}s/update driver {drv / 1e9:.2f} GB')
            elif u % max(1, a.log_every) == 0 or u <= 10:
                self.log(f'loss {acc["loss"]:.5f} (taps {acc["tap1"]:.4f}/{acc["tap2"]:.4f}/{acc["tap3"]:.4f}/'
                         f'{acc["tap4"]:.4f}, cls {acc["cls"]:.4f}, pair {acc["pair"]:.4f}) lr {lr:.2e} '
                         f'|g| {gn:.3e} {dt:.2f}s/update driver {drv / 1e9:.2f} GB')
            self.progress(phase='train', last_loss=acc['loss'], s_update=dt, projection=self.state['projection'])
            if u in ckpt_at:
                row = self.save('milestone', self.ckpt_dir / f'u{u:04d}.pt', False)
                self.save_latest('latest@milestone')
                self._read_and_mark(u, u == target, row)
                self.save_latest('latest@read')
            elif time.time() - self.last_save >= a.ckpt_minutes * 60:
                self.save_latest('periodic')

    def _read_and_mark(self, update: int, final: bool, row: Optional[dict]):
        self.closure_read(update, final, row)
        if self.harness:                # --harness-reads: the registered real-metric read of the same checkpoint
            self.harness_read(update, row)
        if update == 0 and self.x_info is not None:     # layout X: G-B on the u0 read, before update 1
            self.x_admit(row)
        if update not in self.state['reads_done']:
            self.state['reads_done'].append(update)

    def _read_from_ckpt(self, path: Path, update: int, final: bool):
        keep = trainable_state(self.student)
        try:
            load_checkpoint(path, self.student)
            rows = [r for r in P.read_csv(self.out / 'checkpoints.csv') if r['path'] == str(path)]
            self._read_and_mark(update, final, rows[-1] if rows else None)
        finally:
            with torch.no_grad():
                for n, p in self.student.named_parameters():
                    if n in keep:
                        p.copy_(keep[n].to(p.device))

    # -- run ------------------------------------------------------------------------------------------------------
    def run(self) -> int:
        a = self.args
        prev = {}
        for sig in (signal.SIGTERM, signal.SIGINT):
            old = signal.getsignal(sig)
            if sig == signal.SIGINT and old is not signal.default_int_handler:
                continue            # SIGINT ignored (nohup / background job) or handled by the caller: leave it
            try:
                signal.signal(sig, self.on_signal)
                prev[sig] = old
            except ValueError:      # not the main thread (tests)
                pass
        stop_record = None
        try:
            self.status = 'running'
            self.progress(phase='setup')
            self.setup()
            if self.objective == 'heads':   # before resume: the student is still as built (u0 terms)
                self.head_weights()
            if a.resume:
                self.resume()
            if self.state['update'] == 0 and not a.no_grad_check and int(a.updates) == 0:
                self.result['grad_check'] = dict(passed=None, skipped='--updates 0: zero-shot read only, no gradient')
                self.log('gradient check skipped: --updates 0 (zero-shot read only)')
            elif self.state['update'] == 0 and not a.no_grad_check:
                self.result['grad_check'] = self.grad_check()
                if not self.result['grad_check']['passed']:
                    gc_res = self.result['grad_check']
                    raise RuntimeError(f'gradient check failed: {gc_res["rel_l2_by_kind"]}' + (
                        f'; heads path {gc_res["heads"]["rel_l2_by_kind"]} (head grads '
                        f'{gc_res["heads"]["head_or_final_norm_grads"]})' if 'heads' in gc_res else ''))
            self.train()
            target = int(a.updates)
            if self.state['update'] < target:      # truncated by the wall cap: checkpoint and read the last update
                u = self.state['update']
                self.state['truncated'] = True
                if u > 0 and u not in self.state['reads_done']:
                    row = self.save('final_truncated', self.ckpt_dir / f'final_u{u:04d}.pt', False)
                    self.save_latest('latest@final')
                    self._read_and_mark(u, True, row)
                    self.save_latest('latest@read')
                self.status = 'truncated'
            else:
                self.status = 'complete'
        except Stop as e:
            self.status = e.kind
            stop_record = dict(kind=e.kind, message=str(e), **e.record)
            self.state['stops'].append(stop_record)
            print(f'STOP ({e.kind}): {e}', file=sys.stderr, flush=True)
        except KeyboardInterrupt as e:
            self.status = 'interrupted'
            stop_record = dict(kind='interrupted', message=str(e) or 'KeyboardInterrupt')
            self.state['stops'].append(stop_record)
        except Exception as e:      # noqa: BLE001  (status and traceback recorded; non-zero exit)
            self.status = 'failed'
            self.result['error'] = f'{type(e).__name__}: {e}'
            self.result['traceback'] = traceback.format_exc()
            traceback.print_exc()
        finally:
            self._closing = True        # a second signal must not interrupt the stop checkpoint or the summary
            if self.status in ('aborted', 'stopped', 'nonfinite', 'interrupted') and getattr(self, 'opt', None) \
                    is not None and self.state['update'] > 0:
                try:
                    self.save_latest(f'latest@{self.status}')
                except Exception as e:  # noqa: BLE001
                    print(f'checkpoint at stop failed: {e}', file=sys.stderr, flush=True)
            if self._pending_signal:
                self.log(f'signal while stopping, ignored: {self._pending_signal}')
            self.write_summary(stop_record)
            for s in self.sinks.values():
                s.close()
            for sig, old in prev.items():
                signal.signal(sig, old)
        return EXIT[self.status]

    def summary_extra(self) -> dict:
        """summary.json keys of the VOD-E017 options, present only when the option is used (a default run's summary
        keeps exactly its keys)."""
        out = {}
        if self.tie_group is not None:  # --tie-lr
            out.update(tie_lr=self.args.tie_lr, tie_group=self.tie_group)
        if self.source != 'dinov2':
            out['trunk_source'] = self.trunk_info or dict(source=self.source)
        if self.width_info is not None:
            out['width_plan'] = self.width_info
            mt = (getattr(self, 'model_info', None) or {}).get('width', {}).get('match_trainable')
            if mt is not None:      # review fix: 'rank' is the rank trained, not the --rank argument it replaced
                out.update(rank=int(mt['rank']), rank_argument=self.args.rank)
        if self.harness:
            rows = self.harness_rows()
            out['harness_reads'] = dict(
                dir=str(self.out / HARNESS_DIR), csv=str(self.out / HARNESS_CSV), rows=rows,
                row_options=dict(controls=self.harness_opts_record('controls'),
                                 read_backbone=self.harness_opts_record('read_backbone')),
                complete=[r['label'] for r in rows if r['status'] in HARNESS_OK],
                not_complete=[dict(label=r['label'], status=r['status'], error=r['error']) for r in rows
                              if r['status'] not in HARNESS_OK],
                note='registered real-metric reads: harness.read_backbone of the exported student (LoRA merged)')
            if self.x_info is not None:     # layout X (review A30-RA-2): export_x keeps the tie factors unmerged
                out['harness_reads']['note'] = ('registered real-metric reads: harness.read_backbone of export_x (tie '
                                                'factors unmerged, adapters folded; identity.json "export")')
        if self.x_info is not None:
            # layout X (review A30-RA-2): --rank is not used (the student spec fixes the tie ranks); the rank trained
            # on top of the spec is the adapter rank (model.x holds the full record)
            out.update(rank=None, rank_argument=self.args.rank, adapter_rank=int(self.x_info['adapter']['rank']))
        if self.no_probe:
            out['probe_reads'] = ('skipped (--no-probe-reads): no P1d probe G / closure; tap-fidelity rows on the '
                                  'probe images are read at every read point')
        if self.objective == 'heads':
            out['objective'] = 'heads'
            out['memory_estimate'] = getattr(self, 'mem_estimate', None)
            if self.heads is not None and self.heads_info is not None:
                sha = _headfit().heads_digest(self.heads)
                out['heads_frozen'] = dict(sha256_setup=self.heads_info['sha256'], sha256_end=sha,
                                           unchanged=sha == self.heads_info['sha256'],
                                           grads=sum(p.grad is not None for p in self.heads.parameters()))
        return out

    def reads_from_csv(self) -> List[dict]:
        """Every closure read of this experiment (all invocations), parsed from closure.csv."""
        return [{k: _parse_cell(v) for k, v in r.items()} for r in P.read_csv(self.out / 'closure.csv')]

    def write_summary(self, stop_record):
        a = self.args
        target = int(a.updates)
        truncated = bool(self.state['truncated']) or self.status == 'truncated'
        reads = [r for r in self.reads_from_csv() if str(r.get('config', '')).startswith('healed_u')]
        final = next((r for r in reversed(reads) if r.get('final') == 1), None)
        if final is None and truncated and self.state['update'] > 0:
            # Review fix: a run truncated before update 1 has no healed trunk; its update-0 read (0 in --reads) is the
            # zero-shot student and must not become the rule-6 read or the S0 bar (it stays in zero_shot_u0)
            final = next((r for r in reversed(reads) if r.get('update') == self.state['update']), None)
        r6_in = None if final is None else dict(
            update=final['update'], closure=dict(point=final.get('closure'), ci=final.get('closure_ci')),
            gap=dict(point=final.get('gap'), ci=final.get('gap_ci'),
                     informative=None if final.get('informative') is None else bool(final['informative'])))
        r6 = rule6(r6_in, truncated, a.layout, target, self.no_probe)
        if self.status not in ('complete', 'truncated') and final is None:
            r6['reason'] = f'run {self.status} at update {self.state["update"]}: {r6["reason"]}'
        tap4 = None if final is None or target <= 0 else final.get('cos4')    # no S0 bar from a zero-shot-only run
        loss = dict(tap_norm=a.tap_norm, pair_weight=a.pair_weight, pair_reduce='mean', loss_device=a.loss_device,
                    mps_ln_fix=a.mps_ln_fix)
        if a.layout == 'D':
            loss.update(local_term=D_LOCAL_TERM, pair_weight_used=False)
        elif a.layout == 'W':
            loss.update(local_term=W_LOCAL_TERM, pair_weight_used=False)
        if self.objective == 'heads':   # module docstring "Objective" (tap_norm stays the fidelity reads' norm)
            loss.update(objective='heads', local_term=HEADS_LOCAL_TERM, pair_weight_used=False,
                        loss_version=(self.heads_info or {}).get('loss_version'), terms=list(HEAD_TERMS),
                        loss_code='headfit.frame_losses / headfit.weighted (VOD-E021)', target=HEADS_TARGET,
                        weights=self.head_w, weights_file=str(self.out / HEAD_WEIGHTS_FILE),
                        weights_sha256=self.head_w_sha, head_checkpoint='on' if self.head_ckpt else 'off',
                        heads=self.heads_info, reduce='mean over the update\'s micro-samples (accum)')
            mwm = getattr(a, 'mask_weight_max', A26_DEFAULTS['mask_weight_max'])
            if mwm is not None:         # --mask-weight-max (Amendment 26 section 5): key present only when given
                loss['mask_weight_max'] = mwm
        summary = dict(
            experiment=self.out.name, status=self.status, exit_code=EXIT[self.status], time=_now(),
            updates_done=self.state['update'], planned_updates=target, truncated=truncated,
            elapsed_s=self.elapsed(), wall_cap_hours=a.max_hours, projection=self.state['projection'],
            stops=self.state['stops'], spec=None if not hasattr(self, 'spec') else self.spec.label,
            layout=a.layout, rank=a.rank, init=a.init, model=getattr(self, 'model_info', {}) and
            {k: v for k, v in self.model_info.items() if k != 'trainable_names'},
            optimiser=dict(name='AdamW', lr=a.lr, betas=[0.9, 0.999], eps=1e-8, weight_decay=0.0, warmup=a.warmup,
                           schedule='linear warm-up then constant', accum=a.accum, batch=1,
                           grad_checkpointing=not a.no_grad_ckpt, grad_clip=None),
            loss=loss,
            train_frames=getattr(self, 'train_info', None), memory_max=self.mem_max,
            p1d_ref={k: v for k, v in getattr(self, 'ref', {}).items() if k != 'per'},
            reads=reads, reads_this_invocation=self.result.get('reads', []),
            probe_table=self.result.get('closure_table'), zero_shot=self.result.get('zero_shot'),
            zero_shot_u0=next((r for r in reads if r.get('update') == 0), None),
            zero_shot_ref_skipped=self.result.get('zero_shot_ref_skipped'),
            whiten=self.whiten_info or dict(mode=getattr(a, 'whiten', 'off')),
            restarted_at_update_0=self.result.get('restarted_at_update_0'),
            grad_check=self.result.get('grad_check'), final_read=final, rule6=r6,
            healed_tap4_cos=tap4,
            s0_gate_bar=None if tap4 is None else dict(
                value=min(S0_BAR_CAP, tap4 - 0.01), formula='min(0.95, healed tap-4 cosine - 0.01) (l.4440)',
                from_update=final.get('update'), truncated=truncated,
                note=('tap-4 cosine = mean patch-token cosine of the LN-normalised tap 4 vs untied L on the probe '
                      'images (p1.compare)')),
            checkpoints=P.read_csv(self.out / 'checkpoints.csv'),
            vodepth_sha256=self.code_digest, code_changed_on_resume=self.result.get('code_changed_on_resume'),
            error=self.result.get('error'), traceback=self.result.get('traceback'))
        summary.update(self.summary_extra())        # VOD-E017 options: keys present only when used
        P.atomic_json(self.out / 'summary.json', summary)
        self.progress(phase='done', final_status=self.status)
        self.log(f'heal {self.status}: update {self.state["update"]}/{target}; rule 6: {r6["decision"]} '
                 f'({r6.get("reason")})')


# --------------------------------------------------------------------------------------------------------------------
# closure subcommand
# --------------------------------------------------------------------------------------------------------------------
def cmd_closure(args, base_env: dict) -> int:
    """Re-run a closure read for a saved checkpoint, with the run's own configuration (config.json of --exp-dir)."""
    exp = Path(args.exp_dir)
    cfg = json.loads((exp / 'config.json').read_text())
    run_args = build_parser().parse_args(['run', '--exp-dir', str(exp), '--manifest', cfg['manifest']])
    for k, v in cfg.items():
        if hasattr(run_args, k):
            setattr(run_args, k, v)
    for k in ('device', 'p1d_ref', 'weights_l', 'weights_b'):
        v = getattr(args, k, None)
        if v is not None:
            setattr(run_args, k, v)
    run_args.resume = False
    h = Healer(run_args, exp, base_env, record_dir=Path(args.record_dir))
    h.status = 'running'
    ckpt = Path(args.ckpt)
    try:
        h.setup()
        meta = load_checkpoint(ckpt, h.student)
        if meta.get('spec_label') != h.spec.label:
            raise ValueError(f'checkpoint is {meta.get("spec_label")}, the run builds {h.spec.label}')
        check_weights_meta(meta, h.weights_sha.get('l'), ckpt)
        h.check_stats_meta(meta, ckpt)          # --whiten on: the run's recorded statistics (reloaded by setup)
        h.check_source_meta(meta, ckpt)         # moge-vitl trunk / layout W plan
        update = int(meta.get('update', 0))
        h.state.update(update=update, truncated=bool(meta.get('truncated')))
        sha = sha256_file(ckpt)
        row = dict(path=str(ckpt), sha256=sha)
        final = update >= int(run_args.updates) or bool(meta.get('truncated'))
        read = h.closure_read(update, final, row, source='closure_cli')
        truncated = update < int(run_args.updates)
        r6 = rule6(read if final else None, truncated, run_args.layout, int(run_args.updates),
                   bool(getattr(run_args, 'no_probe_reads', False)))
        if not final:
            r6['reason'] = f'HL-1 diagnostic read at update {update}; only the {run_args.updates}-update read decides'
        P.atomic_json(Path(args.record_dir) / 'summary.json',
                      dict(status='complete', ckpt=str(ckpt), ckpt_sha256=sha, update=update, read=read, rule6=r6))
        rc = 0
    except Exception as e:      # noqa: BLE001
        traceback.print_exc()
        P.atomic_json(Path(args.record_dir) / 'summary.json',
                      dict(status='failed', ckpt=str(ckpt), error=f'{type(e).__name__}: {e}',
                           traceback=traceback.format_exc()))
        rc = 1
    finally:
        for s in h.sinks.values():
            s.close()
    return rc


# --------------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------------
def cmd_export(args) -> int:
    """`heal export --exp-dir E --update U` (layout X): the student of checkpoint u<U>.pt exactly as the harness reads
    export it: export_x of the student re-assembled from the recorded base (build_x: nothing rebuilt), the checkpoint's
    trainable tensors loaded weights-only (names, shapes and the X meta checked). Written weights-only to
    <ckpt-dir>/export_u<U>.pt ({'format', 'state', 'meta'}) with its record <exp>/exports/u<U>.json: the backbone
    sha256 (harness.backbone_digest) and, when the run read that update, whether it equals the read's student_sha256
    (exit 1 if not). Never writes the run's own records."""
    exp = Path(args.exp_dir)
    cfg = json.loads((exp / 'config.json').read_text())
    if cfg.get('layout') != 'X':
        raise SystemExit(f'{exp}: heal export writes layout-X students only (layout {cfg.get("layout")})')
    ns = build_parser().parse_args(['run', '--exp-dir', str(exp), '--manifest', str(cfg['manifest'])])
    for k, v in cfg.items():
        if k in vars(ns):
            setattr(ns, k, v)
    ns.exp_dir = exp
    if args.device:
        ns.device = args.device
    u = int(args.update)
    rows = [r for r in P.read_csv(exp / 'checkpoints.csv') if Path(r['path']).name == f'u{u:04d}.pt']
    if not rows:
        raise SystemExit(f'{exp}: no checkpoint u{u:04d}.pt recorded in checkpoints.csv')
    path = Path(rows[-1]['path'])
    sha = sha256_file(path)
    if sha != rows[-1]['sha256']:
        raise SystemExit(f'{path}: sha256 {sha[:12]} != recorded {rows[-1]["sha256"][:12]}')
    rec_dir = exp / 'exports'
    h = Healer(ns, exp, record_dir=rec_dir)
    h.device = backend.select_device(ns.device)
    from research_reset.vodepth import teacher_eval as TE
    h.moge_record = {k: (str(v) if isinstance(v, Path) else v)
                     for k, v in dict(TE.resolve_weights(MOGE_MODEL, None, 'pinned')).items()}
    h.objective = 'taps'                # the export needs neither the heads nor their weights
    h.x_pre = check_x_args(ns)
    h.base = h.load_moge_base(json.loads(ns.arch_l) if ns.arch_l else None)
    h.build_x(False)
    meta = load_checkpoint(path, h.student)
    h.x_check_meta(meta, path)
    HA = _harness()
    bb = export_x(h.student)
    n = sum(p.numel() for p in bb.parameters())
    digest = HA.backbone_digest(bb)
    state = {k: v.detach().cpu().clone().contiguous() for k, v in bb.state_dict().items()}
    out = h.ckpt_dir / f'export_u{u:04d}.pt'
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + '.part')
    torch.save(dict(format=X_EXPORT_FORMAT, state=state, meta=dict(update=u, checkpoint=str(path),
                                                                    checkpoint_sha256=sha, backbone_sha256=digest)),
               part)
    with open(part, 'rb') as f:
        os.fsync(f.fileno())
    os.replace(part, out)
    read = exp / HARNESS_DIR / f'{exp.name}@u{u:04d}_dev' / 'identity.json'
    read_sha = json.loads(read.read_text()).get('student_sha256') if read.is_file() else None
    record = dict(update=u, checkpoint=str(path), checkpoint_sha256=sha, export=str(out), export_sha256=sha256_file(out),
                  bytes=out.stat().st_size, backbone_sha256=digest, backbone_params=int(n),
                  harness_read=str(read) if read.is_file() else None, harness_read_student_sha256=read_sha,
                  matches_harness_read=None if read_sha is None else read_sha == digest, base=h.x_info['base'],
                  spec=h.spec.label, time=_now(), code=HA.code_identity(),     # review A30-RA-3: the code digest
                  checks=h.x_info['checks'], device=str(h.device))
    rec_dir.mkdir(parents=True, exist_ok=True)
    P.atomic_json(rec_dir / f'u{u:04d}.json', record)
    print(f'heal export: {h.spec.label} u{u:04d} -> {out} (backbone {digest[:12]}, {n:,} params; harness read '
          f'{"match" if record["matches_harness_read"] else "none" if read_sha is None else "MISMATCH"})', flush=True)
    return 1 if record['matches_harness_read'] is False else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python -m research_reset.vodepth.heal', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='heal the tied trunk (VOD-E005 P1f) with closure reads')
    r.add_argument('--exp-dir', required=True, type=Path, help='experiments/VOD-E###_<name> folder')
    r.add_argument('--manifest', required=True, help='cohort frames.jsonl (train + dev_select records)')
    r.add_argument('--layout', default='F9', choices=LAYOUTS)
    r.add_argument('--rank', default='64', help='LoRA rank r (E004 rule 4; registered survivor F9-r64)')
    r.add_argument('--init', default='aligned+split', choices=sorted(INIT_MODES),
                   help='E004 survivor initialisation: vanilla | aligned (I3) | aligned+split (I3 + 2r split)')
    r.add_argument('--drops', default=None, help='T22: dropped blocks "k1,k2" (from E004 P1b); D: any number of '
                                                 'distinct blocks of B1..B22, order kept in the label (E006a order)')
    r.add_argument('--f8-untie', default=None, help='F8 untied pair "a-b" (from E004 P1c)')
    r.add_argument('--updates', type=int, default=3000, help='planned updates; 0 = the zero-shot read only')
    r.add_argument('--max-hours', type=float, default=6.0, help='wall cap, accumulated over resumes')
    r.add_argument('--p1d-ref', default=None, help='E004 p1d run directory: G(L), G(B) reused if the protocol matches')
    r.add_argument('--device', default='mps', choices=('mps', 'cpu'))
    r.add_argument('--resume', action='store_true')
    r.add_argument('--weights-l', default=None, help='DINOv2-L .pth (default: $VOD_DINOV2_L, then p1.DEFAULT_L)')
    r.add_argument('--weights-b', default=None, help='DINOv2-B .pth, only needed when G(B) must be recomputed')
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--lr', type=float, default=2e-4)
    r.add_argument('--warmup', type=int, default=50)
    r.add_argument('--tie-lr', type=float, default=TIE_LR_DEFAULTS['tie_lr'],
                   help='lr of the closed-form (non-zero lora_B at update 0) LoRA factors; default: --lr for all')
    r.add_argument('--accum', type=int, default=4)
    r.add_argument('--pair-weight', type=float, default=1.0)
    r.add_argument('--loss-device', default='cpu', choices=('cpu', 'model'))
    r.add_argument('--mps-ln-fix', default='cpu', choices=('cpu', 'off'))
    r.add_argument('--no-grad-ckpt', action='store_true', help='disable per-application gradient checkpointing')
    r.add_argument('--no-grad-check', action='store_true', help='skip the one-pair device-vs-CPU gradient check')
    r.add_argument('--reads', default='750,1500,3000',
                   help='closure reads and milestone checkpoints (updates); 0 = a zero-shot read before any step')
    r.add_argument('--whiten', default='off', choices=WHITEN_MODES,
                   help='activation-whitened LoRA/split initialisation with train-frame input statistics (tied '
                        'layouts only; module docstring). off = the initialisation used before this option existed')
    r.add_argument('--stats-images', type=int, default=STATS_DEFAULT_IMAGES,
                   help=f'--whiten on: train frames for the input statistics, family-balanced by the {STATS_SALT!r} '
                        'hash (-1 = all)')
    r.add_argument('--tie-metric', default='meanC', choices=T.TIE_METRICS,
                   help='tied (pair, matrix) construction: meanC = the whitened split (default, unchanged); ps = the '
                        'parallel-sum metric; psc = centred PS with private bias refit (needs --whiten on and --init '
                        'aligned+split; module docstring)')
    r.add_argument('--ps-eps', type=float, default=T.PS_EPS,
                   help='ps / psc ridge: C_u + eps tr(C_u)/d I (default 1e-4; refused with meanC unless default)')
    r.add_argument('--rank-map', default=None,
                   help='JSON per-(pair, matrix) LoRA ranks (0..r*) or "untie"; unlisted matrices use --rank (must '
                        'equal the file\'s default_rank when it has one)')
    r.add_argument('--trunk-source', default=NEW_DEFAULTS['trunk_source'], choices=TRUNK_SOURCES,
                   help='dinov2 (default: the DINOv2-L file) or moge-vitl (the pinned MoGe-2 ViT-L teacher backbone as '
                        'frozen L_heal teacher and initial student weights; teacher-harness preprocessing; docstring)')
    r.add_argument('--width-plan', default=NEW_DEFAULTS['width_plan'],
                   help='layout W: a harness-plan (moge-vitl) or widthprune plan (dinov2) run directory')
    r.add_argument('--width-plan-name', default=NEW_DEFAULTS['width_plan_name'],
                   help='layout W: plan name in the plan run (default: the run\'s selected plan)')
    r.add_argument('--match-trainable', type=int, default=NEW_DEFAULTS['match_trainable'],
                   help='layout W: use the largest LoRA rank whose trainable count is <= N (overrides --rank); layout '
                        'X: the largest adapter rank r with F + r P <= N (refused when N < F)')
    r.add_argument('--student-spec', default=X_DEFAULTS['student_spec'],
                   help='layout X: the student (scalefit subject grammar; a HYB tied:...:mlp=<composed.json>[:wplan=...] '
                        'or a width-spliced tied:...:wplan=...:wblocks=... subject; module docstring "Layout X")')
    r.add_argument('--student-ref', default=X_DEFAULTS['student_ref'],
                   help='layout X: the harness eval row of the student (G-A: its backbone sha256; G-B: its scored '
                        'columns at u0)')
    r.add_argument('--adapter-rank', type=int, default=X_DEFAULTS['adapter_rank'],
                   help='layout X: zero-B LoRA rank r on the refitted / pruned MLP matrices (0: none; or '
                        '--match-trainable N)')
    r.add_argument('--rebuild-base', action='store_true',
                   help='layout X: re-materialise a recorded base whose cache file is gone (must reproduce its digest)')
    r.add_argument('--harness-reads', action='store_true',
                   help='at every read point, read the student (LoRA merged) through the MoGe-2 teacher harness '
                        '(harness.read_backbone; controls once per run); needs --trunk-source moge-vitl')
    r.add_argument('--no-probe-reads', action='store_true',
                   help='skip the P1d probe G reads (tap-fidelity rows on the probe images are still read; rule 6 '
                        'not applicable)')
    r.add_argument('--objective', default=E022_DEFAULTS['objective'], choices=OBJECTIVES,
                   help='taps (default): L_heal; heads: distil the raw outputs of the frozen MoGe-2 neck / heads on the '
                        'student trunk to the unpruned teacher\'s (VOD-E022b; needs --trunk-source moge-vitl; module '
                        'docstring "Objective")')
    r.add_argument('--head-checkpoint', default=E022_DEFAULTS['head_checkpoint'], choices=HEAD_CHECKPOINT_MODES,
                   help='--objective heads: activation checkpointing of the frozen neck / conv heads in the student '
                        'path (memory only; gradients bit-identical on CPU)')
    r.add_argument('--mask-weight-max', type=float, default=A26_DEFAULTS['mask_weight_max'],
                   help='--objective heads: cap of the mask loss weight after the Amendment 20 rule, w_mask = '
                        'min(w_mask, M), M > 0 (VOD-PREREG Amendment 26 section 5; default: no cap, the rule '
                        'unchanged)')
    r.add_argument('--ckpt-minutes', type=float, default=30.0)
    r.add_argument('--ckpt-dir', default=None, help=f'default {CKPT_ROOT}/<exp name> (campaign scratch)')
    r.add_argument('--project-updates', type=int, default=20)
    r.add_argument('--project-hours', type=float, default=5.5)
    r.add_argument('--read-reserve-min', type=float, default=15.0,
                   help='wall time kept for the final closure read (raised to 1.25 x the slowest read)')
    r.add_argument('--abort-gb', type=float, default=12.0, help='abort if the MPS driver exceeds this before update 10')
    r.add_argument('--abort-before', type=int, default=10)
    r.add_argument('--max-mem-gb', type=float, default=24.0, help='whole-run cap on max RSS and MPS driver (<0 off)')
    r.add_argument('--min-free-pct', type=float, default=P.MIN_FREE_PCT)
    r.add_argument('--max-swap-growth-mib', type=float, default=P.MAX_SWAP_GROWTH_MIB)
    r.add_argument('--min-disk-free-gb', type=float, default=20.0)
    r.add_argument('--log-every', type=int, default=10)
    # augmentation (VOD-PREREG Amendment 2)
    r.add_argument('--aug-area-min', type=float, default=0.5)
    r.add_argument('--aug-area-max', type=float, default=1.0)
    r.add_argument('--aug-flip', type=float, default=0.5)
    r.add_argument('--aug-jitter', type=float, default=0.1, help='brightness/contrast/saturation factor half-range')
    r.add_argument('--no-augment', action='store_true')
    # probe (the VOD-E004 P1d protocol; p1d defaults)
    r.add_argument('--tokens', type=int, default=1200)
    r.add_argument('--tap-norm', default='ln', choices=('ln', 'none', 'final'))
    r.add_argument('--probe-n-images', type=int, default=240)
    r.add_argument('--probe-salt', default=P.P1D_SALT)
    r.add_argument('--folds', type=int, default=5)
    r.add_argument('--fold-salt', default=P.FOLD_SALT)
    r.add_argument('--lambdas', default=P.PROBE_LAMBDAS)
    r.add_argument('--ridge-penalty', default='plain', choices=('plain', 'scaled'))
    r.add_argument('--min-pixels', type=int, default=1)
    r.add_argument('--min-patches', type=int, default=8)
    r.add_argument('--draws', type=int, default=10000)
    r.add_argument('--boot-seed', type=int, default=P.BOOT_SEED)
    r.add_argument('--stop-after-updates', type=int, default=None, help=argparse.SUPPRESS)   # tests: interrupt
    r.add_argument('--arch-l', default=None, help=argparse.SUPPRESS)    # JSON DinoVisionTransformer kwargs (tests)
    r.add_argument('--arch-b', default=None, help=argparse.SUPPRESS)
    m = sub.add_parser('materialize', help='layout X: build and admit (G-A) the frozen base, cache it (child process)')
    m.add_argument('--exp-dir', required=True, type=Path)
    m.add_argument('--manifest', required=True)
    m.add_argument('--student-spec', required=True)
    m.add_argument('--student-ref', required=True)
    m.add_argument('--tokens', type=int, default=1200)
    m.add_argument('--device', default='mps', choices=('mps', 'cpu'))
    m.add_argument('--ckpt-dir', default=None)
    m.add_argument('--abort-gb', type=float, default=12.0)
    m.add_argument('--max-mem-gb', type=float, default=24.0)
    m.add_argument('--min-free-pct', type=float, default=P.MIN_FREE_PCT)
    m.add_argument('--max-swap-growth-mib', type=float, default=P.MAX_SWAP_GROWTH_MIB)
    m.add_argument('--min-disk-free-gb', type=float, default=20.0)
    e = sub.add_parser('export', help='layout X: the exported student of a checkpoint, weights-only (export_x)')
    e.add_argument('--exp-dir', required=True, type=Path)
    e.add_argument('--update', required=True, type=int)
    e.add_argument('--device', default=None, choices=('mps', 'cpu'))
    c = sub.add_parser('closure', help='re-run a closure read for a saved checkpoint')
    c.add_argument('--exp-dir', required=True, type=Path)
    c.add_argument('--ckpt', required=True)
    c.add_argument('--p1d-ref', default=None)
    c.add_argument('--device', default=None, choices=('mps', 'cpu'))
    c.add_argument('--weights-l', default=None)
    c.add_argument('--weights-b', default=None)
    return ap


def main(argc: int, *argv: str) -> int:
    args = build_parser().parse_args(list(argv[1:]))
    from research_reset.vodepth import assets as A
    if USE_ASSETS:
        A.setup()                       # scratch folders, TMPDIR, HF/TORCH caches inside the campaign scratch
    exp = Path(args.exp_dir)
    invocation = ['-m', 'research_reset.vodepth.heal', *argv[1:]]
    if args.cmd == 'materialize':       # layout X: the child process of `run` (writes <exp>/base and the cache only)
        return cmd_materialize(args)
    if args.cmd == 'export':
        return cmd_export(args)
    if args.cmd == 'run':
        try:
            check_x_args(args)          # layout X's refusals, before anything is written (no-op for other layouts)
            check_tie_lr(args)
        except ValueError as e:
            raise SystemExit(f'heal run refused: {e}') from None
        started = (exp / 'train_log.csv').exists() or (exp / 'checkpoints.csv').exists()
        if started and not args.resume:
            raise SystemExit(f'{exp} already holds a heal run; pass --resume to continue it (results are never '
                             'overwritten)')
        tie_group = None
        if args.resume:
            old = json.loads((exp / 'config.json').read_text())
            tie_group = old.pop('tie_group', None)      # --tie-lr's build record, not an option: carried over below
            for k, v in RESUME_DEFAULTS.items():    # written before the option existed: it ran with the default
                old.setdefault(k, v)
            new = core_config(args)
            diff = sorted(k for k in set(old) | set(new) if k not in ('resume', 'stop_after_updates', 'registered')
                          and old.get(k) != new.get(k))
            if diff:
                raise SystemExit(f'--resume with a different configuration: {diff}')
            env_old = exp / 'environment.json'
            if env_old.exists():        # assets.Experiment and setup() rewrite it: keep the earlier invocation's copy
                shutil.copy2(env_old, exp / f'environment.before_resume_{time.strftime("%Y%m%dT%H%M%S")}.json')
        registered = dict(prereg='VOD-PREREG VOD-E005 + Amendment 2', loss='REASONED_IDEAS l.4363-4364',
                          rule6='l.4300-4303', s0_gate='l.4440')
        if args.layout == 'D':
            registered = dict(prereg='VOD-PREREG Amendment 6 "Use" (E007 needs its own registration)',
                              loss=f'REASONED_IDEAS l.4363-4364 taps + CLS; {D_LOCAL_TERM}', rule6=D_RULE6)
        if args.whiten == 'on':
            registered['whiten'] = ('activation-whitened initialisation from train-frame input statistics (heal.py '
                                    'docstring): not part of the VOD-E005 registration; its own registration or '
                                    'amendment decides how such a run is used')
        if args.layout == 'W':
            registered = dict(prereg='VOD-PREREG Amendment 15 / VOD-E017 width arm (its registration decides use)',
                              loss=f'REASONED_IDEAS l.4363-4364 taps + CLS; {W_LOCAL_TERM}', rule6=W_RULE6)
        if args.trunk_source != 'dinov2':
            registered['trunk_source'] = ('MoGe-2 ViT-L teacher backbone as trunk and initial weights (heal.py '
                                          'docstring "Trunk source"; VOD-E017)')
        if args.harness_reads:
            registered['harness_reads'] = ('teacher-harness reads (harness.read_backbone) at every read point: the '
                                           'registered real-metric reads of VOD-E017')
        if args.no_probe_reads:
            registered['rule6'] = NO_PROBE_RULE6
        if args.tie_metric != 'meanC' or args.rank_map:
            registered['tie'] = ('PS / PSc tie metric and/or per-matrix rank map (heal.py docstring "Tie metric and '
                                 'per-matrix rank maps"; ALG-2 / ALG-3): not part of the VOD-E005 registration; its own '
                                 'registration or amendment decides how such a run is used')
        if args.objective == 'heads':
            registered['objective'] = ('VOD-PREREG Amendment 21 / VOD-E022b: output-level distillation through the '
                                       'frozen MoGe-2 neck and heads (heal.py docstring "Objective")')
            registered['loss'] = ('VOD-E021 loss (VOD-PREREG Amendment 20 section 1; headfit.LOSS_VERSION), weights by '
                                  'the Amendment 20 rule on this run\'s u0 first-batch terms (weights.json); '
                                  + HEADS_LOCAL_TERM)
        if getattr(args, 'mask_weight_max', A26_DEFAULTS['mask_weight_max']) is not None:
            registered['mask_weight_max'] = ('VOD-PREREG Amendment 26 section 5 / VOD-E027: the Amendment 20 rule\'s '
                                             'mask weight capped, w_mask = min(w_mask, --mask-weight-max) (heal.py '
                                             'docstring "--mask-weight-max")')
        if args.layout == 'X':
            registered['layout_x'] = ('VOD-E030 design (heal.py docstring "Layout X"): the admitted HYB / TB0 base '
                                      '(G-A, G-B), b1\'s trainable rule plus zero-B adapters on the refitted / pruned '
                                      'MLP matrices; its own amendment registers the run and decides its use')
        config = dict(core_config(args), resume=bool(args.resume), registered=registered)
        if tie_group is not None:
            config['tie_group'] = tie_group
        with A.Experiment(exp, invocation, config) as rec:
            base_env = json.loads((exp / 'environment.json').read_text())
            rc = Healer(args, exp, base_env).run()
            rec.rc = rc
        return rc
    record = exp / 'closure_reads' / f'{Path(args.ckpt).stem}_{time.strftime("%Y%m%dT%H%M%S")}'
    args.record_dir = str(record)
    with A.Experiment(record, invocation, dict(vars(args), exp_dir=str(exp))) as rec:
        base_env = json.loads((record / 'environment.json').read_text())
        rc = cmd_closure(args, base_env)
        rec.rc = rc
    return rc


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
