"""VOD-E014 (VOD-PREREG Amendment 11): a real-metric route test through the frozen MoGe-2 ViT-L teacher's own heads;
VOD-E016 (Amendment 13): closed-form tap re-alignment (TRA) of the compressed backbone, folded into the teacher's heads.

DIAGNOSTIC HARNESS ONLY (Amendment 11): the compressed teachers built here are never named, kept, exported or shipped.
Every number is a zero-shot diagnostic (rule 3); nothing here changes rule 6. Never downloads, never calls torch.cuda
(depthModelMax/v5/backend.py helpers), reads weights weights-only with the pinned SHA-256 (teacher_eval.resolve_weights).

Subject
  The MoGe-2 ViT-L teacher loaded exactly as teacher_eval.py loads it for `--model vitl` (prepare_env, resolve_weights,
  research_reset/models/moge_adapter.py load_moge2, fp32, eval, no grad). Its encoder backbone teacher.m.encoder.backbone
  is a DINOv2 DinoVisionTransformer (vendored in pinned MoGe). `backbone_report` verifies the structure and the
  parameter count programmatically and every run records it: depth 24, width d = 1024, MLP hidden m = 4096 (fc1 -> GELU
  -> fc2), 16 heads of 64, LayerScale ls1/ls2, no register tokens, unchunked blocks; parameters 304,368,640 = embedding
  2,008,064 (patch 602,112 + bias 1,024, CLS 1,024, positions 1,370 x 1,024, mask token 1,024) + 24 x 12,598,272 + final
  norm 2,048 (= prune.VITL_TRUNK). One MLP unit costs 2d + 1 = 2,049 parameters (fc1 row, its bias, fc2 column).

Notation (k = block 0..23, j = hidden unit 0..m-1, t = token, CLS included)
  a_kj(t)   the fc2 input of block k (= GELU(fc1 x)_j), captured by forward PRE-hooks on fc2 while
            moge_adapter.encode(model, x, 1200) runs: the teacher's own encode path (bilinear antialiased resize to the
            14 x token grid, ImageNet normalisation, DINOv2 blocks). x is the RGB of a train frame only, capped to
            <= 400,000 pixels exactly as teacher_eval's input protocol caps it (interface._resize_rgb), no label read.
  mu_kj = E_t a_kj, A_kj = E_t |a_kj|, V_kj = E_t (a_kj - mu_kj)^2: float64 accumulation, per-image moments merged
            exactly (Chan), the same formulas as widthprune.collect_neuron_stats (the tests check equality).
  criteria  act s = A, act_w s = A ||fc2[:, j]||, flap s = V ||fc2[:, j]||^2; allocations uniform / global / global_raw;
            bias compensation +bc: fc2.bias' = fc2.bias + sum_{j pruned} fc2.weight[:, j] mu_kj. These are
            widthprune.make_plans / pruned_block / pruned_mlp / compensated_bias applied to the teacher backbone
            unchanged (they need only blk.mlp.fc1/fc2, blk.attn, ls1/ls2 of a DINOv2 block).
  taps      the residual stream after blocks 6, 12, 18, 24 (= MoGe-2 ViT-L intermediate_layers [5, 11, 17, 23]),
            captured by forward hooks on those blocks during moge_adapter.encode and normalised as widthprune does
            (p1.norm_tap, 'ln' = parameter-free per-token LayerNorm). p1.compare: rel_i = ||t_i - r_i||^2 / ||r_i||^2
            over patch tokens (r = unpruned teacher, same input), rel_mean = mean over the 4 taps; cos_i, cls_i.
  size      compressed backbone = full - depth (2d + 1)(m - keep). ViT-L, keep 2,401:
            304,368,640 - 24 x 2,049 x 1,695 = 221,015,320; it is asserted on every built model (count of the
            parameters of the backbone with the sliced blocks swapped in), and equals widthprune's VITL_UNIFORM_TRUNK.

plan (VOD-E014 W: train frames only, RGB only)
  Frames as widthprune plan (E010): manifest role 'train', buckets 0-79 (salt 'vod1', recomputed), statistics = the first
  --n-images (48) of p1.balanced_subset(salt 'vod1-fid120') = the E006a/E010 frames; fidelity = --fid-n-images (48) more
  train frames, disjoint (balanced_subset of the rest, salt 'vod1-wpfid'). Any other role or bucket is refused before
  anything is written (prune.check_selection_args / check_selection_frames). Statistics through the teacher encode path
  at --tokens 1200; plans = criteria x allocations x {plain, +bc} (default act,act_w,flap x uniform,global x both: 12,
  as E010) at the uniform keep --keep 2401 (global allocation prunes the same total); each plan is built (fc1 rows and
  fc2 columns physically sliced, compensated fc2 bias), swapped into the teacher backbone, counted (must equal the
  prediction), and its tap fidelity vs the unpruned teacher measured on the fidelity frames. `selected` = lowest mean
  rel_mean over the fidelity frames (ties: plan order). Writes config.json, command.txt, stdout.txt, stderr.txt,
  environment.json (teacher weights record, backbone_report), progress.json, frames.csv (use stats | fid), per_image.csv
  (p1.FID_FIELDS), fidelity.csv, plans.csv, block_keep.csv, plan.npz (widthprune.plan_arrays: packed keep masks, digests,
  means mu; plus fc2_bias (plan, block, d) = the fc2 bias each plan's compressed block carries; sha256 in summary.json,
  readable by widthprune.read_plan_npz / load_plan_run), stats_meta.json, summary.json (status, result; result.teacher
  names the teacher identity the plan belongs to) and the float64 statistics in
  <scratch>/harness/<experiment>/neuron_stats.npz (sha256 recorded; --resume reloads them; a resume whose recomputed
  plans differ from plan.npz while fidelity rows exist is refused, as widthprune).

eval (VOD-E014 rows on dev_select, E003 registered settings)
  Rows, sequential, one process: W = the plan's selected (or --plan-name) compressor applied to the teacher backbone,
  label --label (default 'vitl-W<keep>'); optional T (--tied, below); controls 'vitl' and 'vitb' (unless --no-controls)
  through teacher_eval's own loading path (teacher=None: resolve_weights, SHA check, load). Every row is
  teacher_eval.run (same frames file, --splits dev_select, --tokens 1200, max_area 400,000, decode_grid image,
  grid_mismatch error, min_pixels 50, per-pixel float16 dumps for the common mask): per_image.csv in the E003 format,
  sketch.jsonl, summary.json etc. in <out>/<row>/. W refuses a plan whose teacher identity differs from the loaded
  teacher (a DINOv2-L widthprune plan has the same shapes and is refused), checks plan.npz's sha256 and digests,
  asserts backbone params == full - depth (2d+1)(m - keep) == the plan's prediction and that every compressed fc2 bias
  equals plan.npz's fc2_bias bit for bit. <row>/harness_row.json records the identity (label, weights, plan, counts;
  identity = compressor, teacher, plan sha256/digest or tied statistics digest, sha256 of the swapped-in backbone).
  --resume skips rows whose summary.json is complete and resumes the others (teacher_eval --resume); a row folder
  that already holds scored frames is resumed or skipped only under the same identity (otherwise refused).
  A row stopped by teacher_eval's memory or disk guard aborts the harness (exit 3); an interrupted row (SIGINT, or
  SIGTERM, which main() maps to KeyboardInterrupt) interrupts it (exit 130). `registered` is false (with `deviations`)
  for --limit, tokens != 1200, a --plan-name other than the plan run's selected one, or an incomplete plan run.

tied (optional, eval --tied): Amendment 11's "F9 r101 i3split+w, statistics on the same train frames". tying.TyingBuilder
  needs only a DINOv2 module (.blocks with attn.qkv/proj, mlp.fc1/fc2, norm1/2, ls1/2; patch_embed, cls_token,
  pos_embed, mask_token, norm), which the teacher backbone is, so the construction applies UNCHANGED: whitening
  statistics C_u = E[x x^T] (uncentred, fp32, every token) of the qkv/proj/fc1/fc2 inputs of every tied block are
  collected by pre-hooks on the teacher encode path over the plan's 48 statistics frames (the accumulation of
  tying.collect_input_stats; the tests check equality), then TyingBuilder(backbone, stats=C,
  max_cached=max(128, 2r)).build(tying.variant('F9', 24, rank=101, mode='i3split', whiten=True)) (heal's whitened
  zero-shot construction, heal.INIT_MODES 'aligned+split' -> 'i3split'), its applications are swapped into the backbone
  and the count must equal tying.spec_trunk_params (220,908,544 for ViT-L, E010 T2). The statistics digest
  (heal.stats_sha256) is recorded.

TRA (eval --tra; VOD-E016, Amendment 13; no SGD, no GT, zero deployed parameters)
  Subject S = a compressed backbone (W, or the tied row) inside the teacher; the teacher T = the same model with its
  own blocks. For every frame of the plan's 48 train STATISTICS frames (summary result.stats.frames, the same ids as
  E014) the teacher pass and the subject pass run moge_adapter.encode_layers at 1200 tokens (the teacher's encode
  path; RGB only, rgb_input) and, per tap key k, the token pairs (s, t) are accumulated in float64 on the CPU:
    k = 'tap<l>' for every tapped layer l (0-based; MoGe-2 ViT-L [5, 11, 17, 23]): the post-final-norm patch tokens
        that encoder.output_projections[i] (a 1x1 Conv2d) receives, N = token grid size per frame;
    k = 'cls': the CLS token of the last tapped layer, the only input of scale_head (one token per frame).
  Moments n, sum s, sum t, S_ss = sum s s^T, S_ts = sum t s^T, sum ||t||^2 (Moments). Fit per k (tra_fit):
    (A_k, c_k) = argmin sum ||t - (A s + c)||^2 + lam ||A||_F^2, centred: A = S_ts_c (S_ss_c + lam I)^-1,
    c = mu_t - A mu_s, lam = r tr(S_ss_c)/d, r in {1e-4, 1e-3, 1e-2, 1e-1} (r x the mean eigenvalue).
  r is chosen per k by the lowest tap SSE sum ||t - (A s + c)||^2 on the plan's 48 disjoint FIDELITY train frames
  (summary result.fid_frames), computed exactly from their moments (tra_sse); fit and selection never share a frame.
  Recorded per k (<row>/tra_fit.json, tra_taps.csv): r, lam, relative MSE sum||t - y||^2 / sum||t||^2 (and vs the
  centred teacher energy) before (A = I, c = 0) and after, in sample and held out, and every candidate's held-out MSE.
  Fold (tra_folded; exact, parameter count asserted unchanged): a consumer y = W u + b of the teacher token u gets
  W' = W A_k, b' = b + W c_k (float64, cast to fp32): output_projections[i] for 'tap<tapped[i]>', scale_head[0] (the
  first Linear of the MLP) for 'cls'. Anything else (non-1x1 conv, no bias, a non-Linear first head module) is refused.
  Rows: '<W label>+TRA' (registered subject: W blocks swapped in, fold active), the control 'vitl+TRA' (the unpruned
  teacher fitted the same way; s = t, so in the limit lam -> 0 the map is the identity on the span of the statistics
  tokens) and, with --tied, '<tied label>+TRA' (descriptive). Each is a teacher_eval.run row as above; the blocks and
  the fold are restored afterwards (asserted by digest). The moments are saved (sha256) under
  <scratch>/harness/<experiment>/tra_<label>_<sha12>.npz; --resume reloads them when their source (subject identity,
  frame ids, tokens, area, capture) is unchanged. A TRA row's identity adds the statistics sha256 (over the moment
  arrays), the prior, the grid, the chosen ratios and the lambdas; resume refuses a mismatch before any TRA record of
  scored frames is replaced. --tra-prior identity (ridge toward A = I, rows '+TRAi') and another --tra-ratios grid
  are labelled deviations. CAVEAT recorded in every run: with 48 statistics frames the CLS fit has n = 48 < d = 1024,
  so ridge toward 0 maps CLS directions outside the span of the 47 centred statistics CLS tokens to 0 (the held-out
  CLS MSE before/after is recorded; a tap whose held-out MSE rises is logged as a warning).

analyze (VOD-E014 estimands)
  teacher_eval.Analysis on the rows' per_image.csv and dumps, mask = common (REG; --mask own is a labelled deviation),
  frame weighting, seed 20261224, 10,000 draws. For each compressed row S and reference R in {vitl, vitb} and readout
  c in {U, K, Kc}: the paired family-mean log ratio of raw AbsRel, x = mean_d log(M_d(S) / M_d(R)), M_d = frame mean
  over family d's frames scored in both rows, with the E003 group bootstrap (teacher_eval.Analysis.ratio_table: groups
  resampled within family, families pooled with aligned draws; LB/UB = 5th/95th percentiles). Also oracle AbsRel
  (log ratio), delta1 and |s_i| (the oracle log-scale error; paired mean differences, same bootstrap scheme).
  Example: M(S) = 0.105, M(L) = 0.100 in each family -> x = log 1.05 = 0.0488 (a 5% raise).
  H14a: W raises U raw AbsRel by <= 5% vs L: supported if UB(x_U(W, L)) <= log 1.05, refuted if LB > log 1.05,
        else inconclusive (the point estimate is reported with it).
  H14b: W beats B: supported if UB(x_U(W, B)) < 0; 'W_worse_than_B' if LB > 0 (Amendment 11 use: the probe G is then
        declared too lenient to rank routes); else inconclusive.
  H14c: K behaves as U: the H14a and H14b verdicts computed in K equal those in U (Kc reported descriptively).
  H14a-c and their uses are registered for the W row only (the eval's compressor 'W' row, or --w-subjects); other
  subjects (the optional tied row) get the same reads labelled registered=false, with no use.
  Rows read: every eval row by default (all of them shape the common mask); with --subjects only those and the two
  references. settings.registered also needs an eval labelled registered and no row with --limit (row_deviations).
  --e003 DIR adds a reproduction check of the vitl/vitb controls against E003's L1200_dev/B1200_dev per-row CSVs.
  VOD-E016 (a TRA subject S+TRA; registered read `analyze --subjects vitl-W2401+TRA`: common mask over W+TRA, L, B):
  H16a: TRA at least halves W's U raw-AbsRel excess over L: supported if the pooled log-ratio POINT x_U(W+TRA, L) <=
        0.35 (Amendment 13: "log-ratio point <= +35%, against +70.2% in E014", the E014 report's log ratio x100);
        verdict_at_log_1_35 reports the same read at log 1.35 = 0.3001.
  H16b: W+TRA beats B: supported if UB(x_U(W+TRA, B)) < 0; worse_than_B if LB > 0; else inconclusive.
  H16c (control): |x_U(vitl+TRA, L)| < log 1.01, the point read on the control's OWN common mask (control and L
        only; the control row never enters the subjects' read unless named in --subjects).
  H16a-c and their uses are registered for the eval's registered W+TRA row only (--h16-subjects overrides; with
  --runs: subjects named vitl-W<keep>+TRA); other TRA subjects are descriptive; H14 is not read for TRA subjects.

VOD-E018 / VOD-E017 (Amendment 15). Every new option defaults to the behaviour above (the E014 / E016 runs and their
resumes are unchanged: an option missing from an old config.json compares at its default).
  plan --bias-comp accepts widthprune's full set (off | on | both, or a comma list of off, on, both, ridge, ridge_u;
    widthprune.parse_bias_comp) and --criteria also 'obs'. obs and ridge need the second moments of the fc2 inputs a_k
    (n, mu, centred scatter M2 per block and split): collect_mlp_moments captures them with fc2 forward pre-hooks
    during moge_adapter.encode at --tokens on the plan's statistics frames (the teacher encode path, as the first-order
    statistics), forms the per-image centred Gram on the device (fp32) and merges it exactly (Chan) into CPU
    accumulators of --moment-dtype (default float64 here: 8 m^2 B per block and split, ViT-L 24 x 4096^2 x 8 B =
    3.2 GB per split, 6.4 GB with the ridge fit/val split; float32 halves it). Plans, the ridge eps selection on the
    fit/val split of the statistics frames (--ridge-grid / --ridge-val-frac / --ridge-val-salt), the OBS paths
    (--obs-damp) and the compensated fc2 arrays are widthprune.make_plans / ridge_split / compensate_ridge / obs_paths
    unchanged. A ridge plan's fc2 (weight, bias) arrays go to <scratch>/<exp>/ridge_<plan>.npz (written as .pending,
    renamed after the resume check; sha256 and content digest in summary.json plan_npz.ridge_files; the plan digest
    includes the content digest); plan.npz fc2_bias holds their biases; plans.csv adds widthprune's ridge columns and
    fc2_weight_match; --save-moments keeps the moments (sha256) for a resume. The protocol (and its hash) records the
    second-order knobs and experiment VOD-E018 only when obs / ridge act; a knob given where it cannot act is refused.
  eval of a ridge plan builds fc2 from those arrays (widthprune.plan_comp: file sha256 and content digest checked) and
    asserts the built blocks' fc2 digest equals the plan's; row label '<W>+ridge' / '+ridgeu'; identity adds the digest.
  eval --tied --tied-metrics meanC,ps,psc: one tied row per metric (tying.TieSpec tie_metric; ps / psc with
    --tied-ps-eps, registered 1e-4; optional --tied-rank-map, a deviation except Amendment 17's T-ps+wf map with
    --tied-metrics ps alone), labels '<tied>', '<tied>+ps', '<tied>+psc' ('+rm<10 hex>' with a rank map).
    The statistics are collected ONCE per invocation on the plan's statistics frames (with the input means
    mu_u = E[x], float64, when psc is requested: tying.collect_input_stats(with_means=True)'s accumulation) and shared;
    TyingBuilder(means=mu) for psc. Every row's count must equal tying.spec_trunk_params; F9 r101 i3split+w on ViT-L
    must be 220,908,544 for every metric. Identities add tie_metric / ps_eps (and the means digest for psc) only for
    ps / psc, so the meanC row's identity is the historical one. Controls run once per invocation.
  Heal-track API (VOD-E017): load_teacher(device) -> teacher_eval.MoGeTeacher (pinned sha256), teacher_backbone(t),
    read_backbone(student, teacher=, label=, out_dir=, manifest=, device=, tokens=1200, max_minutes=None,
    identity=None) -> dict(status, row_dir, n_ok, seconds, ...): the student replaces teacher.m.encoder.backbone for one
    registered dev_select row (teacher_eval.run, E003 settings) in <out_dir>/<label>_dev (per_image.csv + identity.json:
    label, student state sha256, identity, code identity), then the teacher backbone is restored and checked by digest;
    controls(teacher, out_dir, manifest, device, tokens=1200) writes the vitl / vitb rows (L/B<tokens>_dev), skipped
    when present under the same code identity and (review fix) the same recorded row identity (teacher, protocol:
    frames, tokens, limit), refused otherwise. Both results also carry error / detail (the failure reason).
  analyze --rows DIR[,DIR...] (row folders, eval directories or folders of *_dev rows) [--controls DIR with
    L<tokens>_dev / B<tokens>_dev]: the same paired family-mean log ratios; rows scored with different code identities
    (teacher_eval environment.json vodepth_sha256.combined) are refused unless --allow-mixed-code (recorded, then not
    registered). --h18 [role=label,...] (defaults H18_DEFAULT_LABELS) and --h17 A@u0250,B@u0250 (early reads
    @--h17-early u0100, descriptive u0 reads @--h17-zero u0000) add the registered reads (hypotheses_h18 / _h17):
    H18a W-ridge < W-bc (UB < 0, U raw AbsRel); H18b the lower of T-ps / T-psc (point) < T-meanC (UB < 0); H18c the
    best tied vs the best width row (descriptive); E017 arms = the lowest width / tied rows by the U point vs L.
    Amendment 17 (review fix): role tpswf = T-ps+wf (--tied-metrics ps --tied-rank-map <VOD-E020_wf_ps map>: the only
    registered rank map, WF_PS_MAP_DIGEST; 220,908,544 checked; run it with the W-bc eval, whose plan holds E014's
    statistics frames): H18d T-ps+wf < T-ps (UB < 0); the E017 tied arm and H18c's best tied row include it.
    H17a the lower arm at u250 (point) is lower by UB < 0; H17b its U log ratio vs L <= 0.20 (point; the units of
    E014's '+70%'; log 1.20 = 0.1823 and the UB reported too); H17c each arm improves u100 -> u250 (UB < 0), with the
    slope per 100 updates. With --h18 / --h17 H14 is descriptive unless --w-subjects. Review fixes: a missing u250 read
    leaves H17a not estimable with no route use; an E017 arm chosen while a candidate row was not read is 'provisional'.

VOD-E021 (Amendment 19; research_reset/vodepth/headfit.py). Defaults unchanged (read_backbone is read_model with
  heads_state=None: same row identity, records and result).
  read_model(student, *, teacher, label, out_dir, manifest, device, heads_state, ...): read_backbone with the teacher's
    parameters outside the backbone (head_param_names: encoder.output_projections, neck, heads, scale head) replaced
    in place by heads_state for the row and restored afterwards (digest-checked); row identity kind 'read_model' plus
    heads_sha256 / teacher_heads_sha256 (state_digest).
  analyze --h21 L=<S_L base>,W=<S_W base>[,ROLE=<base>...] [--h21-final u1000 --h21-zero u0000 --h21-mid u0250]:
    H21a |x_U(S_L@final, L)| <= 0.03 and LB <= 0 <= UB (else every other read is descriptive); H21b S_W@final <
    S_W@zero (UB < 0); H21c S_W@final < B (UB < 0); H21d (descriptive) per role (G0 - G1) / G0, G = x_U(., L).

CLI (repository root, shared environment active; M = the cohort frames.jsonl, as E003 and E010):
  python -m research_reset.vodepth.harness plan --manifest M --exp-id VOD-E014 --name harness_plan --device mps \
      --max-minutes 60
  python -m research_reset.vodepth.harness eval --manifest M --plan <experiments>/VOD-E014_harness_plan \
      --exp-id VOD-E014 --name harness_eval --device mps --max-minutes 60 [--tied]
  python -m research_reset.vodepth.harness analyze --eval <experiments>/VOD-E014_harness_eval --exp-id VOD-E014 \
      --name harness_analysis [--e003 <experiments>/VOD-E003_teacher_baselines]
  python -m research_reset.vodepth.harness eval --manifest M --plan <experiments>/VOD-E014_harness_plan \
      --exp-id VOD-E016 --name tra_eval --device mps --tra --max-minutes 60
  python -m research_reset.vodepth.harness analyze --eval <experiments>/VOD-E016_tra_eval --subjects vitl-W2401+TRA \
      --exp-id VOD-E016 --name tra_analysis
Exit codes: complete | partial 0, aborted (memory guard) 3, interrupted 130, failed or refused 1.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import prune as PR  # noqa: E402
from research_reset.vodepth import widthprune as WP  # noqa: E402
from research_reset.vodepth import teacher_eval as TE  # noqa: E402
from depthModelMax.v5 import backend  # noqa: E402

EXPERIMENT = 'VOD-E014'
VERSION = 'harness-v1'
USE_ASSETS = True                    # teacher_eval.prepare_env + assets.environment (tests switch this off)
TOKENS = 1200                        # Amendment 11: the teacher harness runs at 1200 tokens
KEEP = WP.VITL_UNIFORM_KEEP          # 2401: the E010 W1 width
VITL = dict(depth=24, d=1024, hidden=4096, heads=16, head_dim=64, registers=0, full=PR.VITL_TRUNK,
            block=PR.VITL_BLOCK, embed=2_008_064, norm=2_048, neuron=2_049)
TIED_DEFAULT = dict(layout='F9', rank=101, init='aligned+split')
TIED_VITL_TRUNK = 220_908_544        # Amendment 10 T2 (F9 r101 i3split+w), E010 T2 student_unique_params
PLAN_FILE = WP.PLAN_FILE
H14A_MAX_LOG = math.log(1.05)        # H14a: W raises U raw AbsRel by <= 5% relative to L
COMPARE_FIELDS = ['subject', 'ref', 'mode', 'metric', 'kind', 'status', 'point', 'lb95', 'ub95', 'se', 'draws',
                  'ratio_point', 'n_families', 'families', 'excluded_families', 'per_family']
ROW_DIRS = {'vitl': 'L{tokens}_dev', 'vitb': 'B{tokens}_dev'}     # E003 row-folder names
# VOD-E018 / VOD-E017 (Amendment 15). None of these changes a default: each new option defaults to the old behaviour.
MOMENT_DTYPE = 'float64'             # harness plan: CPU accumulator of the fc2-input second moments (obs / ridge only)
PLAN_SO_DEFAULTS = dict(ridge_grid=WP.RIDGE_GRID, ridge_val_frac=WP.RIDGE_VAL_FRAC, ridge_val_salt=WP.RIDGE_SALT,
                        obs_damp=WP.OBS_DAMP, moment_dtype=MOMENT_DTYPE, save_moments=False)
# options added after the first harness runs (VOD-E014 / E016): a --resume of a run recorded before them compares as
# if they had been given at these defaults (which reproduce the historical behaviour exactly)
NEW_DEFAULTS = dict(PLAN_SO_DEFAULTS, tied_metrics='meanC', tied_ps_eps=T.PS_EPS, tied_rank_map=None, rows=None,
                    controls=None, allow_mixed_code=False, h18=None, h17=None, h17_early='u0100', h17_zero='u0000',
                    h21=None, h21_final='u1000', h21_zero='u0000', h21_mid='u0250')
H18_ROLES = ('wbc', 'wridge', 'tmeanc', 'tps', 'tpsc')
# Amendment 17 (review fix): the added E018 row T-ps+wf = the ps tie (eps 1e-4) of F9 r101 i3split+w with the rank map
# of VOD-E020_wf_ps/rank_map.json (water-filled at T2's LoRA budget on DINOv2-L train statistics; default_rank 101;
# file sha256 dee054df47757006ba08e4614f610f6a0965f74343d87aa703a581fe45124644), pinned by tying.rank_map_digest of its
# entries; its backbone is TIED_VITL_TRUNK (verified by the build). H18d: T-ps+wf < T-ps; the E017 tied arm is the
# lowest of T-meanC, T-ps, T-psc and T-ps+wf.
WF_PS_MAP_DIGEST = 'a7b4c1693e543ab8f80ad2bd83a57e2a6fab19f4b4c282066b9f5e36d2cf1c84'
WF_PS_MAP_DEFAULT_RANK = 101
H18_A17_ROLES = ('tpswf',)
H18_DEFAULT_LABELS = dict(wbc='vitl-W2401', wridge='vitl-W2401+ridge', tmeanc='vitl-F9r101w', tps='vitl-F9r101w+ps',
                          tpsc='vitl-F9r101w+psc', tpswf=f'vitl-F9r101w+ps+rm{WF_PS_MAP_DIGEST[:10]}')
H18_TIED_ROLES = ('tmeanc', 'tps', 'tpsc', 'tpswf')
H17B_MAX_LOG = 0.20                  # H17b "U raw AbsRel vs L <= +20%" in the units E014 / E016 were reported in
                                     # (+70% / +56% = pooled log ratio x 100), a point read as H16a (Amendment 13)
H17B_ALT_LOG = math.log(1.20)        # the same bound read as a ratio (log 1.20 = 0.1823; stricter), reported too
# VOD-E021 (Amendment 19; units of Amendment 18: log-points = 100 x natural-log ratio). H21a: the S_L re-fit at u1000 is
# within +-3 log-points of L (|pooled U log ratio point| <= 0.03) AND its [LB, UB] includes 0.
H21A_MAX_LOG = 0.03
H21_REQUIRED = ('L', 'W')            # --h21 roles: L = S_L (procedure control), W = S_W (H21b / H21c); others H21d only
ROW_OPTIONS = ('bench_repeats', 'bench_warmup', 'warmup', 'memlog', 'max_mps_bytes', 'data_root', 'dump_root', 'limit',
               'expect_sha', 'row_max_minutes', 'min_free_pct', 'max_swap_growth_mib', 'max_rss_gb', 'weights_b')


# --------------------------------------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------------------------------------
class Run(P.Run):
    """p1.Run (Tee'd stdout/stderr, command.txt, config.json, progress.json, flushed CSV sinks) with this module's name
    in command.txt."""

    def __init__(self, out: Path, argv: Sequence[str], config: dict, resume: bool = False):
        super().__init__(out, argv, config, resume)
        path = out / 'command.txt'
        text = path.read_text().rstrip('\n')
        head, sep, last = text.rpartition('\n')
        last = re.sub(r'(-m )research_reset\.vodepth\.p1(?=\s|$)', r'\1research_reset.vodepth.harness', last, count=1)
        path.write_text(head + sep + last + '\n')


class ResumeRefused(ValueError):
    """A --resume that would mix records of two different plans (summary goes to summary.refused<t>.json)."""


def _sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=P._jsonable).encode()).hexdigest()


def protocol_hash(proto: dict) -> str:
    return _sha256_json(proto)


def _env_setup() -> dict:
    """Scratch-local caches and the offline hub (teacher_eval.prepare_env, then the assets environment record)."""
    if USE_ASSETS:
        TE.prepare_env()
        env = PR._base_env()
    else:
        env = {}
    os.environ['HF_HUB_OFFLINE'] = '1'          # this harness never downloads
    return env


# --------------------------------------------------------------------------------------------------------------------
# Inputs (RGB only)
# --------------------------------------------------------------------------------------------------------------------
def rgb_input(path: Path, max_area: int = TE.MAX_AREA) -> torch.Tensor:
    """(1, 3, h, w) float32 in [0, 1]: the RGB teacher_eval.prepare_frame feeds the teacher, WITHOUT reading any label.
    heal.load_rgb reads only the 'rgb' array; the <= max_area cap is dev_eval._prep's RGB branch
    (interface._resize_rgb: bilinear antialiased, rounded to uint8), so the tensor equals prepare_frame's RGB."""
    from research_reset.data import interface as DI
    rgb = H.load_rgb(Path(path))
    x = rgb.astype(np.float32) / (255.0 if (rgb.dtype == np.uint8 or rgb.max() > 1.0) else 1.0)
    h0, w0 = x.shape[:2]
    f = min(1.0, math.sqrt(max_area / (h0 * w0))) if max_area else 1.0
    if f < 1.0:
        u8 = np.clip(np.round(x.astype(np.float64) * 255.0), 0, 255).astype(np.uint8)
        x = DI._resize_rgb(u8, int(round(h0 * f)), int(round(w0 * f))).astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]


class Item:
    def __init__(self, frame: P.Frame, x: torch.Tensor, grid: Tuple[int, int]):
        self.frame, self.x, self.grid = frame, x, grid


def prepare_items(frames: Sequence[P.Frame], tokens: int, max_area: int) -> Tuple[List[Item], List[dict]]:
    from research_reset.models import moge_adapter as ma
    items, failures = [], []
    for f in frames:
        try:
            x = rgb_input(f.path, max_area)
            items.append(Item(f, x, ma.token_grid(tokens, x.shape[-2], x.shape[-1])))
        except Exception as e:      # noqa: BLE001  (reported; every selection frame is required)
            failures.append({'id': f.id, 'path': str(f.path), 'error': f'{type(e).__name__}: {e}'})
    return items, failures


def selection_frames(manifest: Path, args) -> Tuple[List[P.Frame], List[P.Frame], dict]:
    """widthprune plan's frame rules: statistics and disjoint fidelity frames, train role, buckets 0-79 only."""
    skipped: List[dict] = []
    roles = [r for r in args.roles.split(',') if r]
    frames = P.load_frames(Path(manifest), None, PR._range(args.bucket_range), roles, None, P.SALT, None, skipped)
    PR.check_selection_frames(frames)
    eligible = P.subset_counts(frames)
    pick = P.balanced_subset if args.balance else P.hashed_subset
    pool = pick(frames, args.pool or args.n_images, args.subset_salt)
    sframes = pool[:args.n_images] if args.n_images else pool
    taken = {f.id for f in sframes}
    fframes: List[P.Frame] = []
    if args.fid_n_images:
        rest = [f for f in frames if f.id not in taken]
        fframes = pick(rest, args.fid_n_images, args.fid_salt)[:args.fid_n_images]
        if len(fframes) < args.fid_n_images:
            raise RuntimeError(f'only {len(fframes)} train frames left for --fid-n-images {args.fid_n_images}')
    PR.check_selection_frames(list(sframes) + list(fframes))
    info = dict(salt=args.subset_salt, fid_salt=args.fid_salt, balanced=bool(args.balance), pool=len(pool),
                n=len(sframes), n_fid=len(fframes), by_family=P.subset_counts(sframes),
                fid_by_family=P.subset_counts(fframes), eligible_by_family=eligible, manifest_records_not_ok=skipped,
                roles=roles, bucket_range=args.bucket_range, labels_read=False)
    return list(sframes), list(fframes), info


# --------------------------------------------------------------------------------------------------------------------
# The teacher backbone
# --------------------------------------------------------------------------------------------------------------------
def backbone_of(model) -> nn.Module:
    return model.encoder.backbone


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def backbone_report(bb: nn.Module) -> dict:
    """Structure and parameter counts of a DINOv2-style backbone, read from the module (nothing assumed)."""
    blocks = T._blocks(bb)
    blk = blocks[0]
    dm = WP.dims(bb)
    mlp = blk.mlp
    mlp_ok = all(hasattr(mlp, n) for n in ('fc1', 'fc2', 'act'))
    reg = getattr(bb, 'register_tokens', None)
    n_reg = int(getattr(bb, 'num_register_tokens', 0) or 0)
    per_block = [count_params(b) for b in blocks]
    embed = sum(count_params(m) for m in (bb.patch_embed,)) + sum(
        p.numel() for p in (bb.cls_token, bb.pos_embed, getattr(bb, 'mask_token', None), reg) if p is not None)
    norm = count_params(bb.norm)
    full = count_params(bb)
    shapes_same = all(b.mlp.fc1.weight.shape == blk.mlp.fc1.weight.shape and
                      b.attn.qkv.weight.shape == blk.attn.qkv.weight.shape for b in blocks)
    ls_ok = all(getattr(getattr(b, n), 'gamma', None) is not None for b in blocks for n in ('ls1', 'ls2'))
    rep = dict(cls=type(bb).__name__, block_cls=type(blk).__name__, mlp_cls=type(mlp).__name__,
               act=type(getattr(mlp, 'act', None)).__name__, mlp_fc1_fc2=mlp_ok, layerscale=ls_ok,
               depth=dm['depth'], d=dm['d'], hidden=dm['hidden'], heads=dm['heads'], head_dim=dm['head_dim'],
               registers=n_reg, chunked=bool(getattr(bb, 'chunked_blocks', False)),
               mask_token=getattr(bb, 'mask_token', None) is not None, patch_size=int(getattr(bb, 'patch_size', 0)),
               pos_embed=list(bb.pos_embed.shape), uniform_blocks=shapes_same and len(set(per_block)) == 1,
               params=dict(full=full, embed=embed, norm=norm, block=per_block[0], blocks=sum(per_block),
                           sum_check=bool(embed + norm + sum(per_block) == full)),
               neuron=dm['neuron'], head=dm['head'])
    checks = dict(depth=rep['depth'] == VITL['depth'], d=rep['d'] == VITL['d'], hidden=rep['hidden'] == VITL['hidden'],
                  heads=rep['heads'] == VITL['heads'], registers=rep['registers'] == 0, unchunked=not rep['chunked'],
                  gelu=rep['act'] == 'GELU', mlp=mlp_ok, layerscale=ls_ok, uniform=rep['uniform_blocks'],
                  full=full == VITL['full'], block=per_block[0] == VITL['block'], embed=embed == VITL['embed'],
                  norm=norm == VITL['norm'], neuron=dm['neuron'] == VITL['neuron'], sum=rep['params']['sum_check'])
    rep['vitl_checks'] = checks
    rep['is_vitl'] = all(checks.values())
    return rep


def require_vitl(rep: dict) -> None:
    bad = [k for k, v in rep['vitl_checks'].items() if not v]
    if bad:
        raise ValueError(f'teacher backbone is not the expected MoGe-2 ViT-L DINOv2 structure: failed {bad}; report '
                         f'{ {k: rep[k] for k in ("depth", "d", "hidden", "heads", "registers", "act")} } '
                         f'params {rep["params"]}')


def expected_backbone(full: int, dm: dict, keep: int) -> int:
    """full - depth (2d + 1)(m - keep): the uniform-keep MLP-width backbone (ViT-L keep 2401 -> 221,015,320)."""
    return int(full - dm['depth'] * dm['neuron'] * (dm['hidden'] - int(keep)))


def backbone_digest(bb: nn.Module) -> str:
    """sha256 over the backbone state (names, shapes, dtypes, bytes on the CPU): the identity of an injected model."""
    h = hashlib.sha256()
    for name, t in sorted(bb.state_dict().items()):
        t = t.detach().cpu().contiguous()
        h.update(f'{name}:{list(t.shape)}:{t.dtype}\n'.encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def load_teacher(device, *legacy, **legacy_kw):
    """Two call forms.
    load_teacher(device) -- the heal-track contract (VOD-E017): the MoGe-2 ViT-L teacher as teacher_eval loads it for
        `--model vitl` (prepare_env, resolve_weights against the pinned SHA-256, never downloads; load_moge2
        weights_only, strict; fp32, eval, no grad), wrapped in teacher_eval.MoGeTeacher (`.m` = the MoGe model). The
        object also carries `harness_record` (weights record, identity 'sha256:<file sha>', and the sha256 of the
        backbone state at load, which read_backbone / controls check before every read).
    load_teacher(model_key, weights, expect_sha, device) -- the harness's own loader (returns (model, record))."""
    if legacy or legacy_kw:
        return load_teacher_model(device, *legacy, **legacy_kw)
    _env_setup()
    dev = backend.select_device(device) if isinstance(device, str) else device     # MPS unavailable: raises
    model, rec = load_teacher_model('vitl', None, 'pinned', dev)
    t = TE.MoGeTeacher(model)
    t.harness_record = dict(rec, backbone_sha256=backbone_digest(backbone_of(model)), device=str(dev))
    return t


def teacher_backbone(teacher) -> nn.Module:
    """The heal-track contract: the nn.Module at teacher.m.encoder.backbone (a DINOv2 DinoVisionTransformer)."""
    return teacher.m.encoder.backbone


def load_teacher_model(model_key: str, weights: Optional[str], expect_sha: str, device) -> Tuple[nn.Module, dict]:
    """teacher_eval._setup's loading lines for `model_key`: resolve_weights (SHA-256 against the pin; never downloads),
    moge_adapter.load_moge2 (weights_only, strict), fp32, eval, no grad."""
    from research_reset.training import compat
    compat.install()
    rec = TE.resolve_weights(model_key, weights, expect_sha)
    from research_reset.models import moge_adapter as ma
    t0 = time.time()
    model, info = ma.load_moge2(TE.MODELS[model_key][0], str(device))
    model = model.requires_grad_(False).eval()
    if next(model.parameters()).dtype != torch.float32:
        raise TypeError('teacher is not fp32')
    info = dict(info, load_s=time.time() - t0, memory_after_load=backend.memory_report(device))
    return model, dict(weights=rec, teacher=info, identity=f'sha256:{rec["sha256"]}', injected=False)


def injected_record(model: nn.Module) -> dict:
    return dict(weights=None, teacher=dict(params=count_params(model)), injected=True,
                identity=f'injected:{backbone_digest(backbone_of(model))}')


@contextlib.contextmanager
def swapped_blocks(bb: nn.Module, new_blocks: Sequence[nn.Module]):
    """backbone.blocks[k] = new_blocks[k] for the duration; the original modules are restored on exit (also on error).
    Only the ModuleList entries change: the teacher's own encode path then runs the compressed blocks."""
    blocks = T._blocks(bb)
    if len(new_blocks) != len(blocks):
        raise ValueError(f'{len(new_blocks)} blocks for a backbone of depth {len(blocks)}')
    old = list(blocks)
    try:
        for k, b in enumerate(new_blocks):
            blocks[k] = b
        yield bb
    finally:
        for k, b in enumerate(old):
            blocks[k] = b


def clear_hooks(model: nn.Module) -> int:
    """Remove every forward (pre-)hook from the harness-owned teacher. teacher_eval.run's MemProbe attaches sampling
    hooks to the backbone blocks, neck and heads on MPS and never removes them; without this a later row on the same
    model would also run the earlier rows' probes. The harness's own hooks are always removed in `finally` blocks, so
    nothing else is lost. Returns the number removed."""
    n = 0
    for m in model.modules():
        for d in (m._forward_hooks, m._forward_pre_hooks):
            n += len(d)
            d.clear()
    return n


def compressed_blocks(bb: nn.Module, plan: WP.Plan, means: Dict[str, Optional[np.ndarray]]) -> List[nn.Module]:
    """Per block: widthprune.pruned_block (fc1 rows / fc2 columns physically sliced; compensated fc2 bias with +bc;
    attention, norms and LayerScale are the original modules) or the original block if nothing is pruned there."""
    if plan.mlp_keep.shape[0] != len(T._blocks(bb)):
        raise ValueError(f'{plan.name}: plan depth {plan.mlp_keep.shape[0]} != backbone depth {len(T._blocks(bb))}')
    if not plan.head_keep.all():
        raise ValueError(f'{plan.name}: head pruning is not part of VOD-E014 (MLP width only)')
    comp = WP.plan_comp(plan)       # ridge plans (VOD-E018): the compensated fc2 arrays (sha256 + digest checked)
    out = []
    for k, blk in enumerate(T._blocks(bb)):
        if plan.mlp_keep[k].all():
            out.append(blk)
        else:
            ck = None
            if comp is not None:
                if k not in comp:
                    raise ValueError(f'{plan.name}: no compensated fc2 arrays for block {k}')
                ck = comp[k]
            out.append(WP.pruned_block(blk, plan.mlp_keep[k], plan.head_keep[k],
                                       None if means.get('mlp_mean') is None else means['mlp_mean'][k], None,
                                       plan.bias_comp, ck))
    return out


def plan_fc2_biases(bb: nn.Module, plans: Sequence[WP.Plan], stats: Dict[str, np.ndarray]) -> np.ndarray:
    """(n_plans, depth, d) float32: the fc2 bias of each plan's compressed blocks (widthprune.compensated_bias for +bc,
    the ridge plan's compensated fc2 bias for +ridge / +ridgeu, the original bias otherwise), exactly as pruned_mlp
    computes it."""
    out = []
    for p in plans:
        comp = WP.plan_comp(p)
        rows = []
        for k, blk in enumerate(T._blocks(bb)):
            b = blk.mlp.fc2.bias
            if comp is not None and not p.mlp_keep[k].all() and comp[k][1] is not None:
                rows.append(np.asarray(comp[k][1]).astype(np.float32))
                continue
            if p.bias_comp:
                b = WP.compensated_bias(blk.mlp.fc2.weight, b, np.nonzero(~p.mlp_keep[k])[0], stats['mlp_mean'][k])
            rows.append(b.detach().cpu().to(torch.float32).numpy())
        out.append(np.stack(rows))
    return np.stack(out)


def built_fc2_biases(blocks: Sequence[nn.Module]) -> np.ndarray:
    return np.stack([b.mlp.fc2.bias.detach().cpu().to(torch.float32).numpy() for b in blocks])


def built_comp_digest(blocks: Sequence[nn.Module], plan: WP.Plan) -> str:
    """widthprune.comp_digest of the fc2 (weight, bias) the built blocks of a ridge plan CARRY (pruned blocks only):
    equals plan.comp_digest iff the compensated arrays of the plan file are the ones applied."""
    comp = {}
    for k, b in enumerate(blocks):
        if not plan.mlp_keep[k].all():
            fc2 = b.mlp.fc2
            comp[k] = (fc2.weight.detach().cpu().numpy(), None if fc2.bias is None else fc2.bias.detach().cpu().numpy())
    return WP.comp_digest(comp)


# --------------------------------------------------------------------------------------------------------------------
# Hooks on the teacher encode path
# --------------------------------------------------------------------------------------------------------------------
def _np64(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float64).numpy()


def encode(model, x: torch.Tensor, tokens: int):
    """The teacher's own encode path (moge_adapter.encode: resize to the token grid, normalisation, DINOv2 blocks,
    final norm, output projections)."""
    from research_reset.models import moge_adapter as ma
    return ma.encode(model, x, tokens)


@torch.no_grad()
def collect_mlp_stats(model, images: Iterable[torch.Tensor], tokens: int) -> Dict[str, np.ndarray]:
    """widthprune.collect_neuron_stats's MLP statistics (same keys and formulas), with the activations captured by fc2
    forward pre-hooks while moge_adapter.encode(model, x, tokens) runs."""
    bb = backbone_of(model)
    blocks = T._blocks(bb)
    dm = WP.dims(bb)
    depth, m = dm['depth'], dm['hidden']
    acc = dict(n=np.zeros(depth, np.int64), mlp_abs=np.zeros((depth, m)), mlp_mean=np.zeros((depth, m)),
               mlp_m2=np.zeros((depth, m)))

    def hook(k):
        def fn(module, inputs):
            x = inputs[0].reshape(-1, inputs[0].shape[-1])
            acc['mlp_abs'][k] += _np64(x.abs().sum(0))
            nb = x.shape[0]
            mb = x.mean(0)
            m2b = ((x - mb) ** 2).sum(0)
            mb, m2b = _np64(mb), _np64(m2b)
            na = int(acc['n'][k])
            tot = na + nb
            delta = mb - acc['mlp_mean'][k]
            acc['mlp_mean'][k] += delta * (nb / tot)
            acc['mlp_m2'][k] += m2b + delta ** 2 * (na * nb / tot)
            acc['n'][k] = tot
        return fn

    handles = [blk.mlp.fc2.register_forward_pre_hook(hook(k)) for k, blk in enumerate(blocks)]
    n_images = 0
    try:
        for x in images:
            encode(model, x, tokens)
            n_images += 1
    finally:
        for h in handles:
            h.remove()
    if n_images == 0:
        raise ValueError('no statistics images')
    n = acc['n'].astype(np.float64)[:, None]
    return dict(n_images=np.array(n_images), n_tokens=acc['n'], mlp_abs=acc['mlp_abs'] / n,
                mlp_mean=acc['mlp_mean'], mlp_var=acc['mlp_m2'] / n)


@torch.no_grad()
def collect_tie_stats(model, images: Iterable[torch.Tensor], tokens: int, blocks: Sequence[int],
                      with_means: bool = False):
    """tying.collect_input_stats's statistics (C_u = E[x x^T] of the qkv / proj / fc1 / fc2 inputs, every token,
    per-image Grams on the device accumulated on the CPU in fp32) with the inputs captured by forward pre-hooks while
    moge_adapter.encode(model, x, tokens) runs. with_means=True (the psc tie of VOD-E018) returns (C, mu, n) exactly as
    tying.collect_input_stats(..., with_means=True): also the input means mu = E[x] (per-image token sums on the
    device, accumulated on the CPU in float64) and the token counts; C is computed exactly as without means."""
    blocks = sorted(set(int(k) for k in blocks))
    all_blocks = T._blocks(backbone_of(model))
    acc: Dict[int, Dict[str, torch.Tensor]] = {k: {} for k in blocks}
    sums: Dict[int, Dict[str, torch.Tensor]] = {k: {} for k in blocks}
    count: Dict[int, Dict[str, int]] = {k: {} for k in blocks}

    def hook(k, m):
        def fn(module, inputs):
            x = inputs[0].reshape(-1, inputs[0].shape[-1])
            g = (x.T @ x).cpu().to(torch.float32)
            if m not in acc[k]:
                acc[k][m] = torch.zeros_like(g)
                count[k][m] = 0
                if with_means:
                    sums[k][m] = torch.zeros(g.shape[0], dtype=torch.float64)
            acc[k][m] += g
            count[k][m] += x.shape[0]
            if with_means:
                sums[k][m] += x.sum(0).cpu().to(torch.float64)
        return fn

    handles = [T._linear(all_blocks[k], m).register_forward_pre_hook(hook(k, m)) for k in blocks for m in T.MATRICES]
    try:
        for x in images:
            encode(model, x, tokens)
    finally:
        for h in handles:
            h.remove()
    stats = {k: {m: acc[k][m] / count[k][m] for m in acc[k]} for k in blocks}
    if not with_means:
        return stats
    return (stats, {k: {m: sums[k][m] / count[k][m] for m in sums[k]} for k in blocks},
            {k: dict(count[k]) for k in blocks})


@torch.no_grad()
def collect_mlp_moments(model, images: Iterable[torch.Tensor], tokens: int, blocks: Sequence[int],
                        split: Optional[Sequence[int]] = None, acc_dtype=torch.float64) -> dict:
    """widthprune.collect_mlp_moments (VOD-E018 W-ridge / obs) with the fc2 inputs a (the MLP hidden after GELU)
    captured by fc2 forward PRE-hooks while moge_adapter.encode(model, x, tokens) runs (the teacher's own encode path,
    as collect_mlp_stats). Same hook arithmetic and the same returned dict, so widthprune's block_moments, ridge_solve,
    compensate_ridge and obs_paths read it unchanged: per block k and split s the token count n[s, k], the mean
    mu[s, k] (float64) and the centred scatter M2[s][k] = sum_t (a_t - mu)(a_t - mu)^T over every token (CLS included).
    Per image the centred Gram is formed on the model's device (fp32: MPS has no float64; centring per image keeps it
    well scaled) and merged exactly into the CPU accumulator (Chan: M2 += G_b + n_a n_b / n delta delta^T).
    Memory: the accumulators are 8 m^2 bytes per block and split in float64 (the harness default; ViT-L: 24 x 4096^2 x
    8 B = 3.2 GB per split, 6.4 GB with the ridge fit/val split) or half that in float32 (--moment-dtype float32,
    widthprune's default); nothing else of that size is held (the per-image Gram is freed per hook call)."""
    allb = T._blocks(backbone_of(model))
    blocks = sorted(set(int(k) for k in blocks))
    if not blocks:
        raise ValueError('collect_mlp_moments: no block')
    m = allb[0].mlp.fc2.in_features
    n_splits = 1 + (max(split) if split else 0)
    n = np.zeros((n_splits, len(allb)), np.int64)
    mean = np.zeros((n_splits, len(allb), m))
    m2 = [{k: torch.zeros(m, m, dtype=acc_dtype) for k in blocks} for _ in range(n_splits)]
    cur = [0]

    def hook(k):
        def fn(module, inputs):
            s = cur[0]
            x = inputs[0].reshape(-1, inputs[0].shape[-1])
            nb = x.shape[0]
            mb = x.mean(0)
            xc = x - mb
            acc = m2[s][k]
            acc += (xc.T @ xc).cpu().to(acc_dtype)
            mb = _np64(mb)
            na = int(n[s, k])
            tot = na + nb
            delta = mb - mean[s, k]
            if na:
                dt = torch.from_numpy(delta).to(acc_dtype)
                acc.addr_(dt, dt, alpha=na * nb / tot)
            mean[s, k] += delta * (nb / tot)
            n[s, k] = tot
        return fn

    handles = [allb[k].mlp.fc2.register_forward_pre_hook(hook(k)) for k in blocks]
    n_images = 0
    try:
        for i, x in enumerate(images):
            cur[0] = int(split[i]) if split is not None else 0
            encode(model, x, tokens)
            n_images += 1
    finally:
        for hd_ in handles:
            hd_.remove()
    if n_images == 0:
        raise ValueError('no statistics images')
    if split is not None and n_images != len(split):
        raise ValueError(f'collect_mlp_moments: {n_images} images for a split of {len(split)}')
    return dict(blocks=blocks, n=n, mean=mean, m2=m2, n_images=n_images, splits=n_splits,
                dtype=str(acc_dtype).replace('torch.', ''))


@torch.no_grad()
def encode_taps(model, x: torch.Tensor, tokens: int, taps: Sequence[int], norm: str = 'ln') -> List[torch.Tensor]:
    """Normalised (p1.norm_tap) residual stream after the 1-based blocks `taps`, captured by forward hooks on the
    backbone blocks (whatever modules are in backbone.blocks now) while moge_adapter.encode runs. CPU float32,
    (1 + N, d) each (batch item 0)."""
    bb = backbone_of(model)
    blocks = T._blocks(bb)
    out: Dict[int, torch.Tensor] = {}
    handles = []
    for t in taps:
        def fn(module, inputs, output, t=t):
            out[t] = P.norm_tap(output, norm, bb.norm)
        handles.append(blocks[t - 1].register_forward_hook(fn))
    try:
        encode(model, x, tokens)
    finally:
        for h in handles:
            h.remove()
    missing = [t for t in taps if t not in out]
    if missing:
        raise RuntimeError(f'taps {missing} were not captured on the encode path')
    return [out[t] for t in taps]


# --------------------------------------------------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------------------------------------------------
def _scratch_dir(out: Path, scratch: Optional[str]) -> Path:
    return (Path(scratch) if scratch else Path(P.SCRATCH) / 'harness') / out.name


def _stats_for(run: P.Run, args, model, sitems: Sequence[Item], device, identity: str) -> Tuple[dict, dict]:
    meta_path = run.out / 'stats_meta.json'
    ids = [it.frame.id for it in sitems]
    ids_sha = hashlib.sha256('\n'.join(ids).encode()).hexdigest()
    if run.resume and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        path = Path(meta.get('path', ''))
        if (path.is_file() and T.sha256_file(path) == meta.get('sha256') and meta.get('ids_sha256') == ids_sha
                and meta.get('tokens') == args.tokens and meta.get('teacher') == identity):
            with np.load(path, allow_pickle=False) as z:
                stats = {k: z[k].copy() for k in z.files if not k.startswith('score_')}
            run.log(f'statistics reloaded from {path} (sha256 {meta["sha256"][:12]})')
            return stats, dict(meta, reloaded=True)
        run.log('saved statistics missing or changed: recomputing')
    t0 = time.time()
    stats = collect_mlp_stats(model, (it.x.to(device) for it in sitems), args.tokens)
    run.log(f'neuron statistics on {len(sitems)} train frames through the teacher encode path '
            f'({int(stats["n_tokens"][0])} tokens per block, {time.time() - t0:.0f}s)')
    return stats, dict(n_images=len(sitems), ids_sha256=ids_sha, tokens=args.tokens, teacher=identity,
                       seconds=time.time() - t0, tokens_per_block=int(stats['n_tokens'][0]),
                       capture='fc2 forward pre-hooks during moge_adapter.encode (teacher encode path)')


def _moments_for(run: P.Run, args, model, sitems: Sequence[Item], device, blocks: Sequence[int],
                 split: Optional[Sequence[int]], identity: str) -> Tuple[dict, dict]:
    """Second moments of the fc2 inputs on the statistics frames through the teacher encode path (per split); with
    --save-moments a --resume reloads the sha256-checked scratch copy when frames, split, blocks, dtype, tokens and
    teacher are unchanged (widthprune._moments_for's rule). The copy itself is written after the resume check."""
    meta_path = run.out / 'moments_meta.json'
    ids_sha = _ids_sha([it.frame.id for it in sitems])
    split_sha = hashlib.sha256(json.dumps(list(split) if split is not None else None).encode()).hexdigest()
    want = dict(ids_sha256=ids_sha, split_sha256=split_sha, blocks=list(blocks), dtype=args.moment_dtype,
                tokens=args.tokens, teacher=identity)
    if run.resume and args.save_moments and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        path = Path(meta.get('path') or '')
        if (meta.get('path') and path.is_file() and all(meta.get(k) == v for k, v in want.items())
                and T.sha256_file(path) == meta.get('sha256')):
            mom = WP.load_moments(path)
            run.log(f'second moments reloaded from {path} (sha256 {meta["sha256"][:12]})')
            return mom, dict(meta, reloaded=True)
        run.log('saved second moments missing or changed: recomputing')
    t0 = time.time()
    dt = WP.MOMENT_DTYPES[args.moment_dtype]
    mom = collect_mlp_moments(model, (it.x.to(device) for it in sitems), args.tokens, blocks, split, dt)
    tok = mom['n'][:, blocks[0]].tolist()
    m = int(mom['mean'].shape[-1])
    nbytes = int(mom['splits']) * len(blocks) * m * m * torch.tensor([], dtype=dt).element_size()
    run.log(f'second moments of {len(blocks)} blocks on {len(sitems)} train frames through the teacher encode path '
            f'(tokens per split {tok}, {args.moment_dtype}, {nbytes / 1e9:.2f} GB, {time.time() - t0:.0f}s)')
    return mom, dict(want, n_images=len(sitems), splits=mom['splits'], tokens_per_split=tok, accumulator_bytes=nbytes,
                     seconds=time.time() - t0, saved=bool(args.save_moments),
                     capture=('fc2 forward pre-hooks during moge_adapter.encode (teacher encode path); per-image '
                              'centred Gram on the device (fp32), exact Chan merge into CPU accumulators of '
                              f'{args.moment_dtype}; means float64'))


def _fid_row(plan_name: str, it: Item, scores: dict) -> dict:
    return dict(phase='fid', config=plan_name, variant=plan_name, rank='', mode='', whiten=0, pair='',
                image=it.frame.id, dataset=it.frame.dataset, group=it.frame.group, **scores)


def run_plan(run: P.Run, args, model, sitems: Sequence[Item], fitems: Sequence[Item], device, deadline: float,
             teacher_rec: dict) -> dict:
    bb = backbone_of(model)
    rep = backbone_report(bb)
    if not teacher_rec['injected']:
        require_vitl(rep)
    dm = WP.dims(bb)
    depth = dm['depth']
    full = rep['params']['full']
    taps = T.default_taps(depth)
    criteria = [c for c in str(args.criteria).split(',') if c]
    allocations = [a for a in str(args.allocations).split(',') if a]
    non_backbone = int(teacher_rec['teacher'].get('params') or count_params(model)) - full
    arith = WP.arithmetic(full, dm, list(range(depth)), None, args.keep, None, 1, args.min_keep_frac,
                          non_trunk=non_backbone, cap=PR.TOTAL_CAP)
    expected = expected_backbone(full, dm, args.keep)
    if arith['predicted_trunk'] != expected:
        raise AssertionError(f'widthprune.arithmetic {arith["predicted_trunk"]} != full - depth(2d+1)(m-keep) {expected}')
    arith['note'] = ('non_trunk/total here = the teacher\'s non-backbone parameters and the compressed teacher total; '
                     'cap/meets_cap refer to the VO-Depth student cap and do not apply to the teacher')
    run.log(f'backbone {rep["cls"]}: depth {depth}, d {dm["d"]}, m {dm["hidden"]}, heads {dm["heads"]}, registers '
            f'{rep["registers"]}, params {full:,} (ViT-L checks {"pass" if rep["is_vitl"] else "FAIL"}); keep '
            f'{args.keep}: predicted backbone {expected:,}')
    stats, stats_meta = _stats_for(run, args, model, sitems, device, teacher_rec['identity'])
    # VOD-E018: widthprune's full compensation set (off, on, both, ridge, ridge_u) and the obs criterion. obs and the
    # ridge modes need the second moments of the fc2 inputs (collected here through the teacher encode path); the
    # plans, the ridge eps selection on the fit/val split of the STATISTICS frames, the OBS paths and the compensated
    # fc2 arrays are widthprune's own functions (make_plans / ridge_split / compensate_ridge / obs_paths) unchanged.
    modes = WP.parse_bias_comp(args.bias_comp)
    ridge_modes = [m for m in modes if m in WP.RIDGE_KINDS]
    grid = WP.parse_grid(getattr(args, 'ridge_grid', WP.RIDGE_GRID))
    need_moments = 'obs' in criteria or bool(ridge_modes)
    mom = mom_meta = split = None
    if need_moments:
        if ridge_modes and len(grid) > 1:
            split = WP.ridge_split([it.frame for it in sitems], args.ridge_val_frac, args.ridge_val_salt)
        mom, mom_meta = _moments_for(run, args, model, sitems, device, list(range(depth)), split,
                                     teacher_rec['identity'])
        P.check_guards(run, device, args.max_rss_gb)
    sdir = _scratch_dir(run.out, args.scratch)
    pending: Dict[str, dict] = {}

    def comp_sink(p: WP.Plan):  # a ridge plan's fc2 arrays to a pending scratch file (renamed after the resume check)
        safe = re.sub(r'[^A-Za-z0-9_.-]', '_', p.name)
        rec = WP.save_comp(sdir / f'ridge_{safe}.npz.pending', p.ridge)
        pending[p.name] = dict(rec, final=str(sdir / f'ridge_{safe}.npz'), content_digest=p.comp_digest)
        p.ridge, p.ridge_ref = None, dict(path=rec['path'], sha256=rec['sha256'])

    extra: dict = {}
    ppath = run.out / PLAN_FILE
    prior = P.read_csv(run.out / 'per_image.csv') if run.resume else []
    try:
        plans, scores = WP.make_plans(bb, stats, arith, criteria, allocations, modes, 'norm', False, moments=mom,
                                      ridge_grid=grid, obs_damp=getattr(args, 'obs_damp', WP.OBS_DAMP), info=extra,
                                      comp_sink=comp_sink if ridge_modes else None,
                                      guard=lambda: P.check_guards(run, device, args.max_rss_gb), log=run.log)
        arrays = WP.plan_arrays(plans, stats, dm)
        arrays['fc2_bias'] = plan_fc2_biases(bb, plans, stats)
        same, why = WP._plan_npz_matches(ppath, arrays)
        if not same and prior:
            raise ResumeRefused(f'--resume: the recorded {PLAN_FILE} does not match the plans recomputed now ({why}); '
                                f'the {len(prior)} fidelity rows already written belong to the recorded plans')
    except BaseException:
        for rec in pending.values():
            Path(rec['path']).unlink(missing_ok=True)
        raise
    if split is not None:
        P._write_table(run.out / 'ridge_split.csv',
                       [dict(id=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                             split='val' if sp else 'fit') for it, sp in zip(sitems, split)])
    if need_moments:
        if args.save_moments and not mom_meta.get('reloaded'):
            mom_meta.update(WP.save_moments(sdir / WP.MOMENTS_FILE, mom))
        P.atomic_json(run.out / 'moments_meta.json', mom_meta)
    del mom
    P.free(device)
    ridge_files = {}
    for name, rec in pending.items():   # the resume check passed: the pending files become the plan's files
        os.replace(rec['path'], rec['final'])
        ridge_files[name] = dict(path=rec['final'], bytes=rec['bytes'], sha256=rec['sha256'],
                                 content_digest=rec['content_digest'])
        next(p for p in plans if p.name == name).ridge_ref = dict(path=rec['final'], sha256=rec['sha256'])
    if not stats_meta.get('reloaded'):
        rec = WP._atomic_npz(sdir / 'neuron_stats.npz', dict(stats, **{f'score_{c}': s for c, s in scores.items()}))
        stats_meta.update(rec)
        P.atomic_json(run.out / 'stats_meta.json', stats_meta)
    if same:
        plan_rec = dict(path=str(ppath), bytes=ppath.stat().st_size, sha256=T.sha256_file(ppath), rewritten=False)
    else:
        plan_rec = WP._atomic_npz(ppath, arrays)
    plan_rec['file'] = PLAN_FILE
    if ridge_files:
        plan_rec['ridge_files'] = ridge_files
    means = dict(mlp_mean=stats['mlp_mean'], proj_mean=None)
    # reference taps of the unpruned teacher (only for images that still need a row)
    done = {(r['config'], r['image']) for r in prior}
    rows = list(prior)
    fids = [it.frame.id for it in fitems]
    need = [it for it in fitems if any((p.name, it.frame.id) not in done for p in plans)]
    refs: Dict[str, List[torch.Tensor]] = {}
    t0 = time.time()
    with torch.inference_mode():
        for i, it in enumerate(need):
            if time.time() > deadline:
                break
            refs[it.frame.id] = encode_taps(model, it.x.to(device), args.tokens, taps, args.tap_norm)
            if (i + 1) % 10 == 0:
                P.check_guards(run, device, args.max_rss_gb)
    if need:
        run.log(f'reference taps of the unpruned teacher on {len(refs)} fidelity frames ({time.time() - t0:.0f}s)')
    sink = run.sink('per_image.csv', P.FID_FIELDS)
    plan_rows, block_rows, not_run = [], [], []
    for p in plans:
        t0 = time.time()
        blocks = compressed_blocks(bb, p, means)
        pred = WP.predicted_trunk(full, dm, p)
        with swapped_blocks(bb, blocks):
            measured = count_params(bb)
            if not (measured == pred == expected):
                raise AssertionError(f'{p.name}: backbone params {measured:,} != predicted {pred:,} / expected '
                                     f'{expected:,}')
            bias_ok = bool(np.array_equal(built_fc2_biases(blocks), arrays['fc2_bias'][plans.index(p)]))
            if not bias_ok:
                raise AssertionError(f'{p.name}: built fc2 biases differ from plan.npz fc2_bias')
            comp_ok = None
            if p.comp:              # ridge plans: the compensated fc2 weights AND biases are the plan file's
                comp_ok = built_comp_digest(blocks, p) == p.comp_digest
                if not comp_ok:
                    raise AssertionError(f'{p.name}: built fc2 arrays differ from the compensated plan arrays')
            with torch.inference_mode():
                for i, it in enumerate(fitems):
                    if (p.name, it.frame.id) in done:
                        continue
                    if time.time() > deadline or it.frame.id not in refs:
                        break
                    tt = encode_taps(model, it.x.to(device), args.tokens, taps, args.tap_norm)
                    row = _fid_row(p.name, it, P.compare(tt, refs[it.frame.id]))
                    sink.write(row)
                    rows.append(row)
                    done.add((p.name, it.frame.id))
                    if (i + 1) % 10 == 0:
                        run.write_progress(phase='fid', plan=p.name, images_done=i + 1)
                        P.check_guards(run, device, args.max_rss_gb)
        del blocks
        P.free(device)
        tab = P.summarise_fidelity([r for r in rows if r['config'] == p.name and r['image'] in set(fids)]).get(p.name, {})
        if fitems and tab.get('n_images') != len(fitems):
            not_run.append(f'fidelity {p.name}')
        keep = p.mlp_keep.sum(1)
        plan_rows.append(dict(name=p.name, criterion=p.criterion, allocation=p.allocation, bias_comp=int(p.bias_comp),
                              keep_min=int(keep.min()), keep_median=float(np.median(keep)), keep_max=int(keep.max()),
                              keep_mean=float(keep.mean()), pruned_neurons=int((~p.mlp_keep).sum()),
                              predicted_backbone=pred, measured_backbone=measured, expected_backbone=expected,
                              match=bool(measured == pred == expected), fc2_bias_match=bias_ok, digest=p.digest(),
                              n_fid_images=tab.get('n_images', 0),
                              **{k: tab.get(k) for k in ('rel1', 'rel2', 'rel3', 'rel4', 'rel_mean', 'cos4', 'cls4')}))
        if ridge_modes:         # extra columns only in runs with ridge plans (default runs write the same table)
            plan_rows[-1].update(WP._ridge_summary(p), fc2_weight_match=comp_ok)
        block_rows += [dict(name=p.name, block=k, mlp_keep=int(keep[k])) for k in range(depth)]
        P._write_table(run.out / 'plans.csv', plan_rows)
        run.log(f'{p.name}: backbone {measured:,} (predicted {pred:,}), keep {int(keep.min())}-{int(keep.max())}, fid '
                f'rel_mean {tab.get("rel_mean")} ({time.time() - t0:.0f}s)')
        run.write_progress(phase='plans', done=[r['name'] for r in plan_rows])
        P.check_guards(run, device, args.max_rss_gb)
    del refs
    P.free(device)
    P._write_table(run.out / 'block_keep.csv', block_rows)
    P._write_table(run.out / 'fidelity.csv', P.table_rows(P.summarise_fidelity(
        [r for r in rows if r['image'] in set(fids)]), phase='fid'))
    ranked = [r for r in plan_rows if r['rel_mean'] is not None and fitems and r['n_fid_images'] == len(fitems)]
    selected = min(ranked, key=lambda r: r['rel_mean'])['name'] if ranked and not not_run else None
    best = {}
    for r in ranked:
        if r['allocation'] not in best or r['rel_mean'] < best[r['allocation']]['rel_mean']:
            best[r['allocation']] = dict(name=r['name'], rel_mean=r['rel_mean'])
    experiment = 'VOD-E018' if need_moments else EXPERIMENT
    proto = dict(experiment=experiment, version=VERSION, subject='MoGe-2 teacher encoder backbone',
                 teacher=teacher_rec['identity'], tokens=args.tokens, max_area=args.max_area, keep=args.keep,
                 criteria=criteria, allocations=allocations, bias_comp=args.bias_comp, tap_norm=args.tap_norm,
                 taps=list(taps), min_keep_frac=args.min_keep_frac, stats_ids_sha256=stats_meta['ids_sha256'],
                 fid_ids_sha256=hashlib.sha256('\n'.join(fids).encode()).hexdigest())
    so = None
    if need_moments:            # second-order knobs: in the protocol (and its hash) only when they act
        proto['second_order'] = {k: getattr(args, k) for k in PLAN_SO_DEFAULTS}
        so = WP._second_order_record(args, modes, grid, criteria, mom_meta, split, sitems, extra, plans, run.out,
                                     fitems)
    out = dict(phase='harness-plan', experiment=experiment, harness=VERSION,
               registration=('VOD-PREREG Amendment 15, VOD-E018 W-ridge (diagnostic harness; zero-shot, rule 3)'
                            if need_moments else
                            'VOD-PREREG Amendment 11, VOD-E014 W (diagnostic harness; zero-shot, rule 3)'),
               teacher=dict(identity=teacher_rec['identity'], injected=teacher_rec['injected'],
                            weights=teacher_rec.get('weights'), params=teacher_rec['teacher'].get('params')),
               backbone=rep, dims=dm, arithmetic=arith, expected_backbone=expected, keep=args.keep,
               criteria=criteria, allocations=allocations, bias_comp=args.bias_comp, tap_norm=args.tap_norm,
               taps=list(taps), stats=dict(stats_meta, frames=[it.frame.id for it in sitems]), fid_frames=fids,
               plans=plan_rows, all_match=all(r['match'] for r in plan_rows), selected=selected,
               selection_rule=('lowest mean over the train fidelity frames of the mean-tap relative MSE vs the unpruned '
                               f'teacher backbone ({args.tap_norm} taps {list(taps)}, teacher encode path); ties: plan '
                               'order'),
               best_by_allocation=best, plan_npz=plan_rec, protocol=proto, protocol_hash=protocol_hash(proto),
               labels_read=False, not_run=not_run, complete=not not_run)
    if so is not None:
        out['second_order'] = so
    return out


# --------------------------------------------------------------------------------------------------------------------
# eval
# --------------------------------------------------------------------------------------------------------------------
def load_plan(plan_dir: Path, bb: nn.Module, identity: str) -> Tuple[Dict[str, WP.Plan], dict, dict, np.ndarray]:
    """widthprune.load_plan_run (sha256 and digests checked, shapes against the backbone) plus this harness's checks:
    the plan was made by this harness for THIS teacher (identity), and its fc2_bias array."""
    s = json.loads((Path(plan_dir) / 'summary.json').read_text())
    res = s.get('result') or {}
    if res.get('phase') != 'harness-plan':
        raise ValueError(f'{plan_dir} is not a harness plan run (a widthprune DINOv2 plan is not a teacher plan)')
    if (res.get('teacher') or {}).get('identity') != identity:
        raise ValueError(f'{plan_dir}: plan teacher {(res.get("teacher") or {}).get("identity")} != loaded teacher '
                         f'{identity}')
    plans, means, info = WP.load_plan_run(Path(plan_dir), bb)
    with np.load(Path(plan_dir) / PLAN_FILE, allow_pickle=False) as z:
        if 'fc2_bias' not in z.files:
            raise ValueError(f'{plan_dir}: {PLAN_FILE} has no fc2_bias array')
        fc2 = z['fc2_bias'].copy()
    return plans, means, dict(info, summary_status=s.get('status'), protocol_hash=res.get('protocol_hash'),
                              keep=res.get('keep'), expected_backbone=res.get('expected_backbone'),
                              stats_frames=(res.get('stats') or {}).get('frames'), fid_frames=res.get('fid_frames'),
                              tokens=(res.get('protocol') or {}).get('tokens'),
                              max_area=(res.get('protocol') or {}).get('max_area')), fc2


def te_guard_args(args) -> List[str]:
    """teacher_eval's memory-guard options from the harness's. Review fix: the harness options follow p1 ('<0 = off',
    type float) while teacher_eval's --min-free-pct is an int and it has no 'off' value: '20.0' made its parser exit
    and a negative swap limit stopped every row at its first check (growth 0 > -1). Free % readings are integers, so
    free < x <=> free < ceil(x); off = -1 (free < -1 never holds) and swap growth off = inf (recorded as null)."""
    free, swap = args.min_free_pct, args.max_swap_growth_mib
    return ['--min-free-pct', '-1' if free is None or free < 0 else str(int(math.ceil(free))),
            '--max-swap-growth-mib', 'inf' if swap is None or swap < 0 else f'{swap:g}']


def row_args(args, model_key: str, label: str, out: Path, weights: Optional[str], minutes: float,
             argv: Sequence[str]) -> argparse.Namespace:
    """teacher_eval run arguments of one row: the E003 registered settings (dev_select, 1200 tokens, max_area 400,000,
    decode_grid image, grid_mismatch error, min_pixels 50, per-pixel dumps); the model label replaces --model."""
    a = ['run', '--model', model_key, '--tokens', str(args.tokens), '--frames', str(args.manifest), '--splits',
         'dev_select', '--out', str(out), '--device', args.device, '--max-minutes', f'{minutes:g}',
         '--expect-sha', args.expect_sha, '--bench-repeats', str(args.bench_repeats), '--bench-warmup',
         str(args.bench_warmup), '--memlog', args.memlog, '--max-mps-bytes', f'{args.max_mps_bytes:g}',
         *te_guard_args(args)]
    if weights:
        a += ['--weights', str(weights)]
    if args.data_root:
        a += ['--data-root', str(args.data_root)]
    if args.dump_root:
        a += ['--dump-dir', str(Path(args.dump_root) / f'{out.parent.name}__{out.name}')]
    if args.limit:
        a += ['--limit', str(args.limit)]
    if args.warmup is not None:
        a += ['--warmup', str(args.warmup)]
    ns = TE.parser().parse_args(a)
    ns.model = label
    ns.resume = (out / 'per_image.csv').exists()
    ns.argv = ['python', '-m', 'research_reset.vodepth.harness', *argv]
    ns.teacher_eval_argv = a
    return ns


def _row_status(out: Path) -> Optional[str]:
    p = out / 'summary.json'
    try:
        return json.loads(p.read_text()).get('status') if p.exists() else None
    except Exception:  # noqa: BLE001
        return None


def _canon(obj):
    return json.loads(json.dumps(obj, sort_keys=True, default=P._jsonable))


def _check_row_identity(out: Path, row: dict) -> None:
    """Review fix: a row folder that already holds scored frames (per_image.csv) may only be resumed or skipped by the
    SAME compressor. teacher_eval's own resume check compares the label and the protocol, not the weights: a plan run
    re-made, another --plan-name, tied statistics that differ (stats_sha256), a changed construction (backbone_sha256:
    sha256 of the swapped-in backbone state) or another teacher would otherwise mix two models' frames in one row. The
    identity is recorded in <row>/harness_row.json before teacher_eval runs."""
    if not (out / 'per_image.csv').exists():
        return
    try:
        prev = json.loads((out / 'harness_row.json').read_text()).get('identity')
    except Exception as e:  # noqa: BLE001
        prev = f'unreadable harness_row.json ({type(e).__name__})'
    now = _canon(row['identity'])
    if prev != now:
        diff = (sorted(k for k in set(prev) | set(now) if prev.get(k) != now.get(k)) if isinstance(prev, dict)
                else prev)
        raise ResumeRefused(f'row {row["label"]}: {out / "per_image.csv"} was scored by another compressor identity '
                            f'(differs in {diff}); recorded {prev}, now {now}. Use a new --exp-id/--name.')


def run_row(run: P.Run, args, row: dict, teacher, argv) -> dict:
    """One teacher_eval.run row (resumed or skipped when already complete). Returns the row record. A row stopped by
    teacher_eval's memory or disk guard aborts the harness (P.GuardError, exit 3) and an interrupted row interrupts it
    (KeyboardInterrupt, exit 130): teacher_eval.run catches KeyboardInterrupt and returns 130, so without this the
    harness went on to load and run the next teacher."""
    out = run.out / row['dir']
    out.mkdir(parents=True, exist_ok=True)
    _check_row_identity(out, row)
    if _row_status(out) == 'complete' and args.resume:
        run.log(f'row {row["label"]}: complete, skipped (--resume)')
        return dict(row, status='complete', skipped=True, per_image=str(out / 'per_image.csv'))
    left = (run.deadline - time.time()) / 60 if math.isfinite(run.deadline) else args.row_max_minutes
    if left <= 0.05:
        return dict(row, status='not_run', detail='harness --max-minutes reached', per_image=None)
    ns = row_args(args, row['model_key'], row['label'], out, row.get('weights'), min(args.row_max_minutes, left), argv)
    rec = dict(row, teacher_eval_argv=ns.teacher_eval_argv, resumed=bool(ns.resume), started=time.time())
    P.atomic_json(out / 'harness_row.json', rec)
    run.log(f'row {row["label"]}: teacher_eval run -> {out} ({"resume" if ns.resume else "new"})')
    try:
        rc = TE.run(ns, teacher=teacher)
        status = _row_status(out) or 'unknown'
    except Exception as e:  # noqa: BLE001  (the row is recorded as failed; the other rows still run)
        rc, status = 1, 'failed'
        rec['error'] = f'{type(e).__name__}: {e}'
        traceback.print_exc()
    try:
        detail = json.loads((out / 'summary.json').read_text()).get('detail')
    except Exception:  # noqa: BLE001  (no or unreadable summary.json)
        detail = None
    rec.update(exit_code=rc, status=status, detail=detail, finished=time.time(), per_image=str(out / 'per_image.csv'))
    P.atomic_json(out / 'harness_row.json', rec)
    run.log(f'row {row["label"]}: {status} (exit {rc})')
    if status == 'interrupted' or rc == 130:
        raise KeyboardInterrupt(f'row {row["label"]} interrupted')
    if status in ('stopped_memory', 'stopped_disk'):
        raise P.GuardError(f'row {row["label"]}: teacher_eval {status}: {detail}')
    return rec


def tied_metrics(args) -> List[str]:
    """--tied-metrics: comma list of tying.TIE_METRICS in the given order (default 'meanC' = the historical --tied)."""
    out = [m.strip() for m in str(getattr(args, 'tied_metrics', 'meanC') or 'meanC').split(',') if m.strip()]
    bad = [m for m in out if m not in T.TIE_METRICS]
    if not out or bad or len(set(out)) != len(out):
        raise ValueError(f'--tied-metrics {getattr(args, "tied_metrics", None)!r}: a comma list of distinct values of '
                         f'{T.TIE_METRICS}')
    return out


def tied_rank_map(args) -> Optional[dict]:
    """--tied-rank-map FILE (tying.load_rank_map schema) or None: dict(path, file_sha256, default_rank, entries,
    digest). A default_rank in the file must equal --tied-rank (which is the default rank either way)."""
    path = getattr(args, 'tied_rank_map', None)
    if not path:
        return None
    default, entries, sha = T.load_rank_map(path)
    if default is not None and int(default) != int(args.tied_rank):
        raise ValueError(f'--tied-rank-map {path}: default_rank {default} != --tied-rank {args.tied_rank}; pass '
                         f'--tied-rank {default}')
    return dict(path=str(path), file_sha256=sha, default_rank=default, entries=entries,
                digest=T.rank_map_digest(entries) if entries else None)


def tied_spec(args, depth: int, metric: str = 'meanC', rank_map: Optional[dict] = None) -> T.TieSpec:
    """The tied compressor: Amendment 11's F9 r101 i3split+w by default; VOD-E018 adds the tie metric (meanC, ps, psc
    with --tied-ps-eps) and an optional per-matrix rank map. A metric other than meanC needs whiten (always on here) and
    the split init (tying.TieSpec refuses otherwise)."""
    kw = {}
    if metric != 'meanC':
        kw.update(tie_metric=metric, ps_eps=float(getattr(args, 'tied_ps_eps', T.PS_EPS)))
    if rank_map is not None and rank_map['entries']:
        kw['rank_map'] = rank_map['entries']
    return T.variant(args.tied_layout, depth, rank=int(args.tied_rank), mode=H.INIT_MODES[args.tied_init], whiten=True,
                     **kw)


def tied_label(spec: T.TieSpec, base: Optional[str] = None) -> str:
    """'vitl-<layout>r<rank>w' (Amendment 11; or --tied-label) + '+ps' / '+psc' (VOD-E018; '@<eps>' when eps is not
    the registered 1e-4) + '+rm<10 hex of the rank-map digest>' with a rank map. meanC without a map: unchanged."""
    out = base or (f'vitl-{spec.name}r{spec.rank}' + ('w' if spec.whiten else ''))
    if spec.tie_metric != 'meanC':
        out += f'+{spec.tie_metric}' + ('' if spec.ps_eps == T.PS_EPS else f'@{spec.ps_eps:g}')
    if spec.rank_map:
        out += f'+rm{spec.rank_map_digest[:10]}'
    return out


def expected_tied_vitl(spec: T.TieSpec) -> Optional[int]:
    """The registered ViT-L tied size (E010 T2, Amendment 15 'backbone 220,908,544'): F9 r101 i3split+w without a rank
    map, for every tie metric (the metric never changes the count), and (Amendment 17, review fix) with the registered
    T-ps+wf rank map (WF_PS_MAP_DIGEST, water-filled at the same budget); None for other specs."""
    if (spec.name, spec.rank, spec.mode, spec.whiten) == ('F9', 101, 'i3split', True) and (
            not spec.rank_map or spec.rank_map_digest == WF_PS_MAP_DIGEST):
        return TIED_VITL_TRUNK
    return None


def tied_rank_map_deviations(trm: Optional[dict], tspecs: Sequence[Tuple[T.TieSpec, str]], args) -> List[str]:
    """--tied-rank-map is a labelled deviation, except Amendment 17's T-ps+wf row (review fix): the registered map
    (entry digest WF_PS_MAP_DIGEST, --tied-rank WF_PS_MAP_DEFAULT_RANK) applied to the ps tie alone (--tied-metrics ps;
    a non-registered --tied-ps-eps is its own deviation) with the registered layout and init."""
    if trm is None:
        return []
    if (trm.get('digest') == WF_PS_MAP_DIGEST and int(args.tied_rank) == WF_PS_MAP_DEFAULT_RANK
            and [s.tie_metric for s, _ in tspecs] == ['ps'] and args.tied_layout == TIED_DEFAULT['layout']
            and args.tied_init == TIED_DEFAULT['init']):
        return []
    return [f'--tied-rank-map {trm["path"]} (only the Amendment 17 T-ps+wf row is registered: the VOD-E020_wf_ps map '
            f'(entry digest {WF_PS_MAP_DIGEST[:12]}) with --tied-metrics ps alone)']


def build_tied(model, spec: T.TieSpec, sitems: Optional[Sequence[Item]], tokens: int, device,
               stats=None) -> Tuple[List[nn.Module], dict]:
    """The tied applications of `spec` on the teacher backbone. `stats`: None (collected here on `sitems`, the
    historical path) or (C, mu, n, info) shared by several specs of one invocation (collect_tie_stats on the plan's
    statistics frames; mu / n are None unless means were collected)."""
    bb = backbone_of(model)
    t0 = time.time()
    blocks = H.tied_blocks(spec)
    if stats is None:
        C, mu, info0 = collect_tie_stats(model, (it.x.to(device) for it in sitems), tokens, blocks), None, {}
        n_frames = len(sitems)
    else:
        C, mu, _, info0 = stats
        n_frames = info0.get('n_stats_frames')
        missing = sorted(set(blocks) - set(C))
        if missing:
            raise ValueError(f'tied statistics lack blocks {missing} needed by {spec.label}')
    if spec.tie_metric == 'psc' and mu is None:
        raise ValueError(f'{spec.label}: the psc tie needs the input means (collect_tie_stats with_means=True)')
    t1 = time.time()
    rank = int(spec.rank) if isinstance(spec.rank, int) else 0
    builder = T.TyingBuilder(bb, stats=C, max_cached=max(128, 2 * rank),
                             means=mu if spec.tie_metric == 'psc' else None)
    trunk = builder.build(spec).eval()
    apps = list(trunk.apps)
    info = dict(spec=spec.label, stats_sha256=H.stats_sha256(C), stats_blocks=blocks, n_stats_frames=n_frames,
                stats_seconds=info0.get('stats_seconds', t1 - t0), build_seconds=time.time() - t1,
                trunk_unique_params=trunk.unique_params(),
                statistic='C_u = E[x x^T] of qkv/proj/fc1/fc2 inputs, every token, fp32, teacher encode path')
    if spec.tie_metric != 'meanC' or spec.rank_map:
        info.update(tie_metric=spec.tie_metric, ps_eps=spec.ps_eps if spec.tie_metric != 'meanC' else None,
                    rank_map_digest=spec.rank_map_digest, tie_log=[_canon(r) for r in builder.tie_log])
        if spec.tie_metric == 'psc':
            info.update(means_sha256=H.means_sha256(mu), bias_refit='b_u\' = b_u + E_u mu_u (psc)',
                        means='mu_u = E[x] of the tied matrices\' inputs, float64, the same frames and tokens')
    del C, mu, builder, trunk
    return apps, info


def _ids_sha(ids: Sequence[str]) -> str:
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest()


def _plan_train_frames(args, ids: Sequence[str], what: str) -> List[P.Frame]:
    """The plan run's recorded train frames (by id, in the recorded order), re-read from the manifest and re-checked
    against the train role and buckets (prune.check_selection_frames). Nothing but the manifest is read here."""
    frames = {f.id: f for f in P.load_frames(Path(args.plan_manifest or args.manifest), None,
                                             PR._range(f'{PR.TRAIN_BUCKETS[0]}-{PR.TRAIN_BUCKETS[1]}'),
                                             list(PR.SELECTION_ROLES), None, P.SALT, None, [])}
    missing = [i for i in ids if i not in frames]
    if not ids or missing:
        raise ValueError(f'{what} frames: plan lists {len(ids)}, {len(missing)} not train frames of the '
                         f'manifest (e.g. {missing[:3]})')
    out = [frames[i] for i in ids]
    PR.check_selection_frames(out)
    return out


# --------------------------------------------------------------------------------------------------------------------
# TRA: closed-form tap re-alignment (VOD-E016, VOD-PREREG Amendment 13)
# --------------------------------------------------------------------------------------------------------------------
TRA_EXPERIMENT = 'VOD-E016'
TRA_RATIOS = (1e-4, 1e-3, 1e-2, 1e-1)       # Amendment 13: lambda = r x mean eigenvalue = r tr(S_ss_c) / d
TRA_PRIORS = ('zero', 'identity')           # ridge toward A = 0 (registered) or toward A = I (labelled deviation)
TRA_SUFFIX = {'zero': '+TRA', 'identity': '+TRAi'}
TRA_CAPTURE = ('moge_adapter.encode_layers at --tokens: the post-final-norm patch tokens of every tapped layer (the '
               'inputs of encoder.output_projections) and the CLS token of the last tapped layer (the scale_head '
               'input), teacher backbone vs subject backbone on the same RGB')
H16A_MAX_LOG = 0.35                         # Amendment 13 text: "log-ratio point <= +35%, against +70.2% in E014"
H16A_ALT_LOG = math.log(1.35)               # the build task's reading of the same bound (stricter; reported too)
H16C_MAX_LOG = math.log(1.01)               # H16c: |log(M_{L+TRA} / M_L)| < log 1.01 in U


def is_tra_label(label: str) -> bool:
    return '+TRA' in str(label)


def tra_suffix(label: str) -> str:
    """'+TRA' or '+TRAi' (the part of a harness TRA row label from '+TRA' on)."""
    return label[label.index('+TRA'):]


class Moments:
    """float64 moments of the affine least-squares problem t ~ A s + c over token pairs (s = subject token,
    t = teacher token of the same tap, image and position): n, s1 = sum s, t1 = sum t, ss = sum s s^T,
    ts = sum t s^T, tt = sum ||t||^2. Accumulated on the CPU in float64 (inputs are moved there per call)."""
    FIELDS = ('n', 's1', 't1', 'ss', 'ts', 'tt')

    def __init__(self, d_s: int, d_t: int):
        self.n = 0
        self.s1, self.t1 = np.zeros(d_s), np.zeros(d_t)
        self.ss, self.ts = np.zeros((d_s, d_s)), np.zeros((d_t, d_s))
        self.tt = 0.0

    def add(self, s: torch.Tensor, t: torch.Tensor) -> None:
        same = s is t
        s = s.detach().reshape(-1, s.shape[-1]).cpu().to(torch.float64)
        t = s if same else t.detach().reshape(-1, t.shape[-1]).cpu().to(torch.float64)
        if s.shape[0] != t.shape[0]:
            raise ValueError(f'{s.shape[0]} subject tokens vs {t.shape[0]} teacher tokens')
        ss = s.T @ s
        self.n += int(s.shape[0])
        self.s1 += s.sum(0).numpy()
        self.t1 += t.sum(0).numpy()
        self.ss += ss.numpy()
        self.ts += (ss if same else t.T @ s).numpy()
        self.tt += float((t * t).sum())

    def arrays(self, prefix: str) -> Dict[str, np.ndarray]:
        return {f'{prefix}{f}': np.asarray(getattr(self, f), dtype=np.int64 if f == 'n' else np.float64)
                for f in self.FIELDS}

    @classmethod
    def from_arrays(cls, z, prefix: str) -> 'Moments':
        m = cls(z[f'{prefix}s1'].shape[0], z[f'{prefix}t1'].shape[0])
        m.n = int(z[f'{prefix}n'])
        m.s1, m.t1 = np.array(z[f'{prefix}s1'], np.float64), np.array(z[f'{prefix}t1'], np.float64)
        m.ss, m.ts = np.array(z[f'{prefix}ss'], np.float64), np.array(z[f'{prefix}ts'], np.float64)
        m.tt = float(z[f'{prefix}tt'])
        return m


def tra_fit(m: Moments, ratio: float, prior: str = 'zero') -> Tuple[np.ndarray, np.ndarray, float]:
    """(A, c, lam) = argmin_{A, c} sum_n ||t_n - (A s_n + c)||^2 + lam ||A - A0||_F^2, A0 = 0 (prior 'zero',
    registered) or I (prior 'identity'). Centred closed form (c is unpenalised):
        S_ss_c = ss - n mu_s mu_s^T, S_ts_c = ts - n mu_t mu_s^T, lam = ratio tr(S_ss_c) / d_s (ratio x the mean
        eigenvalue of the centred scatter), A = (S_ts_c + lam A0)(S_ss_c + lam I)^-1, c = mu_t - A mu_s.
    Example (d = 1, prior zero): s = t = (1, 3) -> S_ss_c = S_ts_c = 2, lam = 2r, A = 2/(2 + 2r) = 1/(1 + r),
    c = 2 - 2A = 2r/(1 + r)."""
    if prior not in TRA_PRIORS:
        raise ValueError(f'unknown TRA prior {prior!r}')
    if m.n < 2:
        raise ValueError(f'TRA fit needs >= 2 tokens, got {m.n}')
    mu_s, mu_t = m.s1 / m.n, m.t1 / m.n
    css = m.ss - m.n * np.outer(mu_s, mu_s)
    css = (css + css.T) / 2
    cts = m.ts - m.n * np.outer(mu_t, mu_s)
    d = css.shape[0]
    lam = float(ratio) * float(np.trace(css)) / d
    if not (math.isfinite(lam) and lam > 0):
        raise ValueError(f'TRA ridge lambda {lam} (ratio {ratio}, trace {np.trace(css)}) is not positive')
    if prior == 'identity':
        if cts.shape[0] != d:
            raise ValueError('the identity prior needs equal subject and teacher widths')
        cts = cts + lam * np.eye(d)
    a = np.linalg.solve(css + lam * np.eye(d), cts.T).T
    return a, mu_t - a @ mu_s, lam


def tra_sse(m: Moments, a: np.ndarray, c: np.ndarray) -> float:
    """sum_n ||t_n - (A s_n + c)||^2 from the moments alone (exact algebra, float64):
    tt - 2<A, ts> - 2 c.t1 + <A ss, A> + 2 c.(A s1) + n c.c."""
    return float(m.tt - 2.0 * np.sum(a * m.ts) - 2.0 * (c @ m.t1) + np.sum((a @ m.ss) * a)
                 + 2.0 * (c @ (a @ m.s1)) + m.n * (c @ c))


def tra_sse_identity(m: Moments) -> float:
    """sum ||t - s||^2 (no re-alignment: A = I, c = 0)."""
    return float(m.tt - 2.0 * np.trace(m.ts) + np.trace(m.ss))


def _rel(sse: float, den: float) -> Optional[float]:
    return max(sse, 0.0) / den if den > 0 else None


def tra_select(fit: Dict[str, Moments], sel: Dict[str, Moments], ratios: Sequence[float], prior: str = 'zero'
               ) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], List[dict]]:
    """Per tap key: fit (A, c) on the STATISTICS moments for every ratio, keep the ratio with the lowest tap SSE on the
    disjoint SELECTION (fidelity) moments (ties: grid order). The selection never sees the statistics frames and the
    fit never sees the selection frames. Records the relative MSE sum ||t - y||^2 / sum ||t||^2 (rel) and against the
    centred teacher energy sum ||t - mean t||^2 (rel_c), before (A = I, c = 0) and after, in sample (statistics
    frames) and held out (selection frames)."""
    if set(fit) != set(sel):
        raise ValueError(f'TRA statistics keys {sorted(fit)} != selection keys {sorted(sel)}')
    maps: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    recs: List[dict] = []
    for key in fit:
        mf, ms = fit[key], sel[key]
        cands = []
        for r in ratios:
            a, c, lam = tra_fit(mf, r, prior)
            cands.append((float(r), lam, a, c, tra_sse(ms, a, c)))
        best = min(range(len(cands)), key=lambda i: cands[i][4])       # first minimum = grid order on ties
        r, lam, a, c, sse_sel = cands[best]
        den_f, den_s = mf.tt, ms.tt
        cen_f, cen_s = mf.tt - float(mf.t1 @ mf.t1) / mf.n, ms.tt - float(ms.t1 @ ms.t1) / ms.n
        same_w = a.shape[0] == a.shape[1]
        b_f = tra_sse_identity(mf) if same_w else None
        b_s = tra_sse_identity(ms) if same_w else None
        a_f = tra_sse(mf, a, c)
        rec = dict(key=key, n_fit=mf.n, n_sel=ms.n, d_s=a.shape[1], d_t=a.shape[0], prior=prior, ratio=r, lam=lam,
                   fit_rel_before=None if b_f is None else _rel(b_f, den_f), fit_rel_after=_rel(a_f, den_f),
                   heldout_rel_before=None if b_s is None else _rel(b_s, den_s), heldout_rel_after=_rel(sse_sel, den_s),
                   fit_rel_c_before=None if b_f is None else _rel(b_f, cen_f), fit_rel_c_after=_rel(a_f, cen_f),
                   heldout_rel_c_before=None if b_s is None else _rel(b_s, cen_s),
                   heldout_rel_c_after=_rel(sse_sel, cen_s),
                   heldout_rel_by_ratio={f'{x[0]:g}': _rel(x[4], den_s) for x in cands},
                   heldout_improves=None if b_s is None else bool(sse_sel < b_s),
                   a_fro_dist_identity=float(np.linalg.norm(a - np.eye(*a.shape))) if same_w else None,
                   c_norm=float(np.linalg.norm(c)))
        maps[key] = (a, c)
        recs.append(rec)
    return maps, recs


def _tra_taps(enc: dict) -> Dict[str, torch.Tensor]:
    """moge_adapter.encode_layers output -> {'tap<l>': (N, d) patch tokens of tapped layer l (0-based) as they enter
    encoder.output_projections, 'cls': (1, d) CLS token of the last tapped layer as it enters scale_head}."""
    out = {f'tap{l}': enc['layers'][l][0].flatten(1).T for l in enc['tapped']}
    out['cls'] = enc['cls'][:1]
    return out


def _iter_items(frames: Sequence[P.Frame], tokens: int, max_area: int) -> Iterable[Item]:
    """RGB-only items, built one at a time (rgb_input reads only the 'rgb' array); every frame is required."""
    from research_reset.models import moge_adapter as ma
    for f in frames:
        x = rgb_input(f.path, max_area)
        yield Item(f, x, ma.token_grid(tokens, x.shape[-2], x.shape[-1]))


@torch.no_grad()
def tra_collect(model, subject_blocks: Optional[Sequence[nn.Module]], frames: Sequence[P.Frame], tokens: int,
                max_area: int, device, check=None) -> Tuple[Dict[str, Moments], List[str]]:
    """Per frame: the teacher pass (the backbone's own blocks) and the subject pass (`subject_blocks` swapped in; None
    = the teacher itself, s = t) through moge_adapter.encode_layers at `tokens`; the tap and CLS tokens of both are
    added to float64 Moments on the CPU and the activations are freed before the next frame. RGB only."""
    from research_reset.models import moge_adapter as ma
    bb = backbone_of(model)
    moms: Dict[str, Moments] = {}
    ids: List[str] = []
    for i, it in enumerate(_iter_items(frames, tokens, max_area)):
        x = it.x.to(device)
        t = _tra_taps(ma.encode_layers(model, x, tokens))
        if subject_blocks is None:
            s = t
        else:
            with swapped_blocks(bb, subject_blocks):
                s = _tra_taps(ma.encode_layers(model, x, tokens))
        for k in t:
            if k not in moms:
                moms[k] = Moments(int(s[k].shape[-1]), int(t[k].shape[-1]))
            moms[k].add(s[k], t[k])
        ids.append(it.frame.id)
        del x, t, s, it
        if check is not None and (i + 1) % 10 == 0:
            check()
    if not moms:
        raise ValueError('no TRA frames')
    return moms, ids


def tra_targets(model) -> Tuple[List[int], List[nn.Conv2d], nn.Linear]:
    """The affine consumers TRA folds into, checked exactly (refused otherwise): encoder.output_projections[i] must be
    a 1x1 nn.Conv2d (stride 1, no padding or dilation, groups 1, with bias, in_channels = d) applied to tapped layer
    tapped[i]; model.scale_head must be an nn.Sequential whose first module is an nn.Linear (with bias, in_features =
    d) applied to the CLS token. MoGe-2 (pinned moge/model/modules/dinov2_encoder.py, mlp.py) satisfies both."""
    enc = model.encoder
    blocks = T._blocks(enc.backbone)
    il = enc.intermediate_layers
    tapped = list(il) if not isinstance(il, int) else list(range(len(blocks) - il, len(blocks)))
    d = int(blocks[0].attn.qkv.in_features)
    projs = list(enc.output_projections)
    if len(projs) != len(tapped):
        raise ValueError(f'TRA refused: {len(projs)} output projections for {len(tapped)} tapped layers')
    for i, p in enumerate(projs):
        ok = (type(p) is nn.Conv2d and tuple(p.kernel_size) == (1, 1) and tuple(p.stride) == (1, 1)
              and p.padding in ((0, 0), 'valid', 'same') and tuple(p.dilation) == (1, 1) and p.groups == 1
              and p.bias is not None and p.in_channels == d and p.padding_mode == 'zeros')
        if not ok:
            raise ValueError(f'TRA refused: output_projections[{i}] is not a 1x1 affine Conv2d with bias on width {d} '
                             f'({p!r})')
    head = getattr(model, 'scale_head', None)
    first = head[0] if isinstance(head, nn.Sequential) and len(head) else None
    if type(first) is not nn.Linear or first.bias is None or first.in_features != d:
        raise ValueError(f'TRA refused: the scale head\'s first module is not an nn.Linear with bias on the CLS width '
                         f'{d} ({first!r}); no exact fold exists')
    return tapped, projs, first


def tra_target_digest(model) -> str:
    """sha256 of the parameters TRA folds into (output_projections, the scale head's first Linear)."""
    tapped, projs, first = tra_targets(model)
    h = hashlib.sha256()
    for name, m in [(f'proj{i}', p) for i, p in enumerate(projs)] + [('scale0', first)]:
        for pn in ('weight', 'bias'):
            t = getattr(m, pn).detach().cpu().contiguous()
            h.update(f'{name}.{pn}:{list(t.shape)}:{t.dtype}\n'.encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()


@contextlib.contextmanager
def tra_folded(model, maps: Dict[str, Tuple[np.ndarray, np.ndarray]]):
    """Fold the tap maps into the model for the duration, exactly and with zero extra parameters: a consumer
    y = W u + b of the teacher-space token u, fed the re-aligned subject token u = A s + c, is replaced by
    W' = W A, b' = b + W c (float64 on the CPU, cast back to the parameter dtype): output_projections[i] (1x1 conv,
    W reshaped to (out, d)) for 'tap<tapped[i]>' and the scale head's first Linear for 'cls'. Keys missing from `maps`
    are left unchanged. The original tensors are restored on exit (also on error); the parameter count is asserted
    unchanged."""
    tapped, projs, first = tra_targets(model)
    mods = [(f'tap{l}', p) for l, p in zip(tapped, projs)] + [('cls', first)]
    unknown = sorted(set(maps) - {k for k, _ in mods})
    if unknown:
        raise ValueError(f'TRA maps for unknown taps {unknown}')
    n0 = count_params(model)
    saved = []
    try:
        with torch.no_grad():
            for key, mod in mods:
                if key not in maps:
                    continue
                a, c = maps[key]
                w, b = mod.weight, mod.bias
                saved.append((w, w.detach().clone(), b, b.detach().clone()))
                w64 = w.detach().cpu().to(torch.float64).reshape(w.shape[0], -1)
                a64, c64 = torch.as_tensor(np.asarray(a, np.float64)), torch.as_tensor(np.asarray(c, np.float64))
                if a64.shape != (w64.shape[1], w64.shape[1]) or c64.shape != (w64.shape[1],):
                    raise ValueError(f'TRA map {key}: A {tuple(a64.shape)}, c {tuple(c64.shape)} for a consumer of '
                                     f'width {w64.shape[1]}')
                w.copy_((w64 @ a64).reshape(w.shape).to(w.dtype))
                b.copy_((b.detach().cpu().to(torch.float64) + w64 @ c64).to(b.dtype))
        if count_params(model) != n0:
            raise AssertionError(f'TRA fold changed the parameter count {n0:,} -> {count_params(model):,}')
        yield model
    finally:
        with torch.no_grad():
            for w, w0, b, b0 in reversed(saved):
                w.copy_(w0)
                b.copy_(b0)


def _tra_ratios(args) -> Tuple[float, ...]:
    return tuple(float(x) for x in str(args.tra_ratios).split(',') if x.strip())


def tra_registered_config(args) -> List[str]:
    """Deviations of the TRA configuration from Amendment 13 (empty = registered)."""
    dev = []
    if args.tra_prior != 'zero':
        dev.append(f'--tra-prior {args.tra_prior} (registered: ridge toward 0)')
    if _tra_ratios(args) != TRA_RATIOS:
        dev.append(f'--tra-ratios {args.tra_ratios} (registered: {",".join(f"{r:g}" for r in TRA_RATIOS)})')
    return dev


def _arrays_sha256(arrays: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(f'{k}:{list(a.shape)}:{a.dtype.str}\n'.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _safe(label: str) -> str:
    return re.sub(r'[^A-Za-z0-9._+-]', '_', label)


def tra_build(run: P.Run, args, model, subject_blocks: Optional[Sequence[nn.Module]], base: dict, label: str,
              frames: Tuple[Sequence[P.Frame], Sequence[P.Frame], int], device) -> dict:
    """TRA statistics (or their sha256-checked reload on --resume), fit and selection for one subject. Statistics: the
    plan's train statistics frames; selection: the plan's disjoint train fidelity frames. No label, no dev frame, no
    GT. Returns maps, the record and the arrays to save (nothing is written here)."""
    sframes, fframes, max_area = frames
    ratios, prior = _tra_ratios(args), args.tra_prior
    sids, fids = [f.id for f in sframes], [f.id for f in fframes]
    if set(sids) & set(fids):
        raise ValueError(f'TRA statistics and selection frames overlap: {sorted(set(sids) & set(fids))[:3]}')
    source = _canon(dict(base=base['identity'], stats_ids_sha256=_ids_sha(sids), fid_ids_sha256=_ids_sha(fids),
                         tokens=args.tokens, max_area=max_area, capture=TRA_CAPTURE))
    rec_path = run.out / f'{label}_dev' / 'tra_fit.json'
    t0 = time.time()
    fit = sel = None
    reloaded = False
    if args.resume and rec_path.exists():
        try:
            prev = json.loads(rec_path.read_text())
            p = Path((prev.get('moments') or {}).get('path', ''))
            if prev.get('source') == source and p.is_file() and T.sha256_file(p) == prev['moments'].get('sha256'):
                with np.load(p, allow_pickle=False) as z:
                    arrays = {k: z[k].copy() for k in z.files}
                if _arrays_sha256(arrays) == prev.get('stats_sha256'):
                    keys = prev['keys']
                    fit = {k: Moments.from_arrays(arrays, f'fit__{k}__') for k in keys}
                    sel = {k: Moments.from_arrays(arrays, f'sel__{k}__') for k in keys}
                    reloaded = True
                    run.log(f'{label}: TRA statistics reloaded from {p} (stats sha256 {prev["stats_sha256"][:12]})')
        except Exception as e:  # noqa: BLE001  (recomputed below)
            run.log(f'{label}: TRA statistics not reloaded ({type(e).__name__}: {e}); recomputing')
    if fit is None:
        check = lambda: P.check_guards(run, device, args.max_rss_gb)    # noqa: E731
        fit, seen_s = tra_collect(model, subject_blocks, sframes, args.tokens, max_area, device, check)
        P.free(device)
        sel, seen_f = tra_collect(model, subject_blocks, fframes, args.tokens, max_area, device, check)
        P.free(device)
        if seen_s != sids or seen_f != fids:
            raise AssertionError('TRA frames read differ from the plan\'s statistics / fidelity ids')
        arrays = {}
        for k in fit:
            arrays.update(fit[k].arrays(f'fit__{k}__'))
            arrays.update(sel[k].arrays(f'sel__{k}__'))
    t1 = time.time()
    keys = list(fit)
    maps, taps = tra_select(fit, sel, ratios, prior)
    stats_sha = _arrays_sha256(arrays)
    chosen = {r['key']: r['ratio'] for r in taps}
    lambdas = {r['key']: r['lam'] for r in taps}
    deviations = tra_registered_config(args)
    record = dict(label=label, base_label=base['label'], experiment=TRA_EXPERIMENT,
                  registration='VOD-PREREG Amendment 13 (VOD-E016 TRA; diagnostic harness, zero-shot, rule 3)',
                  prior=prior, ratios=list(ratios), registered=not deviations, deviations=deviations, keys=keys,
                  stats_sha256=stats_sha, source=source, reloaded=reloaded, stats_seconds=t1 - t0,
                  fit_seconds=time.time() - t1, n_stats_frames=len(sids), n_fid_frames=len(fids),
                  frames=dict(stats=sids, fid=fids), chosen_ratio=chosen, lambdas=lambdas, taps=taps,
                  rule=('per tap: (A, c) = argmin sum ||t - (A s + c)||^2 + lam ||A - A0||_F^2 on the statistics '
                        f'frames (A0 = {"0" if prior == "zero" else "I"}), lam = r tr(S_ss_c)/d, r in {list(ratios)} '
                        'chosen by the lowest tap SSE on the disjoint fidelity frames (ties: grid order); float64'),
                  fold='output_projections[i]: W\' = W A, b\' = b + W c; scale_head[0] (Linear): W\' = W A, '
                       'b\' = b + W c; zero added parameters',
                  labels_read=False, capture=TRA_CAPTURE)
    worse = [r['key'] for r in taps if r['heldout_improves'] is False]
    if worse:
        run.log(f'{label}: WARNING TRA raises the held-out tap MSE on {worse} (every candidate ratio is worse than '
                f'no re-alignment there; recorded, not changed: the registered rule has no identity candidate)')
    run.log(f'{label}: TRA fit on {len(sids)} statistics frames, ratios chosen on {len(fids)} fidelity frames: '
            + ', '.join(f'{r["key"]} r={r["ratio"]:g} rel {r["heldout_rel_before"]} -> {r["heldout_rel_after"]}'
                        for r in taps))
    identity = dict(base['identity'], compressor=f'{base["identity"].get("compressor")}+TRA', label=label,
                    tra=dict(stats_sha256=stats_sha, prior=prior, ratios=list(ratios), chosen_ratio=chosen,
                             lambdas=lambdas, source_sha256=_sha256_json(source)))
    return dict(maps=maps, record=record, arrays=None if reloaded else arrays, identity=_canon(identity),
                registered=not deviations)


def run_tra_row(run: P.Run, args, model, subject_blocks: Optional[Sequence[nn.Module]], base: dict,
                frames: Tuple[Sequence[P.Frame], Sequence[P.Frame], int], device, argv) -> dict:
    """One '<base>+TRA' row: TRA statistics, fit and selection; the maps folded into output_projections and the scale
    head (zero extra parameters, counts asserted); `subject_blocks` swapped in (None: the teacher itself, the vitl+TRA
    control); teacher_eval.run as every other row; the fold and the blocks are restored afterwards (asserted)."""
    label = base['label'] + TRA_SUFFIX[args.tra_prior]
    out = run.out / f'{label}_dev'
    role = 'tra_control' if base['role'] in ('control', 'tra_control') else base['role']
    if math.isfinite(run.deadline) and time.time() > run.deadline:
        return dict(role=role, compressor=f'{base.get("compressor")}+TRA', label=label, dir=out.name,
                    status='not_run', detail='harness --max-minutes reached before the TRA statistics', per_image=None)
    bb = backbone_of(model)
    digest0 = tra_target_digest(model)
    tra = tra_build(run, args, model, subject_blocks, base, label, frames, device)
    P.check_guards(run, device, args.max_rss_gb)
    row = dict(base, role=role, compressor=f'{base.get("compressor")}+TRA', label=label, dir=out.name,
               identity=tra['identity'], tra_registered=tra['registered'],
               tra=dict(stats_sha256=tra['record']['stats_sha256'], prior=args.tra_prior,
                        chosen_ratio=tra['record']['chosen_ratio'], lambdas=tra['record']['lambdas'],
                        record=str(out / 'tra_fit.json')))
    out.mkdir(parents=True, exist_ok=True)
    _check_row_identity(out, row)               # refuse BEFORE any TRA record of the scored frames is replaced
    rec = tra['record']
    if tra['arrays'] is not None:
        rec['moments'] = WP._atomic_npz(_scratch_dir(run.out, args.scratch) /
                                        f'tra_{_safe(label)}_{rec["stats_sha256"][:12]}.npz', tra['arrays'])
    else:
        rec['moments'] = json.loads((out / 'tra_fit.json').read_text())['moments']
    tra['arrays'] = None                        # the moments are on disk; free ~170 MB (ViT-L) before the row
    with contextlib.ExitStack() as stack:
        if subject_blocks is not None:
            stack.enter_context(swapped_blocks(bb, subject_blocks))
        n_model, n_bb = count_params(model), count_params(bb)
        stack.enter_context(tra_folded(model, tra['maps']))
        if count_params(model) != n_model or count_params(bb) != n_bb:
            raise AssertionError('TRA changed the parameter count')
        rec.update(params=dict(model_total=n_model, backbone=n_bb, added=0), folded_sha256=tra_target_digest(model),
                   unfolded_sha256=digest0)
        P.atomic_json(out / 'tra_fit.json', rec)
        P._write_table(out / 'tra_taps.csv', [{k: v for k, v in r.items() if k != 'heldout_rel_by_ratio'}
                                              for r in rec['taps']] +
                       [dict(key=r['key'], ratio=x, heldout_rel_after=v, candidate=1) for r in rec['taps']
                        for x, v in r['heldout_rel_by_ratio'].items()])
        row['counts'] = dict(base.get('counts') or {}, compressed_total=n_model, tra_params_added=0)
        result = run_row(run, args, row, TE.MoGeTeacher(model), argv)
        clear_hooks(model)
    if tra_target_digest(model) != digest0:
        raise AssertionError(f'{label}: the TRA fold was not restored')
    del tra
    P.free(device)
    return result


def run_eval(run: P.Run, args, device, argv, models: Optional[Dict[str, nn.Module]] = None) -> dict:
    models = dict(models or {})        # injected models (tests); otherwise every teacher is loaded from its pin
    rows_out: List[dict] = []
    result: dict = dict(phase='harness-eval', experiment=TRA_EXPERIMENT if args.tra else EXPERIMENT, harness=VERSION,
                        registration='VOD-PREREG Amendment 11, VOD-E014 (diagnostic harness; zero-shot, rule 3)' + (
                            '; Amendment 13, VOD-E016 TRA rows' if args.tra else ''),
                        rows=rows_out)
    # --- subject rows on the vitl teacher --------------------------------------------------------------------------
    if 'vitl' in models:
        model, rec = models['vitl'], injected_record(models['vitl'])
    else:
        model, rec = load_teacher('vitl', args.weights_l, args.expect_sha, device)
    bb = backbone_of(model)
    rep = backbone_report(bb)
    if not rec['injected']:
        require_vitl(rep)
    dm = WP.dims(bb)
    full = rep['params']['full']
    plans, means, pinfo, fc2 = load_plan(Path(args.plan), bb, rec['identity'])
    name = pinfo['selected'] if args.plan_name == 'selected' else args.plan_name
    if not name or name not in plans:
        raise ValueError(f'plan {args.plan_name!r} -> {name!r} not in {list(plans)} (plan run status '
                         f'{pinfo["summary_status"]})')
    plan = plans[name]
    keep_counts = plan.mlp_keep.sum(1)
    keep = int(pinfo['keep'] if pinfo.get('keep') is not None else keep_counts.max())
    if pinfo.get('tokens') is not None and int(pinfo['tokens']) != args.tokens:
        raise ValueError(f'plan statistics at {pinfo["tokens"]} tokens; eval at {args.tokens}')
    expected = expected_backbone(full, dm, keep)
    pred = WP.predicted_trunk(full, dm, plan)
    # a ridge plan's row (VOD-E018 W-ridge) is labelled '<W>+ridge' / '+ridgeu' by default; other plans as before
    label = args.label or f'vitl-W{keep}' + (WP.RIDGE_SUFFIX[plan.comp] if plan.comp else '')
    # VOD-E018 tied rows: every spec is built (and refused if undefined) before any row runs
    tspecs: List[Tuple[T.TieSpec, str]] = []
    trm = None
    if args.tied:
        trm = tied_rank_map(args)
        for metric in tied_metrics(args):
            spec = tied_spec(args, dm['depth'], metric, trm)
            if spec.rank_map:
                T.check_rank_map_caps(spec, dm['d'], dm['hidden'])
            tspecs.append((spec, tied_label(spec, args.tied_label)))
        if len({lab for _, lab in tspecs}) != len(tspecs):
            raise ValueError(f'tied row labels collide: {[lab for _, lab in tspecs]}')
    tra_frames = None
    if args.tra:                # Amendment 13: the plan's own statistics frames (fit) and fidelity frames (selection)
        tra_targets(model)      # refused here, before any row, if the fold would not be exact
        tra_frames = (_plan_train_frames(args, pinfo.get('stats_frames') or [], 'TRA statistics'),
                      _plan_train_frames(args, pinfo.get('fid_frames') or [], 'TRA selection (fidelity)'),
                      int(pinfo.get('max_area') or TE.MAX_AREA))
        result['tra'] = dict(prior=args.tra_prior, ratios=list(_tra_ratios(args)),
                             deviations=tra_registered_config(args), n_stats_frames=len(tra_frames[0]),
                             n_fid_frames=len(tra_frames[1]), max_area=tra_frames[2])
    result.update(teacher=dict(identity=rec['identity'], weights=rec.get('weights'), backbone=rep),
                  plan=dict(dir=str(args.plan), name=name, digest=plan.digest(), sha256=pinfo['sha256'],
                            protocol_hash=pinfo.get('protocol_hash'), keep=keep, allocation=plan.allocation,
                            criterion=plan.criterion, bias_comp=plan.bias_comp))
    if plan.comp:
        result['plan'].update(comp=plan.comp, comp_digest=plan.comp_digest,
                              ridge_file=(plan.ridge_ref or {}).get('path'))
    blocks = compressed_blocks(bb, plan, means)
    with swapped_blocks(bb, blocks):
        measured = count_params(bb)
        total = count_params(model)
        if not (measured == pred == expected):
            raise AssertionError(f'{name}: backbone params {measured:,} != predicted {pred:,} / expected {expected:,}')
        if rep['is_vitl'] and measured != full - 24 * 2049 * (4096 - keep):
            raise AssertionError(f'{name}: backbone params {measured:,} != 304,368,640 - 24*2049*(4096-{keep})')
        bias_ok = bool(np.array_equal(built_fc2_biases(blocks), fc2[pinfo['names'].index(name)]))
        if not bias_ok:
            raise AssertionError(f'{name}: compressed fc2 biases differ from plan.npz fc2_bias')
        counts = dict(full_backbone=full, compressed_backbone=measured, expected_backbone=expected,
                      teacher_total=int(rec['teacher'].get('params') or full + (total - measured)),
                      compressed_total=total, keep=keep, keep_per_block=[int(v) for v in keep_counts],
                      fc2_bias_match=bias_ok)
        if plan.comp:           # VOD-E018 W-ridge: the compensated fc2 weights and biases of the plan file are applied
            comp_ok = built_comp_digest(blocks, plan) == plan.comp_digest
            if not comp_ok:
                raise AssertionError(f'{name}: compressed fc2 arrays differ from the plan\'s compensated arrays')
            counts.update(fc2_weight_match=comp_ok, comp=plan.comp, comp_digest=plan.comp_digest)
        result['counts'] = counts
        run.log(f'W {name}: backbone {measured:,} of {full:,} (expected {expected:,}); compressed teacher {total:,}')
        ident = dict(compressor='W', label=label, teacher=rec['identity'], plan_sha256=pinfo['sha256'],
                     plan_name=name, plan_digest=plan.digest(), compressed_backbone=measured,
                     backbone_sha256=backbone_digest(bb), tokens=args.tokens)
        if plan.comp:
            ident.update(comp=plan.comp, comp_digest=plan.comp_digest)
        row = dict(role='subject', compressor='W', label=label, model_key='vitl', dir=f'{label}_dev', counts=counts,
                   plan=result['plan'], teacher_identity=rec['identity'], weights=rec.get('weights'), identity=ident)
        rows_out.append(run_row(run, args, row, TE.MoGeTeacher(model), argv))
        clear_hooks(model)
    if args.tra:
        # W+TRA (registered subject), then the vitl+TRA control on the same (restored, unpruned) teacher
        rows_out.append(run_tra_row(run, args, model, blocks, row, tra_frames, device, argv))
        P.check_guards(run, device, args.max_rss_gb)
        base = dict(role='tra_control', compressor='teacher', label='vitl', model_key='vitl',
                    teacher_identity=rec['identity'], weights=rec.get('weights'),
                    identity=dict(compressor='teacher', label='vitl', teacher=rec['identity'], tokens=args.tokens))
        rows_out.append(run_tra_row(run, args, model, None, base, tra_frames, device, argv))
    del blocks
    P.free(device)
    P.check_guards(run, device, args.max_rss_gb)
    # --- optional tied rows (Amendment 11; VOD-E018: one row per --tied-metrics value, shared statistics) ----------
    if args.tied:
        ids = pinfo.get('stats_frames') or []
        sframes = _plan_train_frames(args, ids, 'tied statistics')
        sitems, sfail = prepare_items(sframes, args.tokens, TE.MAX_AREA)
        if sfail:
            raise RuntimeError(f'tied statistics frames failed to load: {sfail}')
        need_means = any(s.tie_metric == 'psc' for s, _ in tspecs)
        tblocks = H.tied_blocks(tspecs[0][0])
        t0 = time.time()
        got = collect_tie_stats(model, (it.x.to(device) for it in sitems), args.tokens, tblocks, with_means=need_means)
        C, mu, cnt = got if need_means else (got, None, None)
        tstats = (C, mu, cnt, dict(n_stats_frames=len(sitems), stats_seconds=time.time() - t0))
        del sitems, got
        run.log(f'tied statistics on {len(ids)} train frames, blocks {tblocks}'
                f'{" with input means" if need_means else ""} ({time.time() - t0:.0f}s); rows '
                f'{[lab for _, lab in tspecs]}')
        result['tied_rows'] = {}
        for spec, tlabel in tspecs:
            apps, tinfo = build_tied(model, spec, None, args.tokens, device, stats=tstats)
            with swapped_blocks(bb, apps):
                measured_t = count_params(bb)
                pred_t = T.spec_trunk_params(spec, dm['d'], dm['hidden'], n_pos=int(bb.pos_embed.shape[1]),
                                             patch=int(getattr(bb, 'patch_size', 14)))
                if not (measured_t == pred_t == tinfo['trunk_unique_params']):
                    raise AssertionError(f'tied {spec.label}: backbone params {measured_t:,} != spec_trunk_params '
                                         f'{pred_t:,} / trunk {tinfo["trunk_unique_params"]:,}')
                want_t = expected_tied_vitl(spec)
                if rep['is_vitl'] and want_t is not None and measured_t != want_t:
                    raise AssertionError(f'tied {spec.label}: backbone {measured_t:,} != E010 T2 {want_t:,}')
                tinfo.update(compressed_backbone=measured_t, predicted_backbone=pred_t,
                             compressed_total=count_params(model), label=tlabel)
                if trm is not None:
                    tinfo['rank_map'] = dict({k: v for k, v in trm.items() if k != 'entries'},
                                             registered=not tied_rank_map_deviations(trm, tspecs, args))
                result.setdefault('tied', tinfo)        # the first tied row (meanC by default), as before
                result['tied_rows'][tlabel] = tinfo
                ident = dict(compressor='T', label=tlabel, teacher=rec['identity'], spec=spec.label,
                             stats_sha256=tinfo['stats_sha256'],
                             stats_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                             compressed_backbone=measured_t, backbone_sha256=backbone_digest(bb), tokens=args.tokens)
                if spec.tie_metric != 'meanC':          # VOD-E018 knobs (absent from the meanC identity, as before)
                    ident.update(tie_metric=spec.tie_metric, ps_eps=spec.ps_eps)
                if spec.tie_metric == 'psc':
                    ident['means_sha256'] = tinfo['means_sha256']
                if spec.rank_map:
                    ident.update(rank_map_digest=spec.rank_map_digest, rank_map_file_sha256=trm['file_sha256'])
                row = dict(role='subject', compressor='T', label=tlabel, model_key='vitl', dir=f'{tlabel}_dev',
                           counts=tinfo, teacher_identity=rec['identity'], weights=rec.get('weights'), identity=ident)
                rows_out.append(run_row(run, args, row, TE.MoGeTeacher(model), argv))
                clear_hooks(model)
            if args.tra:        # descriptive (Amendment 13: the tied row +TRA, after the tying merge)
                rows_out.append(run_tra_row(run, args, model, apps, row, tra_frames, device, argv))
            del apps
            P.free(device)
            P.check_guards(run, device, args.max_rss_gb)
        del tstats, C, mu, cnt
    # Review fix: `bb` kept the subject teacher's backbone (~1.2 GB of ViT-L weights on MPS) alive while the controls
    # below loaded and ran a second ViT-L; every reference to the subject teacher is dropped here.
    del model, bb
    P.free(device)
    # --- controls ---------------------------------------------------------------------------------------------------
    if not args.no_controls:
        for key, weights in (('vitl', args.weights_l), ('vitb', args.weights_b)):
            P.check_guards(run, device, args.max_rss_gb)
            row = dict(role='control', compressor=None, label=key, model_key=key,
                       dir=ROW_DIRS[key].format(tokens=args.tokens), weights=weights)
            teacher = TE.MoGeTeacher(models[key]) if key in models else None   # None: teacher_eval's own loading
            if teacher is not None:
                row['teacher_identity'] = injected_record(models[key])['identity']
            row['identity'] = dict(compressor='control', label=key, model_key=key, weights=weights,
                                   expect_sha=args.expect_sha, teacher=row.get('teacher_identity'), tokens=args.tokens)
            rows_out.append(run_row(run, args, row, teacher, argv))
            if key in models:
                clear_hooks(models[key])
            del teacher
            P.free(device)
    proto = dict(experiment=EXPERIMENT, version=VERSION, tokens=args.tokens, splits='dev_select',
                 max_area=TE.MAX_AREA, decode_grid='image', grid_mismatch='error', min_pixels=TE.MIN_PIXELS,
                 frames_sha256=T.sha256_file(Path(args.manifest)), plan_sha256=pinfo['sha256'], plan_name=name,
                 plan_digest=plan.digest(), limit=args.limit or None,
                 tied=(result.get('tied') or {}).get('spec'),
                 tra=dict(prior=args.tra_prior, ratios=list(_tra_ratios(args))) if args.tra else None)
    if args.tied and (len(tspecs) > 1 or tspecs[0][0].tie_metric != 'meanC' or trm is not None):
        proto['tied_specs'] = [s.label for s, _ in tspecs]          # VOD-E018 (absent from the historical protocol)
    if plan.comp:
        proto['plan_comp'] = plan.comp
    # Review fix: Amendment 11 selects the W compressor by held-out train rel_mean, so another --plan-name or an
    # incomplete plan run is a deviation (it was labelled registered whenever tokens == 1200 and no --limit)
    deviations = ([f'tokens {args.tokens} != {TOKENS}'] if args.tokens != TOKENS else []) + \
        ([f'--limit {args.limit} (smoke)'] if args.limit else []) + \
        ([f'--plan-name {args.plan_name}: not the selected plan'] if args.plan_name != 'selected' else []) + \
        ([f'plan run status {pinfo["summary_status"]}'] if pinfo['summary_status'] != 'complete' else []) + \
        ([f'plan max_area {pinfo["max_area"]} != {TE.MAX_AREA}'] if pinfo.get('max_area') not in (None, TE.MAX_AREA)
         else []) + \
        ([f'TRA: {d}' for d in tra_registered_config(args)] if args.tra else []) + \
        ([f'--tied-ps-eps {args.tied_ps_eps:g} (registered {T.PS_EPS:g})'] if args.tied and any(
            s.tie_metric != 'meanC' for s, _ in tspecs) and float(args.tied_ps_eps) != T.PS_EPS else []) + \
        (tied_rank_map_deviations(trm, tspecs, args) if args.tied else [])
    result.update(protocol=proto, protocol_hash=protocol_hash(proto), deviations=deviations,
                  registered=not deviations,
                  complete=all(r.get('status') == 'complete' for r in rows_out),
                  not_run=[r['label'] for r in rows_out if r.get('status') != 'complete'])
    return result


# --------------------------------------------------------------------------------------------------------------------
# Heal-track API (VOD-E017, Amendment 15): load_teacher(device), teacher_backbone(teacher), read_backbone, controls
# --------------------------------------------------------------------------------------------------------------------
def code_identity() -> str:
    """The code identity of rows written now: teacher_eval.vodepth_digest()['combined'] (sha256 over every file under
    research_reset/vodepth), the value teacher_eval records in every row's environment.json (vodepth_sha256)."""
    return str(TE.vodepth_digest()['combined'])


def row_code_identity(row_dir) -> Optional[str]:
    """The code identity a teacher_eval row was scored with: vodepth_sha256.combined of its environment.json (and of
    initial_environment.json, kept by a --resume). None if unrecorded; 'mixed:<a>,<b>' if the row was resumed under
    another code."""
    ids = set()
    for name in ('environment.json', 'initial_environment.json'):
        p = Path(row_dir) / name
        if p.is_file():
            try:
                ids.add((json.loads(p.read_text()).get('vodepth_sha256') or {}).get('combined'))
            except Exception:  # noqa: BLE001  (unreadable: unverifiable)
                ids.add(None)
    if not ids or ids == {None}:
        return None
    if len(ids) > 1:
        return 'mixed:' + ','.join(sorted(str(x) for x in ids))
    return str(ids.pop())


def _n_ok(row_dir: Path) -> int:
    """Frames scored 'ok' in the U readout of a row's per_image.csv (0 if none)."""
    p = Path(row_dir) / 'per_image.csv'
    if not p.is_file():
        return 0
    with p.open() as fh:
        return sum(1 for r in csv.DictReader(fh) if r.get('mode') == 'U' and r.get('status') == 'ok')


def _row_namespace(manifest, device, tokens: int, opts: dict) -> argparse.Namespace:
    """The harness `eval` options of a row at their defaults (the E003 registered settings the eval rows use), with
    `opts` (names in ROW_OPTIONS) replacing them."""
    bad = sorted(set(opts) - set(ROW_OPTIONS))
    if bad:
        raise TypeError(f'unknown row options {bad} (allowed: {ROW_OPTIONS})')
    dev = device.type if isinstance(device, torch.device) else str(device)
    ns = build_parser().parse_args(['eval', '--manifest', str(manifest), '--plan', '', '--device', dev, '--tokens',
                                    str(int(tokens))])
    for k, v in opts.items():
        setattr(ns, k, v)
    return ns


def _row_protocol(ns) -> dict:
    return dict(splits='dev_select', tokens=int(ns.tokens), max_area=TE.MAX_AREA, decode_grid='image',
                grid_mismatch='error', min_pixels=TE.MIN_PIXELS, frames_sha256=T.sha256_file(Path(ns.manifest)),
                limit=ns.limit or None)


def _row_deviations(ns) -> List[str]:
    return ([f'tokens {ns.tokens} != {TOKENS}'] if int(ns.tokens) != TOKENS else []) + \
        ([f'limit {ns.limit} (smoke)'] if ns.limit else [])


def _hook_state(modules) -> Dict[int, tuple]:
    return {id(m): (m, set(m._forward_hooks), set(m._forward_pre_hooks)) for m in modules}


def _remove_new_hooks(before: Dict[int, tuple], modules) -> int:
    """Remove the forward (pre-)hooks added since `before` (teacher_eval's MemProbe / E001 logger never remove theirs);
    hooks that existed before (e.g. the caller's own) are kept. Returns the number removed."""
    n = 0
    for m in modules:
        old = before.get(id(m))
        fk, pk = (old[1], old[2]) if old is not None and old[0] is m else (set(), set())
        for k in [k for k in m._forward_hooks if k not in fk]:
            m._forward_hooks.pop(k)
            for extra in ('_forward_hooks_with_kwargs', '_forward_hooks_always_called'):
                getattr(m, extra, {}).pop(k, None)
            n += 1
        for k in [k for k in m._forward_pre_hooks if k not in pk]:
            m._forward_pre_hooks.pop(k)
            getattr(m, '_forward_pre_hooks_with_kwargs', {}).pop(k, None)
            n += 1
    return n


def _teacher_identity(teacher, digest: str) -> str:
    """'sha256:<weights file>' for a teacher from load_teacher(device) (whose backbone must still be the loaded one);
    'injected:<backbone state sha256>' otherwise."""
    rec = getattr(teacher, 'harness_record', None) or {}
    if rec.get('backbone_sha256'):
        if rec['backbone_sha256'] != digest:
            raise ValueError(f'the teacher backbone changed since load_teacher (sha256 {digest[:12]} != '
                             f'{rec["backbone_sha256"][:12]}); a read needs the unmodified teacher')
        return str(rec['identity'])
    return f'injected:{digest}'


def _te_call(ns, teacher, out: Path, idp: Path, rec: dict, modules: Sequence[nn.Module]) -> dict:
    """teacher_eval.run of one row; the hooks it adds are removed; the row record is completed. Raises on an
    interrupted row (KeyboardInterrupt) and on teacher_eval's memory or disk stop (p1.GuardError), as run_row."""
    before = _hook_state(modules)
    rc, status = 1, 'failed'
    try:
        rc = TE.run(ns, teacher=teacher)
        status = _row_status(out) or 'unknown'
    except KeyboardInterrupt:
        status, rc = 'interrupted', 130
    except Exception as e:  # noqa: BLE001  (recorded as failed)
        rec['error'] = f'{type(e).__name__}: {e}'
        traceback.print_exc()
    finally:
        rec['hooks_removed'] = _remove_new_hooks(before, modules)
    try:
        detail = json.loads((out / 'summary.json').read_text()).get('detail')
    except Exception:  # noqa: BLE001
        detail = None
    rec.update(exit_code=rc, status=status, detail=detail, finished=time.time(), n_ok=_n_ok(out))
    P.atomic_json(idp, rec)
    return rec


def _raise_for(rec: dict) -> None:
    if rec['status'] == 'interrupted' or rec['exit_code'] == 130:
        raise KeyboardInterrupt(f'row {rec["label"]} interrupted')
    if rec['status'] in ('stopped_memory', 'stopped_disk'):
        raise P.GuardError(f'row {rec["label"]}: teacher_eval {rec["status"]}: {rec.get("detail")}')


def read_backbone(student_backbone: nn.Module, *, teacher, label: str, out_dir, manifest, device: str,
                  tokens: int = TOKENS, max_minutes=None, identity: Optional[dict] = None, **row_opts) -> dict:
    """The heal-track read (VOD-E017): one real-metric row of `student_backbone` inside the frozen MoGe-2 teacher.

    teacher.m.encoder.backbone is replaced by `student_backbone` (a DINOv2-style module exposing
    get_intermediate_layers(x, n=..., return_class_token=True) and .blocks, on the teacher's device) for the duration;
    the registered dev_select evaluation runs exactly as an `eval` row (teacher_eval.run with the E003 settings: 1200
    tokens, max_area 400,000, decode_grid image, grid_mismatch error, min_pixels 50, per-pixel float16 dumps for the
    common mask); the teacher backbone is restored (asserted: the same module object, and its state sha256 unchanged).
    Writes <out_dir>/<label>_dev/per_image.csv (E003 format) and the rest of a teacher_eval row, plus identity.json:
    label, student_sha256 (sha256 over every tensor of the student's state_dict: names, shapes, dtypes, bytes), the
    caller's `identity` dict, the code identity, the teacher identity and the protocol. The student is read in eval
    mode (each module's training flag is restored afterwards); hooks added by teacher_eval are removed, the caller's
    own are kept. Callable repeatedly in one process with the same teacher object.
    Resume: an existing row folder is skipped (complete) or resumed only under the same row identity (label, student
    sha256, identity, code, teacher, protocol); anything else is refused (ResumeRefused) before a frame is scored.
    row_opts (ROW_OPTIONS, default = the eval defaults): e.g. dump_root, bench_repeats, memlog, limit (a deviation).
    Returns dict(status, row_dir, n_ok (frames 'ok' in U), seconds, label, student_sha256, skipped, exit_code,
    registered, error, detail); error / detail (review fix): a failed row's reason (as in identity.json), which heal's
    harness_reads.csv records (None otherwise). Raises KeyboardInterrupt on an interrupted row and p1.GuardError on a
    memory or disk stop."""
    return _read_row(student_backbone, None, teacher=teacher, label=label, out_dir=out_dir, manifest=manifest,
                     device=device, tokens=tokens, max_minutes=max_minutes, identity=identity, **row_opts)


def head_param_names(model: nn.Module) -> List[str]:
    """VOD-E021: the parameters of a MoGe-2 model OUTSIDE its encoder backbone (encoder.output_projections, neck,
    points / normal / mask heads, scale head), in named_parameters order. ViT-L: 26,532,904 parameters."""
    return [n for n, _ in model.named_parameters() if not n.startswith('encoder.backbone.')]


def state_digest(state: Dict[str, torch.Tensor]) -> str:
    """sha256 over a {name: tensor} state (names sorted, shapes, dtypes, bytes on the CPU): backbone_digest's scheme,
    so state_digest(bb.state_dict()) == backbone_digest(bb)."""
    h = hashlib.sha256()
    for name, t in sorted(state.items()):
        t = t.detach().cpu().contiguous()
        h.update(f'{name}:{list(t.shape)}:{t.dtype}\n'.encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def read_model(student_backbone: nn.Module, *, teacher, label: str, out_dir, manifest, device: str,
               heads_state: Optional[Dict[str, torch.Tensor]] = None, tokens: int = TOKENS, max_minutes=None,
               identity: Optional[dict] = None, **row_opts) -> dict:
    """VOD-E021 (Amendment 19): read_backbone with the teacher's neck and heads ALSO replaced for the row.

    heads_state = {name: tensor} for exactly the parameters head_param_names(teacher.m) names (same shapes and dtypes;
    the names are the MoGe model's own, e.g. 'encoder.output_projections.0.weight', 'neck.input_blocks.0.weight',
    'scale_head.0.weight'). For the duration of the row those parameters of teacher.m are overwritten in place with
    heads_state (no_grad copy_) while `student_backbone` replaces teacher.m.encoder.backbone exactly as read_backbone
    does; afterwards the teacher's own values are copied back and checked by digest (state_digest of the head
    parameters before == after; a failed restore raises AssertionError after identity.json records it). The row
    identity adds kind 'read_model', heads_sha256 (state_digest(heads_state)) and teacher_heads_sha256 (the teacher's
    own head digest before the swap); identity.json api 'harness.read_model'. Everything else (protocol, resume rules,
    controls pairing, return keys, raised outcomes) is read_backbone's; the result adds heads_sha256.
    heads_state=None is read_backbone exactly (same row identity, records and result)."""
    return _read_row(student_backbone, heads_state, teacher=teacher, label=label, out_dir=out_dir, manifest=manifest,
                     device=device, tokens=tokens, max_minutes=max_minutes, identity=identity, **row_opts)


def _read_row(student_backbone: nn.Module, heads_state: Optional[Dict[str, torch.Tensor]], *, teacher, label: str,
              out_dir, manifest, device: str, tokens: int = TOKENS, max_minutes=None, identity: Optional[dict] = None,
              **row_opts) -> dict:
    """read_backbone (heads_state None) / read_model (heads_state given): see their docstrings."""
    t0 = time.time()
    label = str(label)
    if not re.fullmatch(r'[A-Za-z0-9._+@=-]+', label) or label in ROW_DIRS:
        raise ValueError(f'read_backbone label {label!r}: letters, digits and ._+@=- only; vitl / vitb are the '
                         'controls')
    if not callable(getattr(student_backbone, 'get_intermediate_layers', None)) or not hasattr(student_backbone,
                                                                                                'blocks'):
        raise TypeError('the student must be a DINOv2-style module with get_intermediate_layers and .blocks')
    model = teacher.m
    orig = teacher_backbone(teacher)
    if student_backbone is orig:
        raise ValueError('the student is the teacher backbone object itself; pass a copy')
    d0 = backbone_digest(orig)
    t_id = _teacher_identity(teacher, d0)
    student_sha = backbone_digest(student_backbone)
    own_heads, heads_sha, th0 = None, None, None
    if heads_state is not None:         # read_model (VOD-E021): checked before anything is written
        names = head_param_names(model)
        params = dict(model.named_parameters())
        own_heads = {n: params[n] for n in names}
        if set(heads_state) != set(names):
            raise ValueError(f'read_model {label}: heads_state names differ from the teacher\'s head parameters '
                             f'(missing {sorted(set(names) - set(heads_state))[:5]}, extra '
                             f'{sorted(set(heads_state) - set(names))[:5]})')
        bad = [n for n in names if tuple(heads_state[n].shape) != tuple(own_heads[n].shape)
               or heads_state[n].dtype != own_heads[n].dtype]
        if bad:
            raise ValueError(f'read_model {label}: heads_state shape / dtype differs for {bad[:5]}')
        heads_sha = state_digest(heads_state)
        th0 = state_digest({n: p.detach() for n, p in own_heads.items()})
    ns0 = _row_namespace(manifest, device, tokens, row_opts)
    out = Path(out_dir) / f'{label}_dev'
    row_id = _canon(dict(kind='read_backbone', label=label, student_sha256=student_sha, identity=identity or {},
                         teacher=t_id, code=code_identity(), protocol=_row_protocol(ns0)))
    if heads_state is not None:
        row_id = _canon(dict(row_id, kind='read_model', heads_sha256=heads_sha, teacher_heads_sha256=th0))
    out.mkdir(parents=True, exist_ok=True)
    idp = out / 'identity.json'
    if (out / 'per_image.csv').exists():
        try:
            prev = json.loads(idp.read_text()).get('row_identity')
        except Exception as e:  # noqa: BLE001
            prev = f'unreadable identity.json ({type(e).__name__})'
        if prev != row_id:
            diff = (sorted(k for k in set(prev) | set(row_id) if prev.get(k) != row_id.get(k))
                    if isinstance(prev, dict) else prev)
            raise ResumeRefused(f'read_backbone {label}: {out / "per_image.csv"} was scored under another row identity '
                                f'(differs in {diff}); use another label or out_dir')
        if _row_status(out) == 'complete':
            res = dict(status='complete', skipped=True, row_dir=str(out), n_ok=_n_ok(out), seconds=time.time() - t0,
                       label=label, student_sha256=student_sha, exit_code=0, registered=not _row_deviations(ns0),
                       error=None, detail=None)
            if heads_state is not None:
                res['heads_sha256'] = heads_sha
            return res
    minutes = float(max_minutes) if max_minutes is not None else float(ns0.row_max_minutes)
    ns = row_args(ns0, 'vitl', label, out, None, minutes, ['read_backbone' if heads_state is None else 'read_model',
                                                           label])
    dev = _row_deviations(ns0)
    rec = dict(row_identity=row_id, api='harness.read_backbone', harness=VERSION, label=label,
               student_sha256=student_sha, identity=row_id['identity'], code=row_id['code'], teacher=t_id,
               teacher_backbone_sha256=d0, protocol=row_id['protocol'], registered=not dev, deviations=dev,
               options={k: v for k, v in row_opts.items()}, teacher_eval_argv=ns.teacher_eval_argv,
               resumed=bool(ns.resume), started=time.time(),
               student=dict(cls=type(student_backbone).__name__, params=count_params(student_backbone),
                            hooks_before=sum(len(m._forward_hooks) + len(m._forward_pre_hooks)
                                             for m in student_backbone.modules())))
    if heads_state is not None:
        rec.update(api='harness.read_model', heads_sha256=heads_sha, teacher_heads_sha256=th0,
                   heads=dict(params=int(sum(t.numel() for t in heads_state.values())), tensors=len(heads_state)))
    P.atomic_json(idp, rec)
    modes = [(m, m.training) for m in student_backbone.modules()]
    saved = None
    try:
        student_backbone.eval()
        model.encoder.backbone = student_backbone
        if heads_state is not None:
            with torch.no_grad():
                saved = {n: p.detach().clone() for n, p in own_heads.items()}
                for n, p in own_heads.items():
                    p.copy_(heads_state[n].to(device=p.device, dtype=p.dtype))
        rec = _te_call(ns, teacher, out, idp, rec, list(model.modules()))
    finally:
        model.encoder.backbone = orig
        if saved is not None:
            with torch.no_grad():
                for n, p in own_heads.items():
                    p.copy_(saved[n])
            saved = None
        for m, tr in modes:
            m.training = tr
    restored = teacher_backbone(teacher) is orig and backbone_digest(orig) == d0
    if heads_state is not None:
        heads_restored = state_digest({n: p.detach() for n, p in own_heads.items()}) == th0
        rec.update(heads_restored=heads_restored)
        restored = restored and heads_restored
    rec.update(restored=restored, seconds=time.time() - t0)
    P.atomic_json(idp, rec)
    if not restored:
        raise AssertionError(f'{"read_backbone" if heads_state is None else "read_model"} {label}: the teacher '
                             f'{"backbone" if heads_state is None else "backbone or heads"} was not restored')
    _raise_for(rec)
    res = dict(status=rec['status'], row_dir=str(out), n_ok=rec['n_ok'], seconds=rec['seconds'], label=label,
               student_sha256=student_sha, skipped=False, exit_code=rec['exit_code'], registered=not dev,
               error=rec.get('error'), detail=rec.get('detail'))
    if heads_state is not None:
        res['heads_sha256'] = heads_sha
    return res


def controls(teacher, out_dir, manifest, device, tokens: int = TOKENS, *, models: Optional[Dict[str, nn.Module]] = None,
             **row_opts) -> dict:
    """The vitl and vitb control rows (the eval's L<tokens>_dev / B<tokens>_dev, labels vitl / vitb) into out_dir, with
    the same settings as read_backbone. vitl reads `teacher` itself (its backbone must be the loaded one); vitb is
    loaded by teacher_eval from its pin (sha256-checked; `models={'vitb': model}` injects one, tests only). A row
    already present is skipped when complete and scored with the current code identity, resumed when incomplete with
    it, and refused (ResumeRefused) when scored with another code identity. Review fix: a row written by controls()
    must also carry the same row identity (identity.json: teacher, code and protocol: frames, tokens, limit, ...), as
    read_backbone requires; a smoke (--limit) row or a row of another manifest or teacher used to be skipped as the
    complete control. Returns {'vitl': ..., 'vitb': ...} with the keys of read_backbone's result."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    code = code_identity()
    ns0 = _row_namespace(manifest, device, tokens, row_opts)
    dev = _row_deviations(ns0)
    res = {}
    for key in ('vitl', 'vitb'):
        t0 = time.time()
        out = out_dir / ROW_DIRS[key].format(tokens=int(tokens))
        d_vitl = None
        if key == 'vitl':
            t = teacher
            d_vitl = backbone_digest(teacher_backbone(teacher))
            t_id = _teacher_identity(teacher, d_vitl)
        elif models and 'vitb' in models:
            t = TE.MoGeTeacher(models['vitb'])
            t_id = injected_record(models['vitb'])['identity']
        else:
            t, t_id = None, 'teacher_eval resolve_weights (pinned sha256)'
        row_id = _canon(dict(kind='control', label=key, teacher=t_id, code=code, protocol=_row_protocol(ns0)))
        idp = out / 'identity.json'
        if (out / 'per_image.csv').exists():
            prev = row_code_identity(out)
            if prev != code:
                raise ResumeRefused(f'control row {out}: scored with code identity {prev}, current {code}; controls '
                                    'pair only with reads of the same code (use another out_dir)')
            if idp.exists():        # written by controls(): the whole row identity must match
                try:
                    prev_id = json.loads(idp.read_text()).get('row_identity')
                except Exception as e:  # noqa: BLE001
                    prev_id = f'unreadable identity.json ({type(e).__name__})'
                if prev_id != row_id:
                    diff = (sorted(k for k in set(prev_id) | set(row_id) if prev_id.get(k) != row_id.get(k))
                            if isinstance(prev_id, dict) else prev_id)
                    raise ResumeRefused(f'control row {out} was scored under another row identity (differs in '
                                        f'{diff}); use another out_dir')
            if _row_status(out) == 'complete':
                res[key] = dict(status='complete', skipped=True, row_dir=str(out), n_ok=_n_ok(out), seconds=0.0,
                                label=key, exit_code=0, registered=not dev, error=None, detail=None)
                continue
        out.mkdir(parents=True, exist_ok=True)
        minutes = float(ns0.row_max_minutes)
        ns = row_args(ns0, key, key, out, getattr(ns0, 'weights_b', None) if key == 'vitb' else None, minutes,
                      ['controls', key])
        rec = dict(row_identity=row_id,
                   api='harness.controls', harness=VERSION, label=key, model_key=key, teacher=t_id, code=code,
                   registered=not dev, deviations=dev, options={k: v for k, v in row_opts.items()},
                   teacher_eval_argv=ns.teacher_eval_argv, resumed=bool(ns.resume), started=time.time())
        P.atomic_json(idp, rec)
        rec = _te_call(ns, t, out, idp, rec, list(t.m.modules()) if t is not None else [])
        rec['seconds'] = time.time() - t0
        P.atomic_json(idp, rec)
        _raise_for(rec)
        res[key] = dict(status=rec['status'], row_dir=str(out), n_ok=rec['n_ok'], seconds=rec['seconds'], label=key,
                        skipped=False, exit_code=rec['exit_code'], registered=not dev, error=rec.get('error'),
                        detail=rec.get('detail'))
        if d_vitl is not None and backbone_digest(teacher_backbone(teacher)) != d_vitl:
            raise AssertionError('controls: the teacher backbone changed during the vitl row')
        del t
        P.free(torch.device(device) if isinstance(device, str) else device)
    return res


# --------------------------------------------------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------------------------------------------------
def paired_diff(A, km_a, km_b, fam: str, field: str, draws: int, seed: int, absolute: bool = False):
    """Paired difference of frame means, mean_w(f(x_a)) - mean_w(f(x_b)) on frames scored in both rows (f = |.| with
    absolute), with the same paired group bootstrap as teacher_eval.Analysis.paired_ratio."""
    ids = A._paired([km_a, km_b], fam)
    if not ids:
        return dict(family=fam, status='missing data', n_frames=0), None
    ra, rb = A.ok(*km_a), A.ok(*km_b)
    g = [ra[i]['group'] for i in ids]
    w = TE.frame_weights(g, A.weighting)
    f = np.abs if absolute else (lambda v: v)
    xa = f(np.array([ra[i][field] for i in ids], np.float64))
    xb = f(np.array([rb[i][field] for i in ids], np.float64))
    point = float((TE.mm(w, xa) - TE.mm(w, xb)) / w.sum())
    res = dict(family=fam, status='ok', n_frames=len(ids), n_groups=len(set(g)), m_a=float(TE.mm(w, xa) / w.sum()),
               m_b=float(TE.mm(w, xb) / w.sum()))
    if len(set(g)) < 2 or draws <= 0:
        res['diff'] = dict(point=point)
        return res, None
    W = TE.group_counts(g, draws, TE.stable_seed(seed, f'diff|{km_a}|{km_b}|{fam}|{field}|{int(absolute)}')) * w
    boot = (TE.mm(W, xa) - TE.mm(W, xb)) / W.sum(1)
    res['diff'] = TE.bounds(point, boot)
    return res, boot


def compare_table(A, km_a, km_b, metric: str, draws: int, seed: int) -> dict:
    """Per-family and family-pooled paired statistic. raw_absrel / oracle_absrel: log ratio (Analysis.paired_ratio);
    delta1: difference; abs_s_i: difference of |s_i| (the oracle log-scale error)."""
    fams = sorted(set(A.families(*km_a)) & set(A.families(*km_b)))
    kind = 'log_ratio' if metric in ('raw_absrel', 'oracle_absrel') else 'diff'
    per, fam_ok = {}, {}
    for f in fams:
        if kind == 'log_ratio':
            r, b = A.paired_ratio(km_a, km_b, f, draws, seed, field=metric)
        else:
            field, absolute = ('s_i', True) if metric == 'abs_s_i' else (metric, False)
            r, b = paired_diff(A, km_a, km_b, f, field, draws, seed, absolute)
        per[f] = r
        if r['status'] == 'ok':
            fam_ok[f] = (dict(r, point={kind: r[kind]['point']}), None if b is None else {kind: b})
    return dict(kind=kind, families=per, pooled=TE.pooled(fam_ok, kind))


def verdict_h14a(pool: dict) -> str:
    if pool.get('status') != 'ok' or pool.get('lb95') is None or pool.get('ub95') is None:
        return 'not_estimable'
    if pool['ub95'] <= H14A_MAX_LOG:
        return 'supported'
    if pool['lb95'] > H14A_MAX_LOG:
        return 'refuted'
    return 'inconclusive'


def verdict_h14b(pool: dict) -> str:
    if pool.get('status') != 'ok' or pool.get('lb95') is None or pool.get('ub95') is None:
        return 'not_estimable'
    if pool['ub95'] < 0:
        return 'supported'
    if pool['lb95'] > 0:
        return 'W_worse_than_B'
    return 'inconclusive'


def hypotheses(comp: Dict[tuple, dict], subject: str, ref_l: str, ref_b: str, registered: bool = True) -> dict:
    """H14a-c of `subject`. Amendment 11 registers them (and their uses) for the W compressor only; for any other
    subject (the optional tied row) the same reads are reported with registered=False and no use (review fix: the
    'width is the lead S0 trunk route' use was also issued from the tied row's comparison with B)."""
    def pool(ref, mode):
        return (comp.get((subject, ref, mode, 'raw_absrel')) or {}).get('pooled', {})

    out = {}
    for mode in TE.MODES:
        pl, pb = pool(ref_l, mode), pool(ref_b, mode)
        out[mode] = dict(
            h14a=dict(verdict=verdict_h14a(pl), point=pl.get('point'), lb95=pl.get('lb95'), ub95=pl.get('ub95'),
                      ratio_point=math.exp(pl['point']) if pl.get('point') is not None else None,
                      threshold_log=H14A_MAX_LOG),
            h14b=dict(verdict=verdict_h14b(pb), point=pb.get('point'), lb95=pb.get('lb95'), ub95=pb.get('ub95'),
                      ratio_point=math.exp(pb['point']) if pb.get('point') is not None else None))
    u, k = out['U'], out['K']
    est = all(v['verdict'] != 'not_estimable' for v in (u['h14a'], u['h14b'], k['h14a'], k['h14b']))
    h14c = ('not_estimable' if not est else
            'supported' if (u['h14a']['verdict'] == k['h14a']['verdict'] and u['h14b']['verdict'] == k['h14b']['verdict'])
            else 'refuted')
    use = {'supported': 'H14b holds: width is the lead S0 trunk route for the GPU plan, ahead of tying (Amendment 11)',
           'W_worse_than_B': ('W is worse than B by paired LB > 0: the probe G is declared too lenient to rank routes; '
                              'route choice moves to real-metric harness reads (Amendment 11)')}
    h14b_use = (use.get(verdict_h14b(pool(ref_b, 'U')), 'no registered use fires') if registered else
                'descriptive only: H14a-c and their uses are registered for the W compressor (Amendment 11)')
    return dict(subject=subject, ref_l=ref_l, ref_b=ref_b, registered=bool(registered),
                H14a=dict(statement='W raises U raw AbsRel by <= 5% relative to L', registered_mode='U',
                          rule='supported if UB(log M_W/M_L) <= log 1.05; refuted if LB > log 1.05; else inconclusive',
                          **out['U']['h14a']),
                H14b=dict(statement='W beats MoGe-2 ViT-B: paired UB of log(W/B) < 0 in U', registered_mode='U',
                          rule='supported if UB < 0; W_worse_than_B if LB > 0; else inconclusive', **out['U']['h14b'],
                          use=h14b_use),
                H14c=dict(statement='the K readout behaves the same as U',
                          rule='supported if the H14a and H14b verdicts in K equal those in U', verdict=h14c,
                          K=dict(h14a=k['h14a']['verdict'], h14b=k['h14b']['verdict']),
                          U=dict(h14a=u['h14a']['verdict'], h14b=u['h14b']['verdict']),
                          Kc=dict(h14a=out['Kc']['h14a']['verdict'], h14b=out['Kc']['h14b']['verdict'],
                                  note='descriptive')),
                by_mode=out)


def verdict_h16a(pool: dict, threshold: float = H16A_MAX_LOG) -> str:
    """H16a (point read, as registered): supported if the pooled log-ratio point of U raw AbsRel vs L <= threshold."""
    if pool.get('status') != 'ok' or pool.get('point') is None:
        return 'not_estimable'
    return 'supported' if pool['point'] <= threshold else 'refuted'


def verdict_h16b(pool: dict) -> str:
    """H16b: W+TRA beats B: supported if UB(log M_{W+TRA}/M_B) < 0; worse_than_B if LB > 0; else inconclusive."""
    if pool.get('status') != 'ok' or pool.get('lb95') is None or pool.get('ub95') is None:
        return 'not_estimable'
    if pool['ub95'] < 0:
        return 'supported'
    if pool['lb95'] > 0:
        return 'worse_than_B'
    return 'inconclusive'


def verdict_h16c(pool: dict) -> str:
    """H16c (control, point read): supported if |log(M_{L+TRA}/M_L)| < log 1.01."""
    if pool.get('status') != 'ok' or pool.get('point') is None:
        return 'not_estimable'
    return 'supported' if abs(pool['point']) < H16C_MAX_LOG else 'refuted'


def _pt(pool: dict) -> dict:
    p = pool.get('point')
    return dict(point=p, lb95=pool.get('lb95'), ub95=pool.get('ub95'),
                ratio_point=math.exp(p) if p is not None else None)


def hypotheses_h16(comp: Dict[tuple, dict], subject: str, ref_l: str, ref_b: str, control: Optional[str],
                   registered: bool = True) -> dict:
    """H16a-c (Amendment 13) of a TRA subject: H16a and H16b from the subject's read (paired vs L and B), H16c from
    the control's own read (control vs L). Registered (with their uses) for the registered W+TRA subject only; any
    other TRA subject gets the same reads labelled registered=False with no use."""
    def pool(s, ref, mode):
        return (comp.get((s, ref, mode, 'raw_absrel')) or {}).get('pooled', {})

    by_mode = {}
    for mode in TE.MODES:
        pl, pb = pool(subject, ref_l, mode), pool(subject, ref_b, mode)
        pc = pool(control, ref_l, mode) if control else {}
        by_mode[mode] = dict(
            h16a=dict(verdict=verdict_h16a(pl), verdict_at_log_1_35=verdict_h16a(pl, H16A_ALT_LOG), **_pt(pl)),
            h16b=dict(verdict=verdict_h16b(pb), **_pt(pb)),
            h16c=dict(verdict=verdict_h16c(pc), **_pt(pc)))
    u = by_mode['U']
    if registered:
        uses = []
        if u['h16a']['verdict'] == 'refuted':
            uses.append('H16a fails: most of the frozen-head damage is not linearly recoverable; healing (VOD-E017, '
                        'registered separately) is then the only route test (Amendment 13)')
        if u['h16b']['verdict'] == 'supported':
            uses.append('H16b holds: the GPU S0 recipe initialises the decoder input projections with TRA '
                        '(Amendment 13)')
        uses = uses or ['no registered use fires']
    else:
        uses = ['descriptive only: H16a-c and their uses are registered for vitl-W2401+TRA (Amendment 13)']
    notes = []
    if u['h16c']['verdict'] == 'refuted':
        notes.append('the TRA control moves U raw AbsRel by >= 1% (|log ratio| >= log 1.01): the fit itself perturbs '
                     'the frozen heads, and the H16a/b reads include that perturbation')
    if u['h16a']['verdict'] != u['h16a']['verdict_at_log_1_35']:
        notes.append(f'H16a differs between the registered bound ({H16A_MAX_LOG:g} log units, "+35%" as E014\'s '
                     f'"+70.2%") and log 1.35 = {H16A_ALT_LOG:.4f}')
    return dict(family='H16', subject=subject, ref_l=ref_l, ref_b=ref_b, control=control, registered=bool(registered),
                H16a=dict(statement='TRA at least halves W\'s U raw-AbsRel excess over L', registered_mode='U',
                          rule=f'supported if the pooled log-ratio point (U raw AbsRel, subject vs L) <= '
                               f'{H16A_MAX_LOG:g} (Amendment 13: "<= +35%", half of E014\'s +70.2, log units x100); '
                               f'refuted otherwise; verdict_at_log_1_35 uses log 1.35 = {H16A_ALT_LOG:.4f}',
                          threshold_log=H16A_MAX_LOG, alt_threshold_log=H16A_ALT_LOG, **u['h16a']),
                H16b=dict(statement='W+TRA beats MoGe-2 ViT-B: paired UB of log(W+TRA / B) < 0 in U',
                          registered_mode='U', rule='supported if UB < 0; worse_than_B if LB > 0; else inconclusive',
                          **u['h16b']),
                H16c=dict(statement='control: vitl+TRA changes U raw AbsRel by less than 1% relative',
                          registered_mode='U', rule=f'supported if |log-ratio point (control vs L)| < log 1.01 = '
                                                    f'{H16C_MAX_LOG:.5f}; read on the control\'s own common mask '
                                                    '(control and L only)', **u['h16c']),
                uses=uses, notes=notes, by_mode=by_mode)


def verdict_lower(pool: dict) -> str:
    """'a < b' by the paired one-sided bound: supported if UB(log M_a/M_b) < 0, refuted if LB > 0, else inconclusive."""
    if pool.get('status') != 'ok' or pool.get('lb95') is None or pool.get('ub95') is None:
        return 'not_estimable'
    if pool['ub95'] < 0:
        return 'supported'
    if pool['lb95'] > 0:
        return 'refuted'
    return 'inconclusive'


def _upool(comp: Dict[tuple, dict], a: Optional[str], b: Optional[str], mode: str = 'U') -> dict:
    if a is None or b is None:
        return {}
    return (comp.get((a, b, mode, 'raw_absrel')) or {}).get('pooled', {})


def _score(comp: Dict[tuple, dict], lab: str, ref_l: str) -> Optional[float]:
    """The registered 'point estimate of U raw AbsRel' used to pick the lower row: the pooled U log ratio vs L (on the
    common mask every row has the same frames, so this orders the rows exactly as their paired log ratios do)."""
    return _upool(comp, lab, ref_l).get('point')


def _lowest(comp, labels: Sequence[str], ref_l: str) -> Optional[str]:
    have = [(s, lab) for lab in labels for s in [_score(comp, lab, ref_l)] if s is not None]
    return min(have, key=lambda t: t[0])[1] if have else None


def _modes_read(comp, a, b) -> dict:
    return {m: dict(raw_absrel=_pt(_upool(comp, a, b, m)),
                    delta1=_pt((comp.get((a, b, m, 'delta1')) or {}).get('pooled', {}))) for m in TE.MODES}


def hypotheses_h18(comp: Dict[tuple, dict], roles: Dict[str, str], present: set, ref_l: str, ref_b: str,
                   registered: bool = True) -> dict:
    """VOD-E018 (Amendment 15) reads. H18a: W-ridge < W-bc (paired UB < 0, U raw AbsRel). H18b: T-ps or T-psc <
    T-meanC (paired UB < 0): the lower of T-ps / T-psc by point is tested (each one's own read is reported too).
    H18c (descriptive): the best tied row vs the best width row. H18d (Amendment 17): T-ps+wf < T-ps (paired UB < 0).
    Use: E017's width arm = the lower of W-bc / W-ridge, tied arm = the lowest of T-meanC / T-ps / T-psc / T-ps+wf
    (Amendment 17), each by the point estimate of U raw AbsRel (pooled log ratio vs L). Rows not read are reported as
    missing (not_estimable): the Amendment 15 rows in `missing`, the Amendment 17 row in `missing_a17`."""
    lab = {r: (roles[r] if roles.get(r) in present else None) for r in H18_ROLES + H18_A17_ROLES}
    missing = [roles[r] for r in H18_ROLES if lab[r] is None]
    missing_a17 = [roles[r] for r in H18_A17_ROLES if roles.get(r) and lab[r] is None]
    a = _upool(comp, lab['wridge'], lab['wbc'])
    h18a = dict(statement='W-ridge < W-bc in U raw AbsRel (paired UB < 0)', subject=lab['wridge'], ref=lab['wbc'],
                rule='supported if UB(log M_ridge / M_bc) < 0; refuted if LB > 0; else inconclusive',
                verdict=verdict_lower(a), **_pt(a), by_mode=_modes_read(comp, lab['wridge'], lab['wbc']))
    cands = [lab[r] for r in ('tps', 'tpsc') if lab[r] is not None]
    best_t = _lowest(comp, cands, ref_l) if lab['tmeanc'] else None
    each = {c: dict(verdict=verdict_lower(_upool(comp, c, lab['tmeanc'])), **_pt(_upool(comp, c, lab['tmeanc'])))
            for c in cands if lab['tmeanc']}
    b = _upool(comp, best_t, lab['tmeanc'])
    h18b = dict(statement='T-ps or T-psc < T-meanC in U raw AbsRel (paired UB < 0)', subject=best_t,
                ref=lab['tmeanc'], rule=('the lower of T-ps / T-psc by point (pooled U log ratio vs L) is tested: '
                                         'supported if UB < 0; refuted if LB > 0; else inconclusive'),
                verdict=verdict_lower(b), **_pt(b), each=each,
                either_ub_below_0=any(v['verdict'] == 'supported' for v in each.values()) if each else None,
                by_mode=_modes_read(comp, best_t, lab['tmeanc']))
    widths = [lab[r] for r in ('wbc', 'wridge') if lab[r] is not None]
    tieds = [lab[r] for r in H18_TIED_ROLES if lab[r] is not None]
    best_w, best_all_t = _lowest(comp, widths, ref_l), _lowest(comp, tieds, ref_l)
    c = _upool(comp, best_all_t, best_w)
    v = verdict_lower(c)
    h18c = dict(statement='the best tied row < the best width row (paired; descriptive)', subject=best_all_t,
                ref=best_w, registered_read='descriptive',
                verdict={'supported': 'tied_lower', 'refuted': 'width_lower'}.get(v, v), **_pt(c),
                by_mode=_modes_read(comp, best_all_t, best_w))
    dd = _upool(comp, lab['tpswf'], lab['tps'])
    h18d = dict(statement='T-ps+wf < T-ps in U raw AbsRel (paired UB < 0; Amendment 17)', subject=lab['tpswf'],
                ref=lab['tps'], rule='supported if UB(log M_ps+wf / M_ps) < 0; refuted if LB > 0; else inconclusive',
                verdict=verdict_lower(dd), **_pt(dd), by_mode=_modes_read(comp, lab['tpswf'], lab['tps']))
    scores = {x: _score(comp, x, ref_l) for x in widths + tieds}
    # review fix: an arm chosen while a candidate row was not read is not the registered choice: marked provisional
    nw = [roles[r] for r in ('wbc', 'wridge') if roles.get(r) and lab[r] is None]
    nt = [roles[r] for r in H18_TIED_ROLES if roles.get(r) and lab[r] is None]
    prov = lambda miss: f' (provisional: candidate rows not read {miss})' if miss else ''  # noqa: E731
    uses = [f'E017 width arm: {best_w}{prov(nw)}' if best_w else 'E017 width arm: not determined (no width row read)',
            f'E017 tied arm: {best_all_t}{prov(nt)}' if best_all_t else
            'E017 tied arm: not determined (no tied row read)']
    return dict(family='H18', registered=bool(registered), roles=roles, missing=missing, missing_a17=missing_a17,
                ref_l=ref_l, ref_b=ref_b, H18a=h18a, H18b=h18b, H18c=h18c, H18d=h18d, scores_U_log_ratio_vs_L=scores,
                e017_arms=dict(width=best_w, tied=best_all_t,
                               rule=('lowest point estimate of U raw AbsRel (pooled U log ratio vs L), dev_select; '
                                     'tied arm among T-meanC, T-ps, T-psc and T-ps+wf (Amendment 17)')),
                uses=uses)


def hypotheses_h17(comp: Dict[tuple, dict], arms: dict, present: set, ref_l: str, ref_b: str,
                   registered: bool = True) -> dict:
    """VOD-E017 (Amendment 15) reads at u250 (final), u100 (early) and u0 (descriptive). H17a: the arm with the lower
    U raw AbsRel at u250 (point) is lower by paired UB < 0. H17b: that arm's U raw AbsRel vs L <= +20% (pooled log
    ratio point <= 0.20, the units of E014's '+70%'; log 1.20 reported too, and the UB readings). H17c: each arm
    improves from u100 to u250 (paired UB < 0). Use: H17a holds -> that arm's route is the lead S0 trunk route; else
    both go to a GPU pilot. The u100 -> u250 slope (exchange rate) sizes the GPU S0 budget."""
    A, B = arms['A'], arms['B']
    fa, fb = (A['final'] if A['final'] in present else None), (B['final'] if B['final'] in present else None)
    x = _upool(comp, fa, fb)
    win = lose = None
    if x.get('point') is not None:
        win, lose = (fa, fb) if x['point'] <= 0 else (fb, fa)
    w = _upool(comp, win, lose)
    v = verdict_lower(w)
    h17a = dict(statement='at u250 the arm with the lower U raw AbsRel is lower by paired UB < 0', subject=win,
                ref=lose, rule='winner by the point of log(M_A / M_B); supported if UB(log M_win / M_lose) < 0, '
                               'else inconclusive', verdict='inconclusive' if v == 'refuted' else v, **_pt(w),
                a_vs_b=_pt(x), by_mode=_modes_read(comp, win, lose))
    pl = _upool(comp, win, ref_l)
    p, ub = pl.get('point'), pl.get('ub95')
    h17b = dict(statement='the better arm at u250 has U raw AbsRel vs L <= +20%', subject=win, ref=ref_l,
                rule=f'supported if the pooled log-ratio point (U raw AbsRel, better arm vs L) <= {H17B_MAX_LOG:g} '
                     f'(the units of E014 / E016\'s +70% / +56%); refuted otherwise; also read at log 1.20 = '
                     f'{H17B_ALT_LOG:.4f} and with the UB',
                verdict='not_estimable' if p is None else ('supported' if p <= H17B_MAX_LOG else 'refuted'),
                verdict_at_log_1_20=None if p is None else ('supported' if p <= H17B_ALT_LOG else 'refuted'),
                verdict_ub=None if ub is None else ('supported' if ub <= H17B_MAX_LOG else 'not_shown'),
                verdict_ub_at_log_1_20=None if ub is None else ('supported' if ub <= H17B_ALT_LOG else 'not_shown'),
                threshold_log=H17B_MAX_LOG, alt_threshold_log=H17B_ALT_LOG, **_pt(pl))
    per = {}
    for name, arm in (('A', A), ('B', B)):
        f = arm['final'] if arm['final'] in present else None
        e = arm['early'] if arm['early'] in present else None
        z = arm['zero'] if arm['zero'] in present else None
        c = _upool(comp, f, e)
        u0, u1, u2 = arm['updates']
        span = (u2 - u1) / 100.0
        per[name] = dict(base=arm['base'], final=f, early=e, zero=z, verdict=verdict_lower(c), **_pt(c),
                         slope_log_per_100_updates=(c['point'] / span) if c.get('point') is not None else None,
                         early_vs_zero=_pt(_upool(comp, e, z)) if z else None,
                         levels_vs_L={k: _score(comp, lab, ref_l) for k, lab in (('zero', z), ('early', e),
                                                                                 ('final', f)) if lab})
    vs = [per['A']['verdict'], per['B']['verdict']]
    h17c = dict(statement='each arm improves from u100 to u250 (paired UB < 0)',
                rule='per arm: supported if UB(log M_u250 / M_u100) < 0, refuted if LB > 0; overall supported iff '
                     'both arms are supported, refuted if either is refuted, else inconclusive / not_estimable',
                verdict=('not_estimable' if 'not_estimable' in vs else 'supported' if vs == ['supported'] * 2 else
                         'refuted' if 'refuted' in vs else 'inconclusive'), arms=per)
    win_arm = next((k for k, a in arms.items() if a['final'] == win), None)
    missing = [lab for a in (A, B) for lab in (a['final'], a['early']) if lab not in present]
    if registered:
        # review fix: a missing / unreadable u250 read leaves H17a not estimable; no route decision is taken on it
        # (it used to read 'H17a does not hold: both routes go forward to a GPU pilot')
        first = (f'H17a holds: arm {win_arm} ({arms[win_arm]["base"]}) is the lead S0 trunk route for the GPU plan'
                 if h17a['verdict'] == 'supported' else
                 'H17a not estimable (u250 reads missing or not estimable: '
                 f'{[a["final"] for a in (A, B) if a["final"] not in present] or "pooled read not ok"}): no route '
                 'decision from this analysis' if h17a['verdict'] == 'not_estimable' else
                 'H17a does not hold: both routes go forward to a GPU pilot')
        uses = ([first]
                + ['the u100 -> u250 slopes (exchange rate, log AbsRel per 100 updates) size the GPU S0 budget: '
                   + ', '.join(f'{k} {v["slope_log_per_100_updates"]}' for k, v in per.items())])
    else:
        uses = ['descriptive only (the analysis is not registered)']
    return dict(family='H17', registered=bool(registered), arms=arms, missing=missing, ref_l=ref_l, ref_b=ref_b,
                better_arm=win_arm, H17a=h17a, H17b=h17b, H17c=h17c, uses=uses)


def verdict_h21a(pool: dict, threshold: float = H21A_MAX_LOG) -> str:
    """H21a: supported iff |point| <= threshold AND LB <= 0 <= UB (the reported one-sided 95% bounds, i.e. the 90%
    interval [LB, UB], includes 0); refuted otherwise; not_estimable without a pooled read and both bounds."""
    if pool.get('status') != 'ok' or pool.get('point') is None or pool.get('lb95') is None or pool.get('ub95') is None:
        return 'not_estimable'
    return 'supported' if abs(pool['point']) <= threshold and pool['lb95'] <= 0 <= pool['ub95'] else 'refuted'


def hypotheses_h21(comp: Dict[tuple, dict], roles: dict, present: set, ref_l: str, ref_b: str,
                   registered: bool = True) -> dict:
    """VOD-E021 (Amendment 19) reads, pooled U raw AbsRel, paired group bootstrap, log ratios (x100 = log-points):
    H21a (procedure control): S_L re-fit at the final read vs L: |point| <= 0.03 and [LB, UB] includes 0 (verdict_h21a).
    If H21a fails (or is not estimable) every other E021 read is descriptive only.
    H21b: S_W re-fit (final) < S_W frozen heads (zero): paired UB < 0 (verdict_lower).
    H21c: S_W re-fit (final) < ViT-B (ref_b): paired UB < 0 (verdict_lower).
    H21d (descriptive): per role, the share of the frozen-head gap the re-fit closes, (G0 - G1) / G0 with G the pooled U
    log ratio vs L at zero (G0), final (G1) and mid; undefined when G0 <= 0 or a read is missing.
    Uses (registered analysis and H21a supported): H21b and H21c hold -> the GPU recipe distils trunk and head jointly
    from the start, frozen-head reads are only lower bounds for route ranking; H21b holds and H21c fails -> head
    adaptation is necessary but not sufficient, trunk healing remains the route decider; H21b fails -> frozen-head reads
    are valid route proxies. E021 never overrides the E017 decision."""
    def lab(r, k):
        x = (roles.get(r) or {}).get(k)
        return x if x in present else None
    l1, w0, w1 = lab('L', 'final'), lab('W', 'zero'), lab('W', 'final')
    a = _upool(comp, l1, ref_l)
    h21a = dict(statement='S_L with re-fit at the final read is within +-3 log-points of L (|point| <= 0.03) and its '
                          'interval includes 0', subject=l1, ref=ref_l,
                rule=f'supported iff |pooled U log ratio point| <= {H21A_MAX_LOG:g} and LB <= 0 <= UB; else refuted',
                verdict=verdict_h21a(a), threshold_log=H21A_MAX_LOG, **_pt(a), by_mode=_modes_read(comp, l1, ref_l))
    b = _upool(comp, w1, w0)
    h21b = dict(statement='S_W with re-fit (final) < S_W with frozen heads (zero) in U raw AbsRel (paired UB < 0)',
                subject=w1, ref=w0, rule='supported if UB(log M_final / M_zero) < 0; refuted if LB > 0; else '
                                         'inconclusive', verdict=verdict_lower(b), **_pt(b),
                by_mode=_modes_read(comp, w1, w0))
    c = _upool(comp, w1, ref_b)
    h21c = dict(statement='S_W with re-fit (final) < ViT-B in U raw AbsRel (paired UB < 0; the parity read)',
                subject=w1, ref=ref_b, rule='supported if UB(log M_final / M_B) < 0; refuted if LB > 0; else '
                                            'inconclusive', verdict=verdict_lower(c), **_pt(c),
                by_mode=_modes_read(comp, w1, ref_b))
    shares = {}
    for r, x in roles.items():
        z, m, f = lab(r, 'zero'), lab(r, 'mid'), lab(r, 'final')
        g0, gm, g1 = (_score(comp, v, ref_l) if v else None for v in (z, m, f))
        share = lambda g: (g0 - g) / g0 if g0 is not None and g is not None and g0 > 0 else None  # noqa: E731
        fz = _upool(comp, f, z)
        shares[r] = dict(base=x['base'], zero=z, mid=m, final=f, G0=g0, G_mid=gm, G1=g1, share=share(g1),
                         share_mid=share(gm), final_vs_zero=dict(verdict=verdict_lower(fz), **_pt(fz)),
                         rule='(G0 - G1) / G0, G = pooled U log ratio vs L (raw AbsRel); undefined if G0 <= 0 or a '
                              'read is missing')
    h21d = dict(statement='share of each subject\'s frozen-head gap closed by the re-fit, (G0 - G1) / G0 '
                          '(descriptive)', registered_read='descriptive', subjects=shares)
    missing = [x for x in [roles['L']['final'], roles['W']['zero'], roles['W']['final']] +
               [v for r, x in roles.items() if r not in H21_REQUIRED for v in (x['zero'], x['final'])]
               if x not in present]
    confirmatory = bool(registered) and h21a['verdict'] == 'supported'
    if not registered:
        uses = ['descriptive only (the analysis is not registered)']
    elif h21a['verdict'] != 'supported':
        uses = [f'H21a (procedure control) {h21a["verdict"]}: every other E021 read is descriptive only']
    else:
        vb, vc = h21b['verdict'], h21c['verdict']
        if vb == 'supported' and vc == 'supported':
            first = ('H21b and H21c hold: the GPU recipe distils trunk and head jointly from the start; frozen-head '
                     'reads are only lower bounds for route ranking')
        elif vb == 'supported' and vc in ('refuted', 'inconclusive'):
            first = ('H21b holds and H21c fails: head adaptation is necessary but not sufficient; trunk healing '
                     'remains the route decider')
        elif vb in ('refuted', 'inconclusive'):
            first = 'H21b fails: frozen-head reads are valid route proxies'
        else:
            first = f'H21b {vb} / H21c {vc}: no use from this analysis'
        uses = [first]
    uses.append('E021 never overrides the E017 decision; it informs the GPU recipe')
    return dict(family='H21', registered=bool(registered), confirmatory=confirmatory, roles=roles, missing=missing,
                ref_l=ref_l, ref_b=ref_b, H21a=h21a, H21b=h21b, H21c=h21c, H21d=h21d, uses=uses)


def e003_check(e003: Path, new_rows: Sequence[dict], label: str, e003_dir: str) -> dict:
    """Reproduction check: per (id, mode) raw_absrel of the new control vs E003's row (own-mask CSV values)."""
    p = Path(e003) / e003_dir / 'per_image.csv'
    if not p.exists():
        return dict(label=label, e003=str(p), status='missing')
    old = {(r['id'], r['mode']): r for r in TE.read_rows([p])}
    new = {(r['id'], r['mode']): r for r in new_rows if r['model'] == label}
    common = sorted(set(old) & set(new))
    diffs = [abs(old[k]['raw_absrel'] - new[k]['raw_absrel']) for k in common
             if np.isfinite(old[k]['raw_absrel']) and np.isfinite(new[k]['raw_absrel'])]
    return dict(label=label, e003=str(p), status='ok', n_new=len(new), n_e003=len(old), n_common=len(common),
                status_mismatch=sum(old[k]['status'] != new[k]['status'] for k in common),
                max_abs_diff_raw_absrel=max(diffs) if diffs else None,
                mean_abs_diff_raw_absrel=float(np.mean(diffs)) if diffs else None)


def _h18_labels(args) -> Dict[str, str]:
    """--h18 ['default' | role=label,...]: the five Amendment 15 E018 rows (roles H18_ROLES) and the Amendment 17 row
    T-ps+wf (role tpswf), defaults H18_DEFAULT_LABELS."""
    spec = getattr(args, 'h18', None)
    if not spec:
        return {}
    out = dict(H18_DEFAULT_LABELS)
    if spec != 'default':
        for item in [x for x in str(spec).split(',') if x.strip()]:
            if '=' not in item:
                raise ValueError(f'--h18 {spec!r}: role=label items (roles {H18_ROLES + H18_A17_ROLES}) or no value')
            role, lab = (v.strip() for v in item.split('=', 1))
            if role not in H18_ROLES + H18_A17_ROLES or not lab:
                raise ValueError(f'--h18 role {role!r} not in {H18_ROLES + H18_A17_ROLES} (or empty label)')
            out[role] = lab
    if len(set(out.values())) != len(out):
        raise ValueError(f'--h18: two roles share a label: {out}')
    return out


def _upd(tag: str) -> int:
    return int(tag[1:])


def _h17_arms(args) -> Optional[dict]:
    """--h17 A@u0250,B@u0250: the two arms' final-read labels; their early (--h17-early, default u0100) and u0
    (--h17-zero, default u0000, descriptive) reads are the same base labels with that tag."""
    spec = getattr(args, 'h17', None)
    if not spec:
        return None
    items = [x.strip() for x in str(spec).split(',') if x.strip()]
    early, zero = getattr(args, 'h17_early', 'u0100'), getattr(args, 'h17_zero', 'u0000')
    if len(items) != 2:
        raise ValueError(f'--h17 {spec!r}: exactly two arm labels ARM_A@u0250,ARM_B@u0250')
    for t in (early, zero):
        if not re.fullmatch(r'u\d+', str(t)):
            raise ValueError(f'--h17-early / --h17-zero {t!r}: u<updates>, e.g. u0100')
    arms = {}
    for name, it in zip(('A', 'B'), items):
        m = re.fullmatch(r'(.+)@(u\d+)', it)
        if not m:
            raise ValueError(f'--h17 item {it!r}: <arm label>@u<updates> (e.g. vitl-W2401+heal@u0250)')
        base, final = m.group(1), m.group(2)
        if _upd(final) <= _upd(early):
            raise ValueError(f'--h17 {it!r}: the final read {final} must come after --h17-early {early}')
        arms[name] = dict(base=base, final=it, early=f'{base}@{early}', zero=f'{base}@{zero}',
                          updates=(_upd(zero), _upd(early), _upd(final)))
    if arms['A']['base'] == arms['B']['base']:
        raise ValueError('--h17: the two arms have the same label')
    return arms


def _h21_roles(args) -> Optional[dict]:
    """--h21 L=<base>,W=<base>[,ROLE=<base>...] (VOD-E021): per role the read labels <base>@<--h21-zero> (frozen heads,
    u0), <base>@<--h21-mid> (descriptive) and <base>@<--h21-final> (re-fit, u1000). L (S_L, the procedure control)
    and W (S_W, H21b / H21c) are required; other roles (e.g. T = S_T, E1 / E2 = S_E017 arms) enter H21d only."""
    spec = getattr(args, 'h21', None)
    if not spec:
        return None
    final, zero, mid = (getattr(args, k, NEW_DEFAULTS[k]) for k in ('h21_final', 'h21_zero', 'h21_mid'))
    for t in (final, zero, mid):
        if not re.fullmatch(r'u\d+', str(t)):
            raise ValueError(f'--h21-final / --h21-zero / --h21-mid {t!r}: u<updates>, e.g. u1000')
    if not _upd(zero) < _upd(mid) < _upd(final):
        raise ValueError(f'--h21: the reads must be ordered zero {zero} < mid {mid} < final {final}')
    roles: Dict[str, dict] = {}
    for item in [x.strip() for x in str(spec).split(',') if x.strip()]:
        if '=' not in item:
            raise ValueError(f'--h21 {spec!r}: ROLE=<label base> items, e.g. L=<exp>-SL,W=<exp>-SW-<plan>')
        role, base = (v.strip() for v in item.split('=', 1))
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', role) or not base or '@' in base or role in roles:
            raise ValueError(f'--h21 item {item!r}: a new role name and a label base without @u...')
        roles[role] = dict(base=base, zero=f'{base}@{zero}', mid=f'{base}@{mid}', final=f'{base}@{final}',
                           updates=(_upd(zero), _upd(mid), _upd(final)))
    missing = [r for r in H21_REQUIRED if r not in roles]
    if missing:
        raise ValueError(f'--h21 {spec!r}: roles {missing} are required (L = S_L control, W = S_W)')
    if len({r['base'] for r in roles.values()}) != len(roles):
        raise ValueError(f'--h21 {spec!r}: two roles share a label base')
    return roles


def _h_labels(args) -> List[str]:
    out = list(_h18_labels(args).values())
    arms = _h17_arms(args)
    for a in (arms or {}).values():
        out += [a['final'], a['early'], a['zero']]
    for r in (_h21_roles(args) or {}).values():
        out += [r['final'], r['mid'], r['zero']]
    return out


def _row_entries(d: Path) -> List[dict]:
    """The teacher_eval rows of one --rows entry: a row folder (per_image.csv), a harness eval directory (its rows), or
    a folder of row folders (*_dev with per_image.csv)."""
    d = Path(d)
    if (d / 'per_image.csv').is_file():
        labs = csv_labels(d / 'per_image.csv')
        if len(labs) != 1:
            raise ValueError(f'{d}: per_image.csv holds {len(labs)} model labels {sorted(labs)}; one row per folder')
        return [dict(label=next(iter(labs)), path=d / 'per_image.csv', source=str(d), kind='row')]
    if (d / 'summary.json').is_file():
        s = json.loads((d / 'summary.json').read_text())
        res = s.get('result') or {}
        if res.get('phase') == 'harness-eval':
            out = []
            for r in res.get('rows', []):
                if not (r.get('per_image') and Path(r['per_image']).exists()):
                    continue
                out.append(dict(label=r['label'], path=Path(r['per_image']), source=str(d), kind='eval',
                                role=r.get('role'), compressor=r.get('compressor'),
                                tra_registered=r.get('tra_registered'), status=r.get('status'),
                                eval_registered=res.get('registered'), eval_deviations=res.get('deviations'),
                                eval_status=s.get('status')))
            return out
    if d.is_dir():
        subs = sorted(p for p in d.iterdir() if p.is_dir() and p.name.endswith('_dev') and
                      (p / 'per_image.csv').is_file())
        if subs:
            return [e for p in subs for e in _row_entries(p)]
    raise ValueError(f'--rows {d}: not a row folder (per_image.csv), a harness eval directory or a folder of *_dev '
                     'row folders')


def _control_entries(d: Path, ref_l: str, ref_b: str) -> List[dict]:
    """--controls DIR: exactly one L<tokens>_dev (label ref_l) and one B<tokens>_dev (label ref_b)."""
    d = Path(d)
    out = []
    for pat, lab in ((r'L\d+_dev', ref_l), (r'B\d+_dev', ref_b)):
        hits = sorted(p for p in d.iterdir() if p.is_dir() and re.fullmatch(pat, p.name)
                      and (p / 'per_image.csv').is_file()) if d.is_dir() else []
        if len(hits) != 1:
            raise ValueError(f'--controls {d}: expected one {pat} row folder, found {[p.name for p in hits]}')
        e = _row_entries(hits[0])[0]
        if e['label'] != lab:
            raise ValueError(f'--controls {hits[0]}: row label {e["label"]!r}, expected {lab!r}')
        out.append(dict(e, kind='control'))
    return out


def resolve_row_dirs(args) -> Tuple[List[Path], List[str], dict]:
    """--rows DIR[,DIR...] [--controls DIR]: rows of several invocations (e.g. a W-ridge eval, a W-bc eval re-run with
    --no-controls, read_backbone rows) read together. The references are --controls's L/B rows (rows labelled ref_l /
    ref_b among --rows are then ignored, and recorded) or else exactly one row each from --rows. Every row read must
    carry the same code identity (teacher_eval environment.json vodepth_sha256.combined); otherwise the analysis is
    refused unless --allow-mixed-code, which is recorded and makes the analysis unregistered."""
    entries = [e for d in str(args.rows).split(',') if d.strip() for e in _row_entries(Path(d.strip()))]
    ignored = []
    if getattr(args, 'controls', None):
        refs = _control_entries(Path(args.controls), args.ref_l, args.ref_b)
        ignored = [dict(label=e['label'], path=str(e['path'])) for e in entries
                   if e['label'] in (args.ref_l, args.ref_b)]
        entries = [e for e in entries if e['label'] not in (args.ref_l, args.ref_b)]
    else:
        refs = []
        for lab in (args.ref_l, args.ref_b):
            hits = [e for e in entries if e['label'] == lab]
            if len(hits) != 1:
                raise ValueError(f'--rows: {len(hits)} rows labelled {lab!r} ({[str(e["path"]) for e in hits]}); give '
                                 'exactly one, or --controls DIR')
            refs.append(hits[0])
        entries = [e for e in entries if e['label'] not in (args.ref_l, args.ref_b)]
    tra_ctl: Dict[str, str] = {}
    subj_entries = []
    for e in entries:
        lab = e['label']
        if e.get('role') == 'tra_control' or (is_tra_label(lab) and lab == args.ref_l + tra_suffix(lab)):
            tra_ctl[lab] = str(e['path'])
        else:
            subj_entries.append(e)
    labs = [e['label'] for e in subj_entries]
    dup = sorted({x for x in labs if labs.count(x) > 1})
    if dup:
        raise ValueError(f'--rows: labels {dup} occur in more than one row '
                         f'({[str(e["path"]) for e in subj_entries if e["label"] in dup]})')
    hl = [x for x in _h_labels(args) if x in labs]
    if args.subjects:
        subjects = args.subjects.split(',')
        for x in hl:
            if x not in subjects:
                subjects.append(x)
        keep = set(subjects)
        subj_entries = [e for e in subj_entries if e['label'] in keep]
        for s in subjects:
            if s not in {e['label'] for e in subj_entries} and s not in tra_ctl:
                raise ValueError(f'--subjects {s!r} not among the rows {sorted(labs)}')
        for s in [s for s in subjects if s in tra_ctl]:     # a TRA control named as a subject is read as one
            subj_entries.append(dict(label=s, path=Path(tra_ctl[s]), kind='row'))
    else:
        subjects = labs
    read = subj_entries + refs
    codes = {e['label']: row_code_identity(Path(e['path']).parent) for e in read}
    codes.update({lab: row_code_identity(Path(p).parent) for lab, p in tra_ctl.items()})
    distinct = sorted({str(v) for v in codes.values()})
    mixed = len(distinct) != 1 or any(v is None or str(v).startswith('mixed:') for v in codes.values())
    allow = bool(getattr(args, 'allow_mixed_code', False))
    if mixed and not allow:
        raise ValueError(f'--rows: the rows were scored with different or unrecorded code identities {codes}; '
                         'refused (pairs need controls of the same code version, Amendment 15). --allow-mixed-code '
                         'reads them anyway, recorded, and the analysis is not registered')
    evals = {e['source']: e for e in read if e.get('kind') == 'eval'}
    warnings = [f'row {e["label"]} status {e.get("status")}' for e in read
                if e.get('kind') == 'eval' and e.get('status') != 'complete']
    warnings += [f'row {e["label"]}: {Path(e["path"]).parent} status {_row_status(Path(e["path"]).parent)}'
                 for e in read if e.get('kind') in ('row', 'control')
                 and _row_status(Path(e['path']).parent) != 'complete']
    eval_reg = None if not evals else all(e.get('eval_registered') is not False for e in evals.values())
    w_rows = [e['label'] for e in subj_entries if e.get('compressor') == 'W']
    h16_rows = [e['label'] for e in subj_entries if e.get('compressor') == 'W+TRA' and e.get('tra_registered')]
    return [Path(e['path']) for e in read], subjects, dict(
        rows=[dict(label=e['label'], path=str(e['path']), source=e['source'], kind=e['kind']) for e in read],
        controls=str(args.controls) if getattr(args, 'controls', None) else None, ignored_ref_rows=ignored,
        evals={k: dict(registered=v.get('eval_registered'), deviations=v.get('eval_deviations'),
                       status=v.get('eval_status')) for k, v in evals.items()},
        eval_registered=eval_reg if eval_reg is not None else True,
        code_identities=codes, code_mixed=mixed, allow_mixed_code=allow,
        w_subjects=args.w_subjects.split(',') if args.w_subjects else w_rows,
        h16_subjects=args.h16_subjects.split(',') if args.h16_subjects else h16_rows,
        tra_control_paths=tra_ctl, warnings=warnings)


def resolve_rows(args) -> Tuple[List[Path], List[str], dict]:
    if getattr(args, 'rows', None):
        return resolve_row_dirs(args)
    if args.eval:
        s = json.loads((Path(args.eval) / 'summary.json').read_text())
        res = s.get('result') or {}
        if res.get('phase') != 'harness-eval':
            raise ValueError(f'{args.eval} is not a harness eval run')
        paths, subjects = [], []
        # Review fix: with --subjects only those rows and the two references are read, so a row that is not analysed
        # (e.g. the optional tied row) no longer shapes the common mask (a pixel counts only if EVERY row read gives a
        # finite positive depth there; a frame failing in any row leaves every row) nor the per-image tables.
        keep = set(args.subjects.split(',')) | {args.ref_l, args.ref_b} | set(_h_labels(args)) if args.subjects \
            else None
        tra_ctl: Dict[str, str] = {}
        for r in res.get('rows', []):
            if not (r.get('per_image') and Path(r['per_image']).exists()):
                continue
            if r.get('role') == 'tra_control':
                # VOD-E016: the vitl+TRA control is read in its own H16c analysis (control vs vitl), so it never
                # shapes the common mask of the subjects' reads unless it is named in --subjects
                tra_ctl[r['label']] = str(r['per_image'])
                if keep is None or r['label'] not in keep:
                    continue
            if keep is None or r['label'] in keep:
                paths.append(Path(r['per_image']))
                if r['role'] == 'subject':
                    subjects.append(r['label'])
        w_rows = [r['label'] for r in res.get('rows', []) if r.get('compressor') == 'W']
        h16_rows = [r['label'] for r in res.get('rows', [])
                    if r.get('compressor') == 'W+TRA' and r.get('tra_registered')]
        return paths, (args.subjects.split(',') if args.subjects else subjects), dict(
            eval=str(args.eval), eval_status=s.get('status'), plan=res.get('plan'), counts=res.get('counts'),
            tied=res.get('tied'), tra=res.get('tra'),
            row_status={r['label']: r.get('status') for r in res.get('rows', [])},
            eval_registered=res.get('registered'), eval_deviations=res.get('deviations'),
            w_subjects=args.w_subjects.split(',') if args.w_subjects else w_rows,
            h16_subjects=args.h16_subjects.split(',') if args.h16_subjects else h16_rows,
            tra_control_paths=tra_ctl,
            ref_paths={r['label']: str(r['per_image']) for r in res.get('rows', []) if r['label'] in
                       (args.ref_l, args.ref_b) and r.get('per_image') and Path(r['per_image']).exists()},
            warnings=[f'row {r["label"]} status {r.get("status")}' for r in res.get('rows', [])
                      if r.get('status') != 'complete'])
    if not args.runs or not args.subjects:
        raise ValueError('give --eval DIR, or --runs CSV... with --subjects LABELS')
    subjects = args.subjects.split(',')
    paths, tra_ctl = [], {}
    for p in map(Path, args.runs):
        labs = csv_labels(p)
        lab = next(iter(labs)) if len(labs) == 1 else None
        if lab is not None and is_tra_label(lab) and lab not in subjects:
            tra_ctl[lab] = str(p)       # a TRA row that is not a subject (the vitl+TRA control): read for H16c only
            continue
        paths.append(p)
    return paths, subjects, dict(
        w_subjects=args.w_subjects.split(',') if args.w_subjects else [x for x in subjects if not is_tra_label(x)],
        h16_subjects=(args.h16_subjects.split(',') if args.h16_subjects else
                      [x for x in subjects if re.fullmatch(r'vitl-W\d+' + re.escape(TRA_SUFFIX['zero']), x)]),
        tra_control_paths=tra_ctl)


def csv_labels(path: Path) -> set:
    with Path(path).open() as fh:
        return {r['model'] for r in csv.DictReader(fh)}


def row_deviations(paths: Sequence[Path]) -> List[str]:
    """Rows whose teacher_eval config.json records a smoke --limit or an unregistered protocol (review fix: such rows
    made an analysis labelled registered)."""
    out = []
    for p in paths:
        f = Path(p).parent / 'config.json'
        cfg = json.loads(f.read_text()) if f.exists() else {}
        if cfg.get('limit'):
            out.append(f'{p}: --limit {cfg["limit"]}')
        if cfg.get('protocol_registered') is False:
            out.append(f'{p}: protocol_registered false')
    return out


def run_analyze(run: P.Run, args) -> dict:
    h18, h17 = _h18_labels(args), _h17_arms(args)      # parsed (and refused if malformed) before any row is read
    h21 = _h21_roles(args)
    paths, subjects, src = resolve_rows(args)
    if 'code_identities' not in src:                    # --eval / --runs: recorded only (VOD-E018)
        src['code_identities'] = {str(p): row_code_identity(Path(p).parent) for p in paths}
    rows = TE.read_rows(paths)
    meta = TE.run_meta(paths)
    bucket = TE.check_buckets(rows, args.bucket_check)
    splits = sorted({r['split'] for r in rows})
    if splits != ['dev_select']:
        raise ValueError(f'VOD-E014 reads dev_select rows only; got splits {splits}')
    tokens = sorted({r['tokens'] for r in rows})
    if len(tokens) != 1:
        raise ValueError(f'rows at different token counts {tokens}')
    tok = tokens[0]
    protocol_ok = all(v['protocol'].get('decode_grid') == 'image' and v['protocol'].get('max_area') == TE.MAX_AREA
                      and v['protocol'].get('min_pixels') == TE.MIN_PIXELS for v in meta.values())
    A = TE.Analysis(rows, None, meta, args.mask, args.weighting, min_pixels=TE.MIN_PIXELS,
                    need_curve=lambda key, mode: False)
    labels = sorted({k[0] for k in A.keys})
    for lab in subjects + [args.ref_l, args.ref_b]:
        if lab not in labels:
            raise ValueError(f'row {lab!r} not among the rows {labels}')
    # VOD-E018 / E017: the rows the H18 / H17 reads name are subjects too (if read)
    subjects = subjects + [x for x in dict.fromkeys(_h_labels(args)) if x in labels and x not in subjects
                           and x not in (args.ref_l, args.ref_b)]
    km = lambda lab, mode: ((lab, tok, 'dev_select'), mode)  # noqa: E731
    comp: Dict[tuple, dict] = {}
    pairs = [(s, r) for s in subjects for r in (args.ref_l, args.ref_b)] + [(args.ref_l, args.ref_b)]
    for s, r in pairs:
        for mode in TE.MODES:
            for metric in ('raw_absrel', 'oracle_absrel', 'delta1', 'abs_s_i'):
                comp[(s, r, mode, metric)] = compare_table(A, km(s, mode), km(r, mode), metric, args.draws,
                                                           args.boot_seed)
    # --- VOD-E018 / E017: the registered paired reads between subjects (same common mask, same bootstrap) ---------
    present = set(labels)

    def ensure(a, b):
        if a is None or b is None or a == b or a not in present or b not in present:
            return
        for mode in TE.MODES:
            for metric in ('raw_absrel', 'delta1'):
                if (a, b, mode, metric) not in comp:
                    comp[(a, b, mode, metric)] = compare_table(A, km(a, mode), km(b, mode), metric, args.draws,
                                                               args.boot_seed)

    if h18:
        ensure(h18['wridge'], h18['wbc'])
        ensure(h18['tps'], h18['tmeanc'])
        ensure(h18['tpsc'], h18['tmeanc'])
        ensure(h18.get('tpswf'), h18['tps'])                # H18d (Amendment 17)
        ensure(_lowest(comp, [h18[r] for r in H18_TIED_ROLES if h18.get(r) in present], args.ref_l),
               _lowest(comp, [h18[r] for r in ('wbc', 'wridge') if h18[r] in present], args.ref_l))
    if h17:
        ensure(h17['A']['final'], h17['B']['final'])
        x = _upool(comp, h17['A']['final'], h17['B']['final'])
        if x.get('point') is not None and x['point'] > 0:
            ensure(h17['B']['final'], h17['A']['final'])
        for arm in h17.values():
            ensure(arm['final'], arm['early'])
            ensure(arm['early'], arm['zero'])
    if h21:                     # VOD-E021: each role's re-fit vs its own frozen-head read (H21b for W; H21d)
        for r in h21.values():
            ensure(r['final'], r['zero'])
            ensure(r['mid'], r['zero'])
    # --- VOD-E016 H16c: each TRA control vs L, read on its OWN common mask (control and L only) ---------------------
    comp_c: Dict[tuple, dict] = {}
    ctl_reads: Dict[str, dict] = {}
    h16_warn: List[str] = []
    controls = sorted({args.ref_l + tra_suffix(s) for s in subjects
                       if is_tra_label(s) and s != args.ref_l + tra_suffix(s)})
    ref_l_path = next((v['src'] for k, v in meta.items() if k[0] == args.ref_l), None)
    for ctl in controls:
        cp = (src.get('tra_control_paths') or {}).get(ctl)
        if not cp or not ref_l_path:
            h16_warn.append(f'H16c: TRA control row {ctl} not found (H16c not estimable)')
            continue
        cpaths = [Path(cp), Path(ref_l_path)]
        crows = TE.read_rows(cpaths)
        cmeta = TE.run_meta(cpaths)
        TE.check_buckets(crows, args.bucket_check)
        if sorted({r['split'] for r in crows}) != ['dev_select'] or sorted({r['tokens'] for r in crows}) != [tok]:
            raise ValueError(f'H16c control read {ctl}: rows must be dev_select at {tok} tokens')
        c_ok = all(v['protocol'].get('decode_grid') == 'image' and v['protocol'].get('max_area') == TE.MAX_AREA
                   and v['protocol'].get('min_pixels') == TE.MIN_PIXELS for v in cmeta.values())
        A2 = TE.Analysis(crows, None, cmeta, args.mask, args.weighting, min_pixels=TE.MIN_PIXELS,
                         need_curve=lambda key, mode: False)
        if ctl not in {k[0] for k in A2.keys}:
            raise ValueError(f'H16c control read: row {ctl!r} not in {cp}')
        for mode in TE.MODES:
            for metric in ('raw_absrel', 'oracle_absrel', 'delta1', 'abs_s_i'):
                comp_c[(ctl, args.ref_l, mode, metric)] = compare_table(A2, km(ctl, mode), km(args.ref_l, mode),
                                                                        metric, args.draws, args.boot_seed)
        TE.write_csv(run.out / f'per_image_h16c_{_safe(ctl)}.csv', A2.per_image())
        ctl_reads[ctl] = dict(
            paths=[str(x) for x in cpaths], protocol_ok=c_ok, row_deviations=row_deviations([Path(cp)]),
            runs=[dict(model=k[0], mode=m, rows=len(A2.rows.get((k, m), {})), scored=len(A2.ok(k, m)))
                  for k in A2.keys for m in TE.MODES],
            common_mask=(dict(excluded_frames=len(A2.common_excluded),
                              examples=dict(list(A2.common_excluded.items())[:10]))
                         if args.mask == 'common' else dict(note='NOT the registered common mask (--mask own)')))
    table = []
    for key, c, read in [(k, v, 'main') for k, v in comp.items()] + [(k, v, f'h16c:{k[0]}+{k[1]}')
                                                                      for k, v in comp_c.items()]:
        s, r, mode, metric = key
        p = c['pooled']
        table.append(dict(read=read, subject=s, ref=r, mode=mode, metric=metric, kind=c['kind'], status=p.get('status'),
                          point=p.get('point'), lb95=p.get('lb95'), ub95=p.get('ub95'), se=p.get('se'),
                          draws=p.get('draws'), ratio_point=(math.exp(p['point']) if c['kind'] == 'log_ratio' and
                                                             p.get('point') is not None else None),
                          n_families=len(p.get('families', [])), families=p.get('families', []),
                          excluded_families=p.get('excluded_families', []),
                          per_family={f: (v.get(c['kind']) or {}).get('point') for f, v in c['families'].items()}))
    P._write_table(run.out / 'comparisons.csv', table)
    TE.write_csv(run.out / 'per_image.csv', A.per_image())
    fam = A.family_table()
    TE.write_csv(run.out / 'family_table.csv', fam)
    hyp = {}
    w_set, h16_set = set(src.get('w_subjects') or []), set(src.get('h16_subjects') or [])
    if (h18 or h17 or h21) and not args.w_subjects:
        w_set = set()           # an E018 / E017 / E021 analysis reads H14 descriptively unless --w-subjects names W rows
    for s in subjects:
        if not is_tra_label(s):
            hyp[s] = hypotheses(comp, s, args.ref_l, args.ref_b, registered=s in w_set)
        elif s == args.ref_l + tra_suffix(s):
            hyp[s] = dict(family='H16', subject=s, role='tra_control', registered=False,
                          note=f'the TRA control; read by H16c against {args.ref_l} on its own common mask')
        else:
            ctl = args.ref_l + tra_suffix(s)
            hyp[s] = hypotheses_h16({**comp, **comp_c}, s, args.ref_l, args.ref_b,
                                    ctl if ctl in ctl_reads else None, registered=s in h16_set)
    qa = {}
    if args.e003:
        qa = {lab: e003_check(Path(args.e003), rows, lab, d) for lab, d in ((args.ref_l, 'L1200_dev'),
                                                                            (args.ref_b, 'B1200_dev'))}
    runs = [dict(model=k[0], tokens=k[1], split=k[2], mode=m, rows=len(A.rows.get((k, m), {})), scored=len(A.ok(k, m)))
            for k in A.keys for m in TE.MODES]
    row_dev = row_deviations(paths) + [d for c in ctl_reads.values() for d in c['row_deviations']]
    h16_reg = [s for s in subjects if (hyp.get(s) or {}).get('family') == 'H16' and hyp[s].get('registered')]
    registered = bool(args.mask == 'common' and args.weighting == 'frame' and args.boot_seed == TE.SEED and
                      args.draws == 10000 and protocol_ok and tok == TOKENS and not src.get('warnings')
                      and not row_dev and src.get('eval_registered', True) is not False
                      and all(c['protocol_ok'] for c in ctl_reads.values()) and not (h16_reg and h16_warn)
                      and not src.get('code_mixed'))
    tra = any(is_tra_label(s) for s in subjects)
    experiment = ('VOD-E021' if h21 else 'VOD-E017' if h17 else 'VOD-E018' if h18 else TRA_EXPERIMENT if tra
                  else EXPERIMENT)
    extra_h = {}
    if h18:
        extra_h['h18'] = hypotheses_h18(comp, h18, present, args.ref_l, args.ref_b, registered)
    if h17:
        extra_h['h17'] = hypotheses_h17(comp, h17, present, args.ref_l, args.ref_b, registered)
    if h21:
        extra_h['h21'] = hypotheses_h21(comp, h21, present, args.ref_l, args.ref_b, registered)
    return dict(phase='harness-analyze', experiment=experiment, harness=VERSION, source=src, **extra_h,
        inputs=[dict(path=str(p), sha256=T.sha256_file(p)) for p in paths] + [
            dict(path=c['paths'][0], sha256=T.sha256_file(Path(c['paths'][0])), read='h16c')
            for c in ctl_reads.values()],
        subjects=subjects, ref_l=args.ref_l, ref_b=args.ref_b, tokens=tok, h16c_reads=ctl_reads, warnings=h16_warn,
        settings=dict(mask=args.mask, weighting=args.weighting, seed=args.boot_seed, draws=args.draws,
                      min_pixels=TE.MIN_PIXELS, registered=registered, run_protocols_registered=protocol_ok,
                      row_deviations=row_dev, eval_registered=src.get('eval_registered'),
                      bound='one-sided 95%: LB = 5th, UB = 95th percentile of the group bootstrap',
                      pooling='equal-weight mean over families of per-family statistics; families resampled '
                              'independently, draws aligned (teacher_eval.pooled)',
                      units='log ratios in natural-log units (x100 = percent of natural-log units); diffs in metric '
                            'units'),
        protocol='common <= 0.4 MP, dev_select, 1200 tokens, raw (no alignment) primary; oracle-scalar AbsRel and |s_i| '
                 'are oracle diagnostics; U unknown intrinsics, K = K_a known focal, Kc known focal as a scale',
        exposure=TE.EXPOSURE, bucket_check=bucket, runs=runs,
        common_mask=(dict(excluded_frames=len(A.common_excluded),
                          examples=dict(list(A.common_excluded.items())[:10]),
                          dump_vs_csv_raw_max_abs_err=max(A.qa['dump_vs_csv_raw_abs_err'], default=None))
                     if args.mask == 'common' else dict(note='NOT the registered common mask (--mask own)')),
        incomplete_frames=dict(n=len(A.incomplete), examples=dict(list(A.incomplete.items())[:10])),
        comparisons=table, hypotheses=hyp, e003_reproduction=qa, family_table=fam, complete=True)


def _h_lines(s: str, h: dict) -> List[str]:
    if h.get('family') != 'H16':
        L = [f'Hypotheses for {s}' + (':' if h.get('registered', True) else
                                      ' (descriptive; H14 is registered for the W compressor only):')]
        for k in ('H14a', 'H14b', 'H14c'):
            L.append(f"  {k}: {h[k]['verdict']}  ({h[k]['statement']}; {h[k]['rule']})")
        L.append(f"  use: {h['H14b']['use']}")
        return L
    if h.get('role') == 'tra_control':
        return [f'{s}: {h["note"]}']
    L = [f'Hypotheses for {s}' + (' (VOD-E016 registered read):' if h.get('registered') else
                                  ' (descriptive; H16 is registered for vitl-W2401+TRA only):')]
    for k in ('H16a', 'H16b', 'H16c'):
        x = h[k]
        pt = 'n/a' if x.get('point') is None else f"{x['point']:+.5f} (ratio {x['ratio_point']:.4f})"
        bd = '' if x.get('lb95') is None else f" [LB {x['lb95']:+.5f}, UB {x['ub95']:+.5f}]"
        extra = f"; at log 1.35: {x['verdict_at_log_1_35']}" if k == 'H16a' else ''
        L.append(f"  {k}: {x['verdict']}{extra}  point {pt}{bd}  ({x['statement']}; {x['rule']})")
    L += [f'  use: {u}' for u in h['uses']] + [f'  note: {n}' for n in h['notes']]
    return L


def _fmt_pt(x: dict) -> str:
    if not x or x.get('point') is None:
        return 'n/a'
    s = f"{x['point']:+.5f} (ratio {math.exp(x['point']):.4f})"
    if x.get('lb95') is not None:
        s += f" [LB {x['lb95']:+.5f}, UB {x['ub95']:+.5f}]"
    return s


def _h18_lines(h: dict) -> List[str]:
    L = ['VOD-E018 hypotheses (Amendment 15)' + (':' if h['registered'] else
                                                  ' (descriptive: analysis not registered):')]
    for k in ('H18a', 'H18b', 'H18c', 'H18d'):
        if k not in h:          # an H18 record written before Amendment 17 (review fix)
            continue
        x = h[k]
        L.append(f"  {k}: {x['verdict']}  {x.get('subject')} vs {x.get('ref')}: {_fmt_pt(x)}  ({x['statement']})")
    for lab, v in (h['H18b'].get('each') or {}).items():
        L.append(f"    H18b {lab} vs {h['H18b']['ref']}: {v['verdict']}  {_fmt_pt(v)}")
    L.append(f"  scores (U pooled log ratio vs {h['ref_l']}): {h['scores_U_log_ratio_vs_L']}")
    L += [f'  use: {u}' for u in h['uses']]
    if h['missing']:
        L.append(f"  missing rows: {h['missing']}")
    if h.get('missing_a17'):
        L.append(f"  missing Amendment 17 row (H18d not estimable; not in the E017 tied-arm choice): {h['missing_a17']}")
    return L


def _h17_lines(h: dict) -> List[str]:
    L = ['VOD-E017 hypotheses (Amendment 15)' + (':' if h['registered'] else
                                                  ' (descriptive: analysis not registered):')]
    a, b = h['H17a'], h['H17b']
    L.append(f"  H17a: {a['verdict']}  {a.get('subject')} vs {a.get('ref')}: {_fmt_pt(a)}  ({a['statement']})")
    L.append(f"  H17b: {b['verdict']} (at log 1.20: {b['verdict_at_log_1_20']}; UB: {b['verdict_ub']})  "
             f"{b.get('subject')} vs {b['ref']}: {_fmt_pt(b)}  ({b['statement']}; {b['rule']})")
    c = h['H17c']
    L.append(f"  H17c: {c['verdict']}  ({c['statement']})")
    for k, v in c['arms'].items():
        L.append(f"    arm {k} {v['base']}: {v['verdict']}  {v['final']} vs {v['early']}: {_fmt_pt(v)}  slope "
                 f"{v['slope_log_per_100_updates']} log/100 updates; levels vs L {v['levels_vs_L']}")
    L += [f'  use: {u}' for u in h['uses']]
    if h['missing']:
        L.append(f"  missing rows: {h['missing']}")
    return L


def _h21_lines(h: dict) -> List[str]:
    L = ['VOD-E021 hypotheses (Amendment 19)' + (':' if h['registered'] else ' (descriptive: analysis not registered):')]
    for k in ('H21a', 'H21b', 'H21c'):
        x = h[k]
        L.append(f"  {k}: {x['verdict']}  {x.get('subject')} vs {x.get('ref')}: {_fmt_pt(x)}  ({x['statement']})")
    for r, v in h['H21d']['subjects'].items():
        L.append(f"  H21d {r} {v['base']}: share {v['share']} (mid {v['share_mid']}); G0 {v['G0']}, G_mid {v['G_mid']}, "
                 f"G1 {v['G1']}; final vs zero {v['final_vs_zero']['verdict']} {_fmt_pt(v['final_vs_zero'])}")
    L.append(f"  confirmatory: {h['confirmatory']}")
    L += [f'  use: {u}' for u in h['uses']]
    if h['missing']:
        L.append(f"  missing rows: {h['missing']}")
    return L


def text_report(res: dict) -> str:
    def fmt(r):
        if r.get('point') is None:
            return 'n/a'
        s = f"{100 * r['point']:+.2f}"
        if r.get('lb95') is not None:
            s += f" [LB {100 * r['lb95']:+.2f}, UB {100 * r['ub95']:+.2f}]"
        return s
    head = {TRA_EXPERIMENT: 'VOD-E016 closed-form tap re-alignment (TRA)',
            'VOD-E018': 'VOD-E018 real-metric zero-shot algorithm ladder',
            'VOD-E017': 'VOD-E017 real-metric paired heal',
            'VOD-E021': 'VOD-E021 head re-fit by teacher-output distillation'}.get(res.get('experiment'),
                                                                'VOD-E014 real-metric route test')
    L = [f'{head} through the MoGe-2 ViT-L teacher heads (diagnostic harness; exposed families)',
         f"settings {res['settings']}", '',
         'Pooled paired statistics (log ratios and diffs x100; percent of natural-log units for log ratios):']
    for r in res['comparisons']:
        rd = '' if r.get('read', 'main') == 'main' else f"  [{r['read']}: own common mask]"
        L.append(f"  {r['subject']:>14} vs {r['ref']:<6} {r['mode']:<2} {r['metric']:<13} {r['kind']:<9} {fmt(r)} "
                 f"families={r['families']}{rd}")
    for s, h in res['hypotheses'].items():
        L += [''] + _h_lines(s, h)
    if res.get('h18'):
        L += [''] + _h18_lines(res['h18'])
    if res.get('h17'):
        L += [''] + _h17_lines(res['h17'])
    if res.get('h21'):
        L += [''] + _h21_lines(res['h21'])
    src = res.get('source') or {}
    if src.get('code_mixed'):
        L += ['', f"WARNING: rows of different code identities read (--allow-mixed-code): {src.get('code_identities')}"]
    for w in res.get('warnings') or []:
        L.append(f'WARNING: {w}')
    if res.get('e003_reproduction'):
        L += ['', f"E003 reproduction: {res['e003_reproduction']}"]
    return '\n'.join(L) + '\n'


# --------------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------------
def check_plan_second_order(args) -> None:
    """widthprune.check_second_order_args against this harness's defaults (its --moment-dtype default is float64):
    a second-order knob at a non-default value where it cannot act is refused before anything is written."""
    ns = argparse.Namespace(**vars(args))
    ns.moment_dtype = (WP.NEW_PLAN_DEFAULTS['moment_dtype'] if args.moment_dtype == PLAN_SO_DEFAULTS['moment_dtype']
                       else f'non-default:{args.moment_dtype}')
    WP.check_second_order_args(ns)


def check_eval_tied_args(args) -> None:
    """VOD-E018 tied options: refused where they cannot act (defaults never trigger this)."""
    metrics = tied_metrics(args)
    if not args.tied:
        bad = [k for k, v in (('--tied-metrics', metrics != ['meanC']),
                              ('--tied-ps-eps', float(args.tied_ps_eps) != T.PS_EPS),
                              ('--tied-rank-map', args.tied_rank_map is not None)) if v]
        if bad:
            raise ValueError(f'{bad} act only with --tied')
    if not float(args.tied_ps_eps) > 0:
        raise ValueError(f'--tied-ps-eps {args.tied_ps_eps} must be > 0')
    if float(args.tied_ps_eps) != T.PS_EPS and not any(m in ('ps', 'psc') for m in metrics):
        raise ValueError('--tied-ps-eps acts only with a ps / psc tie metric')
    if args.tied_rank_map is not None:
        tied_rank_map(args)     # parsed (and its default_rank checked) before anything is written


def check_analyze_args(args) -> None:
    rows = bool(getattr(args, 'rows', None))
    if rows and (args.eval or args.runs):
        raise ValueError('--rows replaces --eval / --runs')
    if not rows:
        bad = [k for k, v in (('--controls', args.controls is not None),
                              ('--allow-mixed-code', bool(args.allow_mixed_code))) if v]
        if bad:
            raise ValueError(f'{bad} act only with --rows')
    if not args.h17:
        bad = [k for k, v in (('--h17-early', args.h17_early != NEW_DEFAULTS['h17_early']),
                              ('--h17-zero', args.h17_zero != NEW_DEFAULTS['h17_zero'])) if v]
        if bad:
            raise ValueError(f'{bad} act only with --h17')
    if not getattr(args, 'h21', None):
        bad = [f'--{k.replace("_", "-")}' for k in ('h21_final', 'h21_zero', 'h21_mid')
               if getattr(args, k, NEW_DEFAULTS[k]) != NEW_DEFAULTS[k]]
        if bad:
            raise ValueError(f'{bad} act only with --h21')
    _h18_labels(args)
    _h17_arms(args)
    _h21_roles(args)


def _check_resume_config(out: Path, config: dict) -> None:
    """prune._check_resume_config, plus this harness's options added after the first runs (NEW_DEFAULTS): a run
    recorded before an option existed compares as if it had been given at its default (which reproduces the old
    behaviour exactly); any other difference refuses the resume."""
    path = out / 'config.json'
    if not path.exists():
        return
    old = json.loads(path.read_text())
    new = json.loads(json.dumps(config, default=P._jsonable))
    dflt = json.loads(json.dumps(NEW_DEFAULTS, default=P._jsonable))
    cfg = {k: v for k, v in new.items() if not (k in dflt and k not in old and v == dflt[k])}
    PR._check_resume_config(out, cfg)


def execute(args, argv: Sequence[str], models: Optional[Dict[str, nn.Module]] = None) -> int:
    """`models` (tests only): {'vitl': model[, 'vitb': model]} injected instead of loading the pinned weights."""
    if args.cmd == 'plan':      # refused before any directory or record is created
        try:
            PR.check_selection_args([r for r in args.roles.split(',') if r], PR._range(args.bucket_range))
            bad = ([c for c in args.criteria.split(',') if c not in WP.ALL_CRITERIA]
                   + [a for a in args.allocations.split(',') if a not in WP.ALLOCATIONS])
            if bad:
                raise ValueError(f'unknown criteria/allocations {bad}')
            if args.keep is None or args.keep < 1:
                raise ValueError('--keep must be a positive uniform MLP keep count')
            WP.parse_bias_comp(args.bias_comp)
            WP.parse_grid(args.ridge_grid)
            if not 0 < args.ridge_val_frac < 1:
                raise ValueError(f'--ridge-val-frac {args.ridge_val_frac} outside (0, 1)')
            if not args.obs_damp > 0:
                raise ValueError(f'--obs-damp {args.obs_damp} must be > 0')
            check_plan_second_order(args)
        except ValueError as e:
            raise SystemExit(f'harness plan refused: {e}')
    if args.cmd == 'eval':
        try:
            check_eval_tied_args(args)
        except ValueError as e:
            raise SystemExit(f'harness eval refused: {e}')
    if args.cmd == 'analyze':
        try:
            check_analyze_args(args)
        except ValueError as e:
            raise SystemExit(f'harness analyze refused: {e}')
    base_env = _env_setup()
    torch.manual_seed(args.seed)
    if args.resume and args.exp_id:
        _check_resume_config(args.experiments_root / f'{args.exp_id}_{args.name}', vars(args))
    out = Path(args.out) if getattr(args, 'out', None) else P.allocate_dir(args.exp_id, args.name, args.resume,
                                                                           args.experiments_root)
    out.mkdir(parents=True, exist_ok=True)
    run = Run(out, argv, dict(vars(args)), args.resume)
    run.deadline = run.t0 + args.max_minutes * 60 if args.max_minutes else float('inf')
    status, result, rc = 'failed', {}, 1
    use = lambda v: None if v is None or v < 0 else v     # noqa: E731
    run.limits.update(min_free_pct=use(args.min_free_pct), max_swap_growth_mib=use(args.max_swap_growth_mib),
                      swap0_mib=P.mac_memory()[0])
    frames: List[P.Frame] = []
    device = torch.device('cpu')
    env_path = out / ('environment.json' if not (args.resume and (out / 'environment.json').exists())
                      else f'environment.resume{int(run.t0)}.json')
    try:
        extra = dict(dtype='float32', harness=VERSION, **PR._code_extra())
        if args.cmd == 'analyze':
            P.atomic_json(env_path, P.environment(device, {}, [], extra, base_env))
            result = run_analyze(run, args)
            (out / 'report.txt').write_text(text_report(result))
            print(text_report(result), flush=True)
        else:
            device = backend.select_device(args.device)        # raises if MPS is unavailable: no silent fallback
            if device.type == 'cpu':
                run.log('device cpu (requested explicitly)')
            if args.cmd == 'plan':
                sframes, fframes, subset = selection_frames(Path(args.manifest), args)
                frames = sframes + fframes
                sitems, sfail = prepare_items(sframes, args.tokens, args.max_area)
                fitems, ffail = prepare_items(fframes, args.tokens, args.max_area)
                run.log(f'plan: {len(sitems)} stats + {len(fitems)} fidelity train frames prepared, RGB only (stats '
                        f'{P.subset_counts(sframes)}, fidelity {P.subset_counts(fframes)}; '
                        f'{len(sfail) + len(ffail)} failed to load)')
                if sfail or ffail or not sitems:
                    raise RuntimeError(f'selection frames failed to load (every frame is needed): {sfail + ffail}')
                P._write_table(out / 'frames.csv',
                               [dict(id=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                                     bucket=it.frame.bucket, role=it.frame.role, use=u, path=str(it.frame.path),
                                     input_hw=list(it.x.shape[-2:]), grid=list(it.grid))
                                for u, its in (('stats', sitems), ('fid', fitems)) for it in its])
                if models and 'vitl' in models:
                    model, rec = models['vitl'], injected_record(models['vitl'])
                else:
                    model, rec = load_teacher('vitl', args.weights_l, args.expect_sha, device)
                P.atomic_json(env_path, P.environment(device, {}, frames, dict(
                    extra, teacher=rec, backbone=backbone_report(backbone_of(model))), base_env))
                result = run_plan(run, args, model, sitems, fitems, device, run.deadline, rec)
                result['subset'] = subset
                del model
            else:
                P.atomic_json(env_path, P.environment(device, {}, [], extra, base_env))
                result = run_eval(run, args, device, argv, dict(models or {}))
        status = 'complete' if result.get('complete') and not result.get('not_run') else 'partial'
        rc = 0
    except P.GuardError as e:
        status, rc = 'aborted', 3
        result = dict(result, error=str(e), progress=dict(run.progress_state))
        print(f'GUARD: {e}', file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        status, rc = 'interrupted', 130
        result = dict(result, error='KeyboardInterrupt', progress=dict(run.progress_state))
    except ResumeRefused as e:
        status, rc = 'resume_refused', 1
        result = dict(error=f'{type(e).__name__}: {e}')
        print(f'REFUSED: {e}', file=sys.stderr, flush=True)
    except Exception as e:      # noqa: BLE001  (status and traceback recorded, non-zero exit)
        status, rc = 'failed', 1
        result = dict(result, error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        if not (out / 'environment.json').exists():
            try:
                P.atomic_json(out / 'environment.json',
                              P.environment(torch.device('cpu'), {}, frames, {'early_exit': status}, base_env))
            except Exception as e:      # noqa: BLE001
                print(f'environment.json not written: {e}', file=sys.stderr, flush=True)
        mem = backend.memory_report(device if device.type == 'mps' else torch.device('cpu'))
        summary = dict(status=status, command=args.cmd, experiment=out.name, elapsed_s=time.time() - run.t0,
                       memory=mem, result=result)
        P.atomic_json(out / (f'summary.refused{int(run.t0)}.json' if status == 'resume_refused' else 'summary.json'),
                      summary)
        run.write_progress(status=status)
        run.log(f'harness {args.cmd} {status}: {out}')
        run.close()
    return rc


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python -m research_reset.vodepth.harness', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p, name):
        p.add_argument('--exp-id', default=None, help='VOD-E### (default: next free number)')
        p.add_argument('--name', default=name)
        p.add_argument('--resume', action='store_true')
        p.add_argument('--max-minutes', type=float, default=None, help='stop starting new work after this')
        p.add_argument('--max-rss-gb', type=float, default=24.0)
        p.add_argument('--min-free-pct', type=float, default=P.MIN_FREE_PCT)
        p.add_argument('--max-swap-growth-mib', type=float, default=P.MAX_SWAP_GROWTH_MIB)
        p.add_argument('--seed', type=int, default=0, help='torch seed (nothing here is random; recorded)')
        p.add_argument('--experiments-root', type=Path, default=P.EXPERIMENTS, help=argparse.SUPPRESS)

    def teacher(p):
        p.add_argument('--manifest', type=Path, required=True, help='cohort frames.jsonl (E003 / E010 file)')
        p.add_argument('--tokens', type=int, default=TOKENS)
        p.add_argument('--device', default='mps', choices=('mps', 'cpu'))
        p.add_argument('--weights-l', default=None, help='MoGe-2 ViT-L model.pt (default: teacher_eval lookup)')
        p.add_argument('--expect-sha', default='pinned', help="'pinned', 'none' or a hex (teacher_eval)")

    g = sub.add_parser('plan', help='VOD-E014 W: width plan on the teacher backbone (train frames, RGB only)')
    common(g, 'harness_plan')
    teacher(g)
    g.add_argument('--roles', default='train', help='selection role (train only; anything else is refused)')
    g.add_argument('--bucket-range', default=f'{PR.TRAIN_BUCKETS[0]}-{PR.TRAIN_BUCKETS[1]}')
    g.add_argument('--n-images', type=int, default=48, help='statistics frames')
    g.add_argument('--pool', type=int, default=48)
    g.add_argument('--balance', action=argparse.BooleanOptionalAction, default=True)
    g.add_argument('--subset-salt', default=P.FID_SALT)
    g.add_argument('--fid-n-images', type=int, default=48, help='fidelity frames (train, disjoint from the stats)')
    g.add_argument('--fid-salt', default=WP.FID_SALT)
    g.add_argument('--keep', type=int, default=KEEP, help='uniform MLP keep count per block (E014: 2401)')
    g.add_argument('--min-keep-frac', type=float, default=WP.MIN_KEEP_FRAC, help='global allocation floor per block')
    g.add_argument('--criteria', default=','.join(WP.CRITERIA),
                   help=f"comma list of {WP.ALL_CRITERIA} ('obs' needs the fc2-input second moments; VOD-E018)")
    g.add_argument('--allocations', default='uniform,global')
    g.add_argument('--bias-comp', default='both',
                   help=f"'off' | 'on' | 'both' (E014), or a comma list of {WP.COMP_TOKENS}: ridge = centred Schur "
                        "refit of fc2 with a mean-preserving bias, ridge_u = uncentred (widthprune; VOD-E018)")
    g.add_argument('--ridge-grid', default=WP.RIDGE_GRID,
                   help='ridge eps grid (lambda = eps x mean diag of the kept block; inf = bias only), validated on '
                        'the fit/val split of the statistics frames (ridge / ridge_u only)')
    g.add_argument('--ridge-val-frac', type=float, default=WP.RIDGE_VAL_FRAC,
                   help='validation share of the statistics frames for the ridge eps (whole family-group units)')
    g.add_argument('--ridge-val-salt', default=WP.RIDGE_SALT)
    g.add_argument('--obs-damp', type=float, default=WP.OBS_DAMP,
                   help="OBS dampening delta = obs_damp x mean diag Sigma ('obs' criterion only)")
    g.add_argument('--moment-dtype', default=MOMENT_DTYPE, choices=tuple(WP.MOMENT_DTYPES),
                   help='CPU accumulator of the fc2-input second moments (obs / ridge only). float64 (default here): '
                        '8 m^2 B per block and split, ViT-L 3.2 GB per split (6.4 GB with the ridge fit/val split); '
                        'float32 halves it')
    g.add_argument('--save-moments', action='store_true',
                   help='keep the second moments in the scratch folder (sha256-recorded; a --resume reloads them)')
    g.add_argument('--tap-norm', default='ln', choices=('ln', 'none', 'final'))
    g.add_argument('--max-area', type=int, default=TE.MAX_AREA, help='input pixel cap (teacher_eval REG 400,000)')
    g.add_argument('--scratch', default=None, help=argparse.SUPPRESS)

    e = sub.add_parser('eval', help='VOD-E014 rows: compressed teacher + vitl/vitb controls on dev_select (E003)')
    common(e, 'harness_eval')
    teacher(e)
    e.add_argument('--plan', required=True, help='harness plan experiment directory')
    e.add_argument('--plan-name', default='selected', help="'selected' or a plan name of the plan run")
    e.add_argument('--plan-manifest', type=Path, default=None, help='manifest of the plan run (default --manifest)')
    e.add_argument('--label', default=None, help="model label of the W row (default 'vitl-W<keep>')")
    e.add_argument('--no-controls', action='store_true', help='skip the vitl and vitb control rows')
    e.add_argument('--weights-b', default=None, help='MoGe-2 ViT-B model.pt (default: teacher_eval lookup)')
    e.add_argument('--tied', action='store_true', help='also run the tied compressor (Amendment 11, optional)')
    e.add_argument('--tied-layout', default=TIED_DEFAULT['layout'], choices=('F9', 'F8', 'T24'))
    e.add_argument('--tied-rank', type=int, default=TIED_DEFAULT['rank'])
    e.add_argument('--tied-init', default=TIED_DEFAULT['init'], choices=sorted(H.INIT_MODES))
    e.add_argument('--tied-label', default=None, help="base label of the tied rows (default 'vitl-<layout>r<rank>w'); "
                                                       "ps / psc rows append '+ps' / '+psc'")
    e.add_argument('--tied-metrics', default='meanC',
                   help=f"VOD-E018: comma list of {T.TIE_METRICS}, one tied row each (default meanC = the Amendment "
                        "11 tied row); statistics collected once, on the plan's statistics frames")
    e.add_argument('--tied-ps-eps', type=float, default=T.PS_EPS,
                   help='eps of the ps / psc tie metrics (registered 1e-4; another value is a labelled deviation)')
    e.add_argument('--tied-rank-map', default=None,
                   help='tying.load_rank_map JSON: per-pair, per-matrix ranks (a labelled deviation, except the '
                        'Amendment 17 T-ps+wf row: the VOD-E020_wf_ps map with --tied-metrics ps alone)')
    e.add_argument('--row-max-minutes', type=float, default=40.0, help='teacher_eval --max-minutes per row')
    e.add_argument('--bench-repeats', type=int, default=50)
    e.add_argument('--bench-warmup', type=int, default=5)
    e.add_argument('--warmup', type=int, default=None)
    e.add_argument('--memlog', choices=('e001', 'off'), default='e001')
    e.add_argument('--max-mps-bytes', type=float, default=12.5e9)
    e.add_argument('--data-root', default=None)
    e.add_argument('--dump-root', default=None, help='per-pixel dump root (default: teacher_eval scratch default)')
    e.add_argument('--limit', type=int, default=0, help='frames per row (smoke only; a labelled deviation)')
    e.add_argument('--tra', action='store_true', help='VOD-E016 (Amendment 13): add the <W>+TRA row, the vitl+TRA '
                                                       'control (and <tied>+TRA with --tied)')
    e.add_argument('--tra-prior', default='zero', choices=TRA_PRIORS,
                   help="ridge toward A = 0 ('zero', registered; rows '+TRA') or A = I ('identity', a labelled "
                        "deviation; rows '+TRAi')")
    e.add_argument('--tra-ratios', default=','.join(f'{r:g}' for r in TRA_RATIOS),
                   help='lambda grid as multiples of the mean eigenvalue of the centred scatter (registered: '
                        '1e-4,1e-3,1e-2,1e-1)')
    e.add_argument('--scratch', default=None, help=argparse.SUPPRESS)

    a = sub.add_parser('analyze', help='VOD-E014 paired log ratios, H14a/b/c (E003 group bootstrap)')
    common(a, 'harness_analysis')
    a.add_argument('--eval', default=None, help='harness eval experiment directory')
    a.add_argument('--rows', default=None,
                   help='VOD-E018 / E017: comma list of row folders (per_image.csv), harness eval directories or '
                        'folders of *_dev row folders, read together (instead of --eval / --runs)')
    a.add_argument('--controls', default=None,
                   help='with --rows: a folder holding the L<tokens>_dev / B<tokens>_dev control rows (the references)')
    a.add_argument('--allow-mixed-code', action='store_true',
                   help='with --rows: read rows of different code identities anyway (recorded; not registered)')
    a.add_argument('--h18', nargs='?', const='default', default=None,
                   help=f'VOD-E018 reads H18a-d (H18d: Amendment 17); optional role=label overrides, roles '
                        f'{H18_ROLES + H18_A17_ROLES} (defaults {H18_DEFAULT_LABELS})')
    a.add_argument('--h17', default=None,
                   help='VOD-E017 reads H17a-c: ARM_A_LABEL@u0250,ARM_B_LABEL@u0250 (the early / u0 reads are the same '
                        'labels @--h17-early / @--h17-zero)')
    a.add_argument('--h17-early', default='u0100', help='tag of the H17c early read (default u0100)')
    a.add_argument('--h17-zero', default='u0000', help='tag of the descriptive u0 read (default u0000)')
    a.add_argument('--h21', default=None,
                   help='VOD-E021 reads H21a-d: L=<S_L label base>,W=<S_W label base>[,ROLE=<base>...] (reads '
                        '<base>@--h21-zero / --h21-mid / --h21-final; extra roles enter H21d only)')
    a.add_argument('--h21-final', default=NEW_DEFAULTS['h21_final'], help='tag of the re-fit read (default u1000)')
    a.add_argument('--h21-zero', default=NEW_DEFAULTS['h21_zero'], help='tag of the frozen-head read (default u0000)')
    a.add_argument('--h21-mid', default=NEW_DEFAULTS['h21_mid'], help='tag of the descriptive mid read (u0250)')
    a.add_argument('--runs', nargs='*', default=None, help='per_image.csv of every row (instead of --eval)')
    a.add_argument('--subjects', default='', help='comma list of compressed-row labels (default: from --eval)')
    a.add_argument('--w-subjects', default='', help='comma list of the W subjects the H14 hypotheses are registered '
                                                     'for (default: the eval\'s W row; with --runs: every subject)')
    a.add_argument('--h16-subjects', default='', help='comma list of the TRA subjects the H16 hypotheses are '
                                                       'registered for (default: the eval\'s registered W+TRA row; '
                                                       'with --runs: the subjects named vitl-W<keep>+TRA)')
    a.add_argument('--ref-l', default='vitl')
    a.add_argument('--ref-b', default='vitb')
    a.add_argument('--draws', type=int, default=10000)
    a.add_argument('--boot-seed', type=int, default=TE.SEED, help='group bootstrap seed (E003: 20261224)')
    a.add_argument('--mask', choices=('common', 'own'), default='common', help='common = REG (needs the dumps)')
    a.add_argument('--weighting', choices=('frame', 'group'), default='frame')
    a.add_argument('--bucket-check', choices=('error', 'warn', 'off'), default='error')
    a.add_argument('--e003', default=None, help='VOD-E003_teacher_baselines directory (control reproduction check)')
    a.add_argument('--out', default=None, help='output directory (default: <experiments>/<exp-id>_<name>)')
    a.set_defaults(device='cpu')
    return ap


def _on_sigterm(signum, frame):
    raise KeyboardInterrupt(f'signal {signum}')


def main(argc: int, *argv: str) -> int:
    """Review fix: SIGTERM -> KeyboardInterrupt as teacher_eval.main does (the rows call teacher_eval.run, not its
    main), so a `kill` of a detached run writes partial results and summary.json (interrupted, exit 130)."""
    import signal
    args = build_parser().parse_args(list(argv[1:]))
    old = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        return execute(args, list(argv[1:]))
    finally:
        signal.signal(signal.SIGTERM, old)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
