"""VO-Depth width pruning of DINOv2-L (MLP hidden neurons, optional attention heads): train-frame importance plans
(`plan`) and the zero-shot P1d probe of the pruned trunks (`probe`). Never downloads anything; never calls torch.cuda.

Status: a TOOL. No width-pruning experiment is registered in VOD-PREREG yet; every number it writes is an unregistered
zero-shot diagnostic (rule 3) until an amendment registers a run (criteria, allocation, selection rule, rows, use).
The probe protocol is VOD-E004 P1d exactly, through the same code prune.py's E006b uses (heal.py's p1d replica:
select_probe, my_protocol, load_p1d_ref, probe_g, closure_table; p1.group_bootstrap via prune.paired_differences).
The selection-frame rules are E006a's (prune.check_selection_args / check_selection_frames / check_greedy_run): plans
are computed from role 'train' frames of buckets 0-79 only, RGB only (prune.prepare_rgb reads no label).

Notation (ViT-L: depth 24 blocks B0..B23, width d = 1024, MLP hidden m = 4d = 4096, H = 16 heads of size h = 64)
  a_kj(t)    activation of hidden neuron j of block k at token t: GELU(fc1 x)_j, i.e. the fc2 input. t runs over EVERY
             token (CLS included, as tying.collect_input_stats) of every stats image; means are token-weighted.
  w_kj       ||fc2.weight[:, j]||_2 of block k  (--fold-ls: ||gamma2 * fc2.weight[:, j]||_2, gamma2 = LayerScale ls2,
             which multiplies the whole MLP output before it is added to the residual stream).
  mu_kj = E_t[a_kj],  A_kj = E_t|a_kj|,  V_kj = E_t[(a_kj - mu_kj)^2]  (population variance; float64 accumulation,
             per-image mean and squared deviations merged exactly (Chan), so a constant activation has V = 0 up to
             rounding).
  criteria   act    s_kj = A_kj                (Minitron-style activation importance)
             act_w  s_kj = A_kj * w_kj         (the same, times the output column norm)
             flap   s_kj = V_kj * w_kj^2       (FLAP fluctuation: E_t||fc2[:, j] (a_kj(t) - mu_kj)||^2, the expected
                                                squared change of the MLP output if a_kj is replaced by its mean)
  allocation uniform     the same n neurons pruned in every eligible block: the n smallest s_kj (ties: the lower index
                         is pruned first). m - n = the predicted MLP hidden size.
             global      FLAP's standardisation z_kj = (s_kj - mean_j s_kj) / std_j s_kj within each block (z = 0 for a
                         constant block), all eligible neurons ranked by (z, block, index), the lowest N = n * (number
                         of eligible blocks) pruned, at most m - min_keep per block. Same N as uniform, so the same
                         parameter count.
             global_raw  as global on the raw s_kj.
  +bc        bias compensation (FLAP): fc2.bias' = fc2.bias + sum_{j pruned} fc2.weight[:, j] mu_kj. With the block's
             input distribution of the stats frames, E_t of the pruned MLP output equals the original's; it is exact
             token by token when every pruned activation is constant. Means come from train frames only.
  Second order (VOD-PREREG E011 H11c / Amendment 10 Part B; opt-in, never a default). Per block k, over the N tokens
  of the stats frames: mu = E_t[a] (m), Sigma = E_t[(a - mu)(a - mu)^T] (m x m, population covariance, activation
  units squared), C = Sigma + mu mu^T (uncentred second moment); W = fc2.weight (d x m), b = fc2.bias (d); K the kept
  and P the pruned hidden units; e(t) = original minus pruned MLP output before ls2 (d, output units; only its square
  enters any criterion).
  +ridge     (--bias-comp ridge; centred, mean-preserving least-squares refit of fc2 on the kept units)
               A = W_P Sigma_PK (Sigma_KK + lam I)^-1    (d x |K|)
               fc2.weight' = W_K + A,   fc2.bias' = b + W_P mu_P - A mu_K
             so e(t) = W_P (a_P - mu_P) - A (a_K - mu_K) has E_t e = 0 on the stats frames, and
               E_t ||e||^2 = tr(W_P Sigma_PP W_P^T) - 2 tr(W_P Sigma_PK A^T) + tr(A Sigma_KK A^T),
             at lam = 0 the Schur residual tr(W_P (Sigma_PP - Sigma_PK Sigma_KK^-1 Sigma_KP) W_P^T) (0 when every pruned
             unit is an affine function of kept units). A minimises E||e||^2 + lam ||A||_F^2, and A = 0 is +bc, so for
             every lam >= 0 the in-sample error is <= that of +bc. +bc is the lam -> inf limit.
  +ridgeu    (--bias-comp ridge_u; the literal uncentred form) A = W_P C_PK (C_KK + lam I)^-1, fc2.weight' = W_K + A,
             bias unchanged; lam -> inf is the plain plan.
             lam = eps * mean diag(M_KK) (M = Sigma or C; scale 1 if 0), eps from --ridge-grid (default 1e-6 .. 1 in
             decades and inf, i.e. A = 0). eps is chosen per plan and block on a validation split of the STATS frames
             (ridge_split: whole (family, group) units, --ridge-val-frac 0.25 of the frames, salt --ridge-val-salt;
             fit split ~36 / val split ~12 of 48 frames): A from the fit-split moments, the error on the val split in
             closed form tr(diag(w) R (Sigma_v + o o^T) R^T), R = [W_P, -A], o = mu_v - mu_fit (the bias uses the fit
             means; uncentred: o = mu_v, C-moments), lowest error wins (ties: larger eps); then A is refitted on all
             stats frames with that eps. The fidelity and probe frames are never used. A single-value grid skips the
             split (eps fixed, not validated). Worked example (centred, one pruned unit p, one kept unit j, d = 1):
             Var a_j = 1, Cov(a_p, a_j) = 0.8, Var a_p = 1, W = [w_j, w_p] = [1, 2]: +bc leaves 2^2 * 1 = 4; at lam = 0
             A = 2 * 0.8 / 1 = 1.6 leaves 4 * (1 - 0.8^2) = 1.44 (the Schur residual); at lam = 1 (eps = 1)
             A = 1.6 / 2 = 0.8, error 4 - 2 * 1.6 * 0.8 + 0.64 = 2.08.
             LayerScale: fc2' feeds the unchanged (shared) ls2, so gamma2 * (fc2' a_K) is compensated exactly; each
             output row is an independent least-squares problem, so W', b' do not depend on --fold-ls, which only
             weights the rows of the selection error by w = gamma2^2 (as it weights the column norms of act_w /
             flap). Pruned heads of a +ridge plan get the +bc proj compensation, of a +ridgeu plan none.
  obs        criterion (--criteria ...,obs): greedy backward elimination per block (OBS / OBC for structured columns,
             SparseGPT-style rank-one inverse downdates). H = Sigma + delta I, delta = --obs-damp (1e-2) * mean diag
             Sigma; V = W (rows times gamma2 with --fold-ls); on the surviving set K the state is Hinv = H_KK^-1 and the
             compensated V_K + V_P H_PK H_KK^-1; each step removes j = argmin ||V[:, j]||^2 / Hinv_jj (ties: lower
             index), V <- V - V[:, j] Hinv_j: / Hinv_jj, Hinv <- Hinv - Hinv_:j Hinv_j: / Hinv_jj. The increments add up
             to the damped Schur residual J(P) = tr(V_P (H_PP - H_PK H_KK^-1 H_KP) V_P^T) of the removed set (score_obs
             in the scratch statistics = the increment at removal). Review correction: J(P) is NOT the +ridge error at
             lambda = delta; it is the penalised ridge objective min_A [E||e||^2 + delta ||A||_F^2] at the absolute
             lambda = delta, plus delta ||V_P||_F^2 (the damping also enters H_PP), so J(P) >= that +ridge error, and
             +ridge's lambda = eps * mean diag Sigma_KK is a different scale from delta = damp * mean diag Sigma. The
             arrays are compacted and the state recomputed exactly from H when <= 75 % of the current units survive.
             Allocation: uniform = the first n removals of each block's path; global_raw = the joint greedy over
             blocks (= the merge of the per-block paths by the next increment, ties lower block, at most m - min_keep
             per block); global = the same on increments divided by the block's output fluctuation energy
             tr(diag(w) W Sigma W^T). Masks are independent of the bias mode (obs x +ridge is the matched pair).
             Cost per block: O(m^3) for the inverse + O(n (m^2 + d m)) for n removals, float64 CPU; measured on a
             synthetic m = 4096, d = 1024 block with 2 threads: 12.1 s for the uniform n = 1,695 (so about 5 min for
             24 blocks); global paths run to m - min_keep = 3,584 removals (about +25 %). Ridge: about 2.5 s per block
             for the 8-value grid (about 1.5 min per +ridge plan for 24 blocks, moment merges included).
  moments    collect_mlp_moments: per image the centred Gram of the fc2 input on the model device, merged exactly
             (Chan) into CPU accumulators of --moment-dtype (float32 default: 67 MB per block and split for m = 4096;
             ViT-L with the ridge split 3.2 GB, obs only 1.6 GB), means and counts float64. A separate forward pass over
             the stats frames (collect_neuron_stats is unchanged).
  heads      optional (--heads-keep H' < H): z_kh(t) = head h's attention output (its h proj-input channels),
             o_kh = Wo_h z_kh (Wo_h = proj.weight[:, h-th channel block]).
               norm  E_t ||o_kh||_2  (head output norm; --fold-ls: ||gamma1 * o_kh||)
               flap  sum_{c in head h} Var_t(z_c) ||proj.weight[:, c]||^2  (gamma1-weighted with --fold-ls)
             The H' highest heads are kept in every eligible block (ties: the lower index is pruned first); +bc adds
             proj.weight[:, pruned channels] E_t[z_pruned] to proj.bias. The pruned attention keeps the head size and
             the softmax scale (PrunedAttention).
  parameters one neuron = fc1 row + its bias + fc2 column = 2d + 1 (2,049 for ViT-L); one head = h (3 (d + 1) + d)
             (qkv rows with their biases + proj columns; 262,336 for ViT-L). Trunk = the tying.Trunk parameters
             (embedding, final norm, blocks), measured with tying.unique_params on every built plan.
             Worked example (ViT-L, MLP only, every block eligible, target trunk 221,021,839 = cap 248,176,158 minus
             27,154,319 non-trunk, prune.TOTAL_CAP - prune.NON_TRUNK):
               need 304,368,640 - 221,021,839 = 83,346,801 parameters -> N = ceil(83,346,801 / 2,049) = 40,677 neurons
               -> uniform n = ceil(40,677 / 24) = 1,695 per block -> keep 2,401 of 4,096 (58.6 %); trunk
               304,368,640 - 24 * 1,695 * 2,049 = 221,015,320; total 248,169,639 <= cap. (Depth pruning D17 for
               comparison: trunk 216,180,736.)

`plan` (selection; train frames only)
  Stats frames: role 'train', buckets 0-79, the first --n-images of p1.balanced_subset (salt 'vod1-fid120', 48 = the
  E006a selection frames by default). Fidelity frames: --fid-n-images more train frames, disjoint from the stats
  frames (balanced_subset of the rest, salt 'vod1-wpfid'), used to rank the plans out of sample. Any other role or a
  bucket outside 0-79 is refused before anything is written. For every criterion x allocation x bias mode (default
  {plain, +bc}) the pruned trunk is built, its parameters are counted (must equal the prediction) and its tap fidelity
  against untied L is measured with p1._fidelity_phase (rule 2 / P1b criterion: mean over images of the mean-tap
  relative MSE of the 'ln'-normalised patch tokens at taps 6, 12, 18, 24). `selected` = the plan with the lowest
  mean rel_mean (ties: plan order); it is a train-only choice.
  Records: config.json, command.txt, stdout.txt, stderr.txt, environment.json, progress.json, frames.csv (use =
  stats | fid), per_image.csv (fidelity, p1.FID_FIELDS), fidelity.csv, plans.csv, block_keep.csv, overlap.csv,
  plan.npz (compact: per plan the packed MLP keep masks and head keep masks, their content digests, and the
  compensation means mu (and E[z] with heads); its sha256 is in summary.json) and summary.json; the full float64
  statistics and scores go to <scratch>/widthprune/<experiment>/neuron_stats.npz (sha256 recorded; recomputable).
  --resume reloads those statistics (sha256-checked) and skips fidelity rows already written. If earlier fidelity rows
  exist and the plans recomputed now differ from plan.npz in any array (masks, digests, compensation means; e.g. the
  scratch statistics were deleted and recomputed differently), the resume is refused (exit 1, the record goes to
  summary.refused<t>.json; plan.npz, the statistics, the rows and summary.json stay as they were).
  With obs / +ridge / +ridgeu (opt-in): the second moments come from one more forward pass over the stats frames;
  extra records ridge_split.csv (fit / val per stats frame), ridge_lambda.csv (per plan, block and eps: validation
  error, its A = 0 reference and ratio, chosen flag), ridge_blocks.csv (per plan and block: chosen eps, lambda on all
  stats frames, in-sample error and its A = 0 reference, solver), obs_blocks.csv (per block: delta, removals, damped
  residual, output energy), moments_meta.json, plans.csv columns comp / ridge_*, summary.result.second_order (every
  knob, the split, per-block records, fid_group_overlap) and plan.npz arrays comp, comp_digests (sha256 of each ridge
  plan's compensated fc2 arrays, part of its plan digest), ridge_eps and ridge_lambda. The compensated fc2 arrays
  (fc2.weight' and fc2.bias' of every pruned block, in the model dtype: 9.8 MB per ViT-L block in float32, 236 MB per
  plan) go to <scratch>/widthprune/<experiment>/ridge_<plan>.npz (written as .pending and renamed only after the
  resume check; path, sha256 and content digest in summary.result.plan_npz.ridge_files); `probe` loads them, checking
  the sha256 and the content digest. They are deterministic given the moments: --save-moments keeps the moments in the
  scratch directory (mlp_moments.npz, sha256 in moments_meta.json), so a --resume recomputes the same plan on the CPU
  and rewrites a deleted file; without it a resume recomputes the moments (one forward pass) and is refused, as
  above, if anything differs from plan.npz.

`probe` (dev_select; the registered P1d protocol)
  dev_select frames, buckets 80-89, hashed subset 'vod1-p1d' (104), 1200 tokens, labels = patch-mean log depth (>= 1
  pixel, >= 8 patches), 5 group folds (salt 'vod1-probe', stratified by family), plain ridge lambda in {1e-2..1e4} by
  inner group CV, G = mean per-image SI-log RMSE, group bootstrap by (family, group) stratified by family, 10,000
  draws, seed 20261224. Rows: L, B and F9|svd64|i3split reused from VOD-E004_p1d_probe only under heal.load_p1d_ref's
  protocol-hash match (else the run fails; --refs recompute computes them); optional rows of other probe directories
  (--probe-refs) reused only under this run's protocol: prune/widthprune probe runs if their probe_protocol.json hash
  equals this run's, p1.py p1d runs (e.g. VOD-E006_e006b_f9_whiten's F9|svd64|i3split+w, E006c) under
  heal.load_p1d_ref's check, as --p1d-ref; rows whose name is L, B, F9 or a plan of --plan are never taken from them;
  W rows (the plans named by --plans: selected | all | names) computed here. Paired differences
  G(W) - G(L), G(W) - G(F9) and G(W) - G(each --probe-refs row) on the same bootstrap draws; closure of the B->L gap
  (p1.probe_summary). With --fidelity (default) the W rows' tap fidelity vs untied L on the kept probe images is
  written too (fidelity_per_image.csv, fidelity.csv; p1._fidelity_phase). The plan run is checked as E006a's is
  (prune.check_greedy_run: frames.csv lists only train frames of buckets 0-79, none shares a (family, group) with the
  probe, same DINOv2-L sha256) and plan.npz must match its recorded sha256 and per-plan digests.

CLI (repository root, shared env active; M = the cohort frames.jsonl):
  python -m research_reset.vodepth.widthprune plan --manifest M --roles train --bucket-range 0-79 --n-images 48 \
      --pool 48 --balance --fid-n-images 16 --tokens 1200 --exp-id VOD-E0xx --name width_plan --device mps \
      --max-minutes 60
  python -m research_reset.vodepth.widthprune probe --manifest M --plan DIR_PLAN --plans selected \
      --p1d-ref DIR_E004_P1D [--probe-refs DIR_E006B] --exp-id VOD-E0xx --name width_probe --device mps \
      --max-minutes 120
  Second order (E011 H11c-style rows; MPS forward passes, CPU float64 algebra):
  python -m research_reset.vodepth.widthprune plan --manifest M --n-images 48 --pool 48 --fid-n-images 48 \
      --criteria flap,obs --allocations uniform,global --bias-comp on,ridge --exp-id VOD-E0xx --name width_ridge \
      --device mps --max-minutes 120
Exit codes as p1.py: complete | partial 0, aborted (memory guard) 3, interrupted 130, failed 1.

Limitations: the importance statistics are per module (each block measured under the unpruned network's inputs;
+bc matches expectations and +ridge the block-local second moments, not the downstream distribution shift; the +ridge
guarantee is in-sample only, hence the validated lambda and the out-of-sample fidelity ranking; the fidelity frames
are frame-disjoint but not group-disjoint from the stats frames (E010: 21 of the 26 stats groups recur among them),
so that ranking can share the fit's optimism: second_order.fid_group_overlap records the exposure); obs uses a fixed
damping, not the validated lambda; the 'global' obs currency (increment / block output energy) has no downstream
sensitivity weight (the search report's G_b) and is unvalidated; a non-default second-order knob that cannot act in a
run (e.g. --obs-damp without obs) is refused; head pruning is uniform only and heads get at most +bc; nothing here
heals the pruned trunk (heal.py has no width layout).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import prune as PR  # noqa: E402
from depthModelMax.v5 import backend  # noqa: E402

CRITERIA = ('act', 'act_w', 'flap')
ALLOCATIONS = ('uniform', 'global', 'global_raw')
HEAD_CRITERIA = ('norm', 'flap')
BIAS_MODES = {'off': (False,), 'on': (True,), 'both': (False, True)}
TARGET_TRUNK = PR.TOTAL_CAP - PR.NON_TRUNK      # 221,021,839: the VO-Depth cap minus the non-trunk parameters
FID_SALT = f'{P.SALT}-wpfid'                    # fidelity frames (train, disjoint from the stats frames)
MIN_KEEP_FRAC = 0.125                           # global allocation: at least m / 8 neurons kept per block
VITL_UNIFORM_KEEP = 2401                        # the worked example above (checked by the tests)
VITL_UNIFORM_TRUNK = 221_015_320
PLAN_FILE = 'plan.npz'
PROBE_FIELDS = PR.PROBE_FIELDS
# Second-order additions (ridge / Schur compensation and the OBS criterion; module docstring). None of them is a
# default: --criteria, --allocations and --bias-comp keep their historical defaults and meanings.
ALL_CRITERIA = CRITERIA + ('obs',)               # 'obs' needs the second moments of the fc2 inputs
COMP_TOKENS = ('off', 'on', 'both', 'ridge', 'ridge_u')
RIDGE_KINDS = ('ridge', 'ridge_u')               # centred (mean-preserving bias refit) / uncentred (bias unchanged)
RIDGE_SUFFIX = {'ridge': '+ridge', 'ridge_u': '+ridgeu'}
RIDGE_GRID = '1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1,inf'   # eps; lambda = eps * mean diag of the kept block; inf = no A
RIDGE_VAL_FRAC = 0.25                            # validation share of the STATS frames (whole family-group units)
RIDGE_SALT = f'{P.SALT}-wpridge'
OBS_DAMP = 1e-2                                  # delta = OBS_DAMP * mean diag Sigma (SparseGPT's 1 % convention)
OBS_COMPACT = 0.75                               # OBS: compact + exact refresh when <= 75 % of the units survive
MOMENT_DTYPES = {'float32': torch.float32, 'float64': torch.float64}
MOMENTS_FILE = 'mlp_moments.npz'
# plan options added after the first width runs (VOD-E010): a --resume of a run recorded before them compares as if
# they had been given at these defaults (which reproduce the historical behaviour exactly)
NEW_PLAN_DEFAULTS = dict(ridge_grid=RIDGE_GRID, ridge_val_frac=RIDGE_VAL_FRAC, ridge_val_salt=RIDGE_SALT,
                         obs_damp=OBS_DAMP, moment_dtype='float32', save_moments=False)


# --------------------------------------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------------------------------------
class Run(P.Run):
    """p1.Run with this module's name in command.txt (p1.Run writes '-m research_reset.vodepth.p1')."""

    def __init__(self, out: Path, argv: Sequence[str], config: dict, resume: bool = False):
        super().__init__(out, argv, config, resume)
        path = out / 'command.txt'
        text = path.read_text().rstrip('\n')
        head, sep, last = text.rpartition('\n')
        last = re.sub(r'(-m )research_reset\.vodepth\.p1(?=\s|$)', r'\1research_reset.vodepth.widthprune', last,
                      count=1)
        path.write_text(head + sep + last + '\n')


class ResumeRefused(ValueError):
    """A --resume that would mix records of two different plans. execute() writes that invocation's summary to
    summary.refused<t>.json, so the earlier summary.json (and its plan.npz record, which `probe` needs) survives."""


class _Redirect:
    """p1._fidelity_phase writes its rows through run.sink('per_image.csv', ...); this proxy sends them to another file
    of the same run. Everything else (log, write_progress, limits for p1.check_guards) is the run's own."""

    def __init__(self, run: P.Run, name: str):
        self._run, self._name = run, name

    def sink(self, name, fields):
        return self._run.sink(self._name, fields)

    def __getattr__(self, key):
        return getattr(self._run, key)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _atomic_npz(path: Path, arrays: Dict[str, np.ndarray], compress: bool = True) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        (np.savez_compressed if compress else np.savez)(f, **arrays)
    os.replace(tmp, path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=T.sha256_file(path))


# --------------------------------------------------------------------------------------------------------------------
# Shapes and parameter arithmetic
# --------------------------------------------------------------------------------------------------------------------
def dims(base) -> dict:
    """Shapes and per-unit parameter costs of a DINOv2 ViT (every block has the same shapes)."""
    blk = T._blocks(base)[0]
    fc1, fc2, qkv, proj = blk.mlp.fc1, blk.mlp.fc2, blk.attn.qkv, blk.attn.proj
    heads = int(blk.attn.num_heads)
    hd = qkv.out_features // (3 * heads)
    return dict(depth=len(T._blocks(base)), d=fc1.in_features, hidden=fc1.out_features, heads=heads, head_dim=hd,
                neuron=fc1.in_features + (1 if fc1.bias is not None else 0) + fc2.out_features,
                head=hd * 3 * (qkv.in_features + (1 if qkv.bias is not None else 0)) + hd * proj.out_features)


def arithmetic(full: int, dm: dict, eligible: Sequence[int], target: Optional[int] = TARGET_TRUNK,
               keep: Optional[int] = None, heads_keep: Optional[int] = None, multiple: int = 1,
               min_keep_frac: float = MIN_KEEP_FRAC, non_trunk: int = PR.NON_TRUNK, cap: int = PR.TOTAL_CAP,
               n_total: Optional[int] = None) -> dict:
    """Uniform keep count meeting the target trunk (or the explicit --keep), and the predicted counts (module
    docstring). Raises if no keep count >= 1 meets the target.
    n_total (VOD-E023 WL2; default None = n_block x the eligible blocks, unchanged): the exact number of MLP units the
    GLOBAL allocations prune over the eligible blocks (e.g. 40,680 over blocks 0..21 = the total W-ridge prunes over
    all 24 blocks); predicted_trunk = full - n_total (2d + 1) - head saving. A uniform allocation can only prune
    n_block x len(eligible): `uniform_consistent` says whether that equals n_total (callers refuse uniform otherwise)."""
    m, nh = dm['hidden'], dm['heads']
    explicit_total, want_total = n_total is not None, n_total
    hk = nh if heads_keep is None else int(heads_keep)
    if not 1 <= hk <= nh:
        raise ValueError(f'--heads-keep {hk} outside 1..{nh}')
    if not eligible:
        raise ValueError('no eligible block')
    head_saving = len(eligible) * (nh - hk) * dm['head']
    if keep is not None:
        k_u, source = int(keep), '--keep'
    else:
        need = full - int(target) - head_saving
        n_total = max(0, math.ceil(need / dm['neuron']))
        k_u, source = m - math.ceil(n_total / len(eligible)), 'target'
    if multiple > 1:
        k_u = (k_u // multiple) * multiple
    if not 1 <= k_u <= m:
        raise ValueError(f'uniform keep {k_u} outside 1..{m} (target {target}, keep {keep}, multiple {multiple})')
    n_block = m - k_u
    uniform_total = n_block * len(eligible)
    if not explicit_total:
        n_total = uniform_total
    else:
        n_total = int(want_total)
        cap_units = len(eligible) * (m - min(k_u, max(1, math.ceil(min_keep_frac * m))))
        if not 0 <= n_total <= cap_units:
            raise ValueError(f'n_total {n_total} outside 0..{cap_units} (eligible {len(eligible)} blocks, floor '
                             f'min_keep per block)')
    trunk = full - n_total * dm['neuron'] - head_saving
    vit_l = bool(dm['depth'] == 24 and dm['d'] == 1024)
    return dict(full_trunk=full, target_trunk=target, keep_source=source, keep_multiple=multiple,
                eligible_blocks=list(eligible), neuron_cost=dm['neuron'], head_cost=dm['head'], heads=nh,
                heads_keep=hk, head_saving=head_saving, hidden=m, uniform_keep=k_u, uniform_prune_per_block=n_block,
                n_pruned_total=n_total, predicted_trunk=trunk,
                meets_target=None if target is None else bool(trunk <= int(target)),
                min_keep_global=min(k_u, max(1, math.ceil(min_keep_frac * m))), non_trunk=non_trunk, cap=cap,
                total=trunk + non_trunk, meets_cap=bool(trunk + non_trunk <= cap),
                **(dict(n_total_source='n_total', uniform_total=uniform_total,
                        uniform_consistent=bool(uniform_total == n_total)) if explicit_total else {}),
                vit_l=dict(applies=vit_l, full_trunk=PR.VITL_TRUNK, uniform_keep=VITL_UNIFORM_KEEP,
                           uniform_trunk=VITL_UNIFORM_TRUNK,
                           match=(bool(full == PR.VITL_TRUNK and k_u == VITL_UNIFORM_KEEP and trunk == VITL_UNIFORM_TRUNK)
                                  if vit_l and keep is None and target == TARGET_TRUNK and hk == nh and multiple == 1
                                  and len(eligible) == 24 else None)))


# --------------------------------------------------------------------------------------------------------------------
# Statistics (train frames, RGB only)
# --------------------------------------------------------------------------------------------------------------------
def _gamma(ls, d: int, like: torch.Tensor) -> torch.Tensor:
    g = getattr(ls, 'gamma', None)
    return torch.ones(d, dtype=like.dtype, device=like.device) if g is None else g.detach()


def _np64(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float64).numpy()


@torch.no_grad()
def collect_neuron_stats(base, images: Iterable[torch.Tensor], heads: bool = False) -> Dict[str, np.ndarray]:
    """Per block and hidden neuron: E|a|, E[a], Var[a] over every token of every image on the untied model (fc2
    forward-pre-hooks, so a is exactly the fc2 input). With heads: per proj-input channel E[z], Var[z], and per head
    E||Wo_h z_h|| (plain and gamma1-weighted). float64 accumulation on the CPU; per-image moments merged exactly."""
    blocks = T._blocks(base)
    dm = dims(base)
    depth, m, d, nh, hd = dm['depth'], dm['hidden'], dm['d'], dm['heads'], dm['head_dim']
    acc = dict(n=np.zeros(depth, np.int64), mlp_abs=np.zeros((depth, m)), mlp_mean=np.zeros((depth, m)),
               mlp_m2=np.zeros((depth, m)))
    if heads:
        acc.update(n_proj=np.zeros(depth, np.int64), proj_mean=np.zeros((depth, d)), proj_m2=np.zeros((depth, d)),
                   head_norm=np.zeros((depth, nh)), head_norm_ls=np.zeros((depth, nh)))
    grams = {}
    if heads:
        for k, blk in enumerate(blocks):
            wo = blk.attn.proj.weight.detach().reshape(d, nh, hd)
            wl = wo * _gamma(blk.ls1, d, wo)[:, None, None]
            grams[k] = (torch.einsum('dhk,dhl->hkl', wo, wo), torch.einsum('dhk,dhl->hkl', wl, wl))

    def merge(nkey, mkey, m2key, k, x):
        nb = x.shape[0]
        mb = x.mean(0)
        m2b = ((x - mb) ** 2).sum(0)
        mb, m2b = _np64(mb), _np64(m2b)
        na = int(acc[nkey][k])
        tot = na + nb
        delta = mb - acc[mkey][k]
        acc[mkey][k] += delta * (nb / tot)
        acc[m2key][k] += m2b + delta ** 2 * (na * nb / tot)
        acc[nkey][k] = tot

    def mlp_hook(k):
        def fn(module, inputs):
            x = inputs[0].reshape(-1, inputs[0].shape[-1])
            acc['mlp_abs'][k] += _np64(x.abs().sum(0))
            merge('n', 'mlp_mean', 'mlp_m2', k, x)
        return fn

    def proj_hook(k):
        def fn(module, inputs):
            x = inputs[0].reshape(-1, inputs[0].shape[-1])
            merge('n_proj', 'proj_mean', 'proj_m2', k, x)
            zh = x.reshape(-1, nh, hd)
            for key, g in zip(('head_norm', 'head_norm_ls'), grams[k]):
                q = torch.einsum('nhk,hkl,nhl->nh', zh, g, zh)
                acc[key][k] += _np64(q.clamp_min(0).sqrt().sum(0))
        return fn

    handles = []
    for k, blk in enumerate(blocks):
        handles.append(blk.mlp.fc2.register_forward_pre_hook(mlp_hook(k)))
        if heads:
            handles.append(blk.attn.proj.register_forward_pre_hook(proj_hook(k)))
    n_images = 0
    try:
        for x in images:
            h = base.prepare_tokens_with_masks(x)
            for blk in blocks:
                h = blk(h)
            n_images += 1
    finally:
        for hd_ in handles:
            hd_.remove()
    if n_images == 0:
        raise ValueError('no statistics images')
    n = acc['n'].astype(np.float64)[:, None]
    out = dict(n_images=np.array(n_images), n_tokens=acc['n'], mlp_abs=acc['mlp_abs'] / n,
               mlp_mean=acc['mlp_mean'], mlp_var=acc['mlp_m2'] / n)
    if heads:
        npj = acc['n_proj'].astype(np.float64)[:, None]
        out.update(proj_mean=acc['proj_mean'], proj_var=acc['proj_m2'] / npj, head_norm=acc['head_norm'] / npj,
                   head_norm_ls=acc['head_norm_ls'] / npj)
    return out


def column_norms(base, which: str = 'fc2', fold_ls: bool = False) -> np.ndarray:
    """(depth, columns) float64: ||fc2.weight[:, j]|| (or proj's), gamma-weighted with fold_ls (ls2 for fc2, ls1 for
    proj)."""
    out = []
    for blk in T._blocks(base):
        lin, ls = (blk.mlp.fc2, blk.ls2) if which == 'fc2' else (blk.attn.proj, blk.ls1)
        w = lin.weight.detach().cpu().to(torch.float64)
        if fold_ls:
            w = w * _gamma(ls, w.shape[0], w).cpu().to(torch.float64)[:, None]
        out.append(w.norm(dim=0).numpy())
    return np.stack(out)


def mlp_scores(stats: Dict[str, np.ndarray], colnorm: np.ndarray, criterion: str) -> np.ndarray:
    if criterion == 'act':
        return stats['mlp_abs'].copy()
    if criterion == 'act_w':
        return stats['mlp_abs'] * colnorm
    if criterion == 'flap':
        return stats['mlp_var'] * colnorm ** 2
    raise ValueError(f'criterion {criterion!r} not in {CRITERIA}')


def head_scores(stats: Dict[str, np.ndarray], base, criterion: str, fold_ls: bool) -> np.ndarray:
    dm = dims(base)
    if 'head_norm' not in stats:
        raise ValueError('head scores need head statistics (collect_neuron_stats(heads=True))')
    if criterion == 'norm':
        return (stats['head_norm_ls'] if fold_ls else stats['head_norm']).copy()
    if criterion == 'flap':
        pc = column_norms(base, 'proj', fold_ls)
        return (stats['proj_var'] * pc ** 2).reshape(dm['depth'], dm['heads'], dm['head_dim']).sum(-1)
    raise ValueError(f'head criterion {criterion!r} not in {HEAD_CRITERIA}')


# --------------------------------------------------------------------------------------------------------------------
# Second moments, ridge (Schur) compensation and OBS selection (train stats frames, RGB only; CPU float64 algebra)
# --------------------------------------------------------------------------------------------------------------------
def parse_bias_comp(text: str) -> Tuple:
    """--bias-comp: 'off' | 'on' | 'both' (= off,on), or a comma list of off, on, both, ridge, ridge_u (order of first
    appearance, duplicates dropped). Returns make_plans' bias_modes: False (plain), True (+bc), 'ridge', 'ridge_u'.
    The three historical values give exactly the historical tuples (BIAS_MODES)."""
    out: list = []
    toks = [t.strip() for t in str(text).split(',') if t.strip()]
    if not toks:
        raise ValueError('--bias-comp is empty')
    for tok in toks:
        if tok not in COMP_TOKENS:
            raise ValueError(f'--bias-comp {tok!r} not in {COMP_TOKENS}')
        for v in BIAS_MODES.get(tok, (tok,)):
            if not any(type(v) is type(o) and v == o for o in out):
                out.append(v)
    return tuple(out)


def parse_grid(text: str) -> Tuple[float, ...]:
    """--ridge-grid: comma list of eps >= 0 (inf allowed), returned sorted ascending without duplicates."""
    try:
        vals = sorted({float(v) for v in str(text).split(',') if v.strip()})
    except ValueError:
        raise ValueError(f'--ridge-grid {text!r}: not a comma list of numbers') from None
    if not vals or any(math.isnan(v) or v < 0 for v in vals):
        raise ValueError(f'--ridge-grid {text!r}: needs values >= 0 (inf allowed)')
    return tuple(vals)


def check_second_order_args(args) -> None:
    """Review fix: a second-order knob given at a non-default value where it cannot act used to be accepted and silently
    ignored (e.g. --obs-damp without the obs criterion, --save-moments in a first-order run, --ridge-val-frac with a
    single-value grid), so a run could be recorded as if the knob had shaped it. Such a combination is refused (before
    anything is written). The defaults never trigger this, so default runs are unchanged."""
    d = NEW_PLAN_DEFAULTS
    criteria = [c for c in str(args.criteria).split(',') if c]
    modes = parse_bias_comp(args.bias_comp)
    ridge = any(m in RIDGE_KINDS for m in modes)
    obs = 'obs' in criteria
    grid = parse_grid(args.ridge_grid)
    bad = []
    if not ridge:
        if grid != parse_grid(d['ridge_grid']):
            bad.append('--ridge-grid')
        if float(args.ridge_val_frac) != d['ridge_val_frac']:
            bad.append('--ridge-val-frac')
        if str(args.ridge_val_salt) != d['ridge_val_salt']:
            bad.append('--ridge-val-salt')
        if bad:
            raise ValueError(f'{bad} act only with --bias-comp ridge or ridge_u')
    elif len(grid) == 1:
        bad = [k for k, v in (('--ridge-val-frac', float(args.ridge_val_frac) != d['ridge_val_frac']),
                              ('--ridge-val-salt', str(args.ridge_val_salt) != d['ridge_val_salt'])) if v]
        if bad:
            raise ValueError(f'{bad} act only with a --ridge-grid of more than one value (one eps is not validated)')
    if not obs and float(args.obs_damp) != d['obs_damp']:
        raise ValueError("--obs-damp acts only with the 'obs' criterion")
    if not (obs or ridge):
        bad = [k for k, v in (('--moment-dtype', args.moment_dtype != d['moment_dtype']),
                              ('--save-moments', bool(args.save_moments) != d['save_moments'])) if v]
        if bad:
            raise ValueError(f"{bad} act only with the 'obs' criterion or --bias-comp ridge / ridge_u")


def ridge_split(frames: Sequence[P.Frame], frac: float = RIDGE_VAL_FRAC, salt: str = RIDGE_SALT) -> List[int]:
    """Validation split of the statistics frames for the ridge lambda (1 = validation, 0 = fit), by whole (family,
    group) units: per family the groups are ordered by sha256('<salt>|<family>|<group>'), the families (sorted by name)
    are interleaved round robin, and groups move to validation in that order until it holds >= max(1, round(frac * n))
    frames; a group whose move would empty the fit split is skipped. Needs >= 2 groups."""
    if not 0 < frac < 1:
        raise ValueError(f'--ridge-val-frac {frac} outside (0, 1)')
    groups: Dict[Tuple[str, str], List[int]] = {}
    for i, f in enumerate(frames):
        groups.setdefault((str(f.dataset), str(f.group)), []).append(i)
    if len(groups) < 2:
        raise ValueError(f'ridge validation split: the {len(frames)} statistics frames form {len(groups)} (family, '
                         'group) unit(s); at least 2 are needed (or give --ridge-grid a single value)')
    fams = sorted({g[0] for g in groups})
    per = {fa: sorted((g for g in groups if g[0] == fa),
                      key=lambda g: _sha256_bytes(f'{salt}|{g[0]}|{g[1]}'.encode())) for fa in fams}
    order = [per[fa][r] for r in range(max(len(v) for v in per.values())) for fa in fams if r < len(per[fa])]
    n = len(frames)
    target = max(1, int(math.floor(frac * n + 0.5)))
    split, nv = [0] * n, 0
    for g in order:
        if nv >= target:
            break
        if n - nv - len(groups[g]) < 1:
            continue
        for i in groups[g]:
            split[i] = 1
        nv += len(groups[g])
    if nv == 0:
        raise ValueError('ridge validation split: no group can be held out without emptying the fit split')
    return split


@torch.no_grad()
def collect_mlp_moments(base, images: Iterable[torch.Tensor], blocks: Sequence[int],
                        split: Optional[Sequence[int]] = None, acc_dtype=torch.float32) -> dict:
    """Per listed block k and split s: token count n[s, k], mean mu[s, k] (float64) and centred scatter
    M2[s][k] = sum_t (a_t - mu)(a_t - mu)^T of the fc2 input a over every token (CLS included) of every image of that
    split, on the untied model (fc2 forward-pre-hooks, as collect_neuron_stats). Per image the centred Gram is formed on
    the model's device and merged exactly (Chan: M2 += G_b + n_a n_b / n delta delta^T, delta = mu_b - mu_a); M2 is
    held on the CPU in acc_dtype (float32: 4 m^2 bytes per block and split, 67 MB for m = 4096), the means and counts
    in float64 / int64. split[i] in 0..S-1 is image i's split (default: one split)."""
    allb = T._blocks(base)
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
            h = base.prepare_tokens_with_masks(x)
            for blk in allb[:blocks[-1] + 1]:
                h = blk(h)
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


def block_moments(mom: dict, k: int, which: str = 'full') -> Tuple[int, torch.Tensor, torch.Tensor]:
    """(N, mu, Sigma) of block k, float64 on the CPU, for split 'fit' (0), 'val' (1) or 'full' (every split merged
    exactly: N = sum N_s, mu = sum N_s mu_s / N, M2 = sum_s M2_s + sum_s N_s (mu_s - mu)(mu_s - mu)^T); Sigma = M2 / N,
    the population covariance, symmetrised. With a single split 'fit' is 'full'."""
    S = int(mom['splits'])
    if which == 'val' and S < 2:
        raise ValueError('block_moments: no validation split was collected')
    ids = {'fit': [0], 'val': [1], 'full': list(range(S))}[which]
    ns = [int(mom['n'][s, k]) for s in ids]
    N = sum(ns)
    if N == 0:
        raise ValueError(f'block_moments: no token for block {k} ({which})')
    mus = [torch.from_numpy(np.asarray(mom['mean'][s, k], np.float64)) for s in ids]
    mu = sum(ni * mi for ni, mi in zip(ns, mus)) / N
    M2 = torch.zeros(mu.shape[0], mu.shape[0], dtype=torch.float64)
    for s, ni, mi in zip(ids, ns, mus):
        M2 += mom['m2'][s][k]
        dd = mi - mu
        M2.addr_(dd, dd, alpha=float(ni))
    M2 /= N
    return N, mu, M2.add_(M2.T.contiguous()).mul_(0.5)


def _spd_solve(M: torch.Tensor, B: torch.Tensor) -> Tuple[torch.Tensor, str]:
    """M^-1 B for a symmetric PSD M (Cholesky; a pseudo-inverse from eigh if M is not positive definite)."""
    L, info = torch.linalg.cholesky_ex(M)
    if int(info) == 0:
        return torch.cholesky_solve(B, L), 'cholesky'
    w, V = torch.linalg.eigh(M)
    cut = float(w.abs().max()) * M.shape[0] * torch.finfo(M.dtype).eps
    inv = torch.where(w > cut, 1.0 / w.clamp_min(cut if cut > 0 else 1.0), torch.zeros_like(w))
    return V @ (inv[:, None] * (V.T @ B)), 'eigh-pinv'


def _kp(keep: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    keep = np.asarray(keep, bool)
    return torch.as_tensor(np.nonzero(keep)[0]), torch.as_tensor(np.nonzero(~keep)[0])


def ridge_solve(W: torch.Tensor, keep: np.ndarray, mu: torch.Tensor, cov: torch.Tensor, eps: float,
                center: bool = True) -> Tuple[torch.Tensor, float, str]:
    """A = W_P M_PK (M_KK + lam I)^-1 (d x |K|, float64) with M = Sigma (center) or Sigma + mu mu^T, lam = eps * mean
    diag(M_KK) (scale 1 if that is 0); eps = inf gives A = 0. Returns (A, lam, solver)."""
    K, Pi = _kp(keep)
    W = W.to(torch.float64)
    if math.isinf(eps) or len(Pi) == 0:
        return torch.zeros(W.shape[0], len(K), dtype=torch.float64), math.inf if math.isinf(eps) else 0.0, 'none'
    M = cov if center else cov + torch.outer(mu, mu)
    MK = M[K]
    MKK = MK[:, K]
    scale = float(MKK.diagonal().mean())
    lam = float(eps) * (scale if scale > 0 else 1.0)
    MKK.diagonal().add_(lam)
    At, solver = _spd_solve(MKK, MK[:, Pi] @ W[:, Pi].T)
    return At.T.contiguous(), lam, solver


def ridge_apply(W: torch.Tensor, b: Optional[torch.Tensor], keep: np.ndarray, mu: torch.Tensor, A: torch.Tensor,
                center: bool = True) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """fc2.weight' = W_K + A; fc2.bias' = b + W_P mu_P - A mu_K (center; the stats-frame mean output is preserved)
    or b (uncentred). float64."""
    K, Pi = _kp(keep)
    W = W.to(torch.float64)
    Wk = W[:, K] + A
    if not center:
        return Wk, None if b is None else b.to(torch.float64).clone()
    if b is None:
        raise ValueError('ridge (centred) compensation needs an fc2 bias')
    return Wk, b.to(torch.float64) + W[:, Pi] @ mu[Pi] - A @ mu[K]


def ridge_errors(W: torch.Tensor, keep: np.ndarray, As: Sequence[Optional[torch.Tensor]], c: torch.Tensor,
                 mu_e: torch.Tensor, cov_e: torch.Tensor, row_w: Optional[torch.Tensor] = None) -> List[float]:
    """For each A (None = 0): E over the evaluation statistics (mu_e, Sigma_e) of sum_i w_i e_i(t)^2 with
    e(t) = W_P (a_P - c_P) - A (a_K - c_K), the original-minus-pruned MLP output (before ls2): c = the means used by
    the compensated bias (centred ridge / +bc) or 0 (uncentred / plain). Closed form tr(diag(w) R (Sigma_e + o o^T)
    R^T), R = [W_P, -A], o = mu_e - c. A = None gives +bc (c = mu) or the uncompensated error (c = 0)."""
    K, Pi = _kp(keep)
    W = W.to(torch.float64)
    w = torch.ones(W.shape[0], dtype=torch.float64) if row_w is None else row_w.to(torch.float64)
    WP = W[:, Pi]
    o = mu_e - c
    CK = cov_e[K]
    base = float((w * ((WP @ cov_e[Pi][:, Pi]) * WP).sum(1)).sum())
    B = WP @ CK[:, Pi].T                    # W_P Sigma_PK  (d x |K|)
    oP = WP @ o[Pi]
    out = []
    for A in As:
        if A is None:
            out.append(base + float((w * oP ** 2).sum()))
            continue
        quad = (w * ((A @ CK[:, K]) * A).sum(1)).sum()
        cross = (w * (B * A).sum(1)).sum()
        out.append(float(base - 2 * cross + quad + (w * (oP - A @ o[K]) ** 2).sum()))
    return out


def schur_residual(W: torch.Tensor, keep: np.ndarray, H: torch.Tensor, row_w: Optional[torch.Tensor] = None) -> float:
    """tr(diag(w) W_P (H_PP - H_PK H_KK^-1 H_KP) W_P^T), the residual of the best refit of the kept columns
    (H = Sigma: ridge at lambda 0; H = Sigma + delta I: the OBS objective). float64."""
    K, Pi = _kp(keep)
    W = W.to(torch.float64)
    if row_w is not None:
        W = W * row_w.to(torch.float64).sqrt()[:, None]
    HK = H[K]
    S = H[Pi][:, Pi] - HK[:, Pi].T @ torch.linalg.solve(HK[:, K], HK[:, Pi])
    WP = W[:, Pi]
    return float(((WP @ S) * WP).sum())


def obs_path(W: torch.Tensor, cov: torch.Tensor, n_steps: int, damp: float = OBS_DAMP,
             row_w: Optional[torch.Tensor] = None,
             compact: float = OBS_COMPACT) -> Tuple[np.ndarray, np.ndarray, float]:
    """Greedy backward elimination of fc2 input columns (OBS / OBC for structured columns), n_steps removals.
    H = Sigma + delta I with delta = damp * mean diag(Sigma); V = W (rows times sqrt(w) if row_w); state on the
    surviving set K: Hinv = H_KK^-1 and the compensated weights V_K + V_P H_PK H_KK^-1. Each step removes
    j = argmin_j ||V[:, j]||^2 / Hinv_jj (ties: the lower unit index), then V <- V - V[:, j] Hinv_j: / Hinv_jj and
    Hinv <- Hinv - Hinv_:j Hinv_j: / Hinv_jj (rank-one downdates, in place). Whenever <= `compact` of the current
    columns survive, the arrays are compacted and the state is recomputed exactly from H (bounds the rounding drift).
    The increments add up to schur_residual(W, keep, H, row_w) of the removed set. Returns (order: global unit
    indices in removal order, increments, delta). Cost O(m^3 + n_steps (m^2 + d m)) float64."""
    W = W.to(torch.float64)
    m = cov.shape[0]
    if not 0 <= int(n_steps) <= m - 1:
        raise ValueError(f'obs_path: {n_steps} removals of {m} units (at least one must stay)')
    if row_w is not None:
        W = W * row_w.to(torch.float64).sqrt()[:, None]
    scale = float(cov.diagonal().mean())
    delta = float(damp) * (scale if scale > 0 else 1.0)
    H = cov.to(torch.float64).clone()
    H.diagonal().add_(delta)
    everyone = torch.arange(m)

    def refresh(sel: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        keep = torch.zeros(m, dtype=torch.bool)
        keep[sel] = True
        rem = everyone[~keep]
        Hs = H[sel]
        Hinv = torch.cholesky_inverse(torch.linalg.cholesky(Hs[:, sel]))
        Hinv = (Hinv + Hinv.T) / 2
        V = W[:, sel].clone()
        if len(rem):
            V += (W[:, rem] @ Hs[:, rem].T) @ Hinv
        return Hinv, V

    idx = everyone.clone()
    Hinv, V = refresh(idx)
    alive = torch.ones(m, dtype=torch.bool)
    order, incr = [], []
    for s in range(int(n_steps)):
        eps = (V * V).sum(0) / Hinv.diagonal()
        eps[~alive] = math.inf
        j = int(torch.argmin(eps))
        order.append(int(idx[j]))
        incr.append(float(eps[j]))
        c = Hinv[:, j].clone()
        p = float(c[j])
        if not p > 0:
            raise FloatingPointError(f'obs_path: non-positive pivot {p} at step {s} (damping {delta})')
        V.addr_(V[:, j].clone(), c, alpha=-1.0 / p)
        Hinv.addr_(c, c, alpha=-1.0 / p)
        alive[j] = False
        if s + 1 < n_steps and int(alive.sum()) <= compact * len(alive):
            idx = idx[alive]
            alive = torch.ones(len(idx), dtype=torch.bool)
            Hinv, V = refresh(idx)
    return np.asarray(order, np.int64), np.asarray(incr, np.float64), delta


def obs_path_joint(Ws: Sequence[torch.Tensor], covs: Sequence[torch.Tensor], n_steps: int, damp: float = OBS_DAMP,
                   row_ws: Optional[Sequence[Optional[torch.Tensor]]] = None,
                   compact: float = OBS_COMPACT) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Lockstep OBS for one aligned tied pair (VOD-E024 composed pair MLP; port of the ALG-2 design script
    hyb_pair.joint_obs): the applications u share one keep set K of fc2 input columns (the common hidden index after
    I3 alignment). Per application the state is obs_path's (H_u = Sigma_u + delta_u I, delta_u = damp * mean diag
    Sigma_u; V_u = W_u, rows times sqrt(w_u) if row_ws; Hinv_u = H_u,KK^-1), and each step removes
      j = argmin_j sum_u ||V_u[:, j]||^2 / Hinv_u[j, j]      (ties: the lower unit index; the sum runs a, b, ...)
    with every application's rank-one downdate, compaction and exact refresh as obs_path. With one application it is
    obs_path exactly; the increments add up to sum_u schur_residual(W_u, keep, H_u, w_u) of the removed set (the
    blocks' objectives are summed, so the joint greedy is the greedy of that sum). Returns (order, increments,
    deltas per application)."""
    if len(Ws) != len(covs) or not Ws:
        raise ValueError('obs_path_joint: one covariance per application, at least one application')
    m = covs[0].shape[0]
    if any(c.shape != (m, m) for c in covs) or any(W.shape[1] != m for W in Ws):
        raise ValueError('obs_path_joint: every application needs the same hidden width (aligned units)')
    if not 0 <= int(n_steps) <= m - 1:
        raise ValueError(f'obs_path_joint: {n_steps} removals of {m} units (at least one must stay)')
    row_ws = list(row_ws) if row_ws is not None else [None] * len(Ws)
    Vs0, Hs, deltas = [], [], []
    for W, cov, rw in zip(Ws, covs, row_ws):
        W = W.to(torch.float64)
        if rw is not None:
            W = W * rw.to(torch.float64).sqrt()[:, None]
        scale = float(cov.diagonal().mean())
        delta = float(damp) * (scale if scale > 0 else 1.0)
        H = cov.to(torch.float64).clone()
        H.diagonal().add_(delta)
        Vs0.append(W)
        Hs.append(H)
        deltas.append(delta)
    everyone = torch.arange(m)

    def refresh(sel: torch.Tensor) -> List[List[torch.Tensor]]:
        keep = torch.zeros(m, dtype=torch.bool)
        keep[sel] = True
        rem = everyone[~keep]
        st = []
        for W, H in zip(Vs0, Hs):
            Hsel = H[sel]
            Hinv = torch.cholesky_inverse(torch.linalg.cholesky(Hsel[:, sel]))
            Hinv = (Hinv + Hinv.T) / 2
            V = W[:, sel].clone()
            if len(rem):
                V += (W[:, rem] @ Hsel[:, rem].T) @ Hinv
            del Hsel
            st.append([Hinv, V])
        return st

    idx = everyone.clone()
    st = refresh(idx)
    alive = torch.ones(m, dtype=torch.bool)
    order, incr = [], []
    for s in range(int(n_steps)):
        sc = None
        for Hinv, V in st:
            t = (V * V).sum(0) / Hinv.diagonal()
            sc = t if sc is None else sc + t
        sc[~alive] = math.inf
        j = int(torch.argmin(sc))
        order.append(int(idx[j]))
        incr.append(float(sc[j]))
        for state in st:
            Hinv, V = state
            c = Hinv[:, j].clone()
            p = float(c[j])
            if not p > 0:
                raise FloatingPointError(f'obs_path_joint: non-positive pivot {p} at step {s}')
            V.addr_(V[:, j].clone(), c, alpha=-1.0 / p)
            Hinv.addr_(c, c, alpha=-1.0 / p)
        alive[j] = False
        if s + 1 < n_steps and int(alive.sum()) <= compact * len(alive):
            idx = idx[alive]
            alive = torch.ones(len(idx), dtype=torch.bool)
            del st
            st = refresh(idx)
    return np.asarray(order, np.int64), np.asarray(incr, np.float64), deltas


def keep_from_path(order: np.ndarray, m: int, kappa: int) -> np.ndarray:
    """Boolean keep mask over m units: every unit but the first m - kappa removals of an OBS path."""
    n = int(m) - int(kappa)
    if not 0 <= n <= len(order):
        raise ValueError(f'keep_from_path: kappa {kappa} needs {n} removals, the path has {len(order)}')
    keep = np.ones(int(m), bool)
    keep[np.asarray(order[:n], np.int64)] = False
    return keep


def ridge_targets_pair(Ws: Sequence[torch.Tensor], bs: Sequence[Optional[torch.Tensor]], keep: np.ndarray,
                       moments: Sequence[Tuple[torch.Tensor, torch.Tensor]], eps: Optional[float] = None,
                       grid: Optional[Sequence[float]] = None,
                       fit: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
                       val: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None, center: bool = True,
                       row_ws: Optional[Sequence[Optional[torch.Tensor]]] = None) -> List[dict]:
    """The ridge / Schur fc2 targets of a common keep set K for each application u of a tied pair (VOD-E024 composed
    pair MLP): ridge_solve + ridge_apply per application on its own (mu_u, Sigma_u) (`moments`, full statistics),
      What_u = W_u[:, K] + A_u,  A_u = W_u,P Sigma_u,PK (Sigma_u,KK + lam_u I)^-1,  lam_u = eps_u mean diag Sigma_u,KK,
      bhat_u = b_u + W_u,P mu_u,P - A_u mu_u,K   (center; uncentred: b_u and C-moments, as +ridgeu).
    eps_u: `eps` (fixed), or chosen from `grid` exactly as compensate_ridge chooses per block: A on the fit moments,
    error on the val moments (ridge_errors with the fit means in the bias, rows weighted by row_ws), lowest wins
    (pick_eps: ties to the larger eps), then refitted on the full moments. Returns per application dict(W (d x |K|),
    b, A, eps, lam, solver, val (rows of the grid choice, [] for a fixed eps)), float64."""
    if (eps is None) == (grid is None):
        raise ValueError('ridge_targets_pair: give exactly one of eps (fixed) or grid (validated)')
    if grid is not None and len(grid) > 1 and (fit is None or val is None):
        raise ValueError('ridge_targets_pair: a grid needs the fit and val moments of every application')
    row_ws = list(row_ws) if row_ws is not None else [None] * len(Ws)
    out = []
    for i, (W, b, (mu, cov)) in enumerate(zip(Ws, bs, moments)):
        W = W.to(torch.float64)
        mu, cov = mu.to(torch.float64), cov.to(torch.float64)
        rows: List[dict] = []
        if eps is not None:
            e = float(eps)
        elif len(grid) == 1:
            e = float(grid[0])
        else:
            muf, covf = (t.to(torch.float64) for t in fit[i])
            muv, covv = (t.to(torch.float64) for t in val[i])
            cf = muf if center else torch.zeros_like(muf)
            fits = [ridge_solve(W, keep, muf, covf, g, center) for g in grid]
            ref, *errs = ridge_errors(W, keep, [None] + [f[0] for f in fits], cf, muv, covv, row_ws[i])
            pick = pick_eps(errs)
            for j, (g, (_, lam, solver), v) in enumerate(zip(grid, fits, errs)):
                rows.append(dict(application=i, eps=g, lam_fit=lam, solver=solver, val_err=v, val_ref=ref,
                                 chosen=int(j == pick)))
            e = float(grid[pick])
        A, lam, solver = ridge_solve(W, keep, mu, cov, e, center)
        Wk, bk = ridge_apply(W, b, keep, mu, A, center)
        out.append(dict(W=Wk, b=bk, A=A, eps=e, lam=lam, solver=solver, val=rows))
    return out


def obs_uniform_mask(paths: Dict[int, Tuple[np.ndarray, np.ndarray]], depth: int, m: int, n_block: int) -> np.ndarray:
    """keep mask: the first n_block removals of every block's OBS path."""
    mask = np.ones((depth, m), bool)
    for k, (order, _) in paths.items():
        if len(order) < n_block:
            raise ValueError(f'obs: block {k} path has {len(order)} < {n_block} removals')
        mask[k, order[:n_block]] = False
    return mask


def obs_global_mask(paths: Dict[int, Tuple[np.ndarray, np.ndarray]], depth: int, m: int, n_total: int,
                    norm: Optional[Dict[int, float]] = None) -> np.ndarray:
    """keep mask of the joint greedy over blocks: the blocks' objectives are independent, so it is the merge of the
    per-block greedy paths by the next increment (divided by norm[k] if given; ties: lower block). The paths end at the
    per-block floor (m - min_keep removals). Raises if n_total cannot be met."""
    import heapq
    mask = np.ones((depth, m), bool)
    ptr = {k: 0 for k in paths}
    scale = {k: (norm[k] if norm and norm[k] > 0 else 1.0) for k in paths}
    heap = [(paths[k][1][0] / scale[k], k) for k in sorted(paths) if len(paths[k][0])]
    heapq.heapify(heap)
    left = int(n_total)
    while left > 0 and heap:
        _, k = heapq.heappop(heap)
        order, inc = paths[k]
        mask[k, order[ptr[k]]] = False
        ptr[k] += 1
        left -= 1
        if ptr[k] < len(order):
            heapq.heappush(heap, (inc[ptr[k]] / scale[k], k))
    if left > 0:
        raise ValueError(f'global allocation (obs): {left} neurons left unpruned (paths end at the floor)')
    return mask


def _row_weights(blk, fold_ls: bool) -> Optional[torch.Tensor]:
    """gamma2^2 (LayerScale ls2) as float64 row weights with --fold-ls, else None (unweighted)."""
    if not fold_ls:
        return None
    w = blk.mlp.fc2.weight
    return _gamma(blk.ls2, w.shape[0], w).detach().cpu().to(torch.float64) ** 2


def obs_paths(base, mom: dict, eligible: Sequence[int], n_steps: int, damp: float = OBS_DAMP, fold_ls: bool = False,
              guard=None, log=None) -> Tuple[Dict[int, Tuple[np.ndarray, np.ndarray]], np.ndarray, Dict[int, float],
                                             List[dict]]:
    """The OBS path of every eligible block on the full statistics. Returns the paths, a (depth, m) score array (the
    increment at which a unit was removed; inf = not removed within the path), the blocks' output fluctuation energy
    tr(diag(w) W Sigma W^T) (the 'global' currency) and per-block records."""
    blocks = T._blocks(base)
    dm = dims(base)
    paths, energy, rows = {}, {}, []
    score = np.full((dm['depth'], dm['hidden']), np.inf)
    for k in eligible:
        t0 = time.time()
        blk = blocks[k]
        W = blk.mlp.fc2.weight.detach().cpu().to(torch.float64)
        rw = _row_weights(blk, fold_ls)
        N, mu, cov = block_moments(mom, k, 'full')
        order, inc, delta = obs_path(W, cov, n_steps, damp, rw)
        Wr = W if rw is None else W * rw.sqrt()[:, None]
        energy[k] = float(((Wr @ cov) * Wr).sum())
        paths[k] = (order, inc)
        score[k, order] = inc
        rows.append(dict(block=k, tokens=N, delta=delta, steps=len(order), energy=energy[k],
                         residual=float(inc.sum()),
                         residual_rel=float(inc.sum() / energy[k]) if energy[k] > 0 else None,
                         seconds=time.time() - t0))
        del cov
        if log:
            log(f'obs block {k}: {len(order)} removals, damped residual {inc.sum():.4g} '
                f'({time.time() - t0:.1f}s)')
        if guard:
            guard()
    return paths, score, energy, rows


def pick_eps(errs: Sequence[float]) -> int:
    """Index of the lowest validation error over the ascending eps grid; ties (within 1e-12 relative, absolute for a
    closed form that rounds to a tiny negative value) go to the larger eps (more shrinkage)."""
    best = min(errs)
    return max(i for i, v in enumerate(errs) if v <= best + 1e-12 * abs(best))


def compensate_ridge(base, plan: 'Plan', mom: dict, grid: Sequence[float], fold_ls: bool = False, guard=None,
                     log=None) -> None:
    """Fill plan.ridge ({block: (fc2.weight' (d, |K|), fc2.bias' (d,) or None)} in the fc2 dtype), plan.ridge_info
    (per block and eps records) and plan.comp_digest. Per pruned block: eps chosen on the fit/val split of the stats
    frames when the grid has more than one value (the validation error with the fit means in the bias; lowest wins,
    ties: larger eps), then A refitted on all stats frames with that eps (module docstring)."""
    center = plan.comp == 'ridge'
    blocks = T._blocks(base)
    comp, info = {}, []
    select = len(grid) > 1
    for k in range(plan.mlp_keep.shape[0]):
        keep = plan.mlp_keep[k]
        if keep.all():
            continue
        t0 = time.time()
        blk = blocks[k]
        fc2 = blk.mlp.fc2
        W = fc2.weight.detach().cpu().to(torch.float64)
        b = None if fc2.bias is None else fc2.bias.detach().cpu().to(torch.float64)
        rw = _row_weights(blk, fold_ls)
        rec = dict(plan=plan.name, block=k, kept=int(keep.sum()), pruned=int((~keep).sum()), center=center)
        val_rows = []
        if select:
            _, muf, covf = block_moments(mom, k, 'fit')
            _, muv, covv = block_moments(mom, k, 'val')
            cf = muf if center else torch.zeros_like(muf)
            fits = [ridge_solve(W, keep, muf, covf, e, center) for e in grid]
            ref, *errs = ridge_errors(W, keep, [None] + [f[0] for f in fits], cf, muv, covv, rw)
            for e, (_, lam, solver), v in zip(grid, fits, errs):
                val_rows.append(dict(plan=plan.name, block=k, eps=e, lam_fit=lam, solver=solver, val_err=v,
                                     val_ref=ref, val_rel=v / ref if ref > 0 else None))
            del covf, covv, fits
            pick = pick_eps(errs)
            best = errs[pick]
            eps = grid[pick]
            for i, r in enumerate(val_rows):
                r['chosen'] = int(i == pick)
            rec.update(eps=eps, val_err=best, val_ref=ref, val_rel=best / ref if ref > 0 else None,
                       at_edge=bool(len(grid) > 1 and pick in (0, len(grid) - 1)))
        else:
            eps = grid[0]
            rec.update(eps=eps, val_err=None, val_ref=None, val_rel=None, at_edge=None)
        N, mu, cov = block_moments(mom, k, 'full')
        A, lam, solver = ridge_solve(W, keep, mu, cov, eps, center)
        c = mu if center else torch.zeros_like(mu)
        ins, ins_ref = ridge_errors(W, keep, [A, None], c, mu, cov, rw)
        Wk, bk = ridge_apply(W, b, keep, mu, A, center)
        dt = fc2.weight.dtype
        comp[k] = (Wk.to(dt).numpy(), None if bk is None else bk.to(dt).numpy())
        rec.update(lam=lam, solver=solver, tokens=N, insample_err=ins, insample_ref=ins_ref,
                   insample_rel=ins / ins_ref if ins_ref > 0 else None, seconds=time.time() - t0, val=val_rows)
        info.append(rec)
        del cov, A
        if log:
            log(f'{plan.name} block {k}: eps {eps:g} (lambda {lam:.3g}), held-out rel {rec["val_rel"]}, in-sample '
                f'rel {rec["insample_rel"]} ({time.time() - t0:.1f}s)')
        if guard:
            guard()
    plan.ridge, plan.ridge_info = comp, info
    plan.comp_digest = comp_digest(comp)


def comp_digest(comp: Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]]) -> str:
    """sha256 over the compensated fc2 arrays (block order; dtype, shape and bytes)."""
    h = hashlib.sha256()
    for k in sorted(comp):
        w, b = comp[k]
        for name, a in (('w', w), ('b', b)):
            if a is None:
                h.update(f'{k}|{name}|none|'.encode())
                continue
            a = np.ascontiguousarray(a)
            h.update(f'{k}|{name}|{a.dtype.str}|{a.shape}|'.encode())
            h.update(a.tobytes())
    return h.hexdigest()


def save_comp(path: Path, comp: Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]]) -> dict:
    arrays = {}
    for k, (w, b) in comp.items():
        arrays[f'w{k}'] = w
        if b is not None:
            arrays[f'b{k}'] = b
    return _atomic_npz(path, arrays, compress=False)


def load_comp(path: Path) -> Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]]:
    with np.load(path, allow_pickle=False) as z:
        ks = sorted(int(n[1:]) for n in z.files if n.startswith('w'))
        return {k: (z[f'w{k}'].copy(), z[f'b{k}'].copy() if f'b{k}' in z.files else None) for k in ks}


def save_moments(path: Path, mom: dict) -> dict:
    arrays = dict(blocks=np.asarray(mom['blocks'], np.int64), n=mom['n'], mean=mom['mean'],
                  n_images=np.array(mom['n_images']), splits=np.array(mom['splits']))
    for s, per in enumerate(mom['m2']):
        for k, t in per.items():
            arrays[f'm2_{s}_{k}'] = t.numpy()
    return _atomic_npz(path, arrays, compress=False)


def load_moments(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        blocks = [int(v) for v in z['blocks']]
        S = int(z['splits'])
        m2 = [{k: torch.from_numpy(z[f'm2_{s}_{k}'].copy()) for k in blocks} for s in range(S)]
        dt = str(m2[0][blocks[0]].dtype).replace('torch.', '')
        return dict(blocks=blocks, n=z['n'].copy(), mean=z['mean'].copy(), m2=m2, n_images=int(z['n_images']),
                    splits=S, dtype=dt)


# --------------------------------------------------------------------------------------------------------------------
# Allocation
# --------------------------------------------------------------------------------------------------------------------
def uniform_mask(score: np.ndarray, eligible: Sequence[int], n_block: int) -> np.ndarray:
    """keep mask (depth, m): in each eligible block the n_block smallest scores are pruned (ties: lower index first)."""
    depth, m = score.shape
    mask = np.ones((depth, m), bool)
    for b in eligible:
        order = np.lexsort((np.arange(m), score[b]))
        mask[b, order[:n_block]] = False
    return mask


def standardise(score: np.ndarray) -> np.ndarray:
    mu = score.mean(1, keepdims=True)
    sd = score.std(1, keepdims=True)
    return np.where(sd > 0, (score - mu) / np.where(sd > 0, sd, 1.0), 0.0)


def global_mask(score: np.ndarray, eligible: Sequence[int], n_total: int, min_keep: int,
                standardised: bool = True) -> np.ndarray:
    """keep mask (depth, m): the n_total lowest (z or raw) scores over all eligible blocks pruned, ranked by (score,
    block, index), at most m - min_keep per block. Raises if n_total cannot be met."""
    depth, m = score.shape
    z = standardise(score) if standardised else score
    el = np.asarray(sorted(set(int(b) for b in eligible)), np.int64)
    blk = np.repeat(el, m)
    idx = np.tile(np.arange(m), len(el))
    val = z[el].ravel()
    order = np.lexsort((idx, blk, val))
    cap = m - min_keep
    cnt = np.zeros(depth, np.int64)
    mask = np.ones((depth, m), bool)
    left = int(n_total)
    for o in order:
        if left <= 0:
            break
        b = blk[o]
        if cnt[b] >= cap:
            continue
        mask[b, idx[o]] = False
        cnt[b] += 1
        left -= 1
    if left > 0:
        raise ValueError(f'global allocation: {left} neurons left unpruned (min_keep {min_keep})')
    return mask


def head_mask(hscore: np.ndarray, eligible: Sequence[int], heads_keep: int) -> np.ndarray:
    depth, nh = hscore.shape
    mask = np.ones((depth, nh), bool)
    for b in eligible:
        order = np.lexsort((np.arange(nh), hscore[b]))
        mask[b, order[:nh - heads_keep]] = False
    return mask


@dataclass
class Plan:
    name: str
    criterion: str
    allocation: str
    bias_comp: bool                 # mean compensation of the biases (+bc; ridge plans: the proj of pruned heads)
    mlp_keep: np.ndarray            # (depth, m) bool, True = kept
    head_keep: np.ndarray           # (depth, H) bool
    comp: str = ''                  # '' (plain or +bc, as bias_comp says) | 'ridge' | 'ridge_u'
    comp_digest: str = ''           # ridge plans: comp_digest() of the compensated fc2 arrays
    ridge: Optional[dict] = None    # ridge plans: {block: (fc2.weight', fc2.bias')} in memory, or None (see ridge_ref)
    ridge_ref: Optional[dict] = None    # ridge plans: {path, sha256} of the scratch file holding them (lazy load)
    ridge_info: Optional[list] = None   # ridge plans built here: per-block records (lambda, errors)

    def digest(self) -> str:
        meta = [self.name, self.criterion, self.allocation, self.bias_comp]
        if self.comp:               # plain / +bc plans hash exactly as before the ridge option existed
            meta += [self.comp, self.comp_digest]
        return _sha256_bytes(np.packbits(self.mlp_keep, axis=-1).tobytes() + self.head_keep.tobytes()
                             + json.dumps(meta).encode())

    def spec(self) -> T.TieSpec:
        depth = self.mlp_keep.shape[0]
        return T.TieSpec(self.name, tuple(range(depth)), (), T.default_taps(depth))


def plan_name(criterion: str, allocation: str, bias_comp: bool, heads_keep: int, heads: int, comp: str = '') -> str:
    """'W<criterion>-<allocation>[+bc|+ridge|+ridgeu][-h<H'>]'; W names collide with no tying.variant name."""
    return (f'W{criterion}-{allocation}' + (RIDGE_SUFFIX[comp] if comp else ('+bc' if bias_comp else ''))
            + (f'-h{heads_keep}' if heads_keep < heads else ''))


def make_plans(base, stats: Dict[str, np.ndarray], arith: dict, criteria: Sequence[str] = CRITERIA,
               allocations: Sequence[str] = ('uniform', 'global'), bias_modes: Sequence = (False, True),
               head_criterion: str = 'norm', fold_ls: bool = False, moments: Optional[dict] = None,
               ridge_grid: Sequence[float] = parse_grid(RIDGE_GRID), obs_damp: float = OBS_DAMP,
               info: Optional[dict] = None, comp_sink=None, guard=None,
               log=None) -> Tuple[List[Plan], Dict[str, np.ndarray]]:
    """Plans for every criterion x allocation x bias mode. bias_modes: False (plain), True (+bc), 'ridge', 'ridge_u';
    criterion 'obs' and the ridge modes need `moments` (collect_mlp_moments over the eligible blocks; a fit/val split
    when ridge_grid has more than one value). Ridge plans are compensated here (compensate_ridge); comp_sink(plan), if
    given, is called right after each (e.g. to move the arrays to a file). `info` (a dict), if given, receives the
    OBS block records ('obs') and the ridge records ('ridge')."""
    dm = dims(base)
    eligible = arith['eligible_blocks']
    colnorm = column_norms(base, 'fc2', fold_ls)
    hk = arith['heads_keep']
    if hk < dm['heads']:
        hmask = head_mask(head_scores(stats, base, head_criterion, fold_ls), eligible, hk)
    else:
        hmask = np.ones((dm['depth'], dm['heads']), bool)
    if moments is None and ('obs' in criteria or any(not isinstance(b, bool) for b in bias_modes)):
        raise ValueError('criterion obs and the ridge compensations need the second moments (collect_mlp_moments)')
    for bm in bias_modes:
        if not isinstance(bm, bool) and bm not in RIDGE_KINDS:
            raise ValueError(f'bias mode {bm!r} not in (False, True, {RIDGE_KINDS})')
    plans, scores = [], {}
    for c in criteria:
        if c == 'obs':
            n_steps = 0
            for a in allocations:
                n_steps = max(n_steps, arith['uniform_prune_per_block'] if a == 'uniform'
                              else dm['hidden'] - arith['min_keep_global'])
            paths, s, energy, orows = obs_paths(base, moments, eligible, n_steps, obs_damp, fold_ls, guard, log)
            if info is not None:
                info['obs'] = orows
        else:
            s = mlp_scores(stats, colnorm, c)
        scores[c] = s
        for a in allocations:
            if a not in ALLOCATIONS:
                raise ValueError(f'allocation {a!r} not in {ALLOCATIONS}')
            if c == 'obs':
                cap = dm['hidden'] - arith['min_keep_global']
                mask = (obs_uniform_mask(paths, dm['depth'], dm['hidden'], arith['uniform_prune_per_block'])
                        if a == 'uniform' else
                        obs_global_mask({k: (o[:cap], i[:cap]) for k, (o, i) in paths.items()}, dm['depth'],
                                        dm['hidden'], arith['n_pruned_total'], energy if a == 'global' else None))
            elif a == 'uniform':
                mask = uniform_mask(s, eligible, arith['uniform_prune_per_block'])
            else:
                mask = global_mask(s, eligible, arith['n_pruned_total'], arith['min_keep_global'], a == 'global')
            for bc in bias_modes:
                if isinstance(bc, bool):
                    plans.append(Plan(plan_name(c, a, bc, hk, dm['heads']), c, a, bool(bc), mask, hmask))
                else:       # ridge: the proj of pruned heads gets +bc (centred) or nothing (uncentred)
                    plans.append(Plan(plan_name(c, a, False, hk, dm['heads'], bc), c, a, bc == 'ridge', mask, hmask,
                                      comp=bc))
    rrows = []
    for p in plans:
        if p.comp:
            compensate_ridge(base, p, moments, ridge_grid, fold_ls, guard, log)
            rrows += p.ridge_info
            if comp_sink is not None:
                comp_sink(p)
    if info is not None and rrows:
        info['ridge'] = rrows
    return plans, scores


def predicted_trunk(full: int, dm: dict, plan: Plan) -> int:
    return int(full - (~plan.mlp_keep).sum() * dm['neuron'] - (~plan.head_keep).sum() * dm['head'])


# --------------------------------------------------------------------------------------------------------------------
# Building the pruned trunk
# --------------------------------------------------------------------------------------------------------------------
class PrunedAttention(nn.Module):
    """The vendored DINOv2 Attention restricted to a subset of heads: same head size, and F.scaled_dot_product_attention
    with its default scale 1/sqrt(head_dim), as the original forward uses."""

    def __init__(self, qkv: nn.Linear, proj: nn.Linear, num_heads: int, head_dim: int):
        super().__init__()
        self.qkv, self.proj = qkv, proj
        self.num_heads, self.head_dim = int(num_heads), int(head_dim)
        self.scale = self.head_dim ** -0.5

    def forward(self, x, attn_bias=None):
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        x = x.permute(0, 2, 1, 3).reshape(B, N, self.num_heads * self.head_dim)
        return self.proj(x)


def _new_linear(weight: torch.Tensor, bias: Optional[torch.Tensor]) -> nn.Linear:
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, device='meta', dtype=weight.dtype)
    lin.weight = nn.Parameter(weight.detach().clone().contiguous(), requires_grad=False)
    if bias is not None:
        lin.bias = nn.Parameter(bias.detach().clone().contiguous(), requires_grad=False)
    return lin


def compensated_bias(weight: torch.Tensor, bias: Optional[torch.Tensor], pruned: np.ndarray,
                     mean: Optional[np.ndarray]) -> torch.Tensor:
    """bias + weight[:, pruned] @ mean[pruned], in float64 on the CPU, cast back to the bias dtype and device."""
    if bias is None:
        raise ValueError('bias compensation needs a bias')
    if len(pruned) == 0:
        return bias.detach().clone()
    if mean is None:
        raise ValueError('bias compensation needs the input means of the pruned columns')
    w = weight.detach()[:, torch.as_tensor(pruned, device=weight.device)].cpu().to(torch.float64)
    delta = w @ torch.as_tensor(np.asarray(mean)[pruned], dtype=torch.float64)
    return (bias.detach().cpu().to(torch.float64) + delta).to(bias.dtype).to(bias.device)


def pruned_mlp(mlp: nn.Module, keep: np.ndarray, mean: Optional[np.ndarray], bias_comp: bool,
               comp: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None) -> nn.Module:
    """fc1 rows and fc2 columns of the kept neurons; fc2.bias + the +bc term with bias_comp; with `comp` (a ridge
    plan's (fc2.weight', fc2.bias') for this block) fc2 is exactly those arrays (bias_comp is then not used here)."""
    idx = np.nonzero(keep)[0]
    if len(idx) == 0:
        raise ValueError('an MLP needs at least one kept neuron')
    t = torch.as_tensor(idx, device=mlp.fc1.weight.device)
    fc1 = _new_linear(mlp.fc1.weight[t], None if mlp.fc1.bias is None else mlp.fc1.bias[t])
    w2 = mlp.fc2.weight
    if comp is not None:
        cw, cb = comp
        if tuple(cw.shape) != (w2.shape[0], len(idx)) or (cb is None) != (mlp.fc2.bias is None):
            raise ValueError(f'ridge fc2 arrays {tuple(cw.shape)} / bias {cb is not None} do not fit the plan '
                             f'({w2.shape[0]}, {len(idx)}) / bias {mlp.fc2.bias is not None}')
        like = dict(device=w2.device, dtype=w2.dtype)
        fc2 = _new_linear(torch.as_tensor(cw).to(**like), None if cb is None else torch.as_tensor(cb).to(**like))
        return copy.deepcopy(mlp, {id(mlp.fc1): fc1, id(mlp.fc2): fc2})
    b2 = mlp.fc2.bias
    if bias_comp:
        b2 = compensated_bias(mlp.fc2.weight, b2, np.nonzero(~keep)[0], mean)
    fc2 = _new_linear(mlp.fc2.weight[:, t], b2)
    return copy.deepcopy(mlp, {id(mlp.fc1): fc1, id(mlp.fc2): fc2})


def pruned_attention(attn: nn.Module, keep: np.ndarray, proj_mean: Optional[np.ndarray],
                     bias_comp: bool) -> PrunedAttention:
    nh = int(attn.num_heads)
    hd = attn.qkv.out_features // (3 * nh)
    heads = np.nonzero(keep)[0]
    if len(heads) == 0:
        raise ValueError('an attention needs at least one kept head')
    rows = np.concatenate([s * nh * hd + h * hd + np.arange(hd) for s in range(3) for h in heads])
    cols = np.concatenate([h * hd + np.arange(hd) for h in heads])
    pruned_cols = np.setdiff1d(np.arange(nh * hd), cols)
    r = torch.as_tensor(rows, device=attn.qkv.weight.device)
    c = torch.as_tensor(cols, device=attn.qkv.weight.device)
    qkv = _new_linear(attn.qkv.weight[r], None if attn.qkv.bias is None else attn.qkv.bias[r])
    pb = attn.proj.bias
    if bias_comp:
        pb = compensated_bias(attn.proj.weight, pb, pruned_cols, proj_mean)
    proj = _new_linear(attn.proj.weight[:, c], pb)
    return PrunedAttention(qkv, proj, len(heads), hd)


def pruned_block(block: nn.Module, mlp_keep: np.ndarray, head_keep: np.ndarray, mlp_mean: Optional[np.ndarray],
                 proj_mean: Optional[np.ndarray], bias_comp: bool,
                 comp: Optional[Tuple[np.ndarray, Optional[np.ndarray]]] = None) -> nn.Module:
    """A copy of `block` (its own forward code) whose MLP (and attention, if a head is pruned) is sliced; norms and
    LayerScale are the original modules (shared, so tying.unique_params counts them once). comp: a ridge plan's fc2
    arrays for this block (pruned_mlp)."""
    memo = {}
    for name in ('norm1', 'norm2', 'ls1', 'ls2', 'drop_path1', 'drop_path2'):
        mod = getattr(block, name, None)
        if mod is not None:
            memo[id(mod)] = mod
    memo[id(block.attn)] = (block.attn if head_keep.all()
                            else pruned_attention(block.attn, head_keep, proj_mean, bias_comp))
    memo[id(block.mlp)] = pruned_mlp(block.mlp, mlp_keep, mlp_mean, bias_comp, comp)
    return copy.deepcopy(block, memo)


def plan_comp(plan: Plan) -> Optional[Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]]]:
    """A ridge plan's compensated fc2 arrays: in memory, or loaded from plan.ridge_ref (file sha256 and the content
    digest recorded in the plan both checked). None for plain / +bc plans."""
    if not plan.comp:
        return None
    if plan.ridge is not None:
        comp = plan.ridge
    else:
        ref = plan.ridge_ref or {}
        path = Path(ref['path']) if ref.get('path') else None
        if path is None:
            raise ValueError(f'{plan.name}: ridge plan without its compensated fc2 weights (no file recorded)')
        if not path.exists():
            raise FileNotFoundError(f'{plan.name}: compensated fc2 weights {path} are missing (scratch cleaned?); '
                                    '`widthprune plan --resume` on the plan run rebuilds them if the recomputed plan '
                                    'equals plan.npz')
        if ref.get('sha256') and T.sha256_file(path) != ref['sha256']:
            raise ValueError(f'{path}: sha256 differs from the plan run record')
        comp = load_comp(path)
    if comp_digest(comp) != plan.comp_digest:
        raise ValueError(f'{plan.name}: compensated fc2 arrays do not match the plan digest')
    return comp


def build_trunk(base, plan: Plan, means: Dict[str, Optional[np.ndarray]], force_copy: bool = False) -> T.Trunk:
    """tying.Trunk of the pruned model: blocks with nothing pruned are the base's own modules (force_copy slices them
    anyway); taps 6, 12, 18, 24 (tying.default_taps), so p1.compare / p1.extract_features read them exactly as p1.
    Ridge plans take their compensated fc2 arrays from plan_comp."""
    blocks = T._blocks(base)
    if plan.mlp_keep.shape[0] != len(blocks):
        raise ValueError(f'{plan.name}: plan depth {plan.mlp_keep.shape[0]} != model depth {len(blocks)}')
    comp = plan_comp(plan)
    apps = []
    for k, blk in enumerate(blocks):
        if force_copy or not plan.mlp_keep[k].all() or not plan.head_keep[k].all():
            ck = None
            if comp is not None and not plan.mlp_keep[k].all():
                if k not in comp:
                    raise ValueError(f'{plan.name}: no compensated fc2 arrays for block {k}')
                ck = comp[k]
            apps.append(pruned_block(blk, plan.mlp_keep[k], plan.head_keep[k],
                                     None if means.get('mlp_mean') is None else means['mlp_mean'][k],
                                     None if means.get('proj_mean') is None else means['proj_mean'][k],
                                     plan.bias_comp, ck))
        else:
            apps.append(blk)
    spec = plan.spec()
    return T.Trunk(base, apps, spec.taps, spec).requires_grad_(False)


# --------------------------------------------------------------------------------------------------------------------
# plan.npz
# --------------------------------------------------------------------------------------------------------------------
def plan_arrays(plans: Sequence[Plan], stats: Dict[str, np.ndarray], dm: dict) -> Dict[str, np.ndarray]:
    out = dict(names=np.array([p.name for p in plans]), criteria=np.array([p.criterion for p in plans]),
               allocations=np.array([p.allocation for p in plans]),
               bias_comp=np.array([p.bias_comp for p in plans], bool),
               digests=np.array([p.digest() for p in plans]),
               mlp_keep_bits=np.stack([np.packbits(p.mlp_keep, axis=-1) for p in plans]),
               head_keep=np.stack([p.head_keep for p in plans]),
               mlp_mean=np.asarray(stats['mlp_mean'], np.float64),
               shape=np.array([dm['depth'], dm['hidden'], dm['heads'], dm['head_dim'], dm['d']], np.int64))
    if 'proj_mean' in stats:
        out['proj_mean'] = np.asarray(stats['proj_mean'], np.float64)
    if any(p.comp for p in plans):  # ridge plans: kind, content digest of the fc2 arrays, chosen eps and lambda
        out['comp'] = np.array([p.comp for p in plans])
        out['comp_digests'] = np.array([p.comp_digest for p in plans])
        eps = np.full((len(plans), dm['depth']), np.nan)
        lam = np.full((len(plans), dm['depth']), np.nan)
        for i, p in enumerate(plans):
            for r in (p.ridge_info or []):
                eps[i, r['block']], lam[i, r['block']] = r['eps'], r['lam']
        out['ridge_eps'], out['ridge_lambda'] = eps, lam
    return out


def read_plan_npz(path: Path) -> Tuple[Dict[str, Plan], Dict[str, Optional[np.ndarray]], List[str]]:
    """Plans (in file order), compensation means and per-plan digests; every digest is recomputed and checked."""
    with np.load(path, allow_pickle=False) as z:
        depth, m, nh, hd, d = (int(v) for v in z['shape'])
        masks = np.unpackbits(z['mlp_keep_bits'], axis=-1, count=m).astype(bool)
        plans: Dict[str, Plan] = {}
        names = [str(n) for n in z['names']]
        comps = [str(c) for c in z['comp']] if 'comp' in z.files else [''] * len(names)
        cdig = [str(c) for c in z['comp_digests']] if 'comp_digests' in z.files else [''] * len(names)
        for i, n in enumerate(names):
            plans[n] = Plan(n, str(z['criteria'][i]), str(z['allocations'][i]), bool(z['bias_comp'][i]), masks[i],
                            z['head_keep'][i].astype(bool), comp=comps[i], comp_digest=cdig[i])
            if plans[n].digest() != str(z['digests'][i]):
                raise ValueError(f'{path}: plan {n} does not match its recorded digest')
        means = dict(mlp_mean=z['mlp_mean'].copy(), proj_mean=z['proj_mean'].copy() if 'proj_mean' in z.files else None)
    return plans, means, names


def load_plan_run(plan_dir: Path, base) -> Tuple[Dict[str, Plan], Dict[str, Optional[np.ndarray]], dict]:
    """A `plan` run's plans, checked against the sha256 in its summary.json and the model's shapes."""
    plan_dir = Path(plan_dir)
    s = json.loads((plan_dir / 'summary.json').read_text())
    if s.get('command') != 'plan':
        raise ValueError(f'{plan_dir} is not a widthprune plan run')
    res = s.get('result') or {}
    rec = res.get('plan_npz') or {}
    path = plan_dir / PLAN_FILE
    if not path.exists() or not rec.get('sha256'):
        raise ValueError(f'{plan_dir}: no {PLAN_FILE} recorded (status {s.get("status")})')
    sha = T.sha256_file(path)
    if sha != rec['sha256']:
        raise ValueError(f'{path}: sha256 {sha[:12]} != recorded {rec["sha256"][:12]}')
    plans, means, names = read_plan_npz(path)
    dm = dims(base)
    any_plan = plans[names[0]]
    if any_plan.mlp_keep.shape != (dm['depth'], dm['hidden']) or any_plan.head_keep.shape != (dm['depth'], dm['heads']):
        raise ValueError(f'{path}: plan shapes {any_plan.mlp_keep.shape} / {any_plan.head_keep.shape} do not fit the '
                         f'model ({dm["depth"]}, {dm["hidden"]}) / ({dm["depth"]}, {dm["heads"]})')
    files = rec.get('ridge_files') or {}
    for n, p in plans.items():      # ridge plans: their fc2 arrays are loaded (and checked) when a trunk is built
        if p.comp:
            f = files.get(n) or {}
            if f.get('content_digest') not in (None, p.comp_digest):
                raise ValueError(f'{plan_dir}: ridge file record of {n} does not match plan.npz')
            p.ridge_ref = dict(path=f.get('path'), sha256=f.get('sha256')) if f else None
    info = dict(plan_dir=str(plan_dir), status=s.get('status'), sha256=sha, names=names,
                selected=res.get('selected'), arithmetic=res.get('arithmetic'),
                plans={r['name']: r for r in res.get('plans', [])})
    return plans, means, info


# --------------------------------------------------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------------------------------------------------
def _scratch_dir(out: Path, scratch: Optional[str]) -> Path:
    return (Path(scratch) if scratch else Path(P.SCRATCH) / 'widthprune') / out.name


def _blocks_arg(text: Optional[str], depth: int) -> List[int]:
    """'' (all), a comma list '0,2,5' or (VOD-E023) ranges 'a-b' within it ('0-21', '0-3,7'); sorted, unique."""
    if not text:
        return list(range(depth))
    out = set()
    for v in (x.strip() for x in str(text).split(',')):
        if not v:
            continue
        if re.fullmatch(r'\d+-\d+', v):
            a, b = (int(x) for x in v.split('-'))
            if a > b:
                raise ValueError(f'--blocks {text}: range {v} is descending')
            out.update(range(a, b + 1))
        else:
            out.add(int(v))
    out = sorted(out)
    if not out or out[0] < 0 or out[-1] >= depth:
        raise ValueError(f'--blocks {text}: needs block indices in 0..{depth - 1}')
    return out


def blocks_text(blocks: Sequence[int]) -> str:
    """Compact text of a block list: [0, 1, 2, 5] -> '0-2,5' (the inverse of _blocks_arg)."""
    out, bl = [], sorted(int(b) for b in blocks)
    i = 0
    while i < len(bl):
        j = i
        while j + 1 < len(bl) and bl[j + 1] == bl[j] + 1:
            j += 1
        out.append(str(bl[i]) if i == j else f'{bl[i]}-{bl[j]}')
        i = j + 1
    return ','.join(out)


def _stats_for(run: P.Run, args, base, sitems: Sequence[P.Item], device, heads: bool) -> Tuple[dict, dict]:
    """Collect (or, on --resume, reload the sha256-checked) statistics; save them under the scratch directory."""
    meta_path = run.out / 'stats_meta.json'
    ids = [it.frame.id for it in sitems]
    ids_sha = _sha256_bytes('\n'.join(ids).encode())
    if run.resume and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        path = Path(meta['path'])
        if (path.exists() and T.sha256_file(path) == meta['sha256'] and meta.get('ids_sha256') == ids_sha
                and bool(meta.get('heads')) == heads):
            with np.load(path, allow_pickle=False) as z:
                stats = {k: z[k].copy() for k in z.files if not k.startswith('score_')}
            run.log(f'statistics reloaded from {path} (sha256 {meta["sha256"][:12]})')
            return stats, dict(meta, reloaded=True)
        run.log('saved statistics missing or changed: recomputing')
    t0 = time.time()
    stats = collect_neuron_stats(base, (it.x.to(device) for it in sitems), heads=heads)
    run.log(f'neuron statistics on {len(sitems)} train frames ({int(stats["n_tokens"][0])} tokens per block, '
            f'{time.time() - t0:.0f}s)')
    meta = dict(n_images=len(sitems), ids_sha256=ids_sha, heads=heads, seconds=time.time() - t0,
                tokens_per_block=int(stats['n_tokens'][0]))
    return stats, meta


def _moments_for(run: P.Run, args, base, sitems: Sequence[P.Item], device, blocks: Sequence[int],
                 split: Optional[Sequence[int]]) -> Tuple[dict, dict]:
    """Second moments of the fc2 inputs of the eligible blocks on the stats frames (per split); on --resume with
    --save-moments reloaded from the sha256-checked scratch copy when frames, split, blocks and dtype are unchanged.
    The copy itself is written by run_plan after the resume check."""
    meta_path = run.out / 'moments_meta.json'
    ids_sha = _sha256_bytes('\n'.join(it.frame.id for it in sitems).encode())
    split_sha = _sha256_bytes(json.dumps(list(split) if split is not None else None).encode())
    want = dict(ids_sha256=ids_sha, split_sha256=split_sha, blocks=list(blocks), dtype=args.moment_dtype)
    if run.resume and args.save_moments and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        path = Path(meta.get('path') or '')
        if (meta.get('path') and path.exists() and all(meta.get(k) == v for k, v in want.items())
                and T.sha256_file(path) == meta.get('sha256')):
            mom = load_moments(path)
            run.log(f'second moments reloaded from {path} (sha256 {meta["sha256"][:12]})')
            return mom, dict(meta, reloaded=True)
        run.log('saved second moments missing or changed: recomputing')
    t0 = time.time()
    mom = collect_mlp_moments(base, (it.x.to(device) for it in sitems), blocks, split, MOMENT_DTYPES[args.moment_dtype])
    tok = mom['n'][:, blocks[0]].tolist()
    run.log(f'second moments of {len(blocks)} blocks on {len(sitems)} train frames (tokens per split {tok}, '
            f'{args.moment_dtype}, {time.time() - t0:.0f}s)')
    return mom, dict(want, n_images=len(sitems), splits=mom['splits'], tokens_per_split=tok,
                     seconds=time.time() - t0, saved=bool(args.save_moments))


def _arrays_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    if a.dtype.kind == 'f' and b.dtype.kind == 'f':
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def _plan_npz_matches(ppath: Path, arrays: Dict[str, np.ndarray]) -> Tuple[bool, str]:
    """Review fix: a resume whose recomputed statistics (scratch file missing or changed, or a changed manifest) gave
    other masks or compensation means used to rewrite plan.npz (or, with equal masks, keep it while building with the
    new means) and still skip the fidelity rows already written, which belong to the recorded plans: rows of two
    different plans under one name. Now plan.npz must equal what is recomputed, array by array (masks, digests, means;
    ridge plans: the content digests of the compensated fc2 arrays, eps and lambda), whenever earlier fidelity rows
    exist; otherwise the resume is refused. Returns (same, reason)."""
    if not ppath.exists():
        return False, f'no {PLAN_FILE}'
    try:
        read_plan_npz(ppath)                                        # digests re-derived (corruption)
        with np.load(ppath, allow_pickle=False) as z:
            old = {k: z[k] for k in z.files}
        diff = sorted(k for k in set(old) | set(arrays)
                      if k not in old or k not in arrays or not _arrays_equal(old[k], arrays[k]))
        return not diff, f'arrays differ: {diff}'
    except Exception as e:  # noqa: BLE001  (rewritten, or refused if rows exist)
        return False, f'unreadable: {type(e).__name__}: {e}'


def run_plan(run: P.Run, args, base, sitems: Sequence[P.Item], fitems: Sequence[P.Item], device,
             deadline: float = float('inf')) -> dict:
    dm = dims(base)
    depth = dm['depth']
    eligible = _blocks_arg(args.blocks, depth)
    criteria = [c for c in str(args.criteria).split(',') if c]
    allocations = [a for a in str(args.allocations).split(',') if a]
    builder = T.TyingBuilder(base)
    L = builder.build(T.variant('L', depth))
    full = L.unique_params()
    arith = arithmetic(full, dm, eligible, None if args.keep is not None else args.target_trunk, args.keep,
                       args.heads_keep, args.keep_multiple, args.min_keep_frac, args.non_trunk, args.cap)
    heads = arith['heads_keep'] < dm['heads']
    run.log(f'arithmetic: keep {arith["uniform_keep"]} of {dm["hidden"]} per block on {len(eligible)} blocks, heads '
            f'{arith["heads_keep"]}/{dm["heads"]}; predicted trunk {arith["predicted_trunk"]:,} (target '
            f'{arith["target_trunk"]}), total {arith["total"]:,} (cap {arith["cap"]:,})')
    stats, stats_meta = _stats_for(run, args, base, sitems, device, heads)
    modes = parse_bias_comp(args.bias_comp)
    ridge_modes = [m for m in modes if m in RIDGE_KINDS]
    grid = parse_grid(getattr(args, 'ridge_grid', RIDGE_GRID))
    need_moments = 'obs' in criteria or bool(ridge_modes)
    mom = mom_meta = split = None
    if need_moments:
        if ridge_modes and len(grid) > 1:
            split = ridge_split([it.frame for it in sitems], args.ridge_val_frac, args.ridge_val_salt)
        mom, mom_meta = _moments_for(run, args, base, sitems, device, eligible, split)
        P.check_guards(run, device, args.max_rss_gb)
    sdir = _scratch_dir(run.out, args.scratch)
    pending: Dict[str, dict] = {}

    def sink(p: Plan):          # a ridge plan's fc2 arrays to a pending scratch file (renamed after the resume check)
        safe = re.sub(r'[^A-Za-z0-9_.-]', '_', p.name)
        rec = save_comp(sdir / f'ridge_{safe}.npz.pending', p.ridge)
        pending[p.name] = dict(rec, final=str(sdir / f'ridge_{safe}.npz'), content_digest=p.comp_digest)
        p.ridge, p.ridge_ref = None, dict(path=rec['path'], sha256=rec['sha256'])

    extra: dict = {}
    try:
        plans, scores = make_plans(base, stats, arith, criteria, allocations, modes, args.head_criterion,
                                   args.fold_ls, moments=mom, ridge_grid=grid,
                                   obs_damp=getattr(args, 'obs_damp', OBS_DAMP), info=extra,
                                   comp_sink=sink if ridge_modes else None,
                                   guard=lambda: P.check_guards(run, device, args.max_rss_gb), log=run.log)
        ppath = run.out / PLAN_FILE
        arrays = plan_arrays(plans, stats, dm)
        prior = P.read_csv(run.out / 'per_image.csv') if run.resume else []
        same, why = _plan_npz_matches(ppath, arrays)
        if not same and prior:
            raise ResumeRefused(f'--resume: the recorded {PLAN_FILE} does not match the plans recomputed now ({why}); '
                                f'the {len(prior)} fidelity rows already written belong to the recorded plans. Start '
                                'a new run (another --exp-id); plan.npz, the statistics, the rows and summary.json '
                                'were left unchanged')
    except BaseException:
        for rec in pending.values():
            Path(rec['path']).unlink(missing_ok=True)
        raise
    # second moments: optional scratch copy (--save-moments: exact CPU rebuild / resume), then freed before the trunks
    if split is not None:
        P._write_table(run.out / 'ridge_split.csv',
                       [dict(id=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                             split='val' if sp else 'fit') for it, sp in zip(sitems, split)])
    if need_moments:
        if args.save_moments and not mom_meta.get('reloaded'):
            mom_meta.update(save_moments(sdir / MOMENTS_FILE, mom))
        P.atomic_json(run.out / 'moments_meta.json', mom_meta)
    del mom
    P.free(device)
    ridge_files = {}
    for name, rec in pending.items():   # the resume check passed: the pending files become the plan's files
        os.replace(rec['path'], rec['final'])
        ridge_files[name] = dict(path=rec['final'], bytes=rec['bytes'], sha256=rec['sha256'],
                                 content_digest=rec['content_digest'])
        next(p for p in plans if p.name == name).ridge_ref = dict(path=rec['final'], sha256=rec['sha256'])
    # statistics and scores: scratch (recomputable); compact plans: the experiment directory
    if not stats_meta.get('reloaded'):
        rec = _atomic_npz(sdir / 'neuron_stats.npz', dict(stats, **{f'score_{c}': s for c, s in scores.items()}))
        stats_meta.update(rec)
        P.atomic_json(run.out / 'stats_meta.json', stats_meta)
    if same:
        plan_rec = dict(path=str(ppath), bytes=ppath.stat().st_size, sha256=T.sha256_file(ppath), rewritten=False)
    else:
        plan_rec = _atomic_npz(ppath, arrays)
    plan_rec['file'] = PLAN_FILE
    if ridge_files:
        plan_rec['ridge_files'] = ridge_files
    means = dict(mlp_mean=stats['mlp_mean'], proj_mean=stats.get('proj_mean'))
    # per plan: build, count, fidelity on the train fidelity frames
    done = {(r['phase'], r['config'], r['image']) for r in prior}
    rows = list(prior)
    fids = {it.frame.id for it in fitems}
    plan_rows, block_rows, not_run = [], [], []
    for p in plans:
        t0 = time.time()
        trunk = build_trunk(base, p, means)
        measured = trunk.unique_params()
        pred = predicted_trunk(full, dm, p)
        ok = True
        if fitems:
            ok = P._fidelity_phase(run, 'fid', {p.name: trunk}, L, fitems, device, args.tap_norm, rows, done,
                                   deadline, args.max_rss_gb)
        del trunk
        P.free(device)
        tab = P.summarise_fidelity([r for r in rows if r['phase'] == 'fid' and r['config'] == p.name
                                    and r['image'] in fids]).get(p.name, {})
        if fitems and (not ok or tab.get('n_images') != len(fitems)):
            not_run.append(f'fidelity {p.name}')
        keep = p.mlp_keep.sum(1)
        plan_rows.append(dict(name=p.name, criterion=p.criterion, allocation=p.allocation, bias_comp=int(p.bias_comp),
                              heads_keep=arith['heads_keep'], keep_min=int(keep.min()),
                              keep_median=float(np.median(keep)), keep_max=int(keep.max()),
                              keep_mean=float(keep.mean()), pruned_neurons=int((~p.mlp_keep).sum()),
                              pruned_heads=int((~p.head_keep).sum()), predicted_trunk=pred, measured_trunk=measured,
                              match=bool(pred == measured), total=measured + args.non_trunk,
                              meets_target=None if arith['target_trunk'] is None
                              else bool(measured <= arith['target_trunk']),
                              meets_cap=bool(measured + args.non_trunk <= args.cap), digest=p.digest(),
                              n_fid_images=tab.get('n_images', 0),
                              **{k: tab.get(k) for k in ('rel1', 'rel2', 'rel3', 'rel4', 'rel_mean', 'cos4', 'cls4')}))
        if ridge_modes:         # extra columns only in runs with ridge plans (default runs write the same table)
            plan_rows[-1].update(_ridge_summary(p))
        block_rows += [dict(name=p.name, block=k, mlp_keep=int(keep[k]), heads_keep=int(p.head_keep[k].sum()))
                       for k in range(depth)]
        P._write_table(run.out / 'plans.csv', plan_rows)
        run.log(f'{p.name}: trunk {measured:,} (predicted {pred:,}), keep {int(keep.min())}-{int(keep.max())}, '
                f'fid rel_mean {tab.get("rel_mean")} ({time.time() - t0:.0f}s)')
        run.write_progress(phase='plans', done=[r['name'] for r in plan_rows])
        P.check_guards(run, device, args.max_rss_gb)
    P._write_table(run.out / 'block_keep.csv', block_rows)
    P._write_table(run.out / 'fidelity.csv', P.table_rows(P.summarise_fidelity(
        [r for r in rows if r['phase'] == 'fid' and r['image'] in fids]), phase='fid'))
    # overlap of the kept sets between criteria, per allocation (masks do not depend on +bc)
    overlap = []
    uniq = {}
    for p in plans:
        uniq.setdefault((p.allocation, p.criterion), p.mlp_keep)
    for a in allocations:
        cs = [c for c in criteria if (a, c) in uniq]
        for i, c1 in enumerate(cs):
            for c2 in cs[i + 1:]:
                m1, m2 = uniq[(a, c1)], uniq[(a, c2)]
                overlap.append(dict(allocation=a, x=c1, y=c2,
                                    jaccard_kept=float((m1 & m2).sum() / max(1, (m1 | m2).sum())),
                                    shared_pruned_frac=float((~m1 & ~m2).sum() / max(1, (~m1).sum()))))
    P._write_table(run.out / 'overlap.csv', overlap)
    ranked = [r for r in plan_rows if r['rel_mean'] is not None and r['n_fid_images'] == len(fitems) and fitems]
    selected = min(ranked, key=lambda r: r['rel_mean'])['name'] if ranked and not not_run else None
    best = {}
    for r in ranked:
        k = r['allocation']
        if k not in best or r['rel_mean'] < best[k]['rel_mean']:
            best[k] = dict(name=r['name'], rel_mean=r['rel_mean'])
    result = dict(phase='width-plan', registration=('not registered: tool output (zero-shot diagnostic, rule 3); a '
                                                    'width-pruning run needs its own VOD-PREREG amendment'),
                  dims=dm, arithmetic=arith, criteria=criteria, allocations=allocations, bias_comp=args.bias_comp,
                  head_criterion=args.head_criterion if heads else None, fold_ls=bool(args.fold_ls),
                  stats=dict(stats_meta, frames=[it.frame.id for it in sitems]),
                  fid_frames=[it.frame.id for it in fitems], tap_norm=args.tap_norm,
                  plans=plan_rows, all_match=all(r['match'] for r in plan_rows),
                  predicted_mlp_hidden=dict(uniform=arith['uniform_keep'],
                                            per_plan={r['name']: [r['keep_min'], r['keep_median'], r['keep_max']]
                                                      for r in plan_rows}),
                  selected=selected,
                  selection_rule=('lowest mean over the train fidelity frames of the mean-tap relative MSE vs untied L '
                                  f'({args.tap_norm} taps; p1._fidelity_phase); ties: plan order'),
                  best_by_allocation=best, overlap=overlap, plan_npz=plan_rec, labels_read=False,
                  not_run=not_run, complete=not not_run)
    if need_moments:            # second-order options: every knob recorded (absent from default runs' summaries)
        result['second_order'] = _second_order_record(args, modes, grid, criteria, mom_meta, split, sitems, extra,
                                                      plans, run.out, fitems)
    return result


def _ridge_summary(p: Plan) -> dict:
    """plans.csv columns of runs with ridge plans (comp: off | bc | ridge | ridge_u)."""
    if not p.comp:
        return dict(comp='bc' if p.bias_comp else 'off')
    info = p.ridge_info or []
    eps = [r['eps'] for r in info]
    fin = [e for e in eps if math.isfinite(e)]
    vr = [r['val_rel'] for r in info if r['val_rel'] is not None]
    ir = [r['insample_rel'] for r in info if r['insample_rel'] is not None]
    return dict(comp=p.comp, ridge_blocks=len(info), ridge_eps_median=float(np.median(fin)) if fin else None,
                ridge_blocks_no_correction=sum(1 for e in eps if math.isinf(e)),
                ridge_blocks_at_edge=sum(1 for r in info if r['at_edge']),
                ridge_val_rel_median=float(np.median(vr)) if vr else None,
                ridge_insample_rel_median=float(np.median(ir)) if ir else None, comp_digest=p.comp_digest)


def fid_group_overlap(sframes: Sequence[P.Frame], fframes: Sequence[P.Frame]) -> dict:
    """How far the fidelity frames are from the statistics frames: they are frame-disjoint, but may share (family,
    group) units (scenes / sequences) with them, through which the in-sample optimism of a fit on the statistics frames
    (the m x m second moments of +ridge) can reach the fidelity ranking. Review addition (record only)."""
    sg = {(str(f.dataset), str(f.group)) for f in sframes}
    fg = [(str(f.dataset), str(f.group)) for f in fframes]
    shared = sorted({g for g in fg if g in sg})
    return dict(n_fid_frames=len(fg), n_fid_frames_sharing_a_stats_group=sum(1 for g in fg if g in sg),
                n_stats_groups=len(sg), n_fid_groups=len(set(fg)), n_shared_groups=len(shared),
                shared_groups=[f'{a}:{b}' for a, b in shared],
                note=('fidelity frames are frame-disjoint, not group-disjoint, from the statistics frames; rank '
                      'second-order plans with this exposure in mind (the ridge eps itself is chosen on whole '
                      'groups of the statistics frames)'))


def _second_order_record(args, modes, grid, criteria, mom_meta, split, sitems, extra, plans, out: Path,
                         fitems: Sequence = ()) -> dict:
    """summary.json record of a run with obs / ridge (knobs, split, per-block records, the stats / fidelity group
    overlap); writes ridge_lambda.csv, ridge_blocks.csv and obs_blocks.csv."""
    rec = dict(knobs={k: getattr(args, k, v) for k, v in NEW_PLAN_DEFAULTS.items()}, bias_modes=[str(m) for m in modes],
               moments={k: v for k, v in (mom_meta or {}).items()},
               frames_used='statistics frames only (train role, buckets 0-79); never the fidelity or probe frames',
               fid_group_overlap=fid_group_overlap([it.frame for it in sitems], [it.frame for it in fitems]))
    rrows = extra.get('ridge') or []
    if rrows:
        P._write_table(out / 'ridge_lambda.csv', [v for r in rrows for v in r['val']])
        P._write_table(out / 'ridge_blocks.csv', [{k: v for k, v in r.items() if k != 'val'} for r in rrows])
        rec['ridge'] = dict(
            grid=list(grid), selection=('per plan and block: A fitted on the fit split, error on the val split (fit '
                                        'means in the bias), lowest wins, ties larger eps; refit on all stats frames'
                                        if len(grid) > 1 else 'single eps, not validated'),
            center={'ridge': True, 'ridge_u': False},
            split=None if split is None else dict(
                val_frac=args.ridge_val_frac, salt=args.ridge_val_salt, n_fit=split.count(0), n_val=split.count(1),
                val_frames=[it.frame.id for it, s in zip(sitems, split) if s],
                val_groups=sorted({f'{it.frame.dataset}:{it.frame.group}' for it, s in zip(sitems, split) if s})),
            plans={p.name: _ridge_summary(p) for p in plans if p.comp})
    if 'obs' in criteria:
        P._write_table(out / 'obs_blocks.csv', extra.get('obs') or [])
        rec['obs'] = dict(damp=args.obs_damp, blocks=extra.get('obs') or [],
                          objective='damped Schur residual tr(W_P (H_PP - H_PK H_KK^-1 H_KP) W_P^T), H = Sigma + '
                                    'delta I, greedy with rank-one inverse downdates')
    return rec


# --------------------------------------------------------------------------------------------------------------------
# probe
# --------------------------------------------------------------------------------------------------------------------
def load_probe_refs(dirs: Sequence[str], mine, ids: Sequence[str], weights_b_sha: Optional[str] = None
                    ) -> Tuple[Dict[str, Dict[str, float]], Dict[str, str], List[dict]]:
    """Complete per-image rows of other probe runs, reused only under this run's protocol:
      * prune/widthprune `probe` directories (probe_protocol.json): the protocol hash recorded there must equal this
        run's AND re-derive from the protocol stored next to it;
      * p1.py p1d directories (no probe_protocol.json, config.json cmd 'p1d'; e.g. VOD-E006_e006b_f9_whiten, E006c):
        heal.load_p1d_ref's check (blocking keys incl. the exact ordered image list and the DINOv2-L sha256), as for
        --p1d-ref.
    `mine` is this run's protocol (heal.my_protocol) or, for probe_protocol.json directories only, its hash.
    Review fix: p1d directories used to fail with FileNotFoundError (probe_protocol.json), although E006b's F9+w row,
    the reference the --probe-refs help names, lives in one."""
    my_hash = mine if isinstance(mine, str) else H.protocol_hash(mine)
    per: Dict[str, Dict[str, float]] = {}
    alias: Dict[str, str] = {}
    recs = []
    for d in dirs:
        d = Path(d)
        if not (d / 'probe_protocol.json').exists():
            if isinstance(mine, str):
                raise ValueError(f'--probe-refs {d}: no probe_protocol.json; a p1d directory is checked against the '
                                 'full protocol (heal.my_protocol), not a hash')
            ref = H.load_p1d_ref(d, mine, weights_b_sha)
            if ref['status'] != 'match' or ref.get('hash_mine') != my_hash or ref.get('hash_ref') != my_hash:
                raise ValueError(f'--probe-refs {d}: {ref["status"]} ({ref["reason"]}); its rows cannot be reused')
            complete = {c: {i: v[i] for i in ids} for c, v in ref['per'].items() if all(i in v for i in ids)}
            for c, v in complete.items():
                if c not in per:
                    per[c] = v
            recs.append(dict(dir=str(d), kind='p1d', hash=ref['hash_ref'], ref_status=ref.get('ref_status'),
                             configs=sorted(complete),
                             incomplete=sorted(set(ref.get('configs') or []) - set(complete))))
            continue
        rec = json.loads((d / 'probe_protocol.json').read_text())
        h = rec.get('hash')
        if h != my_hash or H.protocol_hash(rec.get('protocol') or {}) != h:
            raise ValueError(f'--probe-refs {d}: protocol hash {str(h)[:12]} != this run {my_hash[:12]} (or the '
                             'recorded protocol does not reproduce it); its rows cannot be reused')
        rows = P.read_csv(d / 'per_image.csv')
        got: Dict[str, Dict[str, float]] = {}
        for r in rows:
            got.setdefault(r['config'], {})[r['image']] = float(r['g'])
            if r.get('alias'):
                alias.setdefault(r['config'], r['alias'])
        complete = {c: v for c, v in got.items() if all(i in v for i in ids)}
        for c, v in complete.items():
            if c not in per:
                per[c] = {i: v[i] for i in ids}
        recs.append(dict(dir=str(d), kind='probe', hash=h, configs=sorted(complete),
                         incomplete=sorted(set(got) - set(complete))))
    return per, alias, recs


def run_probe(run: P.Run, args, base, weights_sha: Dict[str, Optional[str]], device, deadline: float,
              weights_b: Optional[Path] = None) -> dict:
    depth = len(T._blocks(base))
    manifest = Path(args.manifest)
    pa = PR.probe_params(args)
    probe = H.select_probe(manifest, pa)
    run.log(f'probe: {len(probe.keep)} kept of {len(probe.items)} prepared ({probe.frames_eligible} eligible '
            'dev_select)')
    kept = set(probe.ids)
    P._write_table(run.out / 'frames.csv', [dict(role='probe', id=it.frame.id, dataset=it.frame.dataset,
                                                 group=it.frame.group, bucket=it.frame.bucket, path=str(it.frame.path),
                                                 grid=list(it.grid), kept=int(it.frame.id in kept))
                                            for it in probe.items])
    plans, means, pinfo = load_plan_run(Path(args.plan), base)
    try:
        sel_check = PR.check_greedy_run(Path(args.plan), probe, weights_sha)
    except ValueError as e:
        raise ValueError(f'width plan run {args.plan}: not a train-only selection on these weights: {e}') from None
    if args.plans == 'selected':
        if not pinfo['selected']:
            raise ValueError(f'{args.plan}: no selected plan (status {pinfo["status"]}); name the plans with --plans')
        names = [pinfo['selected']]
    elif args.plans == 'all':
        names = list(pinfo['names'])
    else:       # review fix: a repeated name ran the fidelity phase twice (duplicate rows): de-duplicated, order kept
        names = list(dict.fromkeys(n.strip() for n in str(args.plans).split(',') if n.strip()))
        bad = [n for n in names if n not in plans]
        if bad:
            raise ValueError(f'--plans {bad} not in {args.plan} ({pinfo["names"]})')
    f9 = T.variant('F9', depth, rank=args.f9_rank, mode=args.f9_mode)
    mine = H.my_protocol(pa, probe, weights_sha)
    my_hash = H.protocol_hash(mine)
    ref = H.load_p1d_ref(Path(args.p1d_ref) if args.p1d_ref else None, mine, weights_sha.get('b'))
    reuse_wanted = ['L', 'B', f9.label]
    per: Dict[str, Dict[str, float]] = {}
    source: Dict[str, str] = {}
    if args.refs == 'reuse':
        if ref['status'] != 'match' or ref.get('hash_mine') != ref.get('hash_ref'):
            raise ValueError(f'--p1d-ref {args.p1d_ref}: {ref["status"]} ({ref["reason"]}); L, B and {f9.label} are '
                             'reused only under a matching protocol (pass --refs recompute to compute them here)')
        missing = [c for c in reuse_wanted if c not in ref['per']]
        if missing:
            raise ValueError(f'--p1d-ref {args.p1d_ref} has no complete rows for {missing}')
        for c in reuse_wanted:
            per[c], source[c] = ref['per'][c], f'p1d_ref:{ref["dir"]}'
    run.log(f'p1d reference: {ref["status"]} ({ref["reason"]}); reused {sorted(per)}')
    extra_per, extra_alias, extra_recs = load_probe_refs([d for d in str(args.probe_refs or '').split(',') if d],
                                                         mine, probe.ids, weights_sha.get('b'))
    extra = []
    # review fix: under --refs recompute `per` is still empty here, so a reference directory's own L, B and F9 rows
    # entered as extra rows (pairs (W, L) twice, and L, B, F9 reported from the wrong source); they are never extras
    reserved = {'L', 'B', f9.label}
    for c, v in extra_per.items():
        if c in per or c in plans or c in reserved:
            continue
        per[c], source[c] = v, 'probe_ref'
        extra.append(c)
    P.atomic_json(run.out / 'probe_protocol.json', dict(protocol=mine, hash=my_hash,
                                                        ref={k: v for k, v in ref.items() if k != 'per'},
                                                        probe_refs=extra_recs, excluded=probe.excluded,
                                                        load_failures=probe.failures,
                                                        manifest_records_not_ok=probe.skipped))
    todo: List[Tuple[str, str]] = []
    if args.refs == 'recompute':
        todo += [('L', 'L'), ('B', 'B'), (f9.label, 'F9')]
    todo += [(n, n) for n in names]
    prior = P.read_csv(run.out / 'per_image.csv') if run.resume else []
    for r in prior:
        per.setdefault(r['config'], {})[r['image']] = float(r['g'])
        source.setdefault(r['config'], 'computed')
    ids = probe.ids
    sink = run.sink('per_image.csv', PROBE_FIELDS)
    meta_path = run.out / 'probe_meta.json'
    meta: Dict[str, dict] = dict((json.loads(meta_path.read_text()).get('meta') or {})
                                 if run.resume and meta_path.exists() else {})
    fid_prior = P.read_csv(run.out / 'fidelity_per_image.csv') if run.resume else []
    fid_done = {(r['phase'], r['config'], r['image']) for r in fid_prior}
    fid_rows = list(fid_prior)
    L = T.TyingBuilder(base).build(T.variant('L', depth))
    not_run: List[str] = []
    for label, a_ in todo:
        have = label in per and all(i in per[label] for i in ids) and source.get(label) == 'computed'
        need_fid = bool(args.fidelity) and label in plans and not all(('probe_fid', label, i) in fid_done for i in ids)
        if have and not need_fid:
            continue
        if time.time() > deadline:
            not_run.append(label)
            continue
        t0 = time.time()
        base_b = None
        if label == 'B':
            if weights_b is None:
                raise FileNotFoundError('--refs recompute needs the DINOv2-B weights (--weights-b)')
            base_b = T.load_dinov2(weights_b, 'vit_base', torch.float32, P._arch(args.arch_b)).to(device)
            trunk = T.TyingBuilder(base_b).build(T.variant('B', len(base_b.blocks)))
        elif label == 'L':
            trunk = L
        elif label == f9.label:
            trunk = T.TyingBuilder(base, max_cached=max(128, 2 * int(args.f9_rank))).build(f9)
        else:
            trunk = build_trunk(base, plans[label], means)
        info = T.describe(trunk)
        if not have:                    # the probe read first; the fidelity diagnostic after it
            res = H.probe_g(trunk, probe, pa, device)
            per[label] = {}
            for it, f, gi in zip(probe.keep, probe.folds, res['g']):
                per[label][it.frame.id] = float(gi)
                sink.write(dict(config=label, alias=a_, image=it.frame.id, dataset=it.frame.dataset,
                                group=it.frame.group, fold=f, **{'lambda': res['lam'][f]}, g=float(gi),
                                n_patches=len(it.y), label_pixels=it.label_pixels))
            source[label] = 'computed'
            prm = info['unique_params']
            meta[label] = dict(alias=a_, seconds=time.time() - t0, features_seconds=res['features_seconds'],
                               probe_seconds=res['probe_seconds'], lambdas=res['lam'],
                               lambda_at_grid_edge=res['lam_at_grid_edge'], unique_params=prm, taps=info['taps'],
                               total_params=prm + args.non_trunk if label in plans else None,
                               meets_cap=bool(prm + args.non_trunk <= args.cap) if label in plans else None,
                               plan=(pinfo['plans'].get(label) or {}) if label in plans else None)
            P.atomic_json(meta_path, dict(meta=meta))
            run.log(f'{label}: G = {np.mean(res["g"]):.5f}, trunk {prm:,} ({time.time() - t0:.0f}s)')
        if need_fid:
            ok = P._fidelity_phase(_Redirect(run, 'fidelity_per_image.csv'), 'probe_fid', {label: trunk}, L,
                                   probe.keep, device, args.tap_norm, fid_rows, fid_done, deadline, args.max_rss_gb)
            if not ok:
                not_run.append(f'fidelity {label}')
        if trunk is not L:
            del trunk
        if base_b is not None:
            del base_b
        P.free(device)
        P.check_guards(run, device, args.max_rss_gb)
        run.write_progress(phase='probe', done=sorted(per))
    complete_rows = {c: v for c, v in per.items() if all(i in v for i in ids)}
    table = H.closure_table(complete_rows, probe, pa)
    w_rows = [n for n in names if n in complete_rows]
    pairs = [(w, y) for w in w_rows for y in ['L', f9.label] + extra]
    paired = PR.paired_differences(complete_rows, probe, pairs, args.draws, args.boot_seed)
    alias = {'L': 'L', 'B': 'B', f9.label: 'F9', **{n: n for n in names},
             **{c: extra_alias.get(c, c) for c in extra}}
    for p in paired:
        p.update(x_alias=alias.get(p['x']), y_alias=alias.get(p['y']))
    rows = [dict(r, alias=alias.get(r['config'], ''), source=source.get(r['config'], ''))
            for r in P.probe_rows(dict(table, n_images=len(ids)))]
    P._write_table(run.out / 'probe.csv', rows)
    P._write_table(run.out / 'paired.csv', paired)
    fid_table = P.summarise_fidelity([r for r in fid_rows if r['phase'] == 'probe_fid' and r['image'] in kept])
    P._write_table(run.out / 'fidelity.csv', P.table_rows(fid_table, phase='probe_fid'))
    return dict(phase='width-probe', registration=('not registered: zero-shot diagnostic (rule 3); a width-pruning '
                                                   'run needs its own VOD-PREREG amendment'),
                diagnostic_only=True, n_images=len(ids), n_groups=len(set(zip(probe.fams, probe.groups))),
                excluded=probe.excluded, plan=dict(pinfo, plans=None), probed=names, f9=f9.label, refs=args.refs,
                reused={c: s for c, s in source.items() if s != 'computed'}, probe_refs=extra_recs,
                p1d_ref={k: v for k, v in ref.items() if k != 'per'}, selection_check=sel_check,
                protocol_hash=my_hash, table=table, paired=paired, fidelity=fid_table, meta=meta, not_run=not_run,
                complete=not not_run and all(c in complete_rows for c, _ in todo))


# --------------------------------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------------------------------
def _resume_config(args, out: Path) -> dict:
    """The configuration compared on --resume: a plan option added after the run was recorded (NEW_PLAN_DEFAULTS)
    and given at its default is left out, so runs recorded before it (VOD-E010) still resume."""
    cfg = dict(vars(args))
    path = Path(out) / 'config.json'
    old = json.loads(path.read_text()) if path.exists() else {}
    for k, v in NEW_PLAN_DEFAULTS.items():
        if k in cfg and k not in old and cfg[k] == v:
            del cfg[k]
    return cfg


def execute(args, argv: Sequence[str]) -> int:
    if args.cmd == 'plan':          # refused before any directory or record is created
        try:
            PR.check_selection_args([r for r in args.roles.split(',') if r], PR._range(args.bucket_range))
            bad = ([c for c in args.criteria.split(',') if c not in ALL_CRITERIA]
                   + [a for a in args.allocations.split(',') if a not in ALLOCATIONS])
            if bad:
                raise ValueError(f'unknown criteria/allocations {bad} (criteria {ALL_CRITERIA}, allocations '
                                 f'{ALLOCATIONS})')
            parse_bias_comp(args.bias_comp)
            parse_grid(args.ridge_grid)
            if not 0 < args.ridge_val_frac < 1:
                raise ValueError(f'--ridge-val-frac {args.ridge_val_frac} outside (0, 1)')
            if not args.obs_damp > 0:
                raise ValueError(f'--obs-damp {args.obs_damp} must be > 0')
            check_second_order_args(args)
        except ValueError as e:
            raise SystemExit(f'widthprune plan refused: {e}')
    base_env = PR._base_env()
    torch.manual_seed(args.seed)
    if args.resume and args.exp_id:
        PR._check_resume_config(args.experiments_root / f'{args.exp_id}_{args.name}',
                                _resume_config(args, args.experiments_root / f'{args.exp_id}_{args.name}'))
    out = P.allocate_dir(args.exp_id, args.name, args.resume, args.experiments_root)
    run = Run(out, argv, dict(vars(args)), args.resume)
    status, result, rc = 'failed', {}, 1
    deadline = run.t0 + args.max_minutes * 60 if args.max_minutes else float('inf')
    use = lambda v: None if v is None or v < 0 else v     # noqa: E731
    run.limits.update(min_free_pct=use(args.min_free_pct), max_swap_growth_mib=use(args.max_swap_growth_mib),
                      swap0_mib=P.mac_memory()[0])
    frames: List[P.Frame] = []
    try:
        weights_l = P.find_weights(args.weights_l, P.DEFAULT_L, 'VOD_DINOV2_L')
        if weights_l is None:
            raise FileNotFoundError(f'DINOv2-L weights not found (--weights-l {args.weights_l}, $VOD_DINOV2_L, '
                                    f'{[str(d) for d in P.DEFAULT_L]}); this tool never downloads')
        weights = {'dinov2_vitl14': weights_l}
        weights_b = None
        if args.cmd == 'probe' and args.refs == 'recompute':
            weights_b = P.find_weights(args.weights_b, P.DEFAULT_B, 'VOD_DINOV2_B')
            if weights_b is None and args.weights_b:
                raise FileNotFoundError(f'--weights-b {args.weights_b} does not exist')
            if weights_b is not None:
                weights['dinov2_vitb14'] = weights_b
        device = backend.select_device(args.device)        # raises if MPS is unavailable: no silent fallback
        if device.type == 'cpu':
            run.log('device cpu (requested explicitly)')
        extra = dict(dtype='float32', **PR._code_extra())
        env_path = out / ('environment.json' if not (args.resume and (out / 'environment.json').exists())
                          else f'environment.resume{int(run.t0)}.json')
        if args.cmd == 'plan':
            skipped: List[dict] = []
            roles = [r for r in args.roles.split(',') if r]
            frames = P.load_frames(Path(args.manifest), None, PR._range(args.bucket_range), roles, None, P.SALT, None,
                                   skipped)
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
            frames = list(sframes) + list(fframes)
            sitems, sfail = PR.prepare_rgb(sframes, args.tokens)
            fitems, ffail = PR.prepare_rgb(fframes, args.tokens)
            run.log(f'plan: {len(sitems)} stats + {len(fitems)} fidelity train frames prepared, RGB only '
                    f'({sum(eligible.values())} eligible {eligible}; stats {P.subset_counts(sframes)}, fidelity '
                    f'{P.subset_counts(fframes)}; {len(sfail) + len(ffail)} failed to load)')
            if sfail or ffail or not sitems:
                raise RuntimeError(f'selection frames failed to load (every frame is needed): {sfail + ffail}')
            P._write_table(out / 'frames.csv',
                           [dict(id=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                                 bucket=it.frame.bucket, role=it.frame.role, use=u, path=str(it.frame.path),
                                 grid=list(it.grid)) for u, its in (('stats', sitems), ('fid', fitems)) for it in its])
            P.atomic_json(env_path, P.environment(device, weights, frames, extra, base_env))
            base = T.load_dinov2(weights_l, 'vit_large', torch.float32, P._arch(args.arch_l)).to(device)
            result = run_plan(run, args, base, sitems, fitems, device, deadline)
            result['subset'] = dict(salt=args.subset_salt, fid_salt=args.fid_salt, balanced=bool(args.balance),
                                    pool=len(pool), n=len(sframes), n_fid=len(fframes),
                                    by_family=P.subset_counts(sframes), fid_by_family=P.subset_counts(fframes),
                                    eligible_by_family=eligible, manifest_records_not_ok=skipped, roles=roles,
                                    bucket_range=args.bucket_range, labels_read=False)
        else:
            env = P.environment(device, weights, [], extra, base_env)
            P.atomic_json(env_path, env)
            weights_sha = {'l': env['weights']['dinov2_vitl14']['sha256'],
                           'b': (env['weights'].get('dinov2_vitb14') or {}).get('sha256')}
            base = T.load_dinov2(weights_l, 'vit_large', torch.float32, P._arch(args.arch_l)).to(device)
            result = run_probe(run, args, base, weights_sha, device, deadline, weights_b)
        status = 'complete' if result.get('complete') and not result.get('not_run') else 'partial'
        rc = 0
    except P.GuardError as e:
        status, rc = 'aborted', 3
        result = dict(error=str(e), progress=dict(run.progress_state))
        print(f'GUARD: {e}', file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        status, rc = 'interrupted', 130
        result = dict(error='KeyboardInterrupt', progress=dict(run.progress_state))
    except ResumeRefused as e:
        status, rc = 'resume_refused', 1
        result = dict(error=f'{type(e).__name__}: {e}')
        print(f'REFUSED: {e}', file=sys.stderr, flush=True)
    except Exception as e:      # noqa: BLE001  (status and traceback recorded, non-zero exit)
        status, rc = 'failed', 1
        result = dict(error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        if not (out / 'environment.json').exists():
            try:
                P.atomic_json(out / 'environment.json',
                              P.environment(torch.device('cpu'), {}, frames, {'early_exit': status}, base_env))
            except Exception as e:      # noqa: BLE001
                print(f'environment.json not written: {e}', file=sys.stderr, flush=True)
        summary = dict(status=status, command=args.cmd, experiment=out.name, elapsed_s=time.time() - run.t0,
                       memory=backend.memory_report(torch.device('cpu')), result=result)
        P.atomic_json(out / (f'summary.refused{int(run.t0)}.json' if status == 'resume_refused' else 'summary.json'),
                      summary)
        run.write_progress(status=status)
        run.log(f'widthprune {args.cmd} {status}: {out}')
        run.close()
    return rc


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python -m research_reset.vodepth.widthprune',
                                 description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p, name):
        p.add_argument('--manifest', type=Path, required=True, help='cohort frames.jsonl')
        p.add_argument('--tokens', type=int, default=1200)
        p.add_argument('--tap-norm', default='ln', choices=('ln', 'none', 'final'))
        p.add_argument('--weights-l', default=None, help='DINOv2-L .pth (default: $VOD_DINOV2_L, then p1.DEFAULT_L)')
        p.add_argument('--device', default='mps', choices=('mps', 'cpu'))
        p.add_argument('--exp-id', default=None, help='VOD-E### (default: next free number)')
        p.add_argument('--name', default=name)
        p.add_argument('--resume', action='store_true')
        p.add_argument('--max-minutes', type=float, default=None, help='stop starting new work after this')
        p.add_argument('--max-rss-gb', type=float, default=24.0)
        p.add_argument('--min-free-pct', type=float, default=P.MIN_FREE_PCT)
        p.add_argument('--max-swap-growth-mib', type=float, default=P.MAX_SWAP_GROWTH_MIB)
        p.add_argument('--seed', type=int, default=0)
        p.add_argument('--non-trunk', type=int, default=PR.NON_TRUNK, help='non-trunk VO-Depth parameters')
        p.add_argument('--cap', type=int, default=PR.TOTAL_CAP, help='VO-Depth total parameter cap')
        p.add_argument('--experiments-root', type=Path, default=P.EXPERIMENTS, help=argparse.SUPPRESS)
        p.add_argument('--arch-l', default=None, help=argparse.SUPPRESS)  # JSON DinoVisionTransformer kwargs (tests)

    g = sub.add_parser('plan', help='neuron/head importance on train frames, keep plans meeting the trunk target')
    common(g, 'width_plan')
    g.add_argument('--roles', default='train', help='selection role (train only; anything else is refused)')
    g.add_argument('--bucket-range', default=f'{PR.TRAIN_BUCKETS[0]}-{PR.TRAIN_BUCKETS[1]}')
    g.add_argument('--n-images', type=int, default=48, help='statistics frames')
    g.add_argument('--pool', type=int, default=48)
    g.add_argument('--balance', action=argparse.BooleanOptionalAction, default=True)
    g.add_argument('--subset-salt', default=P.FID_SALT)
    g.add_argument('--fid-n-images', type=int, default=16, help='fidelity frames (train, disjoint from the stats)')
    g.add_argument('--fid-salt', default=FID_SALT)
    g.add_argument('--target-trunk', type=int, default=TARGET_TRUNK, help='trunk parameter target (<=)')
    g.add_argument('--keep', type=int, default=None, help='explicit uniform MLP keep count (overrides the target)')
    g.add_argument('--keep-multiple', type=int, default=1, help='round the uniform keep count down to a multiple')
    g.add_argument('--blocks', default='', help='eligible blocks (comma list; default all)')
    g.add_argument('--min-keep-frac', type=float, default=MIN_KEEP_FRAC, help='global allocation floor per block')
    g.add_argument('--criteria', default=','.join(CRITERIA),
                   help=f'comma list of {ALL_CRITERIA} (obs: greedy OBS on the second moments; not in the default)')
    g.add_argument('--allocations', default='uniform,global')
    g.add_argument('--bias-comp', default='both',
                   help="off | on | both (= off,on), or a comma list of off, on, both, ridge, ridge_u (ridge: centred "
                        "least-squares refit of fc2 with a mean-preserving bias; ridge_u: uncentred, bias unchanged)")
    g.add_argument('--ridge-grid', default=RIDGE_GRID,
                   help='relative ridge eps (lambda = eps * mean diag of the kept-unit moment block; inf = no '
                        'correction), chosen per plan and block on a validation split of the stats frames')
    g.add_argument('--ridge-val-frac', type=float, default=RIDGE_VAL_FRAC,
                   help='validation share of the stats frames for the ridge eps (whole family-group units)')
    g.add_argument('--ridge-val-salt', default=RIDGE_SALT)
    g.add_argument('--obs-damp', type=float, default=OBS_DAMP,
                   help='obs criterion: H = Sigma + delta I, delta = obs-damp * mean diag Sigma')
    g.add_argument('--moment-dtype', default='float32', choices=tuple(MOMENT_DTYPES),
                   help='CPU accumulator of the second moments (obs / ridge; 4 m^2 bytes per block and split)')
    g.add_argument('--save-moments', action=argparse.BooleanOptionalAction, default=False,
                   help='keep the second moments in the scratch directory (exact CPU resume; 1.6 GB per split '
                        'for ViT-L in float32)')
    g.add_argument('--heads-keep', type=int, default=None, help='heads kept per eligible block (default: all)')
    g.add_argument('--head-criterion', default='norm', choices=HEAD_CRITERIA)
    g.add_argument('--fold-ls', action=argparse.BooleanOptionalAction, default=False,
                   help='weight output columns by LayerScale (ls2 for fc2, ls1 for proj)')
    g.add_argument('--scratch', default=None, help=argparse.SUPPRESS)   # statistics root (default p1.SCRATCH/widthprune)

    p = sub.add_parser('probe', help='zero-shot P1d probe of width-pruned trunks vs reused L, B, F9 (E004 protocol)')
    common(p, 'width_probe')
    p.add_argument('--plan', required=True, help='widthprune plan experiment directory')
    p.add_argument('--plans', default='selected', help="'selected', 'all' or a comma list of plan names")
    p.add_argument('--p1d-ref', default=None, help='VOD-E004_p1d_probe directory (L, B, F9 reused if it matches)')
    p.add_argument('--refs', default='reuse', choices=('reuse', 'recompute'))
    p.add_argument('--probe-refs', default='', help='comma list of other probe directories (prune/widthprune probe '
                                                    'runs, or p1d runs such as VOD-E006_e006b_f9_whiten) whose rows '
                                                    'are reused under an equal protocol')
    p.add_argument('--fidelity', action=argparse.BooleanOptionalAction, default=True,
                   help='also measure tap fidelity of the W rows vs untied L on the probe images')
    p.add_argument('--weights-b', default=None, help='DINOv2-B .pth (only with --refs recompute)')
    p.add_argument('--arch-b', default=None, help=argparse.SUPPRESS)
    p.add_argument('--f9-rank', type=int, default=64)
    p.add_argument('--f9-mode', default='i3split', choices=T.MODES)
    # the VOD-E004 p1d protocol (its config.json values), under prune.probe_params' names
    p.add_argument('--n-images', type=int, default=104)
    p.add_argument('--pool', type=int, default=104)
    p.add_argument('--balance', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--subset-salt', default=P.P1D_SALT)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--fold-salt', default=P.FOLD_SALT)
    p.add_argument('--lambdas', default=P.PROBE_LAMBDAS)
    p.add_argument('--ridge-penalty', default='plain', choices=('plain', 'scaled'))
    p.add_argument('--min-pixels', type=int, default=1)
    p.add_argument('--min-patches', type=int, default=8)
    p.add_argument('--draws', type=int, default=10000)
    p.add_argument('--boot-seed', type=int, default=P.BOOT_SEED)
    return ap


def main(argc: int, *argv: str) -> int:
    args = build_parser().parse_args(list(argv[1:]))
    return execute(args, list(argv[1:]))


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
