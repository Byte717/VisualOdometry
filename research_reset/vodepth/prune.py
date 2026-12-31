"""VO-Depth depth pruning (VOD-E006): greedy block-drop order (E006a) and zero-shot probe of the pruned trunks (E006b).
Never downloads anything and never calls torch.cuda.

Plan of record: DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-PREREG.md Amendment 6 (E006a, E006b,
H6a, H6b, "Use"); rule 2 of Round 15 (the P1b criterion); the P1d protocol of VOD-E004. The fidelity, frame-selection,
probe and bootstrap code is p1.py's own (via heal.py's p1d replica for the probe); nothing here re-implements it.

Notation (ViT-L: 24 blocks B0..B23, width d = 1024, MLP 4d; n = blocks kept, k = 24 - n blocks dropped)
  D_n        the untied DINOv2-L trunk without k blocks of B1..B22 (B0 and B23 always kept), nothing tied. Taps are
             read at the original depth positions (after B5, B11, B17, B23; tying.positional_taps), so a dropped tap
             block reads the stream of the last kept block before it: exactly P1b's skip variants,
             tying.variant('S<c1>+<c2>+...').
             Names list the drops in greedy order ('S7+3+15' = B7 first, then B3, then B15; illustrative numbers, not
             a result); the trunk depends only on the set.
  criterion  rule 2 / P1b: rel_mean(X) = mean over images of (1/4) sum_{k=1..4} rel_k, where
               rel_k = sum_tokens ||f_X - f_L||^2 / sum_tokens ||f_L||^2
             over the patch tokens of tap k after the parameter-free per-token LayerNorm ('ln'), against untied L at
             taps 6, 12, 18, 24 (p1.compare inside p1._fidelity_phase, the function run_p1b uses).
  greedy     step k = 1..K: with c_1..c_{k-1} fixed, every remaining candidate c in B1..B22 is scored by rel_mean of
             S<c_1+...+c_{k-1}+c> on the same images; c_k = argmin, ties broken by the lower block index. Step 1 is
             P1b's single-skip phase and step 2 its greedy phase (on other images).
             Worked example (2 images, 3 candidates): per-image rel_mean of S1 = (0.20, 0.30), S2 = (0.10, 0.30),
             S3 = (0.25, 0.15) -> means 0.25, 0.20, 0.20 -> S2 and S3 tie -> c_1 = 2 (lower index).
  parameters trunk(D_{24-k}) = 304,368,640 - 12,598,272 k (one block = 12 d^2 + 15 d); total = trunk + 27,154,319
             non-trunk VO-Depth parameters (Amendment 6); cap 248,176,158. First k with total <= cap: k >= 83,346,801 /
             12,598,272 = 6.62 -> k = 7 (D17: 216,180,736 + 27,154,319 = 243,335,055). Every count is also measured
             with tying.unique_params on the built trunk.

E006a selection data (Amendment 6: "Dev-select images take no part in selection")
  Role 'train' only, buckets 0-79 (group_bucket(dataset, group, 'vod1'), recomputed by p1.load_frames); 48 frames =
  16 per family by p1.balanced_subset with salt 'vod1-fid120' (--pool 48 --balance: the first 48 by that hash, split
  equally over the families). RGB only: prepare_rgb reads only the rgb array (heal.load_rgb) and applies
  p1.preprocess, so the tensor equals p1.prepare's bit for bit and no label is read. Any other role, or a bucket range
  outside 0-79, is refused before anything is written.

E006b zero-shot probe (`probe`)
  The registered P1d protocol through heal.py's replica of p1d (select_probe, probe_g, closure_table ->
  p1.probe_summary): dev_select frames, buckets 80-89, hashed subset 'vod1-p1d' (104 frames), 1200 tokens,
  labels = patch-mean log depth (>= 1 pixel, >= 8 patches), 5 group folds (salt 'vod1-probe', stratified by family),
  plain ridge lambda in {1e-2..1e4} by inner group CV, G = mean per-image SI-log RMSE, group bootstrap clustered by
  (family, group) and stratified by family, 10,000 draws, seed 20261224.
  Rows computed: D18, D17, D16 (the E006a greedy prefixes of length 6, 7, 8) and F9|svd64|i3split+w (whitened
  initialisation; input second moments C_u of B1..B22 from tying.collect_input_stats over the fidelity subset =
  dev_select frames by the 'vod1-fid120' hash, as E004 P1c defined it, in that order).
  Rows reused: L, B and F9|svd64|i3split from VOD-E004_p1d_probe (--p1d-ref), only if heal.load_p1d_ref finds the
  blocking protocol identical (tokens, tap norm, lambda grid, penalty, folds and salt, label thresholds, the exact
  ordered image list with family, group, fold and labelled-patch count, DINOv2-L sha256). Otherwise the run fails
  (--refs recompute computes them here instead; recorded).
  Paired differences on the same bootstrap draws (p1.group_bootstrap, same seed): G(D_n) - G(F9|svd64|i3split) for each
  n and G(F9+w) - G(F9). H6a: G(D17) < G(F9|svd64|i3split) (prediction: also G(D17) <= 0.30); the Amendment 6 "Use"
  condition is H6a with the paired 95% CI upper bound of G(D17) - G(F9) below 0. H6b: G(F9+w) < G(F9). Both diagnostic
  only (rule 3); rule 6 stays the only route kill.

Why E006b is not a plain `p1 p1d --variants ...` run (checked against p1.py):
  * p1d DOES accept the D rows: variant_items/probe_configs pass 'S7+3+15' to tying.variant, which builds the skip
    trunk (it ignores rank, mode and whiten, so the duplicate rank/mode items collapse onto one label and run once).
    The +w row also runs: `--variants F9@64:i3split --whiten on` gives 'F9|svd64|i3split+w'.
  * It can NOT reuse L, B and F9|svd64|i3split from VOD-E004_p1d_probe under a protocol-hash check: p1d always computes
    L and B itself, and `--resume` into the E004 directory would append to immutable evidence (AGENTS section 2).
  * Its whitening statistics come from its own probe images in p1d order, not from the fidelity subset. With exactly
    104 dev_select frames the image SET is the same, but the fp32 accumulation order differs (C_u equal to rounding).
  * It reports differences vs L and closures only, not the paired G(D17) - G(F9) needed by H6a and the "Use" condition.
  `probe` therefore reuses heal.select_probe / my_protocol / load_p1d_ref / probe_g / closure_table and
  p1.group_bootstrap, and adds only the fidelity-subset statistics and the paired differences.

ALG-4: D-NSR drop-set re-selection (`enumerate`, `score`, `probe --sets-named`). NOT REGISTERED: every number these
write is an unregistered diagnostic until a VOD-PREREG amendment registers the D-NSR criterion, its sets and its reads.
  c_t        tap-t cosine of a trunk vs untied L: the mean over images of the per-image mean over patch tokens of the
             cosine between the normalised ('ln') tap-t tokens (p1.compare's cos_t averaged by p1.summarise_fidelity,
             i.e. greedy.csv's cos1..cos4); dimensionless; t = 1..4 (taps at the original positions after B5, B11, B17,
             B23).
  NSR_t      = (1 - c_t^2) / c_t^2, the noise-to-signal ratio of tap t: if f = a g + n with n orthogonal to g, then
             c = a|g| / sqrt(a^2 |g|^2 + |n|^2) and NSR = |n|^2 / (a^2 |g|^2), which adds over independent errors and
             does not saturate as rel_t = 2 (1 - c_t) does. Defined for c_t > 0; c_t <= 0 is reported as undefined
             (ranked last). Sum NSR = NSR_1 + NSR_2 + NSR_3 + NSR_4; NSR4 = NSR_4.
             Worked example: c = 0.8 -> NSR = 0.36 / 0.64 = 0.5625; c = 0.6 -> 0.64 / 0.36 = 1.778. Greedy D17 on the
             E006a frames (greedy.csv step 7): c = (0.8961, 0.9215, 0.8433, 0.3352) -> NSR = (0.2453, 0.1776, 0.4062,
             7.9009), Sum NSR = 8.730.
  score      measures explicit drop sets on train frames only: --frames greedy = the 48 E006a selection frames (the
             frames, token count, tap norm and positional taps of `prune greedy`, so a set E006a measured reproduces
             its greedy.csv row), or --frames fid = 48 further train frames, disjoint by frame id from those (the
             balanced subset of the remaining train frames by salt 'vod1-wpfid' = widthprune.FID_SALT, i.e. the 48
             fidelity frames of the Amendment 10 width plans). A fid frame may share a (family, group) with an E006a
             frame (up to 4 frames per group); the shared groups are recorded: held-out frames, not held-out groups
             (on the real cohort 21 of the 28 groups of those 48 frames are E006a groups). --fid-groups disjoint
             (unregistered) keeps only frames of groups E006a did not use (28 frames, 7 groups on the real cohort).
             Sets follow `prune greedy`'s rules: blocks of B1..B{depth-2} only (B0 and the last block are always kept),
             distinct, no set twice (the trunk depends only on the set); a set whose measured trunk plus --non-trunk
             exceeds --cap (VO-Depth's 248,176,158) is refused unless --allow-over-cap. Per set: c_t, rel_t, NSR_t,
             Sum NSR, rel_mean, parameters; ranks by Sum NSR, NSR4 and rel_mean (ties: the sorted drop tuple).
             --baseline NAME: paired differences X - NAME of Sum NSR, NSR4 and rel_mean, 95% percentile CI over the
             P1d-style group bootstrap (p1.group_bootstrap: clustered by (family, group), stratified by family; per draw
             the NSRs are taken of the resampled mean cosines).
             --resume reuses earlier rows only on the recorded images, DINOv2-L sha256 and score protocol hash
             (otherwise status resume_refused, summary.refused<t>.json; the earlier records are untouched). The --fid-*
             options are refused with --frames greedy, where they would select nothing.
  enumerate  the ALG-4 additive surrogate (a port of the synthesis' drop_pred.py / drop_nsr.py) on an E006a run:
               N_k,t  = NSR_t of S<k> at greedy step 1 (every single drop k of B1..B{depth-2})
               g_k,t  = NSR_t of S<c1+k> at step 2 - N_c1,t - N_k,t  (c1 = the step-1 drop: the measured interaction
                        of every k with c1; every other pair is ASSUMED additive, g = 0)
               S_t(D) = sum_{k in D} N_k,t + [c1 in D] * sum_{k in D, k != c1} g_k,t
               c^_t = 1 / sqrt(1 + max(S_t, 0)),  rel^_t = 2 (1 - c^_t),  rel_mean^ = mean_t rel^_t,
               Sum NSR^ = sum_t S_t,  NSR4^ = S_4
             Every one of the C(depth-2, k) sets is scored; the --top best by each criterion (ties: the sorted drop
             tuple) go to enumerate.csv (pred_* columns, kind 'SURROGATE') and top_<criterion>.sets (input for
             `score --sets @file`); calibration.csv sets the surrogate against the measured greedy prefixes. These are
             PREDICTIONS, NOT MEASUREMENTS (on E006a the surrogate under-predicts greedy D17's NSR4 about 2x): measure
             every candidate with `score` before using it.
  probe      --sets-named 'name=b1,b2,...;...' adds explicit drop-set rows (flagged unregistered); --pair-ref DIR reuses
             complete skip-variant rows (S...) of other prune/widthprune probe runs only when their protocol hash
             equals this run's (widthprune.load_probe_refs) and pairs each named row with F9 and with the skip rows of
             the same depth (here or in DIR; --pair-with names them explicitly); --sets-from SCORE_DIR checks that the
             named sets were measured by a `score` run on train-only frames with the same DINOv2-L; --no-f9w-row skips
             the F9+w row. Defaults reproduce E006b exactly.

CLI (repository root, shared env active; M = the cohort frames.jsonl):
  python -m research_reset.vodepth.prune greedy --manifest M --roles train --bucket-range 0-79 --n-images 48 --pool 48 \
      --balance --max-k 8 --tokens 1200 --exp-id VOD-E006 --name e006a_greedy --device mps --max-minutes 120
  python -m research_reset.vodepth.prune variants --greedy DIR_E006A [--depths 18,17,16]     # p1d --variants string
  python -m research_reset.vodepth.prune probe --manifest M --greedy DIR_E006A --p1d-ref DIR_E004_P1D \
      --exp-id VOD-E006 --name e006b_probe --device mps --max-minutes 150
  python -m research_reset.vodepth.prune enumerate --greedy DIR_E006A --k 7 --top 10 --exp-id VOD-E0xx --name alg4_enum
  python -m research_reset.vodepth.prune score --manifest M --frames greedy --greedy DIR_E006A \
      --sets '@DIR_ENUM/top_nsr_sum.sets;d17=19,6,5,13,22,18,21' --exp-id VOD-E0xx --name alg4_score_greedy \
      --device mps --max-minutes 30
  python -m research_reset.vodepth.prune score --manifest M --frames fid --greedy DIR_E006A \
      --sets 'nsr7=2,5,6,11,12,13,18;d17=19,6,5,13,22,18,21' --baseline d17 --exp-id VOD-E0xx --name alg4_score_fid \
      --device mps --max-minutes 30
  python -m research_reset.vodepth.prune probe --manifest M --greedy DIR_E006A --depths 17 --no-f9w-row \
      --sets-named nsr7=2,5,6,11,12,13,18 --sets-from DIR_SCORE --pair-ref DIR_E006B --p1d-ref DIR_E004_P1D \
      --exp-id VOD-E0xx --name alg4_probe --device mps --max-minutes 60
Records (as p1.py): config.json, command.txt, stdout.txt, stderr.txt, environment.json, progress.json, frames.csv,
per_image.csv (flushed per row), greedy.csv | probe.csv + paired.csv + probe_meta.json (statistics record and per-row
meta, kept across --resume), summary.json (status complete | partial | aborted | interrupted | failed, exit
0 | 0 | 3 | 130 | 1). --max-minutes stops starting new work; --resume --exp-id continues a run from its per_image.csv
(a resume with a different configuration, the device included, is refused). `probe` refuses an E006a directory whose
frames.csv is missing or lists a non-train frame, a frame outside buckets 0-79 or a probe group, or whose DINOv2-L
sha256 differs from this run's.
`score` writes frames.csv (use = greedy | fid), per_image.csv (phase 'score', p1.FID_FIELDS), score.csv, paired.csv
(with --baseline), score_protocol.json (its hash covers the ordered image ids, tokens, tap norm, positional taps,
DINOv2-L sha256 and the criterion version) and summary.json; `enumerate` writes enumerate.csv, inputs.csv,
calibration.csv, top_<criterion>.sets, environment.json and summary.json (no weights, no device, no frames read).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from depthModelMax.v5 import backend  # noqa: E402

USE_ASSETS = True                       # assets.setup() + environment() (tests switch this off)
SELECTION_ROLES = ('train',)            # Amendment 6: dev-select images take no part in selection
TRAIN_BUCKETS = H.TRAIN_BUCKETS         # (0, 79): R15 P0.4 train buckets, salt 'vod1'
MAX_K = 8
P1D_DEPTHS = (18, 17, 16)               # Amendment 6 E006b rows, in registered order
H6A_DEPTH = 17
H6A_PREDICTION = 0.30                   # Amendment 6: "Prediction: holds, with G(D17) <= 0.30"
VITL_TRUNK = 304_368_640                # Amendment 6 parameter arithmetic (DERIVED from E004 counts)
VITL_BLOCK = 12_598_272
NON_TRUNK = 27_154_319
TOTAL_CAP = 248_176_158
GREEDY_FIELDS = ['step', 'candidate', 'config', 'drops', 'n_blocks', 'name', 'n_images', 'rel1', 'rel2', 'rel3', 'rel4',
                 'rel_mean', 'cos1', 'cos2', 'cos3', 'cos4', 'cls4', 'rank', 'chosen']
PROBE_FIELDS = ['config', 'alias', 'image', 'dataset', 'group', 'fold', 'lambda', 'g', 'n_patches', 'label_pixels']
# settings that may differ across --resume (resource limits and the time budget); everything else must match.
# Review fix: 'device' is NOT free: a resume on another device would rank greedy candidates (or pair probe rows) whose
# per-image values come from two devices in one argmin / one paired difference (heal.py refuses it too).
RESUME_FREE = ('resume', 'max_minutes', 'max_rss_gb', 'min_free_pct', 'max_swap_growth_mib')
# ALG-4 (D-NSR) additions: options added after a run's config.json was written resume with their default
NEW_DEFAULTS = {'f9w_row': True, 'pair_with': 'auto'}
HELDOUT_SALT = f'{P.SALT}-wpfid'        # = widthprune.FID_SALT: the 48 disjoint train fidelity frames of Amendment 10
SCORE_FRAMES = ('greedy', 'fid')
SCORE_VERSION = 'alg4-nsr-v1'           # criterion version, part of the score protocol hash
ENUM_CRITERIA = ('nsr_sum', 'nsr4', 'rel_mean')
SURROGATE = ('additive NSR surrogate: S_t(D) = sum_k N_k,t + [c1 in D] sum_{k != c1} g_k,t from E006a steps 1-2; '
             'c^_t = 1/sqrt(1 + max(S_t, 0)); rel^_t = 2(1 - c^_t)')
SURROGATE_WARNING = ('SURROGATE PREDICTIONS, NOT MEASUREMENTS: additive NSR plus the measured interactions with the '
                     'first greedy drop only (every other pair assumed additive); on E006a it under-predicts greedy '
                     "D17's NSR4 about 2x. Measure every candidate with `prune score` before any use.")
NAME_RE = re.compile(r'[A-Za-z][A-Za-z0-9_.-]{0,63}')
SKIP_RE = re.compile(r'S\d+(\+\d+)*')
RESERVED_NAMES = ('L', 'B', 'F9', 'F9+w')
SCORE_KEYS = ['cos1', 'cos2', 'cos3', 'cos4', 'rel1', 'rel2', 'rel3', 'rel4', 'rel_mean', 'cls4']
# score --frames fid options (parser defaults); review fix: refused with --frames greedy, where they did nothing
SCORE_FID_DEFAULTS = dict(fid_n_images=48, fid_salt=HELDOUT_SALT, fid_groups='any')


# --------------------------------------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------------------------------------
class ResumeRefused(ValueError):
    """Review fix: a `score --resume` that would mix rows of two protocols (other images, other DINOv2-L sha256 or
    another score protocol hash). execute() writes that invocation's summary to summary.refused<t>.json, so the
    earlier summary.json, frames.csv, score_protocol.json and per_image.csv survive unchanged (as widthprune)."""


class Run(P.Run):
    """p1.Run (Tee'd stdout/stderr, command.txt, config.json, progress.json, flushed CSV sinks) with this module's name
    in command.txt (p1.Run writes '-m research_reset.vodepth.p1')."""

    def __init__(self, out: Path, argv: Sequence[str], config: dict, resume: bool = False):
        super().__init__(out, argv, config, resume)
        path = out / 'command.txt'
        text = path.read_text().rstrip('\n')
        head, sep, last = text.rpartition('\n')
        last = re.sub(r'(-m )research_reset\.vodepth\.p1(?=\s|$)', r'\1research_reset.vodepth.prune', last, count=1)
        path.write_text(head + sep + last + '\n')


def variant_name(drops: Sequence[int]) -> str:
    """'S<c1>+<c2>+...' in the given (greedy) order; tying.variant parses it into the skip trunk."""
    return 'S' + '+'.join(str(int(k)) for k in drops)


def drops_of(name: str) -> List[int]:
    if not name.startswith('S'):
        raise ValueError(f'{name!r} is not a skip variant')
    return [int(v) for v in name[1:].split('+')]


def prepare_rgb(frames: Sequence[P.Frame], tokens: int) -> Tuple[List[P.Item], List[dict]]:
    """p1.prepare without targets and without reading any label: heal.load_rgb (the rgb array exactly as p1.load_npz
    returns it) + p1.preprocess, so the tensors equal p1.prepare's. Failures are returned, never dropped silently."""
    items, failures = [], []
    for f in frames:
        try:
            x, grid = P.preprocess(H.load_rgb(f.path), tokens)
            items.append(P.Item(f, x, grid))
        except Exception as e:      # noqa: BLE001  (reported in summary.json)
            failures.append({'id': f.id, 'path': str(f.path), 'error': f'{type(e).__name__}: {e}'})
    return items, failures


def _range(text: str) -> Tuple[int, int]:
    lo, hi = (int(v) for v in str(text).split('-'))
    return lo, hi


def check_selection_args(roles: Sequence[str], bucket_range: Tuple[int, int]) -> None:
    """Amendment 6: selection uses train-bucket frames only. Refuses any other role (dev_select, dev_estimate/final,
    confirmation) and any bucket outside 0-79."""
    bad = [r for r in roles if r not in SELECTION_ROLES]
    if not roles or bad:
        raise ValueError(f'greedy selection uses role(s) {list(SELECTION_ROLES)} only (VOD-PREREG Amendment 6: '
                         f'dev-select images take no part in selection); got {list(roles)}')
    lo, hi = bucket_range
    if lo < TRAIN_BUCKETS[0] or hi > TRAIN_BUCKETS[1] or lo > hi:
        raise ValueError(f'--bucket-range {lo}-{hi} is outside the train buckets {TRAIN_BUCKETS[0]}-{TRAIN_BUCKETS[1]}')


def check_selection_frames(frames: Sequence[P.Frame]) -> None:
    for f in frames:
        if f.role not in SELECTION_ROLES or f.bucket is None or not TRAIN_BUCKETS[0] <= f.bucket <= TRAIN_BUCKETS[1]:
            raise ValueError(f'frame {f.id}: role {f.role!r}, bucket {f.bucket}: not a train-bucket frame')


# --------------------------------------------------------------------------------------------------------------------
# Parameter arithmetic
# --------------------------------------------------------------------------------------------------------------------
def cap_table(full_trunk: int, block: int, depth: int, non_trunk: int = NON_TRUNK, cap: int = TOTAL_CAP) -> dict:
    """D_{depth-k} trunk = full - k * block for k = 0..depth-2; total = trunk + non_trunk; first k with total <= cap."""
    rows = []
    for k in range(0, depth - 1):
        trunk = full_trunk - k * block
        rows.append(dict(k=k, n_blocks=depth - k, name=f'D{depth - k}', trunk=trunk, total=trunk + non_trunk,
                         meets_cap=bool(trunk + non_trunk <= cap)))
    first = next((r['k'] for r in rows if r['meets_cap']), None)
    return dict(full_trunk=full_trunk, block=block, non_trunk=non_trunk, cap=cap, rows=rows, first_k_meeting_cap=first,
                first_name_meeting_cap=None if first is None else f'D{depth - first}')


def param_counts(base, order: Sequence[int], non_trunk: int = NON_TRUNK, cap: int = TOTAL_CAP) -> dict:
    """cap_table from the base model's own counts, each row measured with tying.unique_params on the built trunk: the
    greedy prefix of length k when it exists, else drops B1..Bk (a count depends only on k)."""
    depth = len(base.blocks)
    builder = T.TyingBuilder(base)
    full = builder.build(T.variant('L', depth)).unique_params()
    block = T.unique_params(base.blocks[1])
    out = cap_table(full, block, depth, non_trunk, cap)
    for r in out['rows']:
        k = r['k']
        drops = list(order[:k]) if k <= len(order) else list(range(1, k + 1))
        name = variant_name(drops) if k else 'L'
        measured = builder.build(T.variant(name, depth)).unique_params()
        r.update(measured=measured, measured_on=name, greedy_prefix=bool(k <= len(order)), match=measured == r['trunk'])
    out['all_match'] = all(r['match'] for r in out['rows'])
    d = base.embed_dim
    out['vit_l'] = dict(applies=bool(depth == 24 and d == 1024), registered_trunk=VITL_TRUNK,
                        registered_block=VITL_BLOCK, match=bool(full == VITL_TRUNK and block == VITL_BLOCK),
                        block_formula='12 d^2 + 15 d', block_formula_value=12 * d * d + 15 * d)
    return out


# --------------------------------------------------------------------------------------------------------------------
# E006a: greedy depth pruning
# --------------------------------------------------------------------------------------------------------------------
def run_greedy(run: P.Run, base, items: Sequence[P.Item], device, norm: str = 'ln', max_k: int = MAX_K,
               deadline: float = float('inf'), max_rss_gb: Optional[float] = None,
               p1d_depths: Sequence[int] = P1D_DEPTHS) -> dict:
    """Greedy drop order over B1..B{depth-2} (module docstring). Per-image rows go to per_image.csv (phase 'step<k>',
    p1.FID_FIELDS); greedy.csv holds every candidate's aggregate at every step. On --resume the rows already in
    per_image.csv are reused (keyed by phase, config, image), so the drop order is recomputed identically."""
    depth = len(base.blocks)
    cands = list(range(1, depth - 1))
    if not 1 <= max_k <= len(cands):
        raise ValueError(f'--max-k {max_k} outside 1..{len(cands)}')
    builder = T.TyingBuilder(base)
    L = builder.build(T.variant('L', depth))
    prior = P.read_csv(run.out / 'per_image.csv') if run.resume else []
    done = {(r['phase'], r['config'], r['image']) for r in prior}
    rows = list(prior)
    ids = {it.frame.id for it in items}
    order: List[int] = []
    steps: List[dict] = []
    table_rows: List[dict] = []
    complete, not_run = True, []
    keys = ['rel1', 'rel2', 'rel3', 'rel4', 'rel_mean', 'cos1', 'cos2', 'cos3', 'cos4', 'cls4']
    for k in range(1, max_k + 1):
        phase = f'step{k}'
        cand_of = {}
        trunks = {}
        for c in cands:
            if c in order:
                continue
            name = variant_name(order + [c])
            cand_of[name] = c
            trunks[name] = builder.build(T.variant(name, depth))
        t0 = time.time()
        ok = P._fidelity_phase(run, phase, trunks, L, items, device, norm, rows, done, deadline, max_rss_gb)
        table = P.summarise_fidelity([r for r in rows if r['phase'] == phase and r['config'] in trunks
                                      and r['image'] in ids])
        if not ok or set(table) != set(trunks) or any(v['n_images'] != len(items) for v in table.values()):
            complete = False
            not_run.append(f'{phase} (images after the deadline)' if not ok else f'{phase} (incomplete rows)')
            not_run += [f'step{j}' for j in range(k + 1, max_k + 1)]
            run.log(f'{phase}: stopped before every candidate saw every image; drop order so far {order}')
            break
        ranked = sorted(table, key=lambda c: (table[c]['rel_mean'], cand_of[c]))
        best = ranked[0]
        order.append(cand_of[best])
        for rank, c in enumerate(ranked, 1):
            table_rows.append(dict(step=k, candidate=cand_of[c], config=c, drops=drops_of(c), n_blocks=depth - k,
                                   name=f'D{depth - k}', n_images=table[c]['n_images'],
                                   **{m: table[c][m] for m in keys}, rank=rank, chosen=int(c == best)))
        P._write_table(run.out / 'greedy.csv', table_rows)
        rec = dict(step=k, drop=cand_of[best], config=best, name=f'D{depth - k}', n_blocks=depth - k,
                   n_candidates=len(trunks), n_images=len(items), **{m: table[best][m] for m in keys},
                   runner_up=None if len(ranked) < 2 else dict(config=ranked[1], candidate=cand_of[ranked[1]],
                                                                rel_mean=table[ranked[1]]['rel_mean']),
                   margin=None if len(ranked) < 2 else table[ranked[1]]['rel_mean'] - table[best]['rel_mean'],
                   tap4_raise=table[best]['rel4'] - (steps[-1]['rel4'] if steps else 0.0),
                   seconds=time.time() - t0)
        steps.append(rec)
        run.log(f'{phase}: drop B{rec["drop"]} -> {best} ({rec["name"]}), rel_mean {rec["rel_mean"]:.5f}, tap-4 rel '
                f'{rec["rel4"]:.5f}, cos4 {rec["cos4"]:.5f}; runner-up '
                f'{None if rec["runner_up"] is None else rec["runner_up"]["config"]} (+{rec["margin"]})')
        run.write_progress(phase=phase, order=list(order))
        P.check_guards(run, device, max_rss_gb)
    variants = {k: variant_name(order[:k]) for k in range(1, len(order) + 1)}
    by_depth = {f'D{depth - k}': v for k, v in variants.items()}
    want = [n for n in p1d_depths]
    have = [n for n in want if 1 <= depth - n <= len(order)]
    single = [r for r in table_rows if r['step'] == 1]
    return dict(phase='E006a', registration='VOD-PREREG Amendment 6 (E006a)', norm=norm,
                criterion=('rule 2 / P1b: mean over images of the mean-tap relative MSE vs untied L, positional taps, '
                           'ties broken by the lower block index'),
                tap_positions=[t - 1 for t in T.default_taps(depth)], candidates=cands, max_k=max_k,
                n_images=len(items), images=[it.frame.id for it in items], order=order, steps=steps,
                variants={str(k): v for k, v in variants.items()}, by_depth=by_depth,
                p1d_depths=want, p1d_variants=','.join(by_depth[f'D{n}'] for n in have) if have == want else None,
                p1d_variants_available={f'D{n}': by_depth[f'D{n}'] for n in have},
                median_single_tap4=float(np.median([r['rel4'] for r in single])) if single else None,
                params=param_counts(base, order), complete=complete, not_run=not_run)


def greedy_variants(greedy_dir: Path, depths: Sequence[int] = P1D_DEPTHS) -> Dict[str, str]:
    """{'D18': 'S...', ...} from an E006a summary.json; raises if a requested depth was not reached."""
    s = json.loads((Path(greedy_dir) / 'summary.json').read_text())
    res = s.get('result', {})
    if s.get('command') != 'greedy':
        raise ValueError(f'{greedy_dir} is not a prune greedy run')
    by = res.get('by_depth') or {}
    missing = [f'D{n}' for n in depths if f'D{n}' not in by]
    if missing:
        raise ValueError(f'{greedy_dir}: greedy order does not reach {missing} (status {s.get("status")}, order '
                         f'{res.get("order")})')
    return {f'D{n}': by[f'D{n}'] for n in depths}


def check_greedy_run(greedy_dir: Path, probe: H.ProbeSet, weights_sha: Dict[str, Optional[str]]) -> dict:
    """The E006a run behind the D rows (Amendment 6): its selection frames are listed (frames.csv), every one is a
    train-bucket frame (role 'train', bucket 0-79), none shares a (family, group) with the probe, and it ran on the
    same DINOv2-L (the sha256 in every environment*.json it wrote). Raises ValueError otherwise; returns the record
    for summary.json.
    Review fix: the check used to pass vacuously when frames.csv was missing or empty, ignored the buckets and never
    compared the weights the greedy order was measured on."""
    gdir = Path(greedy_dir)
    gcfg = json.loads((gdir / 'config.json').read_text())
    gframes = P.read_csv(gdir / 'frames.csv')
    # every invocation's environment record (a resumed run writes environment.resume<t>.json; an invocation that
    # stopped before loading the weights records none): all recorded DINOv2-L digests must be this run's
    shas = set()
    for path in sorted(gdir.glob('environment*.json')):
        env = json.loads(path.read_text())
        sha = ((env.get('weights') or {}).get('dinov2_vitl14') or {}).get('sha256')
        if sha:
            shas.add(sha)

    def train_bucket(r) -> bool:
        try:
            return TRAIN_BUCKETS[0] <= int(r.get('bucket')) <= TRAIN_BUCKETS[1]
        except (TypeError, ValueError):
            return False

    sel = {(r.get('dataset'), r.get('group')) for r in gframes}
    prb = {(it.frame.dataset, it.frame.group) for it in probe.items}
    g_sha = sorted(shas)[0] if len(shas) == 1 else (sorted(shas) or None)
    out = dict(greedy_dir=str(gdir), greedy_roles=gcfg.get('roles'), greedy_bucket_range=gcfg.get('bucket_range'),
               greedy_frames=len(gframes),
               roles_ok=bool(gframes) and all(r.get('role') in SELECTION_ROLES for r in gframes),
               buckets_ok=bool(gframes) and all(train_bucket(r) for r in gframes),
               shared_groups=sorted(f'{a}:{b}' for a, b in sel & prb),
               weights_l_sha256=g_sha, weights_match=bool(shas) and shas == {weights_sha.get('l')},
               criterion={k: gcfg.get(k) for k in ('tap_norm', 'tokens', 'n_images', 'pool', 'balance', 'subset_salt',
                                                   'max_k', 'device')})
    problems = [k for k in ('roles_ok', 'buckets_ok', 'weights_match') if not out[k]]
    if out['shared_groups']:
        problems.append('shared_groups')
    if problems:
        raise ValueError(f'E006a run {gdir} fails {problems} (frames listed: {len(gframes)}, greedy DINOv2-L sha256 '
                         f'{str(g_sha)[:12]}, this run {str(weights_sha.get("l"))[:12]}, shared groups '
                         f'{out["shared_groups"][:5]})')
    return out


def cmd_variants(args) -> int:
    try:
        names = greedy_variants(Path(args.greedy), _ints(args.depths))
    except Exception as e:      # noqa: BLE001
        print(f'variants: {e}', file=sys.stderr, flush=True)
        return 1
    if args.format == 'p1d':
        text = ','.join(names.values())
    elif args.format == 'json':
        text = json.dumps(names)
    else:
        text = '\n'.join(f'{k} {v}' for k, v in names.items())
    if args.out:
        Path(args.out).write_text(text + '\n')
    print(text, flush=True)
    return 0


# --------------------------------------------------------------------------------------------------------------------
# E006b: zero-shot probe
# --------------------------------------------------------------------------------------------------------------------
def probe_params(args) -> dict:
    """The probe settings under p1d's argument names (heal.protocol_params keys); defaults are VOD-E004 p1d's."""
    return dict(tokens=args.tokens, tap_norm=args.tap_norm, lambdas=args.lambdas, ridge_penalty=args.ridge_penalty,
                folds=args.folds, fold_salt=args.fold_salt, min_pixels=args.min_pixels, min_patches=args.min_patches,
                draws=args.draws, boot_seed=args.boot_seed, subset_salt=args.subset_salt, n_images=args.n_images,
                pool=args.pool, balance=bool(args.balance), roles='dev_select',
                bucket_range=f'{P.DEV_SELECT[0]}-{P.DEV_SELECT[1]}', no_bucket_filter=False, ids_file=None,
                group_field=None)


def stats_frames(manifest: Path, args) -> List[P.Frame]:
    """The fidelity subset (E004 P1c): dev_select frames, buckets 80-89, by the 'vod1-fid120' hash."""
    frames = P.load_frames(manifest, None, P.DEV_SELECT, ['dev_select'], None, P.SALT, None, [])
    pick = P.balanced_subset if args.stats_balance else P.hashed_subset
    pool = pick(frames, args.stats_pool or args.stats_n_images, args.stats_salt)
    return pool[:args.stats_n_images] if args.stats_n_images else pool


def paired_differences(per: Dict[str, Dict[str, float]], probe: H.ProbeSet, pairs: Sequence[Tuple[str, str]],
                       draws: int, seed: int) -> List[dict]:
    """G(x) - G(y) with the 95% percentile CI of the same group bootstrap as p1.probe_summary (p1.group_bootstrap, same
    seed and clusters, so the draws are the ones behind G_ci)."""
    ids = probe.ids
    cols = {c: np.array([per[c][i] for i in ids]) for c in {c for p in pairs for c in p}
            if c in per and all(i in per[c] for i in ids)}
    boot = P.group_bootstrap(probe.groups, cols, draws, seed, strata=probe.fams) if cols else {}
    out = []
    for x, y in pairs:
        if x not in cols or y not in cols:
            out.append(dict(x=x, y=y, point=None, ci=None, ub_below_zero=None, n_images=len(ids),
                            note='not computed (a row is missing)'))
            continue
        d = boot[x] - boot[y]
        ci = P.ci(d)
        out.append(dict(x=x, y=y, point=float(cols[x].mean() - cols[y].mean()), ci=ci, ub_below_zero=bool(ci[1] < 0),
                        lb_above_zero=bool(ci[0] > 0), n_images=len(ids)))
    return out


def hypotheses(G: Dict[str, float], paired: List[dict], alias: Dict[str, str], f9: str, f9w: str,
               h6a_depth: int = H6A_DEPTH) -> dict:
    """H6a, H6b and the Amendment 6 "Use" condition, read from the point estimates and the paired CIs."""
    d = alias.get(f'D{h6a_depth}')
    get = {(p['x'], p['y']): p for p in paired}
    out = dict(diagnostic_only=True, rule='rule 3: zero-shot results are diagnostic only; neither hypothesis kills '
                                          'the tied route (rule 6 stays the only route kill)')
    pa = get.get((d, f9))
    if d is None or pa is None or pa['point'] is None:
        out['H6a'] = dict(decision='not decided (missing row)', d_row=d, f9_row=f9)
    else:
        holds = bool(G[d] < G[f9])
        use = bool(holds and pa['ub_below_zero'])
        out['H6a'] = dict(statement=f'G(D{h6a_depth}) < G({f9})', d_row=d, G_d=G[d], G_f9=G[f9], holds=holds,
                          diff=pa['point'], diff_ci=pa['ci'], prediction_g_le=H6A_PREDICTION,
                          prediction_holds=bool(holds and G[d] <= H6A_PREDICTION),
                          use_condition=f'H6a holds and the paired 95% CI upper bound of G(D{h6a_depth}) - G(F9) < 0',
                          use_condition_met=use,
                          use=('next Mac measurement: E007 (separately registered), a paired short heal of '
                               f'D{h6a_depth} vs {f9} at equal updates') if use
                          else 'the tied route stays the primary')
    pb = get.get((f9w, f9))
    if pb is None or pb['point'] is None:
        out['H6b'] = dict(decision='not decided (missing row)', row=f9w)
    else:
        out['H6b'] = dict(statement=f'G({f9w}) < G({f9})', G_w=G[f9w], G_plain=G[f9], holds=bool(G[f9w] < G[f9]),
                          diff=pb['point'], diff_ci=pb['ci'], ci_excludes_zero=bool(pb['ub_below_zero']
                                                                                    or pb['lb_above_zero']))
    return out


def run_probe(run: P.Run, args, base, weights_sha: Dict[str, Optional[str]], device, deadline: float,
              weights_b: Optional[Path] = None) -> dict:
    depth = len(base.blocks)
    manifest = Path(args.manifest)
    pa = probe_params(args)
    probe = H.select_probe(manifest, pa)
    run.log(f'probe: {len(probe.keep)} kept of {len(probe.items)} prepared ({probe.frames_eligible} eligible '
            'dev_select)')
    kept = set(probe.ids)
    P._write_table(run.out / 'frames.csv', [dict(role='probe', id=it.frame.id, dataset=it.frame.dataset,
                                                 group=it.frame.group, bucket=it.frame.bucket, path=str(it.frame.path),
                                                 grid=list(it.grid), kept=int(it.frame.id in kept))
                                            for it in probe.items])
    # the D rows (E006a greedy prefixes); selection frames must be train-only and group-disjoint from the probe
    alias: Dict[str, str] = {}
    sel_check = None
    if args.greedy:
        alias.update(greedy_variants(Path(args.greedy), _ints(args.depths)))
        sel_check = check_greedy_run(Path(args.greedy), probe, weights_sha)
    for n, name in zip(_ints(args.depths), args.d_variants.split(',') if args.d_variants else []):
        alias[f'D{n}'] = name                       # explicit override (recorded in config.json)
    # Review fix: rows named by --d-variants were reported like the registered ones; they are not a checked E006a
    # (train-only) selection, so H6a and its use condition are flagged as unregistered reads for them (H6b, F9+w vs
    # F9, does not involve the D rows)
    registered_d = bool(args.greedy) and not args.d_variants
    d_source = ('E006a greedy prefixes (check_greedy_run passed)' if registered_d else
                'explicit --d-variants: NOT the registered E006a rows (no train-only selection check)')
    # ALG-4: explicit named drop sets (--sets-named; the literal resolved by execute() before any record was written)
    named_text = getattr(args, 'sets_named_resolved', None) or getattr(args, 'sets_named', None)
    if not alias and not named_text:
        raise ValueError('no D rows: give --greedy (E006a directory) or --d-variants')
    for a_, v in alias.items():                     # D<n> must drop exactly depth - n distinct blocks of B1..B{depth-2}
        dr = drops_of(v)
        if len(set(dr)) != len(dr) or len(dr) != depth - int(a_[1:]) or not set(dr) <= set(range(1, depth - 1)):
            raise ValueError(f'{a_} = {v}: needs {depth - int(a_[1:])} distinct drops among B1..B{depth - 2}')
        T.variant(v, depth)
    named, named_sets = named_rows(named_text, alias, depth)
    sets_check = (check_sets_source(Path(args.sets_from), probe, weights_sha, named_sets)
                  if getattr(args, 'sets_from', None) else None)
    f9w_row = bool(getattr(args, 'f9w_row', True))
    f9 = T.variant('F9', depth, rank=args.f9_rank, mode=args.f9_mode)
    f9w = T.variant('F9', depth, rank=args.f9_rank, mode=args.f9_mode, whiten=True)
    # references (L, B, F9 plain): reused from the E004 p1d directory only if the protocol matches
    mine = H.my_protocol(pa, probe, weights_sha)
    ref = H.load_p1d_ref(Path(args.p1d_ref) if args.p1d_ref else None, mine, weights_sha.get('b'))
    reuse_wanted = ['L', 'B', f9.label]
    per: Dict[str, Dict[str, float]] = {}
    source: Dict[str, str] = {}
    if args.refs == 'reuse':
        if ref['status'] != 'match' or ref.get('hash_mine') != ref.get('hash_ref'):
            raise ValueError(f'--p1d-ref {args.p1d_ref}: {ref["status"]} ({ref["reason"]}); the registered E006b '
                             f'reuses L, B and {f9.label} only under a matching protocol (pass --refs recompute to '
                             'compute them here)')
        missing = [c for c in reuse_wanted if c not in ref['per']]
        if missing:
            raise ValueError(f'--p1d-ref {args.p1d_ref} has no complete rows for {missing}')
        for c in reuse_wanted:
            per[c], source[c] = ref['per'][c], f'p1d_ref:{ref["dir"]}'
    run.log(f'p1d reference: {ref["status"]} ({ref["reason"]}); reused {sorted(per)}')
    # ALG-4: skip rows of other probe runs, only under this run's protocol hash
    pair_dirs = [d.strip() for d in str(getattr(args, 'pair_ref', None) or '').split(',') if d.strip()]
    pref = load_pair_refs(pair_dirs, mine, probe.ids, weights_sha.get('b'))
    record = dict(protocol=mine, hash=H.protocol_hash(mine), ref={k: v for k, v in ref.items() if k != 'per'},
                  excluded=probe.excluded, load_failures=probe.failures, manifest_records_not_ok=probe.skipped)
    if pair_dirs:
        record['pair_refs'] = pref['recs']
    P.atomic_json(run.out / 'probe_protocol.json', record)
    # rows computed here, in order; resume skips rows already complete in per_image.csv
    todo: List[Tuple[str, str]] = []
    if args.refs == 'recompute':
        todo += [('L', 'L'), ('B', 'B'), (f9.label, 'F9')]
    todo += [(v, a_) for a_, v in alias.items()] + [(v, nm) for nm, v in named.items()]
    todo += [(f9w.label, 'F9+w')] if f9w_row else []
    # a skip row of --pair-ref with the same drop set as a row to compute is reused (the trunk depends only on the set
    # and the DINOv2-L sha256, which the protocol hash covers)
    pair_reused: Dict[str, str] = {}
    by_set = {}
    for c in pref['per']:
        by_set.setdefault(frozenset(drops_of(c)), c)
    for label, _ in todo:
        c = by_set.get(frozenset(drops_of(label))) if SKIP_RE.fullmatch(label) else None
        if c is not None and label not in per:
            per[label], source[label] = dict(pref['per'][c]), f'pair_ref:{pref["dir_of"][c]}'
            pair_reused[label] = c
    targets = pair_targets(getattr(args, 'pair_with', 'auto') or 'auto', named, alias, pref)
    for ys in targets.values():
        for y in ys:
            if y not in per and y in pref['per']:
                per[y], source[y] = dict(pref['per'][y]), f'pair_ref:{pref["dir_of"][y]}'
    if pair_reused or targets:
        run.log(f'pair refs: reused {pair_reused}; named-row targets {targets}')
    prior = P.read_csv(run.out / 'per_image.csv') if run.resume else []
    for r in prior:
        per.setdefault(r['config'], {})[r['image']] = float(r['g'])
        source.setdefault(r['config'], 'computed')
    ids = probe.ids
    sink = run.sink('per_image.csv', PROBE_FIELDS)
    # Review fix: the whitening-statistics record and the per-row meta (chosen lambdas, lambda_at_grid_edge, taps,
    # params) of rows computed by an earlier invocation used to vanish from summary.json on --resume
    meta_path = run.out / 'probe_meta.json'
    saved = json.loads(meta_path.read_text()) if run.resume and meta_path.exists() else {}
    stats, stats_info, builder = None, saved.get('stats'), None
    meta: Dict[str, dict] = dict(saved.get('meta') or {})
    not_run: List[str] = []
    for label, a_ in todo:
        if label in per and all(i in per[label] for i in ids) and (source.get(label) == 'computed'
                                                                   or label in pair_reused):
            continue
        if time.time() > deadline:
            not_run.append(label)
            continue
        t0 = time.time()
        if label == f9w.label and stats is None:
            sframes = stats_frames(manifest, args)
            sitems, sfail = prepare_rgb(sframes, args.tokens)
            if sfail or not sitems:
                raise RuntimeError(f'fidelity-subset frames failed to load: {sfail}')
            stats = T.collect_input_stats(base, (it.x.to(device) for it in sitems), range(1, depth - 1))
            stats_info = dict(n=len(sitems), salt=args.stats_salt, balanced=bool(args.stats_balance),
                              by_family=P.subset_counts(sframes), ids=[f.id for f in sframes],
                              ids_sha256=hashlib.sha256('\n'.join(f.id for f in sframes).encode()).hexdigest(),
                              seconds=time.time() - t0, blocks=[1, depth - 2])
            P._write_table(run.out / 'stats_frames.csv', [dict(id=f.id, dataset=f.dataset, group=f.group,
                                                               bucket=f.bucket, path=str(f.path)) for f in sframes])
            run.log(f'input statistics C_u for B1..B{depth - 2} on {len(sitems)} fidelity-subset frames '
                    f'({time.time() - t0:.0f}s)')
            P.atomic_json(meta_path, dict(stats=stats_info, meta=meta))
            P.check_guards(run, device, args.max_rss_gb)
            builder = None
        if builder is None:
            builder = T.TyingBuilder(base, stats=stats or {}, max_cached=max(128, 2 * int(args.f9_rank)))
        if label == 'B':
            if weights_b is None:
                raise FileNotFoundError('--refs recompute needs the DINOv2-B weights (--weights-b)')
            base_b = T.load_dinov2(weights_b, 'vit_base', torch.float32, P._arch(args.arch_b)).to(device)
            trunk = T.TyingBuilder(base_b).build(T.variant('B', len(base_b.blocks)))
        else:
            spec = {f9.label: f9, f9w.label: f9w, 'L': T.variant('L', depth)}.get(label) or T.variant(label, depth)
            trunk = builder.build(spec)
        info = T.describe(trunk)
        res = H.probe_g(trunk, probe, pa, device)
        del trunk
        if label == 'B':
            del base_b
        P.free(device)
        per[label] = {}
        for it, f, gi in zip(probe.keep, probe.folds, res['g']):
            per[label][it.frame.id] = float(gi)
            sink.write(dict(config=label, alias=a_, image=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                            fold=f, **{'lambda': res['lam'][f]}, g=float(gi), n_patches=len(it.y),
                            label_pixels=it.label_pixels))
        source[label] = 'computed'
        meta[label] = dict(alias=a_, seconds=time.time() - t0, features_seconds=res['features_seconds'],
                           probe_seconds=res['probe_seconds'], lambdas=res['lam'],
                           lambda_at_grid_edge=res['lam_at_grid_edge'], unique_params=info['unique_params'],
                           taps=info['taps'], blocks=info['blocks'])
        P.atomic_json(meta_path, dict(stats=stats_info, meta=meta))
        run.log(f'{a_} = {label}: G = {np.mean(res["g"]):.5f} ({time.time() - t0:.0f}s)')
        P.check_guards(run, device, args.max_rss_gb)
        run.write_progress(phase='E006b', done=sorted(per))
    complete_rows = {c: v for c, v in per.items() if all(i in v for i in ids)}
    table = H.closure_table(complete_rows, probe, pa)
    names = {'L': 'L', 'B': 'B', f9.label: 'F9', f9w.label: 'F9+w', **{v: a_ for a_, v in alias.items()}}
    for y in {y for ys in targets.values() for y in ys} - set(names) - set(named.values()):
        names[y] = f'{pref["alias"].get(y) or y}@ref'           # a row of a --pair-ref run only
    names.update({v: nm for nm, v in named.items()})
    pairs = [(v, f9.label) for v in alias.values()] + ([(f9w.label, f9.label)] if f9w_row else [])
    pairs += [p for x in named.values() for p in [(x, f9.label)] + [(x, y) for y in targets.get(x, []) if y != x]]
    paired = paired_differences(complete_rows, probe, pairs, args.draws, args.boot_seed)
    for p in paired:
        p.update(x_alias=names.get(p['x']), y_alias=names.get(p['y']))
    G = table.get('G', {})
    hyp = hypotheses(G, paired, alias, f9.label, f9w.label, args.h6a_depth)
    hyp.update(registered_d_rows=registered_d, d_rows_source=d_source)
    if isinstance(hyp.get('H6a'), dict):
        hyp['H6a']['registered'] = registered_d
    rows = []
    for r in P.probe_rows(dict(table, n_images=len(ids))):
        rows.append(dict(r, alias=names.get(r['config'], ''), source=source.get(r['config'], '')))
    P._write_table(run.out / 'probe.csv', rows)
    P._write_table(run.out / 'paired.csv', paired)
    if hyp.get('H6a', {}).get('holds') is not None:
        h = hyp['H6a']
        run.log(f'H6a: G(D{args.h6a_depth}) {h["G_d"]:.5f} vs G(F9) {h["G_f9"]:.5f}: diff {h["diff"]:+.5f} CI '
                f'{h["diff_ci"]}; use condition met: {h["use_condition_met"]}')
    out = dict(phase='E006b', registration='VOD-PREREG Amendment 6 (E006b)', diagnostic_only=True,
               n_images=len(ids), n_groups=len(set(zip(probe.fams, probe.groups))), excluded=probe.excluded,
               aliases=alias, f9=f9.label, f9_whitened=f9w.label, refs=args.refs, reused={c: source[c] for c in
                                                                                          reuse_wanted if c in source
                                                                                          and source[c] != 'computed'},
               p1d_ref={k: v for k, v in ref.items() if k != 'per'}, selection_check=sel_check, stats=stats_info,
               registered_d_rows=registered_d, d_rows_source=d_source,
               protocol_hash=H.protocol_hash(mine), table=table, paired=paired, hypotheses=hyp, meta=meta,
               not_run=not_run, complete=not not_run and all(c in complete_rows for c, _ in todo))
    if named or pair_dirs or not f9w_row:           # ALG-4 options (absent from a default, registered-E006b run)
        # review fix: such a run re-reads H6a / H6b on rows the registered E006b run read (or reused from it); it used
        # to carry E006b's registration and H6a registered True, i.e. look like a second registered read
        out['registration'] = ('NOT registered: a probe run with ALG-4 options (--sets-named / --pair-ref / '
                               '--no-f9w-row); its hypothesis reads repeat the registered E006b reads and are not '
                               'independent reads (the D rows are still the checked E006a prefixes)')
        for key in ('H6a', 'H6b'):
            if isinstance(hyp.get(key), dict):
                hyp[key].update(registered=False, note=f'{key} re-read in an unregistered ALG-4 probe run: not an '
                                                       'independent or registered read (the registered read is E006b)')
        out['alg4'] = dict(
            named_rows=named, named_rows_registered=False if named else None,
            named_rows_source=('explicit --sets-named drop sets: NOT registered E006a/E006b rows; a D-NSR (ALG-4) '
                               'read needs its own VOD-PREREG amendment') if named else None,
            named_params={nm: named_params(base, v) for nm, v in named.items()}, sets_check=sets_check,
            pair_refs=pref['recs'], pair_refs_ignored=pref['ignored'], pair_reused=pair_reused,
            pair_with=getattr(args, 'pair_with', 'auto'), pair_targets=targets, f9w_row=f9w_row,
            sources={c: source.get(c) for c in sorted(complete_rows)})
    return out


# --------------------------------------------------------------------------------------------------------------------
# ALG-4: D-NSR drop-set re-selection (module docstring; not registered)
# --------------------------------------------------------------------------------------------------------------------
def nsr(c) -> float:
    """NSR = (1 - c^2) / c^2 of a tap cosine c (dimensionless); inf (undefined) for c <= 0.
    Worked example: nsr(0.8) = 0.36 / 0.64 = 0.5625; nsr(1) = 0."""
    c = float(c)
    return (1.0 - c * c) / (c * c) if c > 0 else float('inf')


def nsr_array(c) -> np.ndarray:
    c = np.asarray(c, np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(c > 0, (1.0 - c * c) / (c * c), np.inf)


def _finite(v):
    return None if v is None or not math.isfinite(float(v)) else float(v)


def _json_safe(rec: dict) -> dict:
    return {k: (_finite(v) if isinstance(v, float) else v) for k, v in rec.items()}


def _ids_sha(ids: Sequence[str]) -> str:
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest()


def parse_sets(text, need_names: bool = False) -> Tuple[List[Tuple[str, List[int]]], dict]:
    """Drop sets '[name=]b1,b2,...;[name=]...'; a ';'-separated item '@path' reads a file with one set per line (or
    ';'-separated), blank lines and '#' comments ignored (`enumerate` writes such files), e.g.
    '@DIR/top_nsr_sum.sets;d17=19,6,5,13,22,18,21'. Returns ([(name, drops in the given order)], source record with
    each file's sha256). An unnamed set is named by its variant name ('S2+5+6'). Refused: no set, a non-integer block, an empty set,
    a block twice in a set, a name twice, the same set twice in any order (the trunk depends only on the set), a missing
    name when need_names, a name that is not [A-Za-z][A-Za-z0-9_.-]*, or one that reads as a row name (L, B, F9, F9+w,
    D<n>, S<b>+...)."""
    raw = str(text or '').strip()
    src: dict = dict(arg=raw, files=[])
    parts: List[str] = []
    for token in raw.split(';'):
        if token.strip().startswith('@'):
            path = Path(token.strip()[1:]).expanduser()
            body = path.read_text()
            src['files'].append(dict(file=str(path), sha256=hashlib.sha256(body.encode()).hexdigest()))
            parts += [p for line in body.splitlines() for p in line.split('#', 1)[0].split(';')]
        else:
            parts.append(token)
    if src['files']:
        src.update(file=src['files'][0]['file'], sha256=','.join(f['sha256'] for f in src['files']))
    out: List[Tuple[str, List[int]]] = []
    literal: List[str] = []
    names: Dict[str, str] = {}
    keys: Dict[frozenset, str] = {}
    for part in parts:
        part = part.strip()
        if not part:
            continue
        name, sep, body = part.partition('=')
        name = name.strip() if sep else None
        body = body if sep else part
        try:
            drops = [int(v) for v in body.split(',') if v.strip()]
        except ValueError:
            raise ValueError(f'set {part!r}: blocks must be integers') from None
        if not drops:
            raise ValueError(f'set {part!r} drops no block')
        if len(set(drops)) != len(drops):
            raise ValueError(f'set {part!r} names a block twice')
        if name is None:
            if need_names:
                raise ValueError(f'set {part!r} has no name (name=b1,b2,...)')
            name = variant_name(drops)
            literal.append(','.join(map(str, drops)))
        elif (not NAME_RE.fullmatch(name) or name in RESERVED_NAMES or re.fullmatch(r'D\d+', name)
              or SKIP_RE.fullmatch(name)):
            raise ValueError(f'set name {name!r}: use [A-Za-z][A-Za-z0-9_.-]*, not a row name (L, B, F9, D<n>, S...)')
        if name in names:
            raise ValueError(f'set name {name!r} used twice')
        key = frozenset(drops)
        if key in keys:
            raise ValueError(f'set {part!r} drops the same blocks as {keys[key]!r} (the trunk depends only on the set)')
        names[name], keys[key] = name, name
        out.append((name, drops))
        if len(literal) < len(out):
            literal.append(f'{name}={",".join(map(str, drops))}')
    if not out:
        raise ValueError('no drop set given')
    src['sets'] = literal            # the literal form: parse_sets(';'.join(src['sets'])) returns the same sets
    return out, src


def check_drop_sets(sets: Sequence[Tuple[str, Sequence[int]]], depth: int) -> None:
    """`prune greedy`'s candidate rule: only B1..B{depth-2} may be dropped (B0 and the last block are always kept)."""
    mid = set(range(1, depth - 1))
    for name, drops in sets:
        bad = sorted(set(int(b) for b in drops) - mid)
        if bad:
            raise ValueError(f'set {name}: blocks {bad} are not drop candidates B1..B{depth - 2} (B0 and B{depth - 1} '
                             'are always kept, as in prune greedy)')


def _early_sets(args, text, need_names: bool, cap_check: bool) -> Tuple[List[Tuple[str, List[int]]], dict]:
    """Syntax, candidate range (depth from --arch-l, else ViT-L's 24) and, for the ViT-L default, the Amendment 6
    parameter arithmetic against --cap: checked before any directory or record is created."""
    sets, src = parse_sets(text, need_names)
    depth = int((P._arch(args.arch_l) or {}).get('depth', 24))
    check_drop_sets(sets, depth)
    if cap_check and args.arch_l is None and not args.allow_over_cap:
        tab = {r['k']: r for r in cap_table(VITL_TRUNK, VITL_BLOCK, depth, args.non_trunk, args.cap)['rows']}
        over = [f'{n} (k = {len(d)}: total {tab[len(d)]["total"]:,})' for n, d in sets if not tab[len(d)]['meets_cap']]
        if over:
            raise ValueError(f'sets over the cap {args.cap:,} (trunk + --non-trunk {args.non_trunk:,}, Amendment 6 '
                             f'arithmetic): {over}; pass --allow-over-cap to score them as diagnostics')
    return sets, src


def named_rows(text, alias: Dict[str, str], depth: int) -> Tuple[Dict[str, str], List[Tuple[str, List[int]]]]:
    """probe --sets-named: {name: variant label}; a set equal to a D row's (any order) is refused."""
    if not text:
        return {}, []
    sets, _ = parse_sets(text, need_names=True)
    check_drop_sets(sets, depth)
    d_sets = {frozenset(drops_of(v)): a_ for a_, v in alias.items()}
    named: Dict[str, str] = {}
    for nm, dr in sets:
        if nm in alias:
            raise ValueError(f'--sets-named {nm}: the name of a D row')
        if frozenset(dr) in d_sets:
            raise ValueError(f'--sets-named {nm}: drops the same blocks as {d_sets[frozenset(dr)]} '
                             f'({alias[d_sets[frozenset(dr)]]}); the trunk depends only on the set')
        named[nm] = variant_name(dr)
    return named, sets


def named_params(base, label: str) -> dict:
    depth = len(base.blocks)
    prm = T.TyingBuilder(base).build(T.variant(label, depth)).unique_params()
    k = len(drops_of(label))
    return dict(config=label, k=k, n_blocks=depth - k, trunk=prm, total=prm + NON_TRUNK,
                meets_cap=bool(prm + NON_TRUNK <= TOTAL_CAP))


def _env_l_shas(d: Path) -> set:
    shas = set()
    for path in sorted(Path(d).glob('environment*.json')):
        env = json.loads(path.read_text())
        sha = ((env.get('weights') or {}).get('dinov2_vitl14') or {}).get('sha256')
        if sha:
            shas.add(sha)
    return shas


def _train_only(rows: Sequence[dict]) -> bool:
    def ok(r) -> bool:
        try:
            return r.get('role') in SELECTION_ROLES and TRAIN_BUCKETS[0] <= int(r.get('bucket')) <= TRAIN_BUCKETS[1]
        except (TypeError, ValueError):
            return False
    return bool(rows) and all(ok(r) for r in rows)


def check_sets_source(score_dir: Path, probe: H.ProbeSet, weights_sha: Dict[str, Optional[str]],
                      sets: Sequence[Tuple[str, Sequence[int]]]) -> dict:
    """probe --sets-from: the named sets were measured (complete rows) by a `prune score` run whose frames are all
    train-bucket frames, none in a probe (family, group), on this DINOv2-L (check_greedy_run's checks)."""
    d = Path(score_dir)
    s = json.loads((d / 'summary.json').read_text())
    if s.get('command') != 'score':
        raise ValueError(f'--sets-from {d}: not a prune score run (command {s.get("command")!r})')
    try:
        chk = check_greedy_run(d, probe, weights_sha)
    except ValueError as e:
        raise ValueError(f'--sets-from {d}: not a train-only measurement on these weights: {e}') from None
    measured = {frozenset(int(v) for v in str(r['drops']).split(',')): r for r in P.read_csv(d / 'score.csv')
                if str(r.get('complete')) == 'True'}
    missing = [nm for nm, dr in sets if frozenset(dr) not in measured]
    if missing:
        raise ValueError(f'--sets-from {d}: sets {missing} have no complete measurement in its score.csv')
    res = s.get('result') or {}
    chk.update(score_dir=str(d), score_status=s.get('status'), score_frames=res.get('frames'),
               score_protocol_hash=res.get('protocol_hash'),
               measured={nm: {k: measured[frozenset(dr)].get(k) for k in ('name', 'drops', 'nsr_sum', 'nsr4',
                                                                          'rel_mean', 'cos4', 'rank_nsr_sum')}
                         for nm, dr in sets})
    return chk


def load_pair_refs(dirs: Sequence[str], mine: dict, ids: Sequence[str], weights_b_sha: Optional[str] = None) -> dict:
    """Complete per-image G of the skip rows (S...) of other probe runs, through widthprune.load_probe_refs (prune /
    widthprune probe directories: the recorded protocol hash must equal this run's and re-derive from the recorded
    protocol; p1.py p1d directories: heal.load_p1d_ref's check). Only skip rows are used: their trunk is fixed by the
    drop set and the DINOv2-L sha256, both inside the hash; other rows (e.g. a '+w' row, whose whitening statistics
    the hash does not cover) are listed as ignored."""
    out = dict(per={}, alias={}, recs=[], dir_of={}, ignored=[])
    if not dirs:
        return out
    from research_reset.vodepth import widthprune as W      # lazy: widthprune imports this module
    per, alias, recs = W.load_probe_refs(list(dirs), mine, ids, weights_b_sha)
    dir_of: Dict[str, str] = {}
    for rec in recs:
        for c in rec.get('configs') or []:
            dir_of.setdefault(c, rec['dir'])
    skip = {c: v for c, v in per.items() if SKIP_RE.fullmatch(c)}
    out.update(per=skip, alias={c: a for c, a in alias.items() if c in skip}, recs=recs, dir_of=dir_of,
               ignored=sorted(set(per) - set(skip)))
    return out


def pair_targets(spec: str, named: Dict[str, str], alias: Dict[str, str], pref: dict) -> Dict[str, List[str]]:
    """{named row: rows it is paired with, besides F9}. 'auto': the skip rows with the same number of drops (same depth
    and parameter count): this run's D rows first, then the --pair-ref skip rows, one row per drop set, never a named
    set. Otherwise a comma list of D aliases, named aliases, --pair-ref aliases or config labels."""
    if not named:
        return {}
    named_sets = {frozenset(drops_of(v)) for v in named.values()}
    if str(spec).strip() == 'auto':
        out = {}
        for x in named.values():
            seen, ys = set(), []
            for y in list(alias.values()) + list(pref['per']):
                s = frozenset(drops_of(y))
                if len(s) == len(drops_of(x)) and s not in seen and s not in named_sets:
                    seen.add(s)
                    ys.append(y)
            out[x] = ys
        return out
    ys: List[str] = []
    for tok in [t.strip() for t in str(spec).split(',') if t.strip()]:
        if tok in alias:
            y = alias[tok]
        elif tok in named:
            y = named[tok]
        elif tok in alias.values() or tok in named.values() or tok in pref['per']:
            y = tok
        else:
            hits = sorted(c for c, a in pref['alias'].items() if a == tok)
            if len(hits) != 1:
                raise ValueError(f'--pair-with {tok!r}: {"ambiguous " + str(hits) if hits else "no such row"} (D rows '
                                 f'{sorted(alias)}, named {sorted(named)}, --pair-ref skip rows '
                                 f'{sorted(set(pref["alias"].values()) | set(pref["per"]))})')
            y = hits[0]
        if y not in ys:
            ys.append(y)
    return {x: [y for y in ys if y != x] for x in named.values()}


def score_frames(manifest: Path, args) -> Tuple[List[P.Frame], List[P.Frame], dict]:
    """(frames to score, the E006a selection frames, record). The E006a frames are rebuilt as `prune greedy` builds
    them (train, buckets 0-79, the first --n-images of the --balance subset by --subset-salt); --frames fid takes
    --fid-n-images of the remaining train frames by --fid-salt, as widthprune plan builds its fidelity frames."""
    skipped: List[dict] = []
    roles = [r for r in args.roles.split(',') if r]
    frames = P.load_frames(Path(manifest), None, _range(args.bucket_range), roles, None, P.SALT, None, skipped)
    check_selection_frames(frames)
    eligible = P.subset_counts(frames)
    pick = P.balanced_subset if args.balance else P.hashed_subset
    pool = pick(frames, args.pool or args.n_images, args.subset_salt)
    gframes = pool[:args.n_images] if args.n_images else pool
    shared: Optional[List[str]] = None
    if args.frames == 'greedy':
        use = list(gframes)
    else:
        taken = {f.id for f in gframes}
        g = {(f.dataset, f.group) for f in gframes}
        rest = [f for f in frames if f.id not in taken]
        if getattr(args, 'fid_groups', 'any') == 'disjoint':      # unregistered: held-out groups, not only frames
            rest = [f for f in rest if (f.dataset, f.group) not in g]
        use = pick(rest, args.fid_n_images, args.fid_salt)[:args.fid_n_images]
        if len(use) < args.fid_n_images:
            raise RuntimeError(f'only {len(use)} train frames left for --fid-n-images {args.fid_n_images} '
                               f'(--fid-groups {getattr(args, "fid_groups", "any")})')
        shared = sorted(f'{a}:{b}' for a, b in {(f.dataset, f.group) for f in use} & g)
    rec = dict(frames=args.frames, roles=roles, bucket_range=args.bucket_range, salt=args.subset_salt,
               balanced=bool(args.balance), pool=len(pool), n_greedy=len(gframes),
               greedy_ids_sha256=_ids_sha([f.id for f in gframes]),
               fid_salt=args.fid_salt if args.frames == 'fid' else None,
               fid_groups=getattr(args, 'fid_groups', 'any') if args.frames == 'fid' else None,
               n=len(use), by_family=P.subset_counts(use),
               n_groups=len({(f.dataset, f.group) for f in use}), eligible_by_family=eligible,
               shared_groups_with_greedy_frames=shared, n_shared_groups=None if shared is None else len(shared),
               manifest_records_not_ok=skipped, labels_read=False)
    return use, list(gframes), rec


def check_score_greedy(gdir: Path, mode: str, use_ids: Sequence[str], greedy_ids: Sequence[str], weights_l_sha: str,
                       tokens: int, tap_norm: str) -> Tuple[dict, Dict[frozenset, dict]]:
    """score --greedy: the E006a run lists train-bucket frames only, this run rebuilt exactly its frames (in order),
    the scored frames are those frames (--frames greedy) or disjoint from them (--frames fid), and it ran on the same
    DINOv2-L, tokens and tap norm. Returns (record, {drop set: greedy.csv row}) for the reproduction columns."""
    gdir = Path(gdir)
    s = json.loads((gdir / 'summary.json').read_text())
    gcfg = json.loads((gdir / 'config.json').read_text())
    gframes = P.read_csv(gdir / 'frames.csv')
    gids = [r['id'] for r in gframes]
    shas = _env_l_shas(gdir)
    problems = []
    if s.get('command') != 'greedy':
        problems.append('not_a_greedy_run')
    if not _train_only(gframes):
        problems.append('train_only')
    if gids != list(greedy_ids):
        problems.append('greedy_frames_match')
    if mode == 'greedy' and list(use_ids) != gids:
        problems.append('frames_match')
    if mode == 'fid' and set(use_ids) & set(gids):
        problems.append('disjoint')
    if not shas or shas != {weights_l_sha}:
        problems.append('weights_match')
    problems += [k for k, v in (('tokens', tokens), ('tap_norm', tap_norm)) if gcfg.get(k) != v]
    if problems:
        raise ValueError(f'E006a run {gdir} fails {problems} (frames listed {len(gids)}, rebuilt here '
                         f'{len(greedy_ids)}; DINOv2-L sha256 {sorted(shas)}, this run {str(weights_l_sha)[:12]})')
    measured: Dict[frozenset, dict] = {}
    for r in P.read_csv(gdir / 'greedy.csv'):
        measured.setdefault(frozenset(int(v) for v in json.loads(r['drops'])), r)
    rec = dict(greedy_dir=str(gdir), greedy_status=s.get('status'), greedy_device=gcfg.get('device'),
               greedy_frames=len(gids), frames_checked=mode, train_only=True, greedy_frames_match=True,
               weights_match=True, tokens=tokens, tap_norm=tap_norm)
    return rec, measured


def score_protocol(args, items: Sequence[P.Item], depth: int, weights_l_sha: Optional[str]) -> dict:
    """What determines a score row given the set: hashed (score_protocol_hash) so score runs stay comparable."""
    return dict(kind='prune score', criterion=SCORE_VERSION, frames=args.frames, images=[it.frame.id for it in items],
                tokens=args.tokens, tap_norm=args.tap_norm, tap_positions=[t - 1 for t in T.default_taps(depth)],
                candidates=[1, depth - 2], weights_l_sha256=weights_l_sha)


def score_protocol_hash(proto: dict) -> str:
    return hashlib.sha256(json.dumps(proto, sort_keys=True, default=str).encode()).hexdigest()


def check_score_resume(out: Path, ids: Sequence[str], weights_l_sha: Optional[str]) -> None:
    """Review fix: before a `score --resume` rewrites frames.csv or records its environment, the rows already in
    per_image.csv must have been measured on these images (in this order) with this DINOv2-L (the recorded
    score_protocol.json); otherwise ResumeRefused. run_score then compares the whole protocol hash."""
    out = Path(out)
    if not P.read_csv(out / 'per_image.csv'):
        return                                          # nothing measured yet: nothing to mix
    path = out / 'score_protocol.json'
    if not path.exists():
        raise ResumeRefused(f'--resume: {out} has per_image.csv rows but no score_protocol.json; they cannot be checked')
    old = json.loads(path.read_text()).get('protocol') or {}
    diff = [k for k, v in (('images', list(ids)), ('weights_l_sha256', weights_l_sha)) if old.get(k) != v]
    if diff:
        raise ResumeRefused(f'--resume: {diff} differ from the recorded score protocol of {out} (recorded DINOv2-L '
                            f'{str(old.get("weights_l_sha256"))[:12]}, now {str(weights_l_sha)[:12]}; recorded '
                            f'{len(old.get("images") or [])} images, now {len(ids)}); the earlier rows would be mixed '
                            'with rows of another protocol')


def paired_score(per_img: Dict[str, Dict[str, dict]], items: Sequence[P.Item], recs: Dict[str, dict], base: str,
                 draws: int, seed: int) -> List[dict]:
    """X - base for Sum NSR, NSR4 and rel_mean: point = the difference of the score.csv values; 95% percentile CI over
    p1.group_bootstrap draws (clustered by (family, group), stratified by family, paired across sets); per draw each
    NSR is taken of the resampled mean cosine."""
    ids = [it.frame.id for it in items]
    groups = [it.frame.group for it in items]
    fams = [it.frame.dataset for it in items]
    cols = {f'{lab}|{k}': np.array([float(per_img[lab][i][k]) for i in ids])
            for lab in recs for k in ('cos1', 'cos2', 'cos3', 'cos4', 'rel_mean')}
    boot = P.group_bootstrap(groups, cols, draws, seed, strata=fams)

    def stats(lab):
        n = [nsr_array(boot[f'{lab}|cos{t}']) for t in range(1, 5)]
        return dict(nsr_sum=n[0] + n[1] + n[2] + n[3], nsr4=n[3], rel_mean=boot[f'{lab}|rel_mean'])
    sb = stats(base)
    out = []
    for x in recs:
        if x == base:
            continue
        sx = stats(x)
        for crit in ENUM_CRITERIA:
            with np.errstate(invalid='ignore'):
                d = sx[crit] - sb[crit]
            fin = bool(np.isfinite(d).all())
            ci = P.ci(d) if fin else None
            out.append(dict(x=x, y=base, x_name=recs[x]['name'], y_name=recs[base]['name'], stat=crit,
                            point=_finite(recs[x][crit] - recs[base][crit]) if fin else None, ci=ci,
                            ub_below_zero=None if ci is None else bool(ci[1] < 0),
                            lb_above_zero=None if ci is None else bool(ci[0] > 0), n_images=len(ids),
                            n_groups=len(set(zip(fams, groups))), draws=draws, seed=seed,
                            note='' if fin else 'NSR undefined in some draws (a resampled mean cosine <= 0)'))
    return out


def run_score(run: P.Run, args, base, items: Sequence[P.Item], device, deadline: float,
              sets: Sequence[Tuple[str, List[int]]], weights_l_sha: Optional[str],
              greedy: Optional[Tuple[dict, Dict[frozenset, dict]]] = None) -> dict:
    """Tap fidelity (rule-2 / P1b measurement, p1._fidelity_phase, phase 'score') of each explicit drop set against
    untied L on the given train frames, plus c_t, NSR_t, Sum NSR and the ranks (module docstring)."""
    depth = len(base.blocks)
    check_drop_sets(sets, depth)
    builder = T.TyingBuilder(base)
    L = builder.build(T.variant('L', depth))
    trunks: Dict[str, T.Trunk] = {}
    info: Dict[str, dict] = {}
    for name, drops in sets:
        label = variant_name(drops)
        trunks[label] = builder.build(T.variant(label, depth))
        prm = trunks[label].unique_params()
        info[label] = dict(name=name, config=label, drops=','.join(map(str, drops)),
                           drops_sorted=','.join(map(str, sorted(drops))), k=len(drops), n_blocks=depth - len(drops),
                           trunk_params=prm, total_params=prm + args.non_trunk,
                           meets_cap=bool(prm + args.non_trunk <= args.cap))
    over = [f'{v["name"]}: total {v["total_params"]:,}' for v in info.values() if not v['meets_cap']]
    if over and not args.allow_over_cap:
        raise ValueError(f'sets over the cap (measured trunk + --non-trunk {args.non_trunk:,} > --cap {args.cap:,}): '
                         f'{over}; pass --allow-over-cap to score them as diagnostics')
    proto = score_protocol(args, items, depth, weights_l_sha)
    phash = score_protocol_hash(proto)
    prior = P.read_csv(run.out / 'per_image.csv') if run.resume else []
    ppath = run.out / 'score_protocol.json'
    if prior:                       # review fix: rows of an earlier invocation are reused only under the same hash
        old = json.loads(ppath.read_text()) if ppath.exists() else {}
        if old.get('hash') != phash:
            was, now = old.get('protocol') or {}, json.loads(json.dumps(proto, default=str))
            keys = sorted(k for k in set(was) | set(now) if was.get(k) != now.get(k))
            raise ResumeRefused(f'--resume: score protocol hash {str(old.get("hash"))[:12]} recorded, '
                                f'{phash[:12]} now (differing keys {keys}); the earlier rows cannot be reused')
    P.atomic_json(ppath, dict(protocol=proto, hash=phash))
    done = {(r['phase'], r['config'], r['image']) for r in prior}
    rows = list(prior)
    P.check_guards(run, device, args.max_rss_gb)
    t0 = time.time()
    run.log(f'score: {len(trunks)} sets x {len(items)} {args.frames} train frames ({len(done)} rows reused)')
    ok = P._fidelity_phase(run, 'score', trunks, L, items, device, args.tap_norm, rows, done, deadline,
                           args.max_rss_gb)
    ids = [it.frame.id for it in items]
    idset = set(ids)
    mine = [r for r in rows if r['phase'] == 'score' and r['config'] in trunks and r['image'] in idset]
    table = P.summarise_fidelity(mine)
    recs: Dict[str, dict] = {}
    for name, drops in sets:
        label = variant_name(drops)
        v = table.get(label) or {}
        rec = dict(info[label], n_images=int(v.get('n_images', 0)), complete=bool(v.get('n_images') == len(items)))
        if v:
            rec.update({k: v[k] for k in SCORE_KEYS})
            n = [nsr(v[f'cos{t}']) for t in range(1, 5)]
            rec.update({f'nsr{t}': n[t - 1] for t in range(1, 5)}, nsr_sum=float(sum(n)),
                       nsr_defined=bool(all(math.isfinite(x) for x in n)))
        recs[label] = rec
    done_recs = [r for r in recs.values() if r['complete']]
    ranking: Dict[str, List[str]] = {}
    for crit in ENUM_CRITERIA:      # ties: the sorted drop tuple
        ordered = sorted(done_recs, key=lambda r: (r[crit], tuple(int(b) for b in r['drops_sorted'].split(','))))
        ranking[crit] = [r['name'] for r in ordered]
        for i, r in enumerate(ordered, 1):
            r[f'rank_{crit}'] = i
    repro: Dict[str, float] = {}
    if greedy is not None:          # the same set as measured by E006a (any order; the trunk depends only on the set)
        _, measured = greedy
        for r in recs.values():
            m = measured.get(frozenset(int(b) for b in r['drops'].split(',')))
            if m is None:
                continue
            r.update(e006a_step=int(m['step']), e006a_config=m['config'], e006a_rel_mean=float(m['rel_mean']),
                     e006a_nsr_sum=float(sum(nsr(float(m[f'cos{t}'])) for t in range(1, 5))))
            if args.frames == 'greedy' and r['complete']:
                r['e006a_max_abs_diff'] = max(abs(float(m[k]) - r[k]) for k in SCORE_KEYS)
                repro[r['name']] = r['e006a_max_abs_diff']
    P._write_table(run.out / 'score.csv', list(recs.values()))
    paired: List[dict] = []
    if args.baseline:
        base_label = next(variant_name(d) for n, d in sets if n == args.baseline)
        complete = {lab: r for lab, r in recs.items() if r['complete']}
        if base_label in complete and len(complete) > 1:
            per_img: Dict[str, Dict[str, dict]] = {}
            for r in mine:
                per_img.setdefault(r['config'], {})[r['image']] = r
            paired = paired_score(per_img, items, complete, base_label, args.draws, args.boot_seed)
            P._write_table(run.out / 'paired.csv', paired)
    for r in sorted(done_recs, key=lambda r: r['rank_nsr_sum']):
        run.log(f'{r["name"]} ({r["config"]}): Sum NSR {r["nsr_sum"]:.4f}, NSR4 {r["nsr4"]:.4f}, cos '
                f'{[round(r[f"cos{t}"], 4) for t in range(1, 5)]}, rel_mean {r["rel_mean"]:.5f}')
    incomplete = [r['name'] for r in recs.values() if not r['complete']]
    return dict(phase='ALG-4 score', diagnostic_only=True,
                registration=('not registered: ALG-4 (D-NSR) set scores are train-frame tap-fidelity diagnostics; a '
                              'D-NSR selection or read needs its own VOD-PREREG amendment'),
                criterion=('c_t = mean over images of the mean patch-token cosine of the normalised tap t vs untied L; '
                           'NSR_t = (1 - c_t^2) / c_t^2 (undefined for c_t <= 0); Sum NSR = sum_t NSR_t; rel_mean = '
                           'rule 2 / P1b'), frames=args.frames, n_images=len(items), images=ids,
                n_groups=len({(it.frame.dataset, it.frame.group) for it in items}),
                sets=[_json_safe(r) for r in recs.values()], ranking=ranking,
                best={c: (ranking[c][0] if ranking[c] else None) for c in ENUM_CRITERIA}, baseline=args.baseline,
                paired=paired, e006a=None if greedy is None else greedy[0], e006a_reproduction=repro,
                protocol_hash=phash, cap=dict(non_trunk=args.non_trunk, cap=args.cap,
                                              allow_over_cap=bool(args.allow_over_cap)),
                seconds=time.time() - t0, not_run=[] if ok else ['score (images after the deadline)'],
                incomplete=incomplete, complete=bool(ok and not incomplete))


def load_greedy_surrogate(gdir: Path) -> dict:
    """E006a records the surrogate needs: every single drop at step 1, every pair with the step-1 drop c1 at step 2,
    the greedy order, its train-only frames.csv. Raises ValueError otherwise."""
    gdir = Path(gdir)
    s = json.loads((gdir / 'summary.json').read_text())
    if s.get('command') != 'greedy':
        raise ValueError(f'{gdir} is not a prune greedy run (command {s.get("command")!r})')
    res = s.get('result') or {}
    order = [int(v) for v in res.get('order') or []]
    if len(order) < 2:
        raise ValueError(f'{gdir}: greedy order {order} does not reach step 2 (the surrogate needs steps 1 and 2)')
    if not _train_only(P.read_csv(gdir / 'frames.csv')):
        raise ValueError(f'{gdir}: frames.csv is missing or lists a frame that is not a train-bucket frame')
    rows = P.read_csv(gdir / 'greedy.csv')
    s1 = {int(r['candidate']): r for r in rows if int(r['step']) == 1}
    s2 = {int(r['candidate']): r for r in rows if int(r['step']) == 2}
    if not s1:
        raise ValueError(f'{gdir}: greedy.csv has no step-1 rows')
    depth = int(next(iter(s1.values()))['n_blocks']) + 1
    cands = list(range(1, depth - 1))
    c1 = order[0]
    chosen = [k for k, r in s1.items() if str(r.get('chosen')) == '1']
    problems = []
    if sorted(s1) != cands:
        problems.append(f'step 1 candidates {sorted(s1)} != B1..B{depth - 2}')
    if chosen != [c1]:
        problems.append(f'step-1 chosen {chosen} != order[0] {c1}')
    if sorted(s2) != [k for k in cands if k != c1]:
        problems.append(f'step 2 candidates {sorted(s2)} != B1..B{depth - 2} without B{c1}')
    if any(set(json.loads(r['drops'])) != {c1, k} for k, r in s2.items()):
        problems.append('a step-2 row is not {c1, k}')
    if len({r['n_images'] for r in list(s1.values()) + list(s2.values())}) != 1:
        problems.append('steps 1 and 2 were not measured on the same number of images')
    if problems:
        raise ValueError(f'{gdir}: {problems}')
    with open(gdir / 'greedy.csv', 'rb') as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return dict(dir=str(gdir), summary=s, order=order, rows=rows, s1=s1, s2=s2, depth=depth, cands=cands, c1=c1,
                n_images=int(next(iter(s1.values()))['n_images']), greedy_csv_sha256=sha, weights=sorted(_env_l_shas(gdir)))


def surrogate_arrays(g: dict) -> Tuple[np.ndarray, np.ndarray]:
    """N[k, t-1] = N_k,t and G[k, t-1] = g_k,t (module docstring); G[c1] = 0 and rows of unused indices are 0."""
    depth, c1 = g['depth'], g['c1']
    N = np.zeros((depth, 4))
    G = np.zeros((depth, 4))
    for k, r in g['s1'].items():
        N[k] = [nsr(float(r[f'cos{t}'])) for t in range(1, 5)]
    for k, r in g['s2'].items():
        G[k] = [nsr(float(r[f'cos{t}'])) - N[c1, t - 1] - N[k, t - 1] for t in range(1, 5)]
    if not (np.isfinite(N).all() and np.isfinite(G).all()):
        raise ValueError('a step-1 or step-2 tap cosine is <= 0: NSR undefined, no surrogate')
    return N, G


def surrogate_predict(combos, N: np.ndarray, G: np.ndarray, c1: int) -> Dict[str, np.ndarray]:
    """Predicted S_t, c^_t, rel^_t, rel_mean^, Sum NSR^ and NSR4^ of every row of `combos` (n x k block indices)."""
    combos = np.atleast_2d(np.asarray(combos, np.int64))
    has = (combos == c1).any(1)
    tot = N[combos].sum(1) + has[:, None] * G[combos].sum(1)
    c = 1.0 / np.sqrt(1.0 + np.maximum(tot, 0.0))
    rel = 2.0 * (1.0 - c)
    return dict(nsr=tot, cos=c, rel=rel, rel_mean=rel.mean(1), nsr_sum=tot.sum(1), nsr4=tot[:, 3], contains_c1=has)


def _pred_row(pred: Dict[str, np.ndarray], i: int) -> dict:
    out = {f'pred_cos{t}': float(pred['cos'][i, t - 1]) for t in range(1, 5)}
    out.update({f'pred_rel{t}': float(pred['rel'][i, t - 1]) for t in range(1, 5)})
    out.update(pred_rel_mean=float(pred['rel_mean'][i]))
    out.update({f'pred_nsr{t}': float(pred['nsr'][i, t - 1]) for t in range(1, 5)})
    out.update(pred_nsr_sum=float(pred['nsr_sum'][i]))
    return out


def run_enumerate(run: P.Run, args, g: dict) -> dict:
    """Every k-drop subset of B1..B{depth-2} under the surrogate; top --top by each criterion (module docstring)."""
    depth, c1, cands, k = g['depth'], g['c1'], g['cands'], int(args.k)
    if not 1 <= k <= len(cands):
        raise ValueError(f'--k {k} outside 1..{len(cands)}')
    n_sub = math.comb(len(cands), k)
    if n_sub > args.max_subsets:
        raise ValueError(f'C({len(cands)}, {k}) = {n_sub:,} subsets > --max-subsets {args.max_subsets:,}')
    cap_rows = (((g['summary'].get('result') or {}).get('params') or {}).get('rows') or [])
    cap_row = next((r for r in cap_rows if int(r.get('k', -1)) == k), None)
    meets = None if cap_row is None else bool(cap_row.get('meets_cap'))
    if meets is False and not args.allow_over_cap:
        raise ValueError(f'k = {k} ({cap_row.get("name")}: total {cap_row.get("total"):,}) does not meet the cap; pass '
                         '--allow-over-cap to rank such sets anyway')
    N, G = surrogate_arrays(g)
    t0 = time.time()
    combos = np.fromiter(itertools.chain.from_iterable(itertools.combinations(cands, k)), np.int64,
                         n_sub * k).reshape(n_sub, k)
    pred = surrogate_predict(combos, N, G, c1)
    keys = tuple(combos[:, j] for j in range(k - 1, -1, -1))      # np.lexsort: the last key is the primary one
    order_g = g['order']
    gset = sorted(order_g[:k]) if len(order_g) >= k else None
    gidx = int(np.flatnonzero((combos == np.array(gset)).all(1))[0]) if gset else None
    rows, top, ranks = [], {}, {}
    for crit in ENUM_CRITERIA:
        order = np.lexsort(keys + (pred[crit],))
        if gidx is not None:
            ranks[crit] = int(np.flatnonzero(order == gidx)[0]) + 1
        lines = [f'# {SURROGATE_WARNING}', f'# top {args.top} {k}-drop sets by predicted {crit} (prune enumerate on '
                                           f'{g["dir"]}; greedy.csv sha256 {g["greedy_csv_sha256"][:12]})']
        top[crit] = []
        for rank, i in enumerate(order[:args.top], 1):
            drops = [int(v) for v in combos[i]]
            row = dict(kind='SURROGATE', criterion=crit, rank=rank, name=f'{crit}_{rank:02d}',
                       drops=','.join(map(str, drops)), config=variant_name(drops), k=k, n_blocks=depth - k,
                       contains_c1=bool(pred['contains_c1'][i]), gamma_applied=bool(pred['contains_c1'][i]),
                       **_pred_row(pred, i), measured=False)
            rows.append(row)
            top[crit].append(row)
            lines.append(f'{row["name"]}={row["drops"]}')
        (run.out / f'top_{crit}.sets').write_text('\n'.join(lines) + '\n')
    P._write_table(run.out / 'enumerate.csv', rows)
    P._write_table(run.out / 'inputs.csv', [dict(kind='MEASURED (E006a)', block=b, single=variant_name([b]),
                                                 pair=variant_name([c1, b]) if b != c1 else '',
                                                 **{f'N{t}': float(N[b, t - 1]) for t in range(1, 5)},
                                                 **{f'g{t}': (float(G[b, t - 1]) if b != c1 else '')
                                                    for t in range(1, 5)}) for b in cands])
    calib = []
    for j in range(1, len(order_g) + 1):
        ch = [r for r in g['rows'] if int(r['step']) == j and str(r.get('chosen')) == '1']
        if not ch:
            break
        m = ch[0]
        p = surrogate_predict([sorted(order_g[:j])], N, G, c1)
        meas = [nsr(float(m[f'cos{t}'])) for t in range(1, 5)]
        pr = _pred_row(p, 0)
        calib.append(dict(k=j, drops=','.join(map(str, order_g[:j])), name=f'D{depth - j}', in_fit=bool(j <= 2),
                          **{f'meas_cos{t}': float(m[f'cos{t}']) for t in range(1, 5)},
                          **{f'pred_cos{t}': pr[f'pred_cos{t}'] for t in range(1, 5)},
                          meas_nsr_sum=float(sum(meas)), pred_nsr_sum=pr['pred_nsr_sum'], meas_nsr4=meas[3],
                          pred_nsr4=pr['pred_nsr4'],
                          nsr4_ratio=(meas[3] / pr['pred_nsr4']) if pr['pred_nsr4'] > 0 else None,
                          meas_rel_mean=float(m['rel_mean']), pred_rel_mean=pr['pred_rel_mean']))
    P._write_table(run.out / 'calibration.csv', calib)
    greedy_set = None
    if gidx is not None:
        greedy_set = dict(drops=','.join(map(str, order_g[:k])), name=f'D{depth - k}', rank=ranks,
                          **_pred_row(pred, gidx), measured=next((c for c in calib if c['k'] == k), None))
    for crit in ENUM_CRITERIA:
        best = top[crit][0]
        run.log(f'SURROGATE best by {crit}: ({best["drops"]}) predicted Sum NSR {best["pred_nsr_sum"]:.3f}, NSR4 '
                f'{best["pred_nsr4"]:.3f}, cos4 {best["pred_cos4"]:.3f}, rel_mean {best["pred_rel_mean"]:.3f}'
                + (f'; greedy D{depth - k} ranks {ranks[crit]}' if crit in ranks else ''))
    run.log(SURROGATE_WARNING)
    return dict(phase='ALG-4 enumerate', kind='SURROGATE', warning=SURROGATE_WARNING, surrogate=SURROGATE,
                registration='not registered: a ranking by a surrogate is a planning aid, never a read',
                greedy_dir=g['dir'], greedy_csv_sha256=g['greedy_csv_sha256'], greedy_status=g['summary'].get('status'),
                greedy_weights_l_sha256=g['weights'], greedy_n_images=g['n_images'], c1=c1, depth=depth,
                candidates=cands, k=k, n_subsets=n_sub, top_n=args.top, cap_row=cap_row, meets_cap=meets,
                top={c: [{kk: r[kk] for kk in ('name', 'drops', 'pred_nsr_sum', 'pred_nsr4', 'pred_rel_mean',
                                               'pred_cos1', 'pred_cos2', 'pred_cos3', 'pred_cos4')} for r in v]
                     for c, v in top.items()},
                greedy_set=greedy_set, calibration=calib, seconds=time.time() - t0,
                files=['enumerate.csv', 'inputs.csv', 'calibration.csv'] + [f'top_{c}.sets' for c in ENUM_CRITERIA])


def cmd_enumerate(args, argv: Sequence[str]) -> int:
    try:                            # refused before any directory or record is created
        if args.top < 1:            # review fix: a negative --top used to write every set but the last |top| ones
            raise ValueError(f'--top {args.top}: give at least 1')
        g = load_greedy_surrogate(Path(args.greedy))
    except (ValueError, OSError, KeyError) as e:
        raise SystemExit(f'prune enumerate refused: {e}')
    base_env = _base_env()
    out = P.allocate_dir(args.exp_id, args.name, False, args.experiments_root)
    run = Run(out, argv, dict(vars(args)))
    status, result, rc = 'failed', {}, 1
    try:
        P.atomic_json(out / 'environment.json', P.environment(torch.device('cpu'), {}, [], _code_extra(), base_env))
        result = run_enumerate(run, args, g)
        status, rc = 'complete', 0
    except KeyboardInterrupt:
        status, rc = 'interrupted', 130
        result = dict(error='KeyboardInterrupt')
    except Exception as e:      # noqa: BLE001  (status and traceback recorded, non-zero exit)
        status, rc = 'failed', 1
        result = dict(error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        P.atomic_json(out / 'summary.json', dict(status=status, command='enumerate', experiment=out.name,
                                                 elapsed_s=time.time() - run.t0, result=result))
        run.write_progress(status=status)
        run.log(f'prune enumerate {status}: {out}')
        run.close()
    return rc


# --------------------------------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------------------------------
def _ints(text) -> List[int]:
    return [int(v) for v in str(text).split(',') if str(v).strip()]


def _base_env() -> dict:
    if USE_ASSETS:
        try:            # the build's single source of scratch paths, caps and ledger (as p1.main)
            from research_reset.vodepth import assets as A
            A.setup()
            return A.environment()
        except Exception as e:      # noqa: BLE001  (recorded; the local fallback sets the same variables)
            P.scratch_env()
            return {'assets_error': f'{type(e).__name__}: {e}'}
    P.scratch_env()
    return {}


def _check_resume_config(out: Path, config: dict) -> None:
    path = out / 'config.json'
    if not path.exists():
        return
    old = json.loads(path.read_text())
    new = json.loads(json.dumps(config, default=P._jsonable))
    for k, v in NEW_DEFAULTS.items():       # a run started before an option existed ran with its default
        if k not in old and k in new:
            old[k] = v
    diff = sorted(k for k in set(old) | set(new) if k not in RESUME_FREE and old.get(k) != new.get(k))
    if diff:
        raise SystemExit(f'--resume with a different configuration: {diff}')


def _code_extra() -> dict:
    try:
        from research_reset.vodepth import teacher_eval as TE
        return dict(vodepth_sha256_recursive=TE.vodepth_digest(), reasoned_ideas_sha256=TE.reasoned_ideas_sha256())
    except Exception as e:      # noqa: BLE001
        return dict(vodepth_sha256_recursive=f'error: {e}')


def execute(args, argv: Sequence[str]) -> int:
    if args.cmd == 'greedy':        # refused before any directory or record is created
        try:
            check_selection_args([r for r in args.roles.split(',') if r], _range(args.bucket_range))
        except ValueError as e:
            raise SystemExit(f'prune greedy refused: {e}')
    if args.cmd == 'score':         # train-only frames and valid sets, refused before any directory or record
        try:
            check_selection_args([r for r in args.roles.split(',') if r], _range(args.bucket_range))
            sets, src = _early_sets(args, args.sets, need_names=False, cap_check=True)
            if args.baseline is not None and args.baseline not in [n for n, _ in sets]:
                raise ValueError(f'--baseline {args.baseline!r} is not one of the sets {[n for n, _ in sets]}')
            # review fix: the --fid-* options select --frames fid frames only; with --frames greedy (the default)
            # they were ignored, so e.g. '--fid-groups disjoint' alone scored the E006a selection frames
            ignored = [f'--{k.replace("_", "-")}' for k, v in SCORE_FID_DEFAULTS.items() if getattr(args, k) != v]
            if args.frames != 'fid' and ignored:
                raise ValueError(f'{ignored} apply to --frames fid only (this run scores --frames {args.frames})')
        except (ValueError, OSError) as e:
            raise SystemExit(f'prune score refused: {e}')
        args.sets_resolved = ';'.join(src['sets'])        # recorded in config.json: a resume must score the same sets
        args.sets_file_sha256 = src.get('sha256')
    # review fix: --pair-with names the targets of --sets-named rows; without them it was accepted and ignored
    if args.cmd == 'probe' and str(getattr(args, 'pair_with', 'auto') or 'auto').strip() != 'auto' \
            and not getattr(args, 'sets_named', None):
        raise SystemExit(f'prune probe refused: --pair-with {args.pair_with!r} pairs --sets-named rows; none given')
    if args.cmd == 'probe' and (getattr(args, 'sets_named', None) or getattr(args, 'sets_from', None)):
        try:
            if not args.sets_named:
                raise ValueError('--sets-from needs --sets-named')
            _, src = _early_sets(args, args.sets_named, need_names=True, cap_check=False)
        except (ValueError, OSError) as e:
            raise SystemExit(f'prune probe refused: {e}')
        args.sets_named_resolved = ';'.join(src['sets'])
        args.sets_named_file_sha256 = src.get('sha256')
    base_env = _base_env()
    torch.manual_seed(args.seed)
    if args.resume and args.exp_id:
        _check_resume_config(args.experiments_root / f'{args.exp_id}_{args.name}', vars(args))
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
        extra = dict(dtype='float32', **_code_extra())
        if args.cmd == 'greedy':
            skipped: List[dict] = []
            roles = [r for r in args.roles.split(',') if r]
            frames = P.load_frames(Path(args.manifest), None, _range(args.bucket_range), roles, None, P.SALT, None,
                                   skipped)
            check_selection_frames(frames)
            eligible = P.subset_counts(frames)
            pick = P.balanced_subset if args.balance else P.hashed_subset
            pool = pick(frames, args.pool or args.n_images, args.subset_salt)
            frames = pool[:args.n_images] if args.n_images else pool
            items, failures = prepare_rgb(frames, args.tokens)
            run.log(f'greedy: {len(items)} train frames prepared, RGB only ({sum(eligible.values())} eligible '
                    f'{eligible}; subset {P.subset_counts(frames)}; {len(failures)} failed to load)')
            if failures or not items:
                raise RuntimeError(f'selection frames failed to load (every registered frame is needed): {failures}')
            P._write_table(out / 'frames.csv', [dict(id=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                                                     bucket=it.frame.bucket, role=it.frame.role,
                                                     path=str(it.frame.path), grid=list(it.grid)) for it in items])
            env_path = out / ('environment.json' if not (args.resume and (out / 'environment.json').exists())
                              else f'environment.resume{int(run.t0)}.json')
            P.atomic_json(env_path, P.environment(device, weights, frames, extra, base_env))
            base = T.load_dinov2(weights_l, 'vit_large', torch.float32, P._arch(args.arch_l)).to(device)
            result = run_greedy(run, base, items, device, args.tap_norm, args.max_k, deadline, args.max_rss_gb,
                                _ints(args.p1d_depths))
            result['subset'] = dict(salt=args.subset_salt, balanced=bool(args.balance), pool=len(pool),
                                    n=len(frames), by_family=P.subset_counts(frames), eligible_by_family=eligible,
                                    manifest_records_not_ok=skipped, roles=roles, bucket_range=args.bucket_range,
                                    labels_read=False)
        elif args.cmd == 'score':
            sets, _ = parse_sets(args.sets_resolved)
            use, gframes, sub = score_frames(Path(args.manifest), args)
            frames = list(use)
            items, failures = prepare_rgb(use, args.tokens)
            run.log(f'score: {len(items)} {args.frames} train frames prepared, RGB only (subset {sub["by_family"]}, '
                    f'{sub["n_groups"]} groups; {len(failures)} failed to load)')
            if failures or not items:
                raise RuntimeError(f'score frames failed to load (every frame is needed): {failures}')
            env = P.environment(device, weights, frames, extra, base_env)
            sha = env['weights']['dinov2_vitl14']['sha256']
            if args.resume:             # review fix: before this invocation rewrites frames.csv or records anything
                check_score_resume(out, [it.frame.id for it in items], sha)
            P._write_table(out / 'frames.csv', [dict(id=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                                                     bucket=it.frame.bucket, role=it.frame.role, use=args.frames,
                                                     path=str(it.frame.path), grid=list(it.grid)) for it in items])
            env_path = out / ('environment.json' if not (args.resume and (out / 'environment.json').exists())
                              else f'environment.resume{int(run.t0)}.json')
            P.atomic_json(env_path, env)
            greedy = (check_score_greedy(Path(args.greedy), args.frames, [f.id for f in use],
                                         [f.id for f in gframes], sha, args.tokens, args.tap_norm)
                      if args.greedy else None)
            base = T.load_dinov2(weights_l, 'vit_large', torch.float32, P._arch(args.arch_l)).to(device)
            result = run_score(run, args, base, items, device, deadline, sets, sha, greedy)
            result['subset'] = sub
            result['sets_source'] = dict(arg=args.sets, file_sha256=args.sets_file_sha256, sets=args.sets_resolved)
        else:
            env_path = out / ('environment.json' if not (args.resume and (out / 'environment.json').exists())
                              else f'environment.resume{int(run.t0)}.json')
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
    except ResumeRefused as e:      # review fix: the earlier invocation's records stay as they were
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
        run.log(f'prune {args.cmd} {status}: {out}')
        run.close()
    return rc


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python -m research_reset.vodepth.prune', description=__doc__.split('\n')[0])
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
        p.add_argument('--experiments-root', type=Path, default=P.EXPERIMENTS, help=argparse.SUPPRESS)
        p.add_argument('--arch-l', default=None, help=argparse.SUPPRESS)  # JSON DinoVisionTransformer kwargs (tests)

    g = sub.add_parser('greedy', help='E006a: greedy depth-pruning order on train-bucket frames')
    common(g, 'e006a_greedy')
    g.add_argument('--roles', default='train', help='selection role (train only; anything else is refused)')
    g.add_argument('--bucket-range', default=f'{TRAIN_BUCKETS[0]}-{TRAIN_BUCKETS[1]}')
    g.add_argument('--n-images', type=int, default=48)
    g.add_argument('--pool', type=int, default=48)
    g.add_argument('--balance', action=argparse.BooleanOptionalAction, default=True)
    g.add_argument('--subset-salt', default=P.FID_SALT)
    g.add_argument('--max-k', type=int, default=MAX_K)
    g.add_argument('--p1d-depths', default=','.join(map(str, P1D_DEPTHS)), help='D_n rows named for p1d/probe')

    v = sub.add_parser('variants', help='print the D_n variant names of an E006a run (p1d --variants format)')
    v.add_argument('--greedy', required=True, help='E006a experiment directory')
    v.add_argument('--depths', default=','.join(map(str, P1D_DEPTHS)))
    v.add_argument('--format', default='p1d', choices=('p1d', 'lines', 'json'))
    v.add_argument('--out', default=None, help='also write the text to this file')

    p = sub.add_parser('probe', help='E006b: zero-shot P1d probe of D_n and whitened F9 vs reused L, B, F9')
    common(p, 'e006b_probe')
    p.add_argument('--greedy', default=None, help='E006a experiment directory (source of the D_n names)')
    p.add_argument('--d-variants', default=None, help=argparse.SUPPRESS)  # explicit S names matching --depths
    p.add_argument('--depths', default=','.join(map(str, P1D_DEPTHS)))
    p.add_argument('--h6a-depth', type=int, default=H6A_DEPTH)
    p.add_argument('--p1d-ref', default=None, help='VOD-E004_p1d_probe directory (L, B, F9 reused if it matches)')
    p.add_argument('--refs', default='reuse', choices=('reuse', 'recompute'))
    p.add_argument('--weights-b', default=None, help='DINOv2-B .pth (only with --refs recompute)')
    p.add_argument('--arch-b', default=None, help=argparse.SUPPRESS)
    p.add_argument('--f9-rank', type=int, default=64)
    p.add_argument('--f9-mode', default='i3split', choices=T.MODES)
    # the VOD-E004 p1d protocol (its config.json values)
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
    # whitening statistics: the fidelity subset as VOD-E004 p1c defined it
    p.add_argument('--stats-salt', default=P.FID_SALT)
    p.add_argument('--stats-n-images', type=int, default=104)
    p.add_argument('--stats-pool', type=int, default=104)
    p.add_argument('--stats-balance', action=argparse.BooleanOptionalAction, default=False)
    # ALG-4 (D-NSR) rows; every default reproduces the registered E006b run
    p.add_argument('--sets-named', default=None,
                   help="extra drop-set rows 'name=b1,b2,...;...' or @file (unregistered; flagged in summary.json)")
    p.add_argument('--sets-from', default=None,
                   help='prune score directory that measured the --sets-named sets (train-only and weights check)')
    p.add_argument('--pair-ref', default=None,
                   help='probe directories (comma-separated): their skip rows are reused and paired, only under an '
                        'equal protocol hash')
    p.add_argument('--pair-with', default='auto',
                   help="'auto' (the skip rows with as many drops as each named set) or aliases / config labels")
    p.add_argument('--f9w-row', action=argparse.BooleanOptionalAction, default=True,
                   help='compute the whitened F9 row (registered E006b: yes)')

    s = sub.add_parser('score', help='ALG-4: measure explicit drop sets (c_t, rel_t, NSR_t) on train frames')
    common(s, 'alg4_score')
    s.add_argument('--sets', required=True, help="drop sets '[name=]b1,b2,...;...' or @file (one set per line)")
    s.add_argument('--frames', default='greedy', choices=SCORE_FRAMES,
                   help="greedy: the 48 E006a selection frames; fid: 48 train frames disjoint from them "
                        "(salt 'vod1-wpfid', the Amendment 10 width fidelity frames)")
    s.add_argument('--greedy', default=None,
                   help='E006a directory: checks its frames, weights, tokens and tap norm; reproduces its rows')
    s.add_argument('--roles', default='train', help='train only; anything else is refused')
    s.add_argument('--bucket-range', default=f'{TRAIN_BUCKETS[0]}-{TRAIN_BUCKETS[1]}')
    s.add_argument('--n-images', type=int, default=48, help='E006a selection frames (as prune greedy)')
    s.add_argument('--pool', type=int, default=48)
    s.add_argument('--balance', action=argparse.BooleanOptionalAction, default=True)
    s.add_argument('--subset-salt', default=P.FID_SALT)
    s.add_argument('--fid-n-images', type=int, default=SCORE_FID_DEFAULTS['fid_n_images'],
                   help='--frames fid: frames disjoint from the E006a ones')
    s.add_argument('--fid-salt', default=SCORE_FID_DEFAULTS['fid_salt'])
    s.add_argument('--fid-groups', default=SCORE_FID_DEFAULTS['fid_groups'], choices=('any', 'disjoint'),
                   help="any: the registered vod1-wpfid frames (may share groups with E006a's); disjoint: only "
                        "frames of groups E006a did not use (unregistered; the real cohort has 28 such frames)")
    s.add_argument('--baseline', default=None, help='a set name: paired differences of every other set against it')
    s.add_argument('--draws', type=int, default=10000)
    s.add_argument('--boot-seed', type=int, default=P.BOOT_SEED)
    s.add_argument('--non-trunk', type=int, default=NON_TRUNK)
    s.add_argument('--cap', type=int, default=TOTAL_CAP)
    s.add_argument('--allow-over-cap', action='store_true', help='score sets over the cap (diagnostic)')

    e = sub.add_parser('enumerate', help='ALG-4: rank every k-drop set by the additive NSR SURROGATE (E006a steps 1-2)')
    e.add_argument('--greedy', required=True, help='E006a experiment directory')
    e.add_argument('--k', type=int, default=24 - H6A_DEPTH, help='blocks dropped (7 = D17)')
    e.add_argument('--top', type=int, default=10)
    e.add_argument('--max-subsets', type=int, default=2_000_000)
    e.add_argument('--allow-over-cap', action='store_true')
    e.add_argument('--exp-id', default=None, help='VOD-E### (default: next free number)')
    e.add_argument('--name', default='alg4_enum')
    e.add_argument('--experiments-root', type=Path, default=P.EXPERIMENTS, help=argparse.SUPPRESS)
    return ap


def main(argc: int, *argv: str) -> int:
    args = build_parser().parse_args(list(argv[1:]))
    if args.cmd == 'variants':
        return cmd_variants(args)
    if args.cmd == 'enumerate':
        return cmd_enumerate(args, list(argv[1:]))
    return execute(args, list(argv[1:]))


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
