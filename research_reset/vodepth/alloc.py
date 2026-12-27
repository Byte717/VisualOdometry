"""VO-Depth tie allocation tools: per-block input statistics, the PS-tie gate (ALG-2 Stage A), water-filled per-matrix
LoRA ranks (ALG-3) and their exchange rates. Never downloads anything; never calls torch.cuda (devices through
depthModelMax/v5/backend.py); loads DINOv2 weights weights-only (tying.load_dinov2).

Plan of record: the 2026-12-24 algorithm synthesis, ALG-2 (PS-tie at r101, Stage A gate) and ALG-3 (water-filled ranks
at T2's bytes, with per-matrix untie and caps at r*). NOT REGISTERED: every number written here is an unregistered
diagnostic until a VOD-PREREG amendment registers the gate, the allocation and its reads. Statistics, selection and
exchange rates use train-bucket frames only (role 'train', group buckets 0-79, salt 'vod1'); no label is ever read.

Notation (one item = one tied pair p = (a, b) and one matrix m in {qkv, proj, fc1, fc2})
  W_a, W_b    out x in weights; block b I3-aligned to block a (tying.compute_alignment, weights only), as i3split does.
  D           W_a - W_b (out x in).
  C_u, mu_u   input second moment E[x x^T] (in x in, units activation^2) and mean E[x] of matrix m in block u (block b's
              in its aligned coordinates: tying.align_stats / align_means), over every token (CLS included) of the
              statistics frames (tying.collect_input_stats, as heal --whiten on collects them).
  Ridges      meanC: psd_sqrt's eps x mean eigenvalue of Cbar = (C_a + C_b)/2, eps = 1e-6 (the builder's, so T2's).
              ps / psc: C_u' = C_u + eps tr(C_u)/in I (tying.ridge_spd); psc on Sigma_u = C_u - mu_u mu_u^T.
  Metric M    meanC: M = (Cbar + lam I)/2.   ps: M = P = C_a' (C_a' + C_b')^-1 C_b' (tying.parallel_sum).
              psc: P of the ridged centred Sigma_u.
  sigma_i     singular values of D M^(1/2), descending, i = 1..k, k = min(out, in).
  c(r)        components kept by the 2r split at LoRA rank r: r_a + r_b = min(2r, k) (tying.application_ranks).
  J(r)        sum_u tr(E_u C_u E_u^T) (+ the bias terms for psc), units output^2, summed over both applications. For the
              2r split J(r) = sum_{i > c(r)} sigma_i^2: exact for ps / psc (tying.ps_tie info J) and for meanC on the
              ridged statistics (meanC: E_a = -E_b = R/2, so J = tr(R (Cbar + lam I) R^T)/2).
  N           (tr(W_a C_a W_a^T) + tr(W_b C_b W_b^T)) / 2: mean output energy of the two applications (uncentred,
              unridged; invariant under the I3 alignment).
  rho(r)      J(r) / N, dimensionless; rho(untie) = 0 (both original matrices kept).
  cost        parameters beyond the shared out x in, exactly tying.spec_trunk_params' accounting: rank r ->
              (r_a + r_b)(out + in) (both LoRAs); untie -> out x in (the second full matrix).
  r*          floor(out in / (2 (out + in))) (tying.break_even_rank): ViT-L qkv 384, proj 256, fc1 / fc2 409.

`stats` (MPS or CPU): C_u, mu_u and token counts for the four matrix inputs of the listed blocks (--blocks all = every
  block; F9 = its 18 tied blocks), on --n-images train frames picked by heal.select_stats_frames (p1.balanced_subset
  over the families, salt --salt; 48 with salt 'vod1-fid120' = the E006a / E010 statistics frames). --exclude-stats
  FILE removes the frames (--exclude-scope frames, default) or every (family, group) (--exclude-scope groups) of another
  statistics file first, so e.g. `--exclude-stats <in-sample file> --salt vod1-wpfid` gives Amendment 10's 48 disjoint
  train frames. Frame-disjoint sets from 11 groups per family share groups; the overlap is recorded, never hidden.
  The images are heal.stats_input (RGB only, p1.preprocess, no augmentation) and the collector is
  tying.collect_input_stats(with_means=True), the code heal --whiten on uses, so C is bit-identical to heal's on the
  same frames. Output: heal's 'vod-heal-stats-v2' file (heal.save_stats; fp32 C, float64 mu, counts; stats_sha256 and
  means_sha256 in its meta; ~80 MB per ViT-L block) in the campaign scratch (--out-dir, default
  <scratch>/vod/alloc/<experiment>/input_stats.pt), with its path, bytes and sha256 in summary.json (ledger row).
  Memory guards every 8 images; the campaign disk cap is checked before writing.

`psgate` (ALG-2 Stage A, CPU): for every item at rank r (default 101) build meanC (eps 1e-6), ps and psc
  (tying.build_tie) from the IN-SAMPLE statistics (--stats) and evaluate tying.pair_objective (no ridge; bias terms
  included for psc) on (i) the in-sample and (ii) the HELD-OUT statistics (--heldout, frame-disjoint train frames).
    h = 1 - J_ps / J_meanC    per item, on each statistics set.
  eps rule: per construction, the ONE eps of --eps-grid (default 1e-6, 1e-4, 1e-2) minimising the mean over items of
  J_ho(eps) / J_meanC,ho (ties: smaller eps); it is the value a heal run would pass as --ps-eps. Choosing eps on the
  held-out set that the gate then reads is a 3-point selection on that set (mild optimism, recorded).
  Gate: median over items of held-out h at the chosen eps >= 0.05 -> PASS (else FAIL: spend no probe read).
  psc row: median over items of 1 - J_psc,ho / J_ps,ho (each at its chosen eps) >= 0.05 -> a T2-PSc read is warranted.
  Worked example (tying.py docstring): in = 2, r = 0, D = I, C_a = diag(1, 0.01), C_b = diag(0.01, 1):
  J_meanC = 0.505, J_ps = tr P = 2 x 0.01/1.01 = 0.0198, h = 0.961.
  One pair at a time (two fc2 C_u are 4096^2 float64 = 134 MB each per statistics set); rows go to psgate.csv as they
  are computed (--resume skips done items).

`waterfill` (ALG-3, CPU; the solve itself takes milliseconds): full spectra sigma_i (no extrapolation) of every item in
  --metric (meanC | ps | psc; ps / psc with --ps-eps), normalised to rho(r), then the multiple-choice knapsack
    maximise sum_pm w_pm (rho_pm(0) - rho_pm(choice_pm))   s.t.   sum_pm cost_pm(choice_pm) <= B,
  one choice per item among rank 0..r* and untie; w_pm = 1, or the exchange rates of --rates (a `rates` JSON).
  B (--budget): 'uniform' (default) = the LoRA parameters of uniform --uniform-rank (101: 9 pairs x 2 applications x
  101 x 16,384 = 29,786,112 for ViT-L F9, trunk 220,908,544); 'cap' = --trunk-cap (221,021,839 = VOD-PREREG total cap
  248,176,158 - 27,154,319 non-trunk) minus the rank-0 trunk; or an integer. Solved EXACTLY by dynamic programming
  over parameter units of g = gcd of every option cost (ViT-L: 2,048, so B = 14,544 units); a cost that --granularity
  does not divide is rounded up (feasible, exact only for the rounded problem; recorded). Certificates: the greedy
  solution on the upper concave hulls (<= DP) and the LP-relaxation bound (>= DP) are reported with the gap.
  Uniform --uniform-rank is evaluated as a feasible point of the same problem and reported (the DP can only beat it).
  VOD-E023 (Amendment 23) TB0r: the integer budget Lambda re-solves the same problem at more LoRA bytes, e.g.
  `--budget 37129728` (= 29,786,112 + 7,343,616, the bytes block 0's width pruning to keep 512 frees) with
  `--width-credit 7343616`: the tied trunk is 191,122,432 + 37,128,192 = 228,250,624 and the deployed trunk (block 0 at
  keep 512) 228,250,624 - 7,343,616 = 220,907,008 <= --trunk-cap; the credit only enters the cap check (and budget
  'cap'), never the DP. On the E020 ps spectra (in48, eps 1e-4, w = 1) it gives Phi_in = 0.448405 (E020: 0.594683),
  fc2 ranks 19 / 8 / 32 / 77 / 80 / 124 / 177 / 167 / 148 and proj untied in pairs 11-12 .. 17-18 (rank-map entry
  digest ba4fd8da0e40...; ALG2 synthesis tb0r_map.json reproduced exactly).
  Outputs: rank_map.json in heal's --rank-map schema (default_rank = --uniform-rank, every item listed, ranks 0..r*
  or "untie"; checked by tying.parse_rank_map / check_rank_map_caps and counted by tying.spec_trunk_params, which must
  equal the rank-0 trunk + the DP cost and stay <= --trunk-cap), waterfill.csv (one row per item) and spectra.json.
  Worked example (2 items, B = 8): item 1 costs {r0: 0, r1: 4, untie: 6} with rho {1.0, 0.3, 0}; item 2 the same
  costs with rho {0.5, 0.1, 0}. (r1, r1): cost 8, gain 0.7 + 0.4 = 1.1; (untie, r0): cost 6, gain 1.0; (r0, untie):
  0.5; (untie, r1): cost 10 > 8. Optimum (r1, r1).

`rates` (MPS later; CPU in the tests): per item, the trunk with ONLY that matrix tied at --rank (default 32; i3split,
  whitened, --metric) and everything else untied: tying.variant('P<a>-<b>') with a rank map that unties the pair's
  other three matrices (an untied matrix keeps both original matrices, so every other application is exact; equal to
  F9 with every other (pair, matrix) untied). Its tap fidelity vs untied L on --n-images train frames (48 with salt
  'vod1-fid120' = the 48 E006a frames): p1.compare per image (rel_k = relative MSE of the 'ln'-normalised patch tokens
  at tap k, cos_k, rel_mean = mean over the 4 taps), averaged over images.
    w_pm = measure_pm(r) / rho_pm(r)   (measure = rel_mean, or nsr_sum = sum_t (1 - c_t^2)/c_t^2 of the mean cosines),
  i.e. the tap error per unit of normalised local residual, used by waterfill --rates. Worked example: rel_mean 0.012
  at rho(32) = 0.02 -> w = 0.6; moving that item to rho(64) = 0.012 is then worth 0.6 x 0.008 = 0.0048 rel_mean.
  --linearity 'a-b:m,...' also measures those items at --linearity-ranks (16, 64): the least-squares log-log slope of
  measure against rho over the ranks; outside 0.7-1.3 the linear rate is flagged (use the measured curves instead).
  Additivity across items is an assumption (tie errors were measured to compound super-additively).

Records (as prune / widthprune / calib): config.json, command.txt, stdout.txt, stderr.txt, environment.json (device,
weights sha256, code digests), progress.json, events.jsonl (phase events of this experiment; the campaign events.jsonl
is not written), frames.csv, per-subcommand tables, and summary.json {status complete | partial | stopped | aborted |
interrupted | failed, command, experiment, protocol, protocol_sha256, result}; exit 0 | 0 | 3 | 3 | 130 | 1.
protocol = every knob and input digest that determines the numbers (statistics file sha256 and content digests, frame
id digests, weights sha256, ranks, eps, budget, ...), so two runs are comparable iff their protocol_sha256 are equal.
--resume continues an experiment only with the same configuration (memory / time limits may change) and, for psgate /
rates, the same inputs: inputs.json (statistics file sha256s, DINOv2-L sha256, rates frame digest) is recorded before
the first row; a resume whose inputs differ while rows exist is refused (status resume_refused, exit 1,
summary.refused<t>.json; the earlier records stay untouched).
Memory guards (VOD-PREREG §3): --max-rss-gb (RSS and MPS driver), --min-free-pct 20, --max-swap-growth-mib 768.

CLI (repository root, shared env active; M = the cohort frames.jsonl)
  python -m research_reset.vodepth.alloc stats --manifest M --exp-id VOD-E0NN --name stats_in48 --device mps
  python -m research_reset.vodepth.alloc stats --manifest M --exp-id VOD-E0NN --name stats_ho48 --device mps \
      --exclude-stats <in-sample input_stats.pt> --salt vod1-wpfid
  python -m research_reset.vodepth.alloc psgate --stats IN.pt --heldout HO.pt --exp-id VOD-E0NN --name psgate
  python -m research_reset.vodepth.alloc waterfill --stats IN.pt --metric ps --exp-id VOD-E0NN --name wf_ps
  python -m research_reset.vodepth.alloc rates --stats IN.pt --manifest M --metric ps --exp-id VOD-E0NN --name rates
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
from functools import reduce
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
TRUNK_CAP = 221_021_839                 # VOD-PREREG: total cap 248,176,158 - non-trunk 27,154,319 (prune constants)
UNIFORM_RANK = 101                      # T2: F9 r101 whitened (Amendment 10 (iii))
GATE_RANK = 101
EPS_GRID = (1e-6, 1e-4, 1e-2)
MEANC_EPS = 1e-6                        # tying.TyingBuilder default eps: the meanC ridge T2 was built with
GATE_H = 0.05                           # ALG-2: median held-out h >= 0.05, else no probe read
PSC_MARGIN = 0.05                       # ALG-2: T2-PSc only if its held-out J is >= 5% below PS
RATES_RANK = 32
LINEARITY_RANKS = (16, 64)
LINEARITY_BAND = (0.7, 1.3)
MEASURES = ('rel_mean', 'nsr_sum')
METRICS = T.TIE_METRICS                 # meanC | ps | psc
LAYOUTS = ('F9', 'F8', 'T24')
GUARD_EVERY = 8
MAX_DP_UNITS = 1_000_000                # DP table width cap (ViT-L F9 at the T2 budget needs 14,545)
RATES_FORMAT = 'vod-alloc-rates-v1'
SPECTRA_FORMAT = 'vod-alloc-spectra-v1'
STATS_FILE = H.STATS_FILE
RESUME_FREE = ('resume', 'max_minutes', 'max_rss_gb', 'min_free_pct', 'max_swap_growth_mib', 'threads')
STATUS_RC = {'complete': 0, 'partial': 0, 'stopped': 3, 'aborted': 3, 'interrupted': 130, 'failed': 1,
             'resume_refused': 1}
INPUTS_FILE = 'inputs.json'             # review fix: input identities a --resume must match (psgate, rates)
NEW_OPTION_DEFAULTS = dict(width_credit=0, iso_phi=None)  # VOD-E023 / E024 options (a resume of an older run
#                                                           compares them at the default)
ISO_GRID = 1_000_000                    # --iso-phi trunk grid (Amendment 23, HYBiso)
COMPOSED_FORMAT = 'vod-alloc-composed-v1'
COMPOSED_PAIRS = '5-6,7-8,9-10,11-12,13-14,15-16,17-18'  # Amendment 23: F9 pairs (5,6)..(17,18) composed, (1,2) (3,4) not
COMPOSED_KAPPAS = (4096, 3584, 3072, 2560, 2048, 1536)
COMPOSED_R1 = (0, 10, 15, 25, 50, 75, 101, 150, 206, 250, 300, 'untie')
COMPOSED_R2 = (0, 15, 50, 101, 150, 200, 300, 'untie')
T0_TRUNK = 220_908_544                  # VOD-E023 T0 (T-ps+wf): HYB221's trunk bound
GH_NODES = 80                           # Gauss-Hermite nodes of the GELU moments (hyb_pair_q)
COMPOSED_FIELDS = ['pair', 'kappa', 'r1', 'fc2', 'cost', 'params', 'e1_in', 'e1_ho', 'e2_in', 'e2_ho', 'e_in', 'e_ho',
                   'keep_sha256']
TB0_WIDTH_CREDIT = 3_584 * 2_049        # VOD-E023 TB0: block 0 MLP 4096 -> 512 units = 7,343,616 parameters
PSGATE_FIELDS = ['pair', 'a', 'b', 'matrix', 'out', 'in', 'rank', 'construction', 'eps', 'J_in', 'J_ho', 'h_in',
                 'h_ho', 'J_ridged', 'ridge_a', 'ridge_b', 'psd_projected_a', 'psd_projected_b', 'seconds']
RATE_FIELDS = ['config', 'pair', 'matrix', 'rank', 'image', 'dataset', 'group', 'rel1', 'rel2', 'rel3', 'rel4',
               'rel_mean', 'cos1', 'cos2', 'cos3', 'cos4', 'cls1', 'cls2', 'cls3', 'cls4']


class Stopped(RuntimeError):
    """--max-minutes reached before a result that cannot be partial (stats)."""


class ResumeRefused(ValueError):
    """Review fix: a --resume whose inputs (statistics file contents, DINOv2-L weights, frames) differ from those of the
    invocation that wrote the earlier rows; status resume_refused, summary.refused<t>.json, earlier records untouched."""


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
        last = re.sub(r'(-m )research_reset\.vodepth\.p1(?=\s|$)', r'\1research_reset.vodepth.alloc', last, count=1)
        path.write_text(head + sep + last + '\n')

    def event(self, kind: str, **kw) -> None:
        """One line of <experiment>/events.jsonl (append-only, flushed)."""
        rec = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), kind=kind, **kw)
        with open(self.out / 'events.jsonl', 'a') as f:
            f.write(json.dumps(rec, default=P._jsonable) + '\n')
            f.flush()
            os.fsync(f.fileno())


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


def _code_extra() -> dict:
    try:
        from research_reset.vodepth import teacher_eval as TE
        return dict(vodepth_sha256_recursive=TE.vodepth_digest(), reasoned_ideas_sha256=TE.reasoned_ideas_sha256())
    except Exception as e:      # noqa: BLE001
        return dict(vodepth_sha256_recursive=f'error: {e}')


def _check_resume_config(out: Path, config: dict) -> None:
    """--resume needs the same configuration (RESUME_FREE excepted). An option added later (NEW_OPTION_DEFAULTS) that
    is absent from an older config.json compares equal at its default (which reproduces the older behaviour)."""
    path = out / 'config.json'
    if not path.exists():
        return
    old = json.loads(path.read_text())
    new = json.loads(json.dumps(config, default=P._jsonable))
    new = {k: v for k, v in new.items() if not (k in NEW_OPTION_DEFAULTS and k not in old
                                                and v == NEW_OPTION_DEFAULTS[k])}
    diff = sorted(k for k in set(old) | set(new) if k not in RESUME_FREE and old.get(k) != new.get(k))
    if diff:
        raise SystemExit(f'--resume with a different configuration: {diff}')


def check_resume_inputs(run: P.Run, inputs: dict, rows_file: str) -> None:
    """Review fix: the rows a --resume reuses (rows_file) must come from the same inputs. config.json only pins the
    PATHS, so a statistics file replaced at the same path (or DINOv2-L resolved from another $VOD_DINOV2_L) would mix
    rows of two protocols under the new protocol_sha256. The first invocation records `inputs` (file sha256s, weights
    sha256, frame digests) in inputs.json before it writes any row; a resume whose inputs differ while rows exist
    raises ResumeRefused before anything is (re)written (with no row yet there is nothing to mix: re-recorded)."""
    path = run.out / INPUTS_FILE
    new = json.loads(json.dumps(inputs, sort_keys=True, default=P._jsonable))
    has_rows = bool(P.read_csv(run.out / rows_file))
    if path.exists():
        old = json.loads(path.read_text()).get('inputs') or {}
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        if not diff:
            return
        if has_rows:
            raise ResumeRefused(f'--resume: inputs {diff} differ from those recorded in {path} by the invocation that '
                                f'wrote {rows_file}; its rows would be mixed with rows of another protocol')
    elif has_rows:
        raise ResumeRefused(f'--resume: {run.out / rows_file} has rows but no {INPUTS_FILE}; they cannot be checked')
    P.atomic_json(path, dict(inputs=new, rows_file=rows_file, time=time.strftime('%Y-%m-%dT%H:%M:%S%z')))


def protocol_sha256(proto: dict) -> str:
    return hashlib.sha256(json.dumps(proto, sort_keys=True, default=P._jsonable).encode()).hexdigest()


def _ids_sha(ids: Sequence[str]) -> str:
    return hashlib.sha256('\n'.join(ids).encode()).hexdigest()


def _num(v):
    """A CSV cell back to a number (None for '')."""
    if v is None or v == '':
        return None
    if isinstance(v, (int, float)):
        return v
    try:
        return json.loads(v)
    except ValueError:
        return v


def _median(xs) -> Optional[float]:
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return float(np.median(xs)) if xs else None


def _mean(xs) -> Optional[float]:
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return float(np.mean(xs)) if xs else None


# --------------------------------------------------------------------------------------------------------------------
# Pairs, layouts, statistics files
# --------------------------------------------------------------------------------------------------------------------
def layout_spec(layout: str, depth: int, rank=0, metric: str = 'meanC', ps_eps: float = T.PS_EPS, rank_map=(),
                f8_untie: Optional[str] = None) -> T.TieSpec:
    """The whitened i3split TieSpec of a tied layout (heal.make_spec, --init aligned+split --whiten on)."""
    f8 = T.parse_pairs(f8_untie)[0] if f8_untie else None
    return H.make_spec(layout, depth, rank, 'aligned+split', None, f8, whiten=True, tie_metric=metric,
                       ps_eps=ps_eps if metric != 'meanC' else T.PS_EPS, rank_map=rank_map)


def parse_blocks(text: str, depth: int, f8_untie: Optional[str] = None) -> List[int]:
    """'all' -> every block; a layout name (F9 | F8 | T24) -> its tied blocks; else '1-18' / '1,2,5' (ranges)."""
    text = str(text).strip()
    if text == 'all':
        return list(range(depth))
    if text in LAYOUTS:
        return H.tied_blocks(layout_spec(text, depth, f8_untie=f8_untie))
    out = set()
    for part in filter(None, (s.strip() for s in text.split(','))):
        if '-' in part:
            lo, hi = (int(v) for v in part.split('-'))
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    bad = sorted(k for k in out if not 0 <= k < depth)
    if bad or not out:
        raise ValueError(f'--blocks {text!r}: blocks {bad} outside 0..{depth - 1}' if bad else f'--blocks {text!r}')
    return sorted(out)


def load_moments(path) -> dict:
    """A heal statistics file (format v1 or v2; heal.save_stats / alloc stats), memory-mapped when possible (only the
    pairs being processed are paged in), weights-only. The content digests must equal the ones in its meta.
    Returns dict(path, format, stats, means (None for v1), counts, meta, bytes, file_sha256)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'{path}: no such statistics file')
    try:
        obj = torch.load(str(path), map_location='cpu', weights_only=True, mmap=True)
    except RuntimeError:            # mmap needs the zipfile format; any other file is loaded normally
        obj = torch.load(str(path), map_location='cpu', weights_only=True)
    if not isinstance(obj, dict) or obj.get('format') not in (H.STATS_FORMAT, H.STATS_FORMAT_V2):
        raise ValueError(f'{path}: not a heal / alloc input-statistics file')
    stats = {int(k): dict(v) for k, v in obj['stats'].items()}
    meta = dict(obj.get('meta', {}))
    if H.stats_sha256(stats) != meta.get('stats_sha256'):
        raise ValueError(f'{path}: statistics digest differs from the one recorded in the file')
    means = counts = None
    if obj['format'] == H.STATS_FORMAT_V2:
        means = {int(k): dict(v) for k, v in obj['means'].items()}
        counts = {int(k): dict(v) for k, v in obj.get('counts', {}).items()}
        if H.means_sha256(means) != meta.get('means_sha256'):
            raise ValueError(f'{path}: input-means digest differs from the one recorded in the file')
    return dict(path=str(path), format=obj['format'], stats=stats, means=means, counts=counts, meta=meta,
                bytes=path.stat().st_size, file_sha256=T.sha256_file(path))


def moments_identity(mom: dict) -> dict:
    """What identifies a statistics file in a protocol: file sha256, content digests, frames, blocks, tokens."""
    meta = mom['meta']
    ids = list(meta.get('frame_ids') or [])
    return dict(file_sha256=mom['file_sha256'], format=mom['format'], stats_sha256=meta.get('stats_sha256'),
                means_sha256=meta.get('means_sha256'), n_frames=len(ids), frame_ids_sha256=_ids_sha(ids),
                blocks=meta.get('blocks'), tokens=meta.get('tokens'), salt=meta.get('salt'),
                weights_l_sha256=meta.get('weights_l_sha256'))


def check_moments(mom: dict, blocks: Sequence[int], weights_sha: Optional[str], need_means: bool = False,
                  what: str = 'statistics') -> None:
    """Refuse a statistics file that lacks a needed block or matrix, was computed on other DINOv2-L weights, or (psc)
    has no input means."""
    st = mom['stats']
    missing = sorted(k for k in blocks if k not in st or set(st[k]) != set(T.MATRICES))
    if missing:
        raise ValueError(f'{what} {mom["path"]}: no statistics for blocks {missing}')
    got = mom['meta'].get('weights_l_sha256')
    if weights_sha and got and got != weights_sha:
        raise ValueError(f'{what} {mom["path"]}: computed on DINOv2-L sha256 {got[:12]}, this run loads '
                         f'{weights_sha[:12]}')
    if need_means:
        mu = mom['means']
        if mu is None or any(k not in mu or set(mu[k]) != set(T.MATRICES) for k in blocks):
            raise ValueError(f'{what} {mom["path"]} (format {mom["format"]!r}) has no per-block input means: psc '
                             f'needs a {H.STATS_FORMAT_V2!r} file (alloc stats writes one)')


def pair_moments(builder: T.TyingBuilder, mom: dict, a: int, b: int, aligned: bool = True):
    """(C_a, C_b, mu_a, mu_b) float64 per matrix for pair (a, b), block b in its I3-aligned coordinates (the builder's
    alignment): exactly TyingBuilder.pair_stats / pair_means, for any statistics file. mu None without means."""
    st, mu = mom['stats'], mom['means']
    Ca = {m: st[a][m].to(torch.float64) for m in T.MATRICES}
    Cb = {m: st[b][m].to(torch.float64) for m in T.MATRICES}
    mua = mub = None
    if mu is not None and a in mu and b in mu:
        mua = {m: mu[a][m].to(torch.float64) for m in T.MATRICES}
        mub = {m: mu[b][m].to(torch.float64) for m in T.MATRICES}
    if aligned:
        al = builder.alignment(a, b)
        Cb = T.align_stats(Cb, al, builder.H)
        if mub is not None:
            mub = T.align_means(mub, al, builder.H)
    return Ca, Cb, mua, mub


def train_frames(manifest: Path, run: Optional[P.Run] = None) -> Tuple[List[P.Frame], dict]:
    """Train-role frames of buckets 0-79 (p1.load_frames, bucket recomputed) whose RGB loads, as heal's train stream
    (failures recorded, never silently dropped)."""
    skipped: List[dict] = []
    frames = P.load_frames(Path(manifest), None, H.TRAIN_BUCKETS, ['train'], None, P.SALT, None, skipped)
    ok, failed = [], []
    for f in frames:
        try:
            H.load_rgb(f.path)
            ok.append(f)
        except Exception as e:      # noqa: BLE001
            failed.append(dict(id=f.id, path=str(f.path), error=f'{type(e).__name__}: {e}'))
    if run is not None and failed:
        run.log(f'{len(failed)} train frames failed to load (recorded): {failed[:3]}')
    return ok, dict(n=len(ok), by_family=P.subset_counts(ok), load_failures=failed, manifest_records_not_ok=skipped)


def group_overlap(frames: Sequence[P.Frame], other: Sequence[Tuple[str, str]]) -> dict:
    """(family, group) units shared by `frames` and another frame set (frame-disjoint sets can share groups)."""
    og = {(str(d), str(g)) for d, g in other}
    fg = [(str(f.dataset), str(f.group)) for f in frames]
    shared = sorted({g for g in fg if g in og})
    return dict(n_frames=len(fg), n_frames_sharing_a_group=sum(1 for g in fg if g in og), n_groups=len(set(fg)),
                n_other_groups=len(og), n_shared_groups=len(shared), shared_groups=[f'{a}:{b}' for a, b in shared])


# --------------------------------------------------------------------------------------------------------------------
# Item maths: spectra, options, the multiple-choice knapsack
# --------------------------------------------------------------------------------------------------------------------
def output_energy(Wa: torch.Tensor, Wb: torch.Tensor, Ca: torch.Tensor, Cb: torch.Tensor) -> float:
    """N = (tr(W_a C_a W_a^T) + tr(W_b C_b W_b^T)) / 2."""
    return 0.5 * (T.whitened_error(Wa, Ca) + T.whitened_error(Wb, Cb))


def item_spectrum(Wa: torch.Tensor, Wb: torch.Tensor, Ca: torch.Tensor, Cb: torch.Tensor, metric: str = 'meanC',
                  eps: Optional[float] = None, mu_a: Optional[torch.Tensor] = None,
                  mu_b: Optional[torch.Tensor] = None) -> dict:
    """sigma_i^2 (descending, float64 numpy) of D M^(1/2) in the construction metric (module docstring), so that the
    2r split at rank r leaves J(r) = sum_{i > c(r)} sigma_i^2, plus N and the ridge record. float64 on the CPU."""
    Wa, Wb = Wa.to(torch.float64), Wb.to(torch.float64)
    Ca, Cb = Ca.to(torch.float64), Cb.to(torch.float64)
    D = Wa - Wb
    N = output_energy(Wa, Wb, Ca, Cb)
    if metric == 'meanC':
        e = MEANC_EPS if eps is None else float(eps)
        S, _ = T.psd_sqrt((Ca + Cb) / 2, e)
        sigma2 = torch.linalg.svdvals(D @ S) ** 2 / 2
        info = dict(metric='meanC', eps=e, ridge='psd_sqrt: eps x mean eigenvalue of Cbar', psd_projected_a=None,
                    psd_projected_b=None)
    elif metric in ('ps', 'psc'):
        e = T.PS_EPS if eps is None else float(eps)
        A, B = Ca, Cb
        if metric == 'psc':
            if mu_a is None or mu_b is None:
                raise ValueError('psc spectra need the input means of both applications')
            A = A - torch.outer(mu_a.to(torch.float64), mu_a.to(torch.float64))
            B = B - torch.outer(mu_b.to(torch.float64), mu_b.to(torch.float64))
        A, lam_a, pa = T.ridge_spd(A, e)
        B, lam_b, pb = T.ridge_spd(B, e)
        Pm, _ = T.parallel_sum(A, B)
        del A, B
        Ph, _ = T._spd_sqrt_pair(Pm)
        del Pm
        sigma2 = torch.linalg.svdvals(D @ Ph) ** 2
        info = dict(metric=metric, eps=e, ridge='C_u + eps tr(C_u)/in I' + (' on Sigma_u' if metric == 'psc' else ''),
                    ridge_a=lam_a, ridge_b=lam_b, psd_projected_a=pa, psd_projected_b=pb)
    else:
        raise ValueError(f'metric {metric!r} not in {METRICS}')
    s2 = np.sort(sigma2.numpy().astype(np.float64))[::-1].copy()
    if not (math.isfinite(N) and N > 0):
        raise ValueError(f'output energy N = {N}: no input energy for this item')
    return dict(sigma2=s2, N=float(N), out=int(D.shape[0]), inp=int(D.shape[1]), **info)


def tails(sigma2: np.ndarray) -> np.ndarray:
    """t[c] = sum_{i >= c} sigma2[i] (0-based; c = components kept), t[k] = 0; summed from the smallest term."""
    s = np.asarray(sigma2, dtype=np.float64)
    out = np.zeros(len(s) + 1)
    out[:-1] = np.cumsum(s[::-1])[::-1]
    return out


def components(rank: int, out: int, inp: int) -> int:
    ra, rb = T.application_ranks(rank, out, inp, True)
    return ra + rb


def rho_at(spec: dict, rank) -> float:
    """rho(rank) = J(rank) / N of one item's spectrum record (rank 'untie' -> 0)."""
    if rank == T.UNTIE:
        return 0.0
    t = tails(spec['sigma2'])
    c = min(components(int(rank), spec['out'], spec['inp']), len(t) - 1)
    return float(t[c] / spec['N'])


def item_options(out: int, inp: int, sigma2: np.ndarray, N: float, w: float = 1.0) -> List[dict]:
    """Every option of one item: rank r = 0..r* and untie, with cost (tying's accounting), rho and gain
    w (rho(0) - rho(option))."""
    t = tails(sigma2)
    rho0 = float(t[0] / N)
    opts = []
    for r in range(T.break_even_rank(out, inp) + 1):
        c = components(r, out, inp)
        rho = float(t[min(c, len(t) - 1)] / N)
        opts.append(dict(choice=r, components=c, cost=c * (out + inp), rho=rho, gain=w * (rho0 - rho)))
    opts.append(dict(choice=T.UNTIE, components=min(out, inp), cost=out * inp, rho=0.0, gain=w * rho0))
    return opts


def solve_mckp(costs: Sequence[Sequence[int]], gains: Sequence[Sequence[float]], budget: int,
               granularity: Optional[int] = None, max_units: int = MAX_DP_UNITS) -> dict:
    """Exact multiple-choice knapsack: one option per group, maximise the summed gain with summed cost <= budget.
    Dynamic programming over capacity units of g = granularity (default: the gcd of every positive cost, so the DP is
    exact); costs g does not divide are rounded UP (always feasible; exact only for the rounded problem: exact=False).
    f_j[c] = max_o f_{j-1}[c - u_o] + gain_o (f_0 = 0: 'at most c units'); options are tried cheapest first and only a
    strictly larger value replaces, and the cheapest capacity reaching the optimum (to 1e-12 relative) is backtracked.
    Returns dict(choice, value, cost, granularity, capacity_units, exact)."""
    if budget < 0:
        raise ValueError(f'budget {budget} < 0')
    if len(costs) != len(gains) or any(len(c) != len(g) or not c for c, g in zip(costs, gains)):
        raise ValueError('every group needs one gain per option and at least one option')
    if any(int(c) != c or c < 0 for cs in costs for c in cs):
        raise ValueError('option costs must be integers >= 0')
    pos = [int(c) for cs in costs for c in cs if c > 0]
    g = int(granularity) if granularity else (reduce(math.gcd, pos) if pos else 1)
    if g <= 0:
        raise ValueError(f'granularity {g} <= 0')
    units = [[-(-int(c) // g) for c in cs] for cs in costs]
    exact = all(int(c) % g == 0 for cs in costs for c in cs)
    cap = int(budget) // g
    if cap > max_units:
        raise ValueError(f'budget {budget} is {cap} units of {g}: above the DP cap {max_units} (coarser --granularity)')
    f = np.zeros(cap + 1)
    dt = np.int16 if max(len(c) for c in costs) < 32000 else np.int32
    choice = np.empty((len(costs), cap + 1), dtype=dt)
    for j, (us, gs) in enumerate(zip(units, gains)):
        new = np.full(cap + 1, -np.inf)
        arg = np.full(cap + 1, -1, dtype=dt)
        for o in sorted(range(len(us)), key=lambda o: (us[o], o)):
            u = us[o]
            if u > cap:
                continue
            cand = f[:cap + 1 - u] + float(gs[o])
            seg, sarg = new[u:], arg[u:]
            better = cand > seg
            seg[better] = cand[better]
            sarg[better] = o
        f = new
        choice[j] = arg
    if not np.isfinite(f[cap]):
        raise ValueError('no feasible choice within the budget')
    best = float(f[cap])
    c = int(np.flatnonzero(f >= best - 1e-12 * max(1.0, abs(best)))[0])
    picks = [0] * len(costs)
    for j in reversed(range(len(costs))):
        o = int(choice[j][c])
        picks[j] = o
        c -= units[j][o]
    value = float(sum(float(gains[j][o]) for j, o in enumerate(picks)))
    cost = int(sum(int(costs[j][o]) for j, o in enumerate(picks)))
    assert cost <= budget, (cost, budget)
    return dict(choice=picks, value=value, cost=cost, granularity=g, capacity_units=cap, exact=exact)


def _hull(points: Sequence[Tuple[int, float, int]]) -> List[Tuple[int, float, int]]:
    """Upper concave hull (cost ascending) of one group's (cost, gain, option) points, from its cheapest best point."""
    pts = sorted(points, key=lambda p: (p[0], -p[1], p[2]))
    filt: List[Tuple[int, float, int]] = []
    for p in pts:
        if filt and (p[0] == filt[-1][0] or p[1] <= filt[-1][1]):
            continue
        filt.append(p)
    hull: List[Tuple[int, float, int]] = []
    for p in filt:
        while len(hull) >= 2:
            (c0, g0, _), (c1, g1, _) = hull[-2], hull[-1]
            if (c1 - c0) * (p[1] - g0) - (g1 - g0) * (p[0] - c0) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def greedy_and_bound(costs: Sequence[Sequence[int]], gains: Sequence[Sequence[float]], budget: int) -> dict:
    """Certificates for solve_mckp: hull segments of every group sorted by gain per parameter (ties: group, order).
    lp_bound = the LP-relaxation optimum (whole segments in that order, then a fraction of the first that does not
    fit): an upper bound on the integer optimum. greedy = whole segments in that order while they fit (a group whose
    next segment does not fit takes nothing more): a feasible lower bound."""
    hulls = [_hull([(int(c), float(g), o) for o, (c, g) in enumerate(zip(cs, gs))]) for cs, gs in zip(costs, gains)]
    left = budget - sum(h[0][0] for h in hulls)
    base = sum(h[0][1] for h in hulls)
    if left < 0:
        return dict(feasible=False)
    segs = []
    for j, h in enumerate(hulls):
        for i in range(1, len(h)):
            dc, dg = h[i][0] - h[i - 1][0], h[i][1] - h[i - 1][1]
            segs.append((-(dg / dc), j, i, dc, dg))
    segs.sort()
    lp, lp_left, lp_open = base, float(left), True
    gr, gr_left = base, left
    nxt = {j: 1 for j in range(len(hulls))}
    closed = set()
    pick = {j: hulls[j][0][2] for j in range(len(hulls))}
    for _, j, i, dc, dg in segs:
        if lp_open:
            if dc <= lp_left:
                lp, lp_left = lp + dg, lp_left - dc
            else:
                lp, lp_open = lp + dg * lp_left / dc, False
        if j not in closed and nxt[j] == i:
            if dc <= gr_left:
                gr, gr_left = gr + dg, gr_left - dc
                nxt[j] = i + 1
                pick[j] = hulls[j][i][2]
            else:
                closed.add(j)
    return dict(feasible=True, lp_bound=float(lp), greedy=float(gr), greedy_choice=[pick[j] for j in range(len(hulls))],
                greedy_cost=int(budget - gr_left))


def uniform_budget(spec: T.TieSpec, d: int, hidden: int, rank: int) -> int:
    """LoRA parameters of uniform rank `rank` over every (pair, matrix) of spec (= tying.spec_lora_params summed)."""
    shapes = T.matrix_shapes(d, hidden)
    return sum(components(rank, o, i) * (o + i) for _ in spec.pairs for o, i in shapes.values())


# --------------------------------------------------------------------------------------------------------------------
# psgate (ALG-2 Stage A)
# --------------------------------------------------------------------------------------------------------------------
def _h(J, base) -> Optional[float]:
    if J is None or base is None or not base > 0:
        return None
    return 1.0 - float(J) / float(base)


def psgate_item(Wa: torch.Tensor, Wb: torch.Tensor, rank, Ci: Tuple[torch.Tensor, torch.Tensor],
                Ch: Tuple[torch.Tensor, torch.Tensor], mi: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                mh: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, eps_grid: Sequence[float] = EPS_GRID,
                meanc_eps: float = MEANC_EPS, psc: bool = True) -> List[dict]:
    """Rows for one item: meanC at meanc_eps and ps / psc at every eps, built on the in-sample (Ci = (C_a, C_b), mi =
    (mu_a, mu_b)) statistics and evaluated by tying.pair_objective on the in-sample and held-out (Ch, mh) statistics.
    psc is built only with in-sample means; its held-out J needs held-out means (else None)."""
    rows = []
    t0 = time.time()
    tie = T.build_tie(Wa, Wb, rank, 'meanC', Ci[0], Ci[1], eps=meanc_eps)
    base_in = T.pair_objective(Wa, Wb, tie, Ci[0], Ci[1])
    base_ho = T.pair_objective(Wa, Wb, tie, Ch[0], Ch[1])
    rows.append(dict(construction='meanC', eps=float(meanc_eps), J_in=base_in, J_ho=base_ho, h_in=0.0, h_ho=0.0,
                     seconds=time.time() - t0))
    cons = ('ps', 'psc') if psc and mi is not None else ('ps',)
    for eps in eps_grid:
        for c in cons:
            t0 = time.time()
            mu = mi if c == 'psc' else (None, None)
            t = T.build_tie(Wa, Wb, rank, c, Ci[0], Ci[1], mu[0], mu[1], eps=float(eps))
            J_in = T.pair_objective(Wa, Wb, t, Ci[0], Ci[1], *mu)
            if c == 'psc' and mh is None:
                J_ho = None
            else:
                J_ho = T.pair_objective(Wa, Wb, t, Ch[0], Ch[1], *(mh if c == 'psc' else (None, None)))
            rows.append(dict(construction=c, eps=float(eps), J_in=J_in, J_ho=J_ho, h_in=_h(J_in, base_in),
                             h_ho=_h(J_ho, base_ho), J_ridged=t.info.get('J'), ridge_a=t.info.get('ridge_a'),
                             ridge_b=t.info.get('ridge_b'), psd_projected_a=int(bool(t.info.get('psd_projected_a'))),
                             psd_projected_b=int(bool(t.info.get('psd_projected_b'))), seconds=time.time() - t0))
    return rows


def psgate_decision(rows: Sequence[dict], eps_grid: Sequence[float] = EPS_GRID, gate_h: float = GATE_H,
                    psc_margin: float = PSC_MARGIN, items: Optional[Sequence[Tuple[str, str]]] = None) -> dict:
    """The gate from per-item rows (psgate_item rows with 'pair' and 'matrix'). Per construction c in (ps, psc) and eps:
    mean over items of J_c,ho / J_meanC,ho (the eps rule: the smallest wins, ties to the smaller eps; only an eps
    with every item computed is eligible), median held-out and in-sample h; at the chosen eps the medians per pair
    and per matrix. gate: median held-out h of ps >= gate_h. psc_row: median of 1 - J_psc,ho / J_ps,ho >= psc_margin.
    'not decided' while an item is missing."""
    items = sorted({(r['pair'], r['matrix']) for r in rows}) if items is None else list(items)
    base = {(r['pair'], r['matrix']): r for r in rows if r['construction'] == 'meanC'}
    by = {(r['pair'], r['matrix'], r['construction'], float(r['eps'])): r for r in rows}
    out: dict = dict(n_items=len(items), eps_grid=[float(e) for e in eps_grid], gate_h=gate_h, psc_margin=psc_margin,
                     eps_rule='argmin over the grid of mean_items(J_ho(eps) / J_meanC_ho); ties -> smaller eps')
    chosen = {}
    for c in ('ps', 'psc'):
        per_eps = []
        for eps in sorted(float(e) for e in eps_grid):
            ratios, h_ho, h_in, n_missing = [], [], [], 0
            for it in items:
                r, b = by.get((*it, c, eps)), base.get(it)
                if r is None or b is None or r.get('J_ho') is None or b.get('J_ho') is None:
                    n_missing += 1
                    continue
                if b['J_ho'] > 0:
                    ratios.append(r['J_ho'] / b['J_ho'])
                    h_ho.append(1.0 - r['J_ho'] / b['J_ho'])
                if b['J_in'] > 0:
                    h_in.append(1.0 - r['J_in'] / b['J_in'])
            per_eps.append(dict(eps=eps, n=len(ratios), n_missing=n_missing, mean_ratio_ho=_mean(ratios),
                                median_h_ho=_median(h_ho), median_h_in=_median(h_in)))
        eligible = [t for t in per_eps if t['n_missing'] == 0 and t['mean_ratio_ho'] is not None]
        if not eligible:
            out[c] = None if all(t['n'] == 0 for t in per_eps) else dict(per_eps=per_eps, eps=None)
            continue
        best = min(eligible, key=lambda t: (t['mean_ratio_ho'], t['eps']))
        chosen[c] = best['eps']
        pairs = sorted({p for p, _ in items}, key=lambda p: tuple(int(v) for v in p.split('-')))
        rec = dict(per_eps=per_eps, eps=best['eps'], mean_ratio_ho=best['mean_ratio_ho'],
                   median_h_ho=best['median_h_ho'], median_h_in=best['median_h_in'], per_pair={}, per_matrix={})
        for p in pairs:
            hs = [(by[(p, m, c, best['eps'])], base[(p, m)]) for pp, m in items if pp == p]
            rec['per_pair'][p] = dict(median_h_ho=_median(_h(r['J_ho'], b['J_ho']) for r, b in hs),
                                      median_h_in=_median(_h(r['J_in'], b['J_in']) for r, b in hs))
        for m in T.MATRICES:
            hs = [(by[(p, m, c, best['eps'])], base[(p, m)]) for p, mm in items if mm == m]
            if hs:
                rec['per_matrix'][m] = dict(median_h_ho=_median(_h(r['J_ho'], b['J_ho']) for r, b in hs),
                                            median_h_in=_median(_h(r['J_in'], b['J_in']) for r, b in hs))
        out[c] = rec
    ps = out.get('ps')
    if ps and ps.get('median_h_ho') is not None:
        passed = ps['median_h_ho'] >= gate_h
        out['gate'] = dict(decision='PASS' if passed else 'FAIL', passed=bool(passed), statistic=ps['median_h_ho'],
                           eps=ps['eps'], rule=f'median over items of held-out h = 1 - J_ps/J_meanC at the chosen eps '
                                               f'>= {gate_h}; FAIL: stop, spend no probe read')
    else:
        out['gate'] = dict(decision='not decided', passed=None, reason='ps rows incomplete')
    if 'ps' in chosen and 'psc' in chosen:
        rel = [1.0 - by[(*it, 'psc', chosen['psc'])]['J_ho'] / by[(*it, 'ps', chosen['ps'])]['J_ho']
               for it in items if by[(*it, 'ps', chosen['ps'])]['J_ho'] > 0]
        med = _median(rel)
        out['psc_vs_ps'] = dict(median_rel_reduction_ho=med, warranted=bool(med is not None and med >= psc_margin),
                                rule=f'T2-PSc read only if the median over items of 1 - J_psc,ho/J_ps,ho >= '
                                     f'{psc_margin}', eps_ps=chosen['ps'], eps_psc=chosen['psc'])
    else:
        out['psc_vs_ps'] = dict(median_rel_reduction_ho=None, warranted=None,
                                reason='psc not computed (no input means in the in-sample or held-out statistics)')
    return out


def _psgate_rows_from_csv(path: Path) -> List[dict]:
    rows = []
    for r in P.read_csv(path):
        rows.append({k: (v if k in ('pair', 'matrix', 'construction') else _num(v)) for k, v in r.items()})
    return rows


def run_psgate(run: Run, args, weights: Path, weights_sha: str, deadline: float) -> dict:
    ins, ho = load_moments(args.stats), load_moments(args.heldout)
    base = T.load_dinov2(weights, 'vit_large', torch.float32, _arch(args.arch_l))
    depth = len(base.blocks)
    spec = layout_spec(args.layout, depth, f8_untie=args.f8_untie)
    pairs = list(T.parse_pairs(args.pairs)) if args.pairs else list(spec.pairs)
    if not pairs or any(p not in spec.pairs for p in pairs):
        raise ValueError(f'--pairs {args.pairs!r}: every pair must be a tied pair of {args.layout} {spec.pairs}')
    blocks = sorted({k for p in pairs for k in p})
    check_moments(ins, blocks, weights_sha, what='in-sample statistics')
    check_moments(ho, blocks, weights_sha, what='held-out statistics')
    ids_in, ids_ho = list(ins['meta'].get('frame_ids') or []), list(ho['meta'].get('frame_ids') or [])
    shared = sorted(set(ids_in) & set(ids_ho))
    if shared:
        raise ValueError(f'in-sample and held-out statistics share {len(shared)} frames ({shared[:3]}): the held-out '
                         'set must be frame-disjoint (alloc stats --exclude-stats)')
    if ins['meta'].get('tokens') != ho['meta'].get('tokens'):
        raise ValueError(f'token counts differ: in-sample {ins["meta"].get("tokens")}, held-out '
                         f'{ho["meta"].get("tokens")}')
    if ins['file_sha256'] == ho['file_sha256']:
        raise ValueError('--stats and --heldout are the same file')
    check_resume_inputs(run, dict(stats_in=moments_identity(ins), stats_ho=moments_identity(ho),
                                  weights_l_sha256=weights_sha), 'psgate.csv')
    rank = 'full' if str(args.rank) == 'full' else int(args.rank)
    grid = sorted(float(e) for e in str(args.eps_grid).split(',') if e.strip())
    psc = not args.no_psc and ins['means'] is not None
    groups = None
    gi, gh = ins['meta'].get('frames'), ho['meta'].get('frames')
    if gi and gh:
        groups = group_overlap([P.Frame(f['id'], Path('.'), f['dataset'], f['group']) for f in gh],
                               [(f['dataset'], f['group']) for f in gi])
    run.event('psgate_start', pairs=[f'{a}-{b}' for a, b in pairs], rank=rank, eps_grid=grid, psc=psc)
    builder = T.TyingBuilder(base)
    path = run.out / 'psgate.csv'
    rows = _psgate_rows_from_csv(path) if args.resume else []
    per_item = 1 + len(grid) * (2 if psc else 1)          # rows one complete item writes
    count: Dict[Tuple[str, str], int] = {}
    for r in rows:
        count[(r['pair'], r['matrix'])] = count.get((r['pair'], r['matrix']), 0) + 1
    done = {it for it, n in count.items() if n >= per_item}
    rows = [r for r in rows if (r['pair'], r['matrix']) in done]     # a partly written item is recomputed
    sink = run.sink('psgate.csv', PSGATE_FIELDS)
    complete = True
    items = [(f'{a}-{b}', m) for a, b in pairs for m in T.MATRICES]
    for a, b in pairs:
        todo = [m for m in T.MATRICES if (f'{a}-{b}', m) not in done]
        if not todo:
            continue
        if time.time() > deadline:
            complete = False
            run.log(f'psgate: --max-minutes reached before pair {a}-{b}')
            break
        t0 = time.time()
        Pa, Pb = builder.params(a, b, True)
        Ci_a, Ci_b, mi_a, mi_b = pair_moments(builder, ins, a, b)
        Ch_a, Ch_b, mh_a, mh_b = pair_moments(builder, ho, a, b)
        for m in todo:
            Wa, Wb = Pa[m + '.weight'], Pb[m + '.weight']
            got = psgate_item(Wa, Wb, rank, (Ci_a[m], Ci_b[m]), (Ch_a[m], Ch_b[m]),
                              None if mi_a is None or not psc else (mi_a[m], mi_b[m]),
                              None if mh_a is None else (mh_a[m], mh_b[m]), grid, args.meanc_eps, psc)
            for r in got:
                r.update(pair=f'{a}-{b}', a=a, b=b, matrix=m, out=int(Wa.shape[0]), **{'in': int(Wa.shape[1])},
                         rank=str(rank))
                sink.write(r)
                rows.append(r)
            ps_ho = [r['h_ho'] for r in got if r['construction'] == 'ps']
            run.log(f'psgate {a}-{b} {m}: J_meanC in {got[0]["J_in"]:.4g} ho {got[0]["J_ho"]:.4g}; ps h_ho by eps '
                    f'{[None if h is None else round(h, 4) for h in ps_ho]}')
        del Pa, Pb, Ci_a, Ci_b, Ch_a, Ch_b, mi_a, mi_b, mh_a, mh_b
        P.free(torch.device('cpu'))
        P.check_guards(run, torch.device('cpu'), args.max_rss_gb)
        run.write_progress(phase='psgate', pair=f'{a}-{b}', seconds=time.time() - t0)
        run.event('pair_done', pair=f'{a}-{b}', seconds=time.time() - t0)
    rows = [r for r in rows if (r['pair'], r['matrix']) in set(items)]
    dec = psgate_decision(rows, grid, args.gate_h, args.psc_margin, items)
    complete = complete and {(r['pair'], r['matrix']) for r in rows if r['construction'] == 'meanC'} >= set(items)
    if not complete:
        dec['gate'] = dict(decision='not decided', passed=None, reason='items missing (partial run)')
    g = dec['gate']
    line = (f'PSGATE {g["decision"]}: median held-out h = {g.get("statistic")} (>= {args.gate_h} to pass) at eps '
            f'{g.get("eps")}; psc row warranted: {dec["psc_vs_ps"].get("warranted")}')
    print(line, flush=True)
    run.event('psgate_decision', decision=g['decision'], statistic=g.get('statistic'), eps=g.get('eps'))
    P._write_table(run.out / 'psgate_eps.csv', [dict(construction=c, **t) for c in ('ps', 'psc')
                                                  if dec.get(c) for t in dec[c].get('per_eps', [])])
    return dict(complete=complete, decision=dec, line=line, n_items=len(items), rank=str(rank), eps_grid=grid,
                psc_computed=psc, stats_in=moments_identity(ins), stats_ho=moments_identity(ho),
                frames_shared=0, group_overlap=groups or 'unknown (a statistics file without per-frame groups)',
                note=('h is a local (per-matrix) output-error reduction on train-frame statistics; it is not a probe '
                      'or tap measurement. Held-out = frame-disjoint train frames (groups may be shared).'))


# --------------------------------------------------------------------------------------------------------------------
# waterfill (ALG-3)
# --------------------------------------------------------------------------------------------------------------------
def compute_spectra(run: Optional[Run], base, mom: dict, pairs: Sequence[Tuple[int, int]], metric: str,
                    eps: Optional[float], deadline: float = float('inf'), guard=None,
                    builder: Optional[T.TyingBuilder] = None) -> List[dict]:
    """Spectrum record of every (pair, matrix) (item_spectrum on the I3-aligned weights and statistics), one pair at a
    time on the CPU in float64. `builder` (optional) shares its alignment cache."""
    builder = builder or T.TyingBuilder(base)
    out = []
    for a, b in pairs:
        if time.time() > deadline:
            raise Stopped(f'--max-minutes reached before the spectra of pair {a}-{b}')
        t0 = time.time()
        Pa, Pb = builder.params(a, b, True)
        Ca, Cb, mua, mub = pair_moments(builder, mom, a, b)
        for m in T.MATRICES:
            rec = item_spectrum(Pa[m + '.weight'], Pb[m + '.weight'], Ca[m], Cb[m], metric, eps,
                                None if mua is None else mua[m], None if mub is None else mub[m])
            rec.update(pair=f'{a}-{b}', a=a, b=b, matrix=m)
            out.append(rec)
        del Pa, Pb, Ca, Cb, mua, mub
        if guard is not None:
            guard()
        if run is not None:
            run.log(f'spectra {a}-{b} ({metric}): {time.time() - t0:.1f}s')
            run.write_progress(phase='spectra', pair=f'{a}-{b}')
    return out


def save_spectra(path: Path, recs: Sequence[dict], header: dict) -> str:
    obj = dict(format=SPECTRA_FORMAT, **header,
               items=[dict({k: v for k, v in r.items() if k != 'sigma2'}, sigma2=[float(x) for x in r['sigma2']])
                      for r in recs])
    P.atomic_json(path, obj)
    return T.sha256_file(path)


def load_spectra(path: Path) -> Tuple[dict, List[dict]]:
    obj = json.loads(Path(path).read_text())
    if obj.get('format') != SPECTRA_FORMAT:
        raise ValueError(f'{path}: not an alloc spectra file')
    recs = [dict(r, sigma2=np.asarray(r['sigma2'], dtype=np.float64)) for r in obj['items']]
    return {k: v for k, v in obj.items() if k != 'items'}, recs


def load_rates(path: Path) -> dict:
    obj = json.loads(Path(path).read_text())
    if obj.get('format') != RATES_FORMAT or not isinstance(obj.get('rates'), dict):
        raise ValueError(f'{path}: not an alloc rates file')
    return obj


def waterfill_solve(recs: Sequence[dict], spec: T.TieSpec, d: int, hidden: int, n_pos: int, patch: int,
                    budget_arg: str = 'uniform', uniform_rank: int = UNIFORM_RANK, trunk_cap: Optional[int] = TRUNK_CAP,
                    weights: Optional[Dict[Tuple[str, str], float]] = None, granularity: Optional[int] = None,
                    max_units: int = MAX_DP_UNITS, width_credit: int = 0,
                    groups: Optional[Sequence[dict]] = None) -> dict:
    """The ALG-3 allocation from spectrum records (one per (pair, matrix) of spec): options, budget, exact DP,
    certificates, the uniform comparison point, the rank-map document and its checked parameter count.
    width_credit (VOD-E023 TB0r; default 0 = unchanged): parameters the deployed trunk removes OUTSIDE the tied
    matrices (TB0: block 0's MLP width at keep 512 = 3,584 x 2,049 = 7,343,616). It is credited where the trunk cap
    acts: the cap check reads planned - width_credit <= trunk_cap, and budget 'cap' = trunk_cap + width_credit - the
    rank-0 trunk. The DP, the rank map and planned_trunk (the tied spec alone, tying.spec_trunk_params) are unchanged;
    planned_trunk_net = planned_trunk - width_credit is recorded.
    groups (VOD-E024 composed pair MLPs; default None = everything above unchanged): see waterfill_groups."""
    if groups is not None:
        return waterfill_groups(recs, spec, d, hidden, n_pos, patch, groups, budget_arg, uniform_rank, trunk_cap,
                                weights, granularity, max_units, width_credit)
    shapes = T.matrix_shapes(d, hidden)
    by = {(r['pair'], r['matrix']): r for r in recs}
    items = [(f'{a}-{b}', m) for a, b in spec.pairs for m in T.MATRICES]
    missing = [it for it in items if it not in by]
    if missing:
        raise ValueError(f'spectra missing for {missing[:4]}')
    trunk0 = T.spec_trunk_params(_with_rank(spec, 0), d, hidden, n_pos, patch)     # every tied matrix at rank 0
    uni_cost = uniform_budget(spec, d, hidden, uniform_rank)
    width_credit = int(width_credit or 0)
    if width_credit < 0:
        raise ValueError(f'width credit {width_credit} < 0')
    if budget_arg == 'uniform':
        budget = uni_cost
    elif budget_arg == 'cap':
        if trunk_cap is None:
            raise ValueError("--budget cap needs --trunk-cap")
        budget = int(trunk_cap) + width_credit - trunk0
    else:
        budget = int(budget_arg)
    if budget < 0:
        raise ValueError(f'budget {budget} < 0')
    w = {it: (1.0 if weights is None else float(weights[it])) for it in items}
    opts = []
    for it in items:
        r = by[it]
        o, i = shapes[it[1]]
        if (r['out'], r['inp']) != (o, i):
            raise ValueError(f'{it}: spectrum shape {(r["out"], r["inp"])} != {(o, i)}')
        opts.append(item_options(o, i, r['sigma2'], r['N'], w[it]))
    for it, os_ in zip(items, opts):
        if uniform_rank > T.break_even_rank(*shapes[it[1]]):
            raise ValueError(f'--uniform-rank {uniform_rank} exceeds r* = {T.break_even_rank(*shapes[it[1]])} of '
                             f'{it[1]}: the uniform point is not a rank-map option')
    costs = [[x['cost'] for x in os_] for os_ in opts]
    gains = [[x['gain'] for x in os_] for os_ in opts]
    t0 = time.time()
    dp = solve_mckp(costs, gains, budget, granularity, max_units)
    dp['seconds'] = time.time() - t0
    cert = greedy_and_bound(costs, gains, budget)
    uni_value = sum(os_[uniform_rank]['gain'] for os_ in opts)
    obj0 = sum(w[it] * os_[0]['rho'] for it, os_ in zip(items, opts))     # sum w rho at rank 0 (nothing stored)
    rows, entries = [], {}
    for it, os_, k in zip(items, opts, dp['choice']):
        c, u = os_[k], os_[uniform_rank]
        o, i = shapes[it[1]]
        entries.setdefault(it[0], {})[it[1]] = c['choice']
        rows.append(dict(pair=it[0], matrix=it[1], out=o, **{'in': i}, r_star=T.break_even_rank(o, i),
                         choice=c['choice'], untie=int(c['choice'] == T.UNTIE), components=c['components'],
                         cost=c['cost'], w=w[it], N=by[it]['N'], rho0=os_[0]['rho'], rho=c['rho'], gain=c['gain'],
                         rank_uniform=uniform_rank, cost_uniform=u['cost'], rho_uniform=u['rho'],
                         gain_uniform=u['gain'],
                         sigma1_sq=float(by[it]['sigma2'][0]) if len(by[it]['sigma2']) else 0.0))
    doc = dict(default_rank=int(uniform_rank), pairs=entries)
    default, canon = T.parse_rank_map(doc)
    mspec = _with_rank(spec, uniform_rank, canon)
    T.check_rank_map_caps(mspec, d, hidden)
    planned = T.spec_trunk_params(mspec, d, hidden, n_pos, patch)
    if planned - trunk0 != dp['cost']:
        raise AssertionError(f'parameter accounting: trunk {planned} - rank-0 trunk {trunk0} != DP cost {dp["cost"]}')
    if trunk_cap is not None and planned - width_credit > trunk_cap:
        raise ValueError(f'the allocation trunk {planned:,}' + (f' - width credit {width_credit:,} = '
                                                                 f'{planned - width_credit:,}' if width_credit else '')
                         + f' exceeds --trunk-cap {trunk_cap:,} (budget {budget:,})')
    uni_spec = _with_rank(spec, uniform_rank)
    uni_trunk = T.spec_trunk_params(uni_spec, d, hidden, n_pos, patch)
    if dp['value'] + 1e-9 * max(1.0, abs(uni_value)) < uni_value and uni_cost <= budget and dp['exact']:
        raise AssertionError(f'DP value {dp["value"]} below the feasible uniform point {uni_value}')
    obj_dp, obj_uni = obj0 - dp['value'], obj0 - uni_value
    return dict(
        items=len(items), budget=budget, budget_rule=budget_arg, trunk_rank0=trunk0, trunk_cap=trunk_cap,
        granularity=dp['granularity'], capacity_units=dp['capacity_units'], exact=dp['exact'],
        dp=dict(value=dp['value'], cost=dp['cost'], slack=budget - dp['cost'], seconds=dp['seconds']),
        certificates=dict(lp_bound=cert.get('lp_bound'), greedy=cert.get('greedy'),
                          gap_dp_to_lp=None if cert.get('lp_bound') is None else cert['lp_bound'] - dp['value'],
                          greedy_cost=cert.get('greedy_cost')),
        objective=dict(definition='sum_pm w_pm rho_pm(choice_pm) (dimensionless; w = 1 without --rates)',
                       rank0=obj0, uniform=obj_uni, optimum=obj_dp,
                       change_vs_uniform=None if not obj_uni > 0 else obj_dp / obj_uni - 1.0),
        uniform=dict(rank=uniform_rank, cost=uni_cost, feasible=uni_cost <= budget, trunk=uni_trunk, value=uni_value),
        planned_trunk=planned, n_untied=sum(r['untie'] for r in rows),
        **(dict(width_credit=width_credit, planned_trunk_net=planned - width_credit) if width_credit else {}),
        rank_hist={k: sum(1 for r in rows if str(r['choice']) == k) for k in sorted({str(r['choice']) for r in rows})},
        rank_map=doc, rank_map_digest=T.rank_map_digest(canon), label=mspec.label, rows=rows)


def _with_rank(spec: T.TieSpec, rank, rank_map=(), mlp_plan=()) -> T.TieSpec:
    """spec with another default rank (and rank map, composed-MLP plan): same blocks, pairs, taps, mode, whitening and
    metric."""
    return T.TieSpec(spec.name, spec.blocks, spec.pairs, spec.taps, rank, spec.mode, spec.whiten, spec.tie_metric,
                     spec.ps_eps, rank_map, **({'mlp_plan': mlp_plan} if mlp_plan else {}))


def _rank_options(recs: Sequence[dict], spec: T.TieSpec, d: int, hidden: int, skip: Sequence[Tuple[str, str]] = (),
                  weights: Optional[Dict[Tuple[str, str], float]] = None) -> Tuple[list, list]:
    """(items, item_options) of every (pair, matrix) of spec but `skip`, from the spectrum records (waterfill_solve's
    options, shape-checked)."""
    shapes = T.matrix_shapes(d, hidden)
    by = {(r['pair'], r['matrix']): r for r in recs}
    items = [(f'{a}-{b}', m) for a, b in spec.pairs for m in T.MATRICES if (f'{a}-{b}', m) not in set(skip)]
    missing = [it for it in items if it not in by]
    if missing:
        raise ValueError(f'spectra missing for {missing[:4]}')
    opts = []
    for it in items:
        r = by[it]
        o, i = shapes[it[1]]
        if (r['out'], r['inp']) != (o, i):
            raise ValueError(f'{it}: spectrum shape {(r["out"], r["inp"])} != {(o, i)}')
        opts.append(item_options(o, i, r['sigma2'], r['N'], 1.0 if weights is None else float(weights[it])))
    return items, opts


def check_groups(groups: Sequence[dict], spec: T.TieSpec) -> None:
    """Composed-MLP groups: one per tied pair at most, every option with an integer cost, a finite rho >= 0 and a
    choice dict(kappa, r1, fc2)."""
    seen = set()
    tied = {f'{a}-{b}' for a, b in spec.pairs}
    for g in groups:
        p = g['pair']
        if p not in tied or p in seen:
            raise ValueError(f'group {p}: not a tied pair of {spec.name} or listed twice')
        seen.add(p)
        if not g['options']:
            raise ValueError(f'group {p}: no options')
        for o in g['options']:
            if int(o['cost']) != o['cost'] or not (math.isfinite(float(o['rho'])) and float(o['rho']) >= 0):
                raise ValueError(f'group {p}: option {o.get("choice")} needs an integer cost and a finite rho >= 0')
            if set(o['choice']) != {'kappa', 'r1', 'fc2'}:
                raise ValueError(f'group {p}: option choice must be dict(kappa, r1, fc2), got {o["choice"]!r}')


def shifted_mckp(costs: Sequence[Sequence[int]], gains: Sequence[Sequence[float]], budget: int,
                 granularity: Optional[int] = None, max_units: int = MAX_DP_UNITS) -> dict:
    """solve_mckp for option costs of any sign (VOD-E024 composed MLP groups; port of the ALG-2 joint_mckp shift):
    every group's costs are shifted by its cheapest option, c' = c - c_min (>= 0), and the budget by the sum of the
    shifts, B' = B - sum c_min, which leaves the feasible set and the objective unchanged. Returns solve_mckp's dict with
    cost (unshifted), shift = sum c_min and the certificates of greedy_and_bound on the shifted problem (gains are
    shift-free)."""
    mins = [min(int(c) for c in cs) for cs in costs]
    shift = int(sum(mins))
    b = int(budget) - shift
    if b < 0:
        raise ValueError(f'no feasible choice within the budget {budget:,} (the cheapest choices cost {shift:,})')
    sc = [[int(c) - m for c in cs] for cs, m in zip(costs, mins)]
    dp = solve_mckp(sc, gains, b, granularity, max_units)
    cert = greedy_and_bound(sc, gains, b)
    return dict(dp, cost=dp['cost'] + shift, shift=shift, shifted_budget=b, certificates=cert,
                greedy_cost=None if cert.get('greedy_cost') is None else cert['greedy_cost'] + shift)


def mckp_objective(recs: Sequence[dict], spec: T.TieSpec, d: int, hidden: int, n_pos: int, patch: int,
                   groups: Optional[Sequence[dict]] = None, weights: Optional[Dict[Tuple[str, str], float]] = None,
                   granularity: Optional[int] = None, max_units: int = MAX_DP_UNITS):
    """(f, trunk0, (min cost, max cost)): f(budget) = the exact MCKP objective (sum w rho of the optimum; None if
    infeasible) of waterfill_solve's problem (groups: waterfill_groups'), trunk0 = the rank-0 trunk, and the summed
    cheapest / dearest option costs. For the iso search."""
    gpairs = {g['pair'] for g in groups or ()}
    items, opts = _rank_options(recs, spec, d, hidden, [(p, m) for p in gpairs for m in ('fc1', 'fc2')], weights)
    costs = [[x['cost'] for x in os_] for os_ in opts]
    gains = [[x['gain'] for x in os_] for os_ in opts]
    base = sum(os_[0]['rho'] * (1.0 if weights is None else float(weights[it])) for it, os_ in zip(items, opts))
    for g in groups or ():
        ref = max(float(o['rho']) for o in g['options'])
        costs.append([int(o['cost']) for o in g['options']])
        gains.append([ref - float(o['rho']) for o in g['options']])
        base += ref
    trunk0 = T.spec_trunk_params(_with_rank(spec, 0), d, hidden, n_pos, patch)
    lo, hi = sum(min(c) for c in costs), sum(max(c) for c in costs)
    cache: Dict[int, Optional[float]] = {}

    def f(budget: int) -> Optional[float]:
        budget = int(budget)
        if budget not in cache:
            if budget < lo:
                cache[budget] = None
            else:
                cache[budget] = base - shifted_mckp(costs, gains, budget, granularity, max_units)['value']
        return cache[budget]
    return f, trunk0, (lo, hi)


def iso_trunk(objective, trunk0: int, width_credit: int, target: float, cost_range: Tuple[int, int],
              grid: int = ISO_GRID) -> dict:
    """The smallest deployed trunk t = k * grid (k integer) whose exact MCKP objective at budget
    Lambda(t) = t + width_credit - trunk0 is <= target (--iso-phi). The exact DP optimum never rises with the budget, so
    a bisection over k between the first feasible grid point and the first one that affords every dearest option
    finds it. Returns dict(trunk, budget, objective, target, grid, evaluations [[trunk, objective], ...]); raises if
    the target is below the objective with every option affordable."""
    if not (math.isfinite(target) and target >= 0) or grid <= 0:
        raise ValueError(f'--iso-phi target {target} / grid {grid}: a finite target >= 0 and a grid > 0 are needed')
    lo_cost, hi_cost = cost_range
    k_of = lambda lam: -(-(int(lam) + trunk0 - width_credit) // grid)       # noqa: E731  smallest k: Lambda >= lam
    lam = lambda k: k * grid + width_credit - trunk0                        # noqa: E731
    k_lo, k_hi = max(k_of(lo_cost), 1), max(k_of(hi_cost), 1)
    evals = {}

    def obj(k):
        if k not in evals:
            evals[k] = objective(lam(k))
        return evals[k]
    if obj(k_hi) is None or obj(k_hi) > target:
        raise ValueError(f'--iso-phi {target}: unreachable (objective {obj(k_hi)} with every option affordable at trunk '
                         f'{k_hi * grid:,})')
    lo, hi = k_lo, k_hi
    while lo < hi:
        mid = (lo + hi) // 2
        v = obj(mid)
        if v is not None and v <= target:
            hi = mid
        else:
            lo = mid + 1
    return dict(trunk=lo * grid, budget=lam(lo), objective=obj(lo), target=float(target), grid=int(grid),
                evaluations=[[k * grid, evals[k]] for k in sorted(evals)])


def waterfill_groups(recs: Sequence[dict], spec: T.TieSpec, d: int, hidden: int, n_pos: int, patch: int,
                     groups: Sequence[dict], budget_arg: str = 'cap', uniform_rank: int = UNIFORM_RANK,
                     trunk_cap: Optional[int] = TRUNK_CAP, weights: Optional[Dict[Tuple[str, str], float]] = None,
                     granularity: Optional[int] = None, max_units: int = MAX_DP_UNITS, width_credit: int = 0) -> dict:
    """waterfill_solve with composed pair-MLP groups (VOD-E024; tying module docstring "Composed pair MLP"): the
    fc1 / fc2 items of every pair with a group are replaced by ONE group whose options are dict(choice=dict(kappa, r1,
    fc2), cost = composed MLP parameters - the pair's standard MLP at rank 0 (2 d m + 2 m + 2 d; negative when kappa
    < m), rho (objective units), optional eps / damp / extras). One exact MCKP (shifted_mckp) over the remaining rank
    items and the groups; objective sum_items rho + sum_groups rho; the rank map omits fc1 / fc2 of composed pairs and
    the mlp plan names each group's pick. Accounting check: tying.spec_trunk_params(rank map + mlp plan) - the rank-0
    trunk == the summed option costs. weights (rates) are not defined for groups (refused)."""
    if weights is not None:
        raise ValueError('rates weights are not defined for composed-MLP groups')
    check_groups(groups, spec)
    shapes = T.matrix_shapes(d, hidden)
    gpairs = [g['pair'] for g in groups]
    items, opts = _rank_options(recs, spec, d, hidden, [(p, m) for p in gpairs for m in ('fc1', 'fc2')])
    trunk0 = T.spec_trunk_params(_with_rank(spec, 0), d, hidden, n_pos, patch)
    width_credit = int(width_credit or 0)
    if width_credit < 0:
        raise ValueError(f'width credit {width_credit} < 0')
    for it in items:
        if uniform_rank > T.break_even_rank(*shapes[it[1]]):
            raise ValueError(f'--uniform-rank {uniform_rank} exceeds r* = {T.break_even_rank(*shapes[it[1]])} of '
                             f'{it[1]}: the uniform point is not a rank-map option')
    uni_pick = []
    for g in groups:
        hit = [j for j, o in enumerate(g['options'])
               if o['choice'] == dict(kappa=hidden, r1=uniform_rank, fc2=uniform_rank)]
        uni_pick.append(hit[0] if hit else None)
    uni_ok = all(j is not None for j in uni_pick)
    uni_cost = sum(os_[uniform_rank]['cost'] for os_ in opts) + (
        sum(int(g['options'][j]['cost']) for g, j in zip(groups, uni_pick)) if uni_ok else 0)
    if budget_arg == 'uniform':
        if not uni_ok:
            raise ValueError(f'--budget uniform: a group has no (kappa {hidden}, r1 {uniform_rank}, fc2 '
                             f'{uniform_rank}) option')
        budget = uni_cost
    elif budget_arg == 'cap':
        if trunk_cap is None:
            raise ValueError("--budget cap needs --trunk-cap")
        budget = int(trunk_cap) + width_credit - trunk0
    else:
        budget = int(budget_arg)
    costs = [[x['cost'] for x in os_] for os_ in opts]
    gains = [[x['gain'] for x in os_] for os_ in opts]
    refs = []
    for g in groups:
        ref = max(float(o['rho']) for o in g['options'])
        refs.append(ref)
        costs.append([int(o['cost']) for o in g['options']])
        gains.append([ref - float(o['rho']) for o in g['options']])
    t0 = time.time()
    dp = shifted_mckp(costs, gains, budget, granularity, max_units)
    dp['seconds'] = time.time() - t0
    cert = dp['certificates']
    n_it = len(items)
    obj0 = sum(os_[0]['rho'] for os_ in opts) + sum(refs)
    uni_value = (sum(os_[uniform_rank]['gain'] for os_ in opts)
                 + sum(gains[n_it + k][j] for k, j in enumerate(uni_pick))) if uni_ok else None
    rows, entries, plan = [], {}, {}
    for it, os_, k in zip(items, opts, dp['choice'][:n_it]):
        c, u = os_[k], os_[uniform_rank]
        o, i = shapes[it[1]]
        entries.setdefault(it[0], {})[it[1]] = c['choice']
        rows.append(dict(pair=it[0], matrix=it[1], out=o, **{'in': i}, r_star=T.break_even_rank(o, i),
                         choice=c['choice'], untie=int(c['choice'] == T.UNTIE), components=c['components'],
                         cost=c['cost'], w=1.0, rho0=os_[0]['rho'], rho=c['rho'], gain=c['gain'],
                         rank_uniform=uniform_rank, cost_uniform=u['cost'], rho_uniform=u['rho']))
    group_rows = []
    for g, k, ref in zip(groups, dp['choice'][n_it:], refs):
        o = g['options'][k]
        ch = o['choice']
        plan[g['pair']] = dict(kappa=int(ch['kappa']), r1=ch['r1'], fc2=ch['fc2'],
                               eps=float(g.get('eps', T.COMPOSED_RIDGE_EPS)),
                               damp=float(g.get('damp', T.COMPOSED_OBS_DAMP)))
        extra = {k2: v for k2, v in o.items() if k2 not in ('choice', 'cost', 'rho')}
        group_rows.append(dict(pair=g['pair'], matrix='mlp', choice=f'k{ch["kappa"]}|fc1 {ch["r1"]}|fc2 {ch["fc2"]}',
                               kappa=ch['kappa'], r1=ch['r1'], fc2=ch['fc2'], untie=int(ch['fc2'] == T.UNTIE) +
                               int(ch['r1'] == T.UNTIE), cost=int(o['cost']), rho=float(o['rho']), rho_ref=ref,
                               gain=ref - float(o['rho']), n_options=len(g['options']), **extra))
    doc = dict(default_rank=int(uniform_rank), pairs=entries)
    default, canon = T.parse_rank_map(doc)
    mp = T.normalise_mlp_plan(plan)
    mspec = _with_rank(spec, uniform_rank, canon, mp)
    T.check_rank_map_caps(mspec, d, hidden)
    T.check_mlp_plan(mspec, d, hidden)
    planned = T.spec_trunk_params(mspec, d, hidden, n_pos, patch)
    if planned - trunk0 != dp['cost']:
        raise AssertionError(f'parameter accounting: trunk {planned} - rank-0 trunk {trunk0} != DP cost {dp["cost"]}')
    if trunk_cap is not None and planned - width_credit > trunk_cap:
        raise ValueError(f'the allocation trunk {planned:,}' + (f' - width credit {width_credit:,} = '
                                                                 f'{planned - width_credit:,}' if width_credit else '')
                         + f' exceeds --trunk-cap {trunk_cap:,} (budget {budget:,})')
    if uni_ok and dp['exact'] and uni_cost <= budget and dp['value'] + 1e-9 * max(1.0, abs(uni_value)) < uni_value:
        raise AssertionError(f'DP value {dp["value"]} below the feasible uniform point {uni_value}')
    obj_dp = obj0 - dp['value']
    obj_uni = None if not uni_ok else obj0 - uni_value
    return dict(
        items=len(items), groups=len(groups), budget=budget, budget_rule=budget_arg, trunk_rank0=trunk0,
        trunk_cap=trunk_cap, granularity=dp['granularity'], capacity_units=dp['capacity_units'], exact=dp['exact'],
        shift=dp['shift'], shifted_budget=dp['shifted_budget'],
        dp=dict(value=dp['value'], cost=dp['cost'], slack=budget - dp['cost'], seconds=dp['seconds']),
        certificates=dict(lp_bound=cert.get('lp_bound'), greedy=cert.get('greedy'),
                          gap_dp_to_lp=None if cert.get('lp_bound') is None else cert['lp_bound'] - dp['value'],
                          greedy_cost=dp.get('greedy_cost')),
        objective=dict(definition='sum over rank items of rho_pm(choice_pm) + sum over composed pairs of the picked '
                                  'option rho (dimensionless)',
                       rank0=obj0, uniform=obj_uni, optimum=obj_dp,
                       change_vs_uniform=None if not (obj_uni or 0) > 0 else obj_dp / obj_uni - 1.0),
        uniform=dict(rank=uniform_rank, cost=uni_cost if uni_ok else None, feasible=uni_ok and uni_cost <= budget,
                     value=uni_value),
        planned_trunk=planned, n_untied=sum(r['untie'] for r in rows),
        **(dict(width_credit=width_credit, planned_trunk_net=planned - width_credit) if width_credit else {}),
        rank_hist={k: sum(1 for r in rows if str(r['choice']) == k) for k in sorted({str(r['choice']) for r in rows})},
        rank_map=doc, rank_map_digest=T.rank_map_digest(canon), mlp_plan=T.mlp_plan_doc(mp),
        mlp_plan_digest=T.mlp_plan_digest(mp), label=mspec.label, rows=rows, group_rows=group_rows)


def run_waterfill(run: Run, args, weights: Optional[Path], weights_sha: Optional[str], deadline: float) -> dict:
    metric = args.metric
    eps = None if metric == 'meanC' else float(args.ps_eps)
    rates = load_rates(args.rates) if args.rates else None
    if args.spectra:
        head, recs = load_spectra(args.spectra)
        if head.get('metric') != metric or (metric != 'meanC' and float(head.get('eps')) != eps):
            raise ValueError(f'--spectra {args.spectra}: metric {head.get("metric")} eps {head.get("eps")}, this run '
                             f'asks {metric} eps {eps}')
        if weights_sha and head.get('weights_l_sha256') and head['weights_l_sha256'] != weights_sha:
            raise ValueError(f'--spectra {args.spectra}: computed on other DINOv2-L weights')
        geo = head['geometry']
        stats_id = head.get('stats')
        spectra_sha, spectra_src = T.sha256_file(args.spectra), str(args.spectra)
    else:
        mom = load_moments(args.stats)
        base = T.load_dinov2(weights, 'vit_large', torch.float32, _arch(args.arch_l))
        depth = len(base.blocks)
        spec = layout_spec(args.layout, depth, f8_untie=args.f8_untie)
        check_moments(mom, H.tied_blocks(spec), weights_sha, need_means=metric == 'psc')
        geo = dict(depth=depth, d=int(base.embed_dim), hidden=int(base.blocks[0].mlp.fc1.out_features),
                   n_pos=int(base.pos_embed.shape[1]), patch=int(base.patch_size))
        stats_id = moments_identity(mom)
        guard = lambda: P.check_guards(run, torch.device('cpu'), args.max_rss_gb)     # noqa: E731
        recs = compute_spectra(run, base, mom, spec.pairs, metric, eps, deadline, guard)
        head = dict(metric=metric, eps=eps if metric != 'meanC' else MEANC_EPS, layout=args.layout,
                    f8_untie=args.f8_untie, pairs=[f'{a}-{b}' for a, b in spec.pairs], geometry=geo, stats=stats_id,
                    weights_l_sha256=weights_sha)
        spectra_sha = save_spectra(run.out / 'spectra.json', recs, head)
        spectra_src = str(run.out / 'spectra.json')
        del base, mom
    spec = layout_spec(args.layout, geo['depth'], metric=metric, ps_eps=eps or T.PS_EPS, f8_untie=args.f8_untie)
    if [f'{a}-{b}' for a, b in spec.pairs] != list(head.get('pairs', [f'{a}-{b}' for a, b in spec.pairs])):
        raise ValueError(f'spectra pairs {head.get("pairs")} differ from layout {args.layout} pairs')
    weights_map = None
    rates_id = None
    if rates is not None:
        if rates.get('metric') != metric or (metric != 'meanC' and float(rates.get('ps_eps')) != eps):
            raise ValueError(f'--rates {args.rates}: measured with metric {rates.get("metric")} eps '
                             f'{rates.get("ps_eps")}; this allocation uses {metric} eps {eps} (rho units differ)')
        weights_map = {}
        for a, b in spec.pairs:
            for m in T.MATRICES:
                v = (rates['rates'].get(f'{a}-{b}') or {}).get(m)
                if v is None or not math.isfinite(float(v)) or float(v) < 0:
                    raise ValueError(f'--rates {args.rates}: no finite rate >= 0 for {a}-{b} {m}')
                weights_map[(f'{a}-{b}', m)] = float(v)
        rates_id = dict(file_sha256=T.sha256_file(args.rates), protocol_sha256=rates.get('protocol_sha256'),
                        measure=rates.get('measure'), rank=rates.get('rank'), stats_sha256=rates.get('stats_sha256'),
                        same_stats=rates.get('stats_sha256') == (stats_id or {}).get('stats_sha256'))
        if not rates_id['same_stats']:
            run.log('WARNING: the rates were measured with other statistics than this allocation (recorded)')
    budget_arg, iso = args.budget, None
    if getattr(args, 'iso_phi', None) is not None:         # VOD-E024 --iso-phi: the smallest grid trunk at <= target
        f, trunk0, rng = mckp_objective(recs, spec, geo['d'], geo['hidden'], geo['n_pos'], geo['patch'], None,
                                        weights_map, args.granularity or None)
        iso = iso_trunk(f, trunk0, int(getattr(args, 'width_credit', 0) or 0), float(args.iso_phi), rng)
        budget_arg = str(iso['budget'])
        run.log(f'iso-phi {args.iso_phi}: trunk {iso["trunk"]:,} (budget {iso["budget"]:,}, objective '
                f'{iso["objective"]:.6g}; {len(iso["evaluations"])} DP solves)')
    res = waterfill_solve(recs, spec, geo['d'], geo['hidden'], geo['n_pos'], geo['patch'], budget_arg,
                          args.uniform_rank, None if args.trunk_cap is not None and args.trunk_cap < 0 else
                          args.trunk_cap, weights_map, args.granularity or None,
                          width_credit=int(getattr(args, 'width_credit', 0) or 0))
    if iso is not None:
        if abs(res['objective']['optimum'] - iso['objective']) > 1e-12 * max(1.0, iso['objective']):
            raise AssertionError(f'iso objective {iso["objective"]} != the allocation objective '
                                 f'{res["objective"]["optimum"]}')
        res['iso'] = iso
    rows = res.pop('rows')
    P._write_table(run.out / 'waterfill.csv', rows)
    credit = int(getattr(args, 'width_credit', 0) or 0)
    doc = dict(res['rank_map'], note=(f'alloc waterfill {run.out.name}: metric {metric}'
                                      f'{"" if metric == "meanC" else f" eps {eps:g}"}, budget {res["budget"]:,} '
                                      f'({args.budget}), weights {"rates" if rates else "1"}; heal --rank '
                                      f'{args.uniform_rank} --init aligned+split --whiten on --tie-metric {metric}'
                                      + (f'; width credit {credit:,} (planned trunk {res["planned_trunk"]:,}, net '
                                         f'{res["planned_trunk_net"]:,})' if credit else '')))
    P.atomic_json(run.out / 'rank_map.json', doc)
    T.load_rank_map(run.out / 'rank_map.json')          # round trip through heal's loader
    res.update(rank_map_file=str(run.out / 'rank_map.json'), rank_map_sha256=T.sha256_file(run.out / 'rank_map.json'),
               spectra_file=spectra_src, spectra_sha256=spectra_sha, stats=stats_id, rates=rates_id, metric=metric,
               eps=eps, geometry=geo, complete=True,
               # review fix: F8's untied pair is part of the layout heal must build (heal --f8-untie), and the eps is
               # written exactly (repr: '0.0001' for 1e-4, as before; ':g' rounded to 6 significant digits)
               heal_options=(f'--layout {args.layout}'
                             f'{f" --f8-untie {args.f8_untie}" if args.layout == "F8" and args.f8_untie else ""} '
                             f'--rank {args.uniform_rank} --init aligned+split --whiten on '
                             f'--tie-metric {metric}{"" if metric == "meanC" else f" --ps-eps {eps!r}"} --rank-map '
                             f'{run.out / "rank_map.json"}'))
    o = res['objective']
    run.log(f'waterfill {metric}: budget {res["budget"]:,} ({res["capacity_units"]} units of {res["granularity"]}); '
            f'objective rank0 {o["rank0"]:.6g}, uniform r{args.uniform_rank} {o["uniform"]:.6g}, optimum '
            f'{o["optimum"]:.6g} ({o["change_vs_uniform"]}); spent {res["dp"]["cost"]:,}, trunk '
            f'{res["planned_trunk"]:,}'
            f', untied {res["n_untied"]}')
    run.event('waterfill_done', objective=o, budget=res['budget'], planned_trunk=res['planned_trunk'])
    return res


# --------------------------------------------------------------------------------------------------------------------
# composed pair MLPs (VOD-E024; tying module docstring "Composed pair MLP")
# --------------------------------------------------------------------------------------------------------------------
def gelu_moments(m: torch.Tensor, s: torch.Tensor, n: int = GH_NODES) -> Tuple[torch.Tensor, ...]:
    """(E g'(z), E g'(z)^2, E g(z), E g(z)^2) per unit for z ~ N(m_j, s_j^2), g = exact GELU z Phi(z), by n-point
    Gauss-Hermite quadrature (port of the ALG-2 design script hyb_pair_q.gelu_moments). float64."""
    x, w = np.polynomial.hermite.hermgauss(int(n))
    x = torch.as_tensor(x, dtype=torch.float64)
    w = torch.as_tensor(w, dtype=torch.float64) / math.sqrt(math.pi)
    m, s = m.to(torch.float64), s.to(torch.float64)
    z = m[:, None] + math.sqrt(2.0) * s[:, None] * x[None, :]
    Phi = 0.5 * (1 + torch.erf(z / math.sqrt(2.0)))
    phi = torch.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    gp = Phi + z * phi
    g = z * Phi
    return (gp * w).sum(1), (gp * gp * w).sum(1), (g * w).sum(1), (g * g * w).sum(1)


def mlp_rank0_params(d: int, hidden: int) -> int:
    """A standard tied pair's MLP at rank 0: shared fc1 and fc2 plus both applications' fc1 / fc2 biases
    (2 d m + 2 m + 2 d = 8,398,848 for ViT-L)."""
    return 2 * d * hidden + 2 * hidden + 2 * d


def composed_cost(d: int, hidden: int, kappa: int, r1, fc2) -> int:
    """The MCKP (Lambda) cost of a composed pair MLP option: tying.composed_mlp_params total - mlp_rank0_params."""
    return T.composed_mlp_params(d, kappa, r1, fc2, True)['total'] - mlp_rank0_params(d, hidden)


class _Quad:
    """tr(R S R^T) for R = W - X_K (X on the kept columns K, 0 elsewhere) for one application and one set of
    statistics S (m x m): E0 - 2 <X, (W S)_K> + <X S_KK, X> with W S and E0 = tr(W S W^T) formed once. float64."""

    def __init__(self, W: torch.Tensor, S: torch.Tensor):
        self.W, self.S = W, S
        self.G = W @ S
        self.E0 = float((self.G * W).sum())

    def err(self, K: torch.Tensor, SKK: torch.Tensor, X: torch.Tensor) -> float:
        return float(self.E0 - 2 * (X * self.G[:, K]).sum() + ((X @ SKK) * X).sum())


def _fc1_out_err(W2K: torch.Tensor, g1: torch.Tensor, q: torch.Tensor, E: torch.Tensor, C: torch.Tensor) -> float:
    """tr(Q E C E^T) with Q = (W2_K^T W2_K) o (g1 g1^T + diag(g2 - g1^2)) (the K-FAC output-unit transfer of an fc1
    error E, hyb_pair_q): tr(F C F^T) with F = W2_K diag(g1) E, plus sum_j q_j (E C E^T)_jj with
    q = diag(W2_K^T W2_K) (g2 - g1^2). float64."""
    F = (W2K * g1) @ E
    EC = E @ C
    return float(((F @ C) * F).sum() + (((EC * E).sum(1)) * q).sum())


def composed_mlp_options(Pa: Dict[str, torch.Tensor], Pb: Dict[str, torch.Tensor], fit: dict, err: dict,
                         kappas: Sequence[int] = COMPOSED_KAPPAS, r1s: Sequence = COMPOSED_R1,
                         r2s: Sequence = COMPOSED_R2, anchor: Tuple = (UNIFORM_RANK, UNIFORM_RANK),
                         eps: float = T.COMPOSED_RIDGE_EPS, damp: float = T.COMPOSED_OBS_DAMP,
                         ps_eps: float = T.PS_EPS, guard=None, log=None) -> dict:
    """Every composed option of one aligned tied pair (port of the ALG-2 design scripts hyb_pair / hyb_pair_q onto
    tying.ps_tie / widthprune): joint OBS keep sets on the fit fc2 covariances, ridge / Schur fc2 targets (eps), the
    PSc fc2 tie of the targets on Sigma_KK (ps_eps) at every tied r2, the PS fc1 tie of the kept rows (uncentred,
    ps_eps) at every tied r1. Errors in MLP-output units, summed over both applications:
      e2 = E||W2_u (h - mu) - W_eff,u (h_K - mu_K)||^2 = tr(R S R^T), R = W2_u - [W_eff,u on K] (fc2 'untie': the
           ridge target, the Schur residual for eps -> 0), S = the fit Sigma (in) or the held-out Sigma + o o^T,
           o = mu_ho - mu_fit (the bias holds the fit means);
      e1 = tr(Q_u E_u C1_u E_u^T), the K-FAC transfer of the fc1 row error E_u = W1_u[K] - W1_eff,u (Q of the fit
           Gaussian GELU' moments g1, g2; C1 the uncentred fc1-input moment of that set); fc1 'untie' 0.
    Pa, Pb: block parameters (block b I3-aligned). fit / err: dict(C1=(a, b), S2=(a, b), mu2=(a, b)) float64 (fc2
    covariances / means in a's unit order), fit also mu1=(a, b) (fc1-input means, for the GELU moments). anchor =
    (r1_wf, r2_wf): the composed construction at kappa = m with those ranks gives e_wf (the unit anchor). Returns
    dict(options [dict(kappa, r1, fc2, cost, params, e1_in, e1_ho, e2_in, e2_ho, e_in, e_ho, keep_sha256)], anchor,
    order, increments, deltas, keep_sha256 {kappa: sha}, gelu_check, ridge)."""
    from research_reset.vodepth import widthprune as WP
    W2 = (Pa['fc2.weight'].to(torch.float64), Pb['fc2.weight'].to(torch.float64))
    b2 = (Pa['fc2.bias'].to(torch.float64), Pb['fc2.bias'].to(torch.float64))
    W1 = (Pa['fc1.weight'].to(torch.float64), Pb['fc1.weight'].to(torch.float64))
    b1 = (Pa['fc1.bias'].to(torch.float64), Pb['fc1.bias'].to(torch.float64))
    d, m = W2[0].shape
    kappas = sorted({int(k) for k in kappas}, reverse=True)
    if not kappas or kappas[-1] < 1 or kappas[0] > m:
        raise ValueError(f'composed options: kappas {kappas} outside 1..{m}')
    r1_wf, r2_wf = anchor
    if r1_wf == T.UNTIE or r2_wf == T.UNTIE:
        raise ValueError('composed options: the anchor ranks must be tied ranks (an untied anchor has rho 0)')
    say = log or (lambda msg: None)
    t0 = time.time()
    order, incr, deltas = WP.obs_path_joint(list(W2), list(fit['S2']), m - kappas[-1], damp)
    say(f'joint OBS: {len(order)} removals, increments {float(np.sum(incr)):.6g} ({time.time() - t0:.1f}s)')
    if guard:
        guard()
    gm, check = [], []
    for u in range(2):
        C1, mu1 = fit['C1'][u].to(torch.float64), fit['mu1'][u].to(torch.float64)
        Sx = C1 - torch.outer(mu1, mu1)
        mz = W1[u] @ mu1 + b1[u]
        sz = ((W1[u] @ Sx) * W1[u]).sum(1).clamp_min(1e-12).sqrt()
        g1, g2, e1, e2 = gelu_moments(mz, sz)
        gm.append((g1, g2))
        mu2 = fit['mu2'][u]
        c2 = fit['S2'][u].diagonal() + mu2 * mu2
        rel = (e1 - mu2).abs() / (mu2.abs() + 1e-3)
        check.append(dict(mean_pred_vs_meas_corr=float(np.corrcoef(e1.numpy(), mu2.numpy())[0, 1]),
                          msq_pred_vs_meas_corr=float(np.corrcoef(e2.numpy(), c2.numpy())[0, 1]),
                          mean_abs_rel_err_median=float(rel.median()), g1_mean=float(g1.mean()),
                          g2_mean=float(g2.mean())))
        del Sx
    quads = {(u, s): _Quad(W2[u], (fit if s == 'in' else err)['S2'][u]) for u in range(2) for s in ('in', 'ho')}
    C1s = {(u, s): (fit if s == 'in' else err)['C1'][u].to(torch.float64) for u in range(2) for s in ('in', 'ho')}
    t1 = sorted({r for r in r1s if r != T.UNTIE}, key=int)
    t2 = sorted({r for r in r2s if r != T.UNTIE}, key=int)
    levels = sorted(set(kappas) | {m}, reverse=True)
    out, shas, ridge_rec, anchor_rec = [], {}, {}, None
    for kappa in levels:
        tk = time.time()
        keep = WP.keep_from_path(order, m, kappa)
        K = torch.as_tensor(np.nonzero(keep)[0])
        sha = T.keep_sha256(K)
        shas[kappa] = sha
        tg = WP.ridge_targets_pair(list(W2), list(b2), keep, [(fit['mu2'][u], fit['S2'][u]) for u in range(2)],
                                   eps=eps)
        ridge_rec[kappa] = [dict(eps=x['eps'], lam=x['lam'], solver=x['solver']) for x in tg]
        SKK = {(u, s): (fit if s == 'in' else err)['S2'][u][K][:, K] for u in range(2) for s in ('in', 'ho')}
        e2 = {}
        e2[T.UNTIE] = {s: sum(quads[(u, s)].err(K, SKK[(u, s)], tg[u]['W']) for u in range(2)) for s in ('in', 'ho')}
        r2list = t2 + ([r2_wf] if kappa == m and r2_wf not in t2 else [])
        if r2list:
            for r, tie in zip(r2list, T.ps_tie_ranks(tg[0]['W'], tg[1]['W'], r2list, SKK[(0, 'in')], SKK[(1, 'in')],
                                                     ps_eps)):
                e2[r] = {s: sum(quads[(u, s)].err(K, SKK[(u, s)], tie.effective('ab'[u])) for u in range(2))
                         for s in ('in', 'ho')}
        del tg
        if guard:
            guard()
        e1 = {T.UNTIE: dict(**{'in': 0.0, 'ho': 0.0})}
        r1list = t1 + ([r1_wf] if kappa == m and r1_wf not in t1 else [])
        if r1list:
            W2K = [W2[u][:, K] for u in range(2)]
            g1 = [gm[u][0][K] for u in range(2)]
            q = [(W2K[u] * W2K[u]).sum(0) * (gm[u][1][K] - gm[u][0][K] ** 2) for u in range(2)]
            W1K = [W1[u][K] for u in range(2)]
            for r, tie in zip(r1list, T.ps_tie_ranks(W1K[0], W1K[1], r1list, C1s[(0, 'in')], C1s[(1, 'in')],
                                                     ps_eps)):
                E = [W1K[u] - tie.effective('ab'[u]) for u in range(2)]
                e1[r] = {s: sum(_fc1_out_err(W2K[u], g1[u], q[u], E[u], C1s[(u, s)]) for u in range(2))
                         for s in ('in', 'ho')}
            del W2K, W1K
        del SKK
        if kappa == m:
            anchor_rec = dict(kappa=m, r1=r1_wf, fc2=r2_wf, e1_in=e1[r1_wf]['in'], e1_ho=e1[r1_wf]['ho'],
                              e2_in=e2[r2_wf]['in'], e2_ho=e2[r2_wf]['ho'],
                              e_in=e1[r1_wf]['in'] + e2[r2_wf]['in'], e_ho=e1[r1_wf]['ho'] + e2[r2_wf]['ho'],
                              cost=composed_cost(d, m, m, r1_wf, r2_wf))
        if kappa in kappas:
            cap1, cap2 = T.break_even_rank(kappa, d), T.break_even_rank(d, kappa)
            for r1 in r1s:
                if r1 != T.UNTIE and int(r1) > cap1:
                    continue
                for r2 in r2s:
                    if r2 != T.UNTIE and int(r2) > cap2:
                        continue
                    a1, a2 = e1[r1], e2[r2]
                    out.append(dict(kappa=kappa, r1=r1, fc2=r2, cost=composed_cost(d, m, kappa, r1, r2),
                                    params=T.composed_mlp_params(d, kappa, r1, r2, True)['total'],
                                    e1_in=a1['in'], e1_ho=a1['ho'], e2_in=a2['in'], e2_ho=a2['ho'],
                                    e_in=a1['in'] + a2['in'], e_ho=a1['ho'] + a2['ho'], keep_sha256=sha))
        if guard:
            guard()
        say(f'kappa {kappa}: fc2 untie in/ho {e2[T.UNTIE]["in"]:.6g}/{e2[T.UNTIE]["ho"]:.6g}, '
            f'{len(r2list)} fc2 and {len(r1list)} fc1 ranks ({time.time() - tk:.1f}s)')
    del quads
    return dict(options=out, anchor=anchor_rec, order=[int(x) for x in order], increments=[float(x) for x in incr],
                deltas=deltas, keep_sha256={str(k): v for k, v in shas.items()}, gelu_check=check,
                ridge={str(k): v for k, v in ridge_rec.items()}, d=d, m=m, kappas=kappas,
                r1s=[r for r in r1s], r2s=[r for r in r2s], eps=float(eps), damp=float(damp), ps_eps=float(ps_eps),
                seconds=time.time() - t0)


def composed_group(pair: str, res: dict, rho_wf: float, group_error: str = 'ho') -> dict:
    """The MCKP group of one pair from composed_mlp_options: rho = rho_wf e / e_wf in the chosen error set (ho: the
    held-out errors, in: the fit errors), with both conversions kept (rho_in, rho_ho). rho_wf: the pair's E020
    in-sample rho_fc1(r1_wf) + rho_fc2(r2_wf) (the unit anchor; DERIVED conversion, ALG-2 joint_mckp)."""
    if group_error not in ('ho', 'in'):
        raise ValueError(f'group error {group_error!r} not ho / in')
    an = res['anchor']
    if not (an['e_in'] > 0 and an['e_ho'] > 0 and rho_wf > 0):
        raise ValueError(f'pair {pair}: degenerate unit anchor (e_wf in {an["e_in"]}, ho {an["e_ho"]}, rho_wf '
                         f'{rho_wf})')
    opts = []
    for o in res['options']:
        r_in, r_ho = rho_wf * o['e_in'] / an['e_in'], rho_wf * o['e_ho'] / an['e_ho']
        opts.append(dict(choice=dict(kappa=o['kappa'], r1=o['r1'], fc2=o['fc2']), cost=int(o['cost']),
                         rho=r_ho if group_error == 'ho' else r_in, rho_in=r_in, rho_ho=r_ho, e_in=o['e_in'],
                         e_ho=o['e_ho'], keep_sha256=o['keep_sha256']))
    return dict(pair=pair, options=opts, eps=res['eps'], damp=res['damp'], rho_wf=rho_wf, anchor=an)


def _parse_grid(text: str, untie_ok: bool = True) -> List:
    out = []
    for v in filter(None, (s.strip() for s in str(text).split(','))):
        if v == T.UNTIE and untie_ok:
            out.append(T.UNTIE)
        else:
            out.append(int(v))
    if not out or any(v != T.UNTIE and v < 0 for v in out):
        raise ValueError(f'grid {text!r}: integers >= 0' + (" or 'untie'" if untie_ok else ''))
    return out


def run_composed(run: Run, args, weights: Path, weights_sha: Optional[str], deadline: float) -> dict:
    """alloc composed: per composed pair the option grid (composed_mlp_options on --stats fit / --heldout errors),
    then one exact MCKP with the attention / standard items (waterfill_groups) at --budget or --iso-phi; writes
    composed_pairs/<a>_<b>.json (resume cache), composed_options.csv, waterfill.csv, rank_map.json, composed.json."""
    metric = args.metric
    eps = float(args.ps_eps)
    head, recs = load_spectra(args.spectra)
    if head.get('metric') != metric or float(head.get('eps')) != eps:
        raise ValueError(f'--spectra {args.spectra}: metric {head.get("metric")} eps {head.get("eps")}, this run '
                         f'asks {metric} eps {eps}')
    if weights_sha and head.get('weights_l_sha256') and head['weights_l_sha256'] != weights_sha:
        raise ValueError(f'--spectra {args.spectra}: computed on other DINOv2-L weights')
    geo = head['geometry']
    spec = layout_spec(args.layout, geo['depth'], metric=metric, ps_eps=eps, f8_untie=args.f8_untie)
    if [f'{a}-{b}' for a, b in spec.pairs] != list(head.get('pairs', [f'{a}-{b}' for a, b in spec.pairs])):
        raise ValueError(f'spectra pairs {head.get("pairs")} differ from layout {args.layout} pairs')
    cpairs = T.parse_pairs(args.pairs)
    bad = [p for p in cpairs if p not in spec.pairs]
    if bad:
        raise ValueError(f'--pairs {bad} are not tied pairs of layout {args.layout}')
    a_default, a_entries, a_sha = T.load_rank_map(args.anchor_map)
    a_ranks = {(p, m_): v for p, m_, v in a_entries}
    by = {(r['pair'], r['matrix']): r for r in recs}
    kappas = _parse_grid(args.kappas, False)
    r1s, r2s = _parse_grid(args.r1_grid), _parse_grid(args.r2_grid)
    rho_wf, anchors = {}, {}
    for a, b in cpairs:
        p = f'{a}-{b}'
        r1w, r2w = a_ranks.get(((a, b), 'fc1'), a_default), a_ranks.get(((a, b), 'fc2'), a_default)
        anchors[p] = (r1w, r2w)
        rho_wf[p] = rho_at(by[(p, 'fc1')], r1w) + rho_at(by[(p, 'fc2')], r2w)
    fit_mom, err_mom = load_moments(args.stats), load_moments(args.heldout)
    blocks = sorted({k for p in cpairs for k in p})
    check_moments(fit_mom, blocks, weights_sha, need_means=True, what='--stats')
    check_moments(err_mom, blocks, weights_sha, need_means=True, what='--heldout')
    inputs = dict(stats=moments_identity(fit_mom), heldout=moments_identity(err_mom),
                  spectra_sha256=T.sha256_file(args.spectra), anchor_map_sha256=a_sha, weights_l_sha256=weights_sha)
    check_resume_inputs(run, inputs, 'composed_options.csv')
    base = T.load_dinov2(weights, 'vit_large', torch.float32, _arch(args.arch_l))
    if [int(base.embed_dim), int(base.blocks[0].mlp.fc1.out_features), len(base.blocks)] != \
            [geo['d'], geo['hidden'], geo['depth']]:
        raise ValueError('the DINOv2-L weights do not match the spectra geometry')
    builder = T.TyingBuilder(base)
    pdir = run.out / 'composed_pairs'
    pdir.mkdir(exist_ok=True)
    sink = P.CsvSink(run.out / 'composed_options.csv', COMPOSED_FIELDS)
    guard = lambda: P.check_guards(run, torch.device('cpu'), args.max_rss_gb)     # noqa: E731
    groups, per_pair = [], {}
    try:
        for a, b in cpairs:
            p = f'{a}-{b}'
            path = pdir / f'{a}_{b}.json'
            if args.resume and path.exists():
                res = json.loads(path.read_text())
                run.log(f'composed {p}: reused {path.name}')
            else:
                if time.time() > deadline:
                    raise Stopped(f'--max-minutes reached before composed pair {p}')
                tp = time.time()
                Pa, Pb = builder.params(a, b, True)
                sets = {}
                for name, mom in (('fit', fit_mom), ('err', err_mom)):
                    Ca, Cb, mua, mub = pair_moments(builder, mom, a, b)
                    sets[name] = dict(C1=(Ca['fc1'], Cb['fc1']), mu1=(mua['fc1'], mub['fc1']),
                                      mu2=(mua['fc2'], mub['fc2']),
                                      S2=(Ca['fc2'] - torch.outer(mua['fc2'], mua['fc2']),
                                          Cb['fc2'] - torch.outer(mub['fc2'], mub['fc2'])))
                    del Ca, Cb
                for u in range(2):          # held-out errors around the fit means (the compensated bias holds them)
                    o = sets['err']['mu2'][u] - sets['fit']['mu2'][u]
                    sets['err']['S2'][u].add_(torch.outer(o, o))
                res = composed_mlp_options(Pa, Pb, sets['fit'], sets['err'], kappas, r1s, r2s, anchors[p],
                                           args.ridge_eps, args.obs_damp, eps, guard,
                                           lambda msg: run.log(f'composed {p}: {msg}'))
                del sets, Pa, Pb
                res.update(pair=p, a=a, b=b, rho_wf=rho_wf[p], anchor_ranks=list(anchors[p]))
                for o in res['options']:            # rows first: a pair file never exists without its rows (the
                    sink.write(dict(pair=p, **o))   # resume input check keys on them); the table is rewritten below
                P.atomic_json(path, res)
                run.log(f'composed {p}: {len(res["options"])} options, e_wf in/ho {res["anchor"]["e_in"]:.6g}/'
                        f'{res["anchor"]["e_ho"]:.6g} ({time.time() - tp:.1f}s)')
                run.write_progress(phase='composed', pair=p)
            per_pair[p] = res
            groups.append(composed_group(p, res, rho_wf[p], args.group_error))
    finally:
        sink.close()
    P._write_table(run.out / 'composed_options.csv', [dict({k: None for k in COMPOSED_FIELDS}, pair=p, **o)
                                                      for p, res in per_pair.items() for o in res['options']])
    del base, builder, fit_mom, err_mom
    credit = int(args.width_credit or 0)
    cap = None if args.trunk_cap is not None and args.trunk_cap < 0 else args.trunk_cap
    iso = None
    budget_arg = args.budget
    if args.iso_phi is not None:
        f, trunk0, rng = mckp_objective(recs, spec, geo['d'], geo['hidden'], geo['n_pos'], geo['patch'], groups,
                                        None, args.granularity or None)
        iso = iso_trunk(f, trunk0, credit, float(args.iso_phi), rng)
        budget_arg = str(iso['budget'])
        run.log(f'iso-phi {args.iso_phi}: trunk {iso["trunk"]:,} (budget {iso["budget"]:,}, objective '
                f'{iso["objective"]:.6g}; {len(iso["evaluations"])} DP solves)')
    res = waterfill_groups(recs, spec, geo['d'], geo['hidden'], geo['n_pos'], geo['patch'], groups, budget_arg,
                           args.uniform_rank, cap, None, args.granularity or None, width_credit=credit)
    if iso is not None and abs(res['objective']['optimum'] - iso['objective']) > 1e-12 * max(1.0, iso['objective']):
        raise AssertionError(f'iso objective {iso["objective"]} != the allocation objective '
                             f'{res["objective"]["optimum"]}')
    rows, grows = res.pop('rows'), res.pop('group_rows')
    P._write_table(run.out / 'waterfill.csv', rows + grows)
    obj_items = sum(r['rho'] for r in rows)
    pairs_out = {}
    for g, gr in zip(groups, grows):
        o = next(x for x in g['options'] if x['choice'] == dict(kappa=gr['kappa'], r1=gr['r1'], fc2=gr['fc2']))
        pairs_out[g['pair']] = dict(kappa=gr['kappa'], keep_sha256=o['keep_sha256'], r1=gr['r1'],
                                    fc2_mode='untie' if gr['fc2'] == T.UNTIE else 'psc', fc2=gr['fc2'],
                                    eps=g['eps'], damp=g['damp'], cost=gr['cost'], phi_in=o['rho_in'],
                                    phi_ho=o['rho_ho'], e_in=o['e_in'], e_ho=o['e_ho'], rho_wf=g['rho_wf'],
                                    anchor_ranks=list(anchors[g['pair']]), e_wf_in=g['anchor']['e_in'],
                                    e_wf_ho=g['anchor']['e_ho'],
                                    keep_source='joint OBS on --stats (DINOv2-L) fc2 covariances; the build '
                                                'recomputes keep sets on its own statistics')
    note = (f'alloc composed {run.out.name}: metric {metric} eps {eps:g}, budget {res["budget"]:,} '
            f'({"iso-phi " + str(args.iso_phi) if iso else args.budget}), group error {args.group_error}')
    doc = dict(res['rank_map'], note=note)
    P.atomic_json(run.out / 'rank_map.json', doc)
    T.load_rank_map(run.out / 'rank_map.json')
    plan_doc = dict(res['mlp_plan'], note=note)
    comp = dict(format=COMPOSED_FORMAT, mlp_plan=plan_doc, rank_map=doc, pairs=pairs_out,
                phi=res['objective']['optimum'], phi_in=obj_items + sum(v['phi_in'] for v in pairs_out.values()),
                phi_ho=obj_items + sum(v['phi_ho'] for v in pairs_out.values()),
                phi_note=('phi = the MCKP objective (rank items: E020 in-sample spectra rho; composed pairs: rho_wf e/'
                          f'e_wf with e the {args.group_error} errors); phi_in / phi_ho use the fit / held-out error '
                          'ratios for the composed pairs (rank items have in-sample rho only)'),
                group_error=args.group_error, budget=res['budget'], planned_trunk=res['planned_trunk'],
                planned_trunk_net=res.get('planned_trunk_net', res['planned_trunk']), width_credit=credit,
                trunk_rank0=res['trunk_rank0'], iso=iso, label=res['label'],
                mlp_plan_digest=res['mlp_plan_digest'], rank_map_digest=res['rank_map_digest'],
                rank_map_sha256=T.sha256_file(run.out / 'rank_map.json'))
    P.atomic_json(run.out / 'composed.json', comp)
    plan = T.load_mlp_plan(run.out / 'composed.json')[0]          # round trip through the builder's loader
    if T.mlp_plan_digest(plan) != res['mlp_plan_digest']:
        raise AssertionError('composed.json mlp plan does not round-trip')
    res.update(composed_file=str(run.out / 'composed.json'), composed_sha256=T.sha256_file(run.out / 'composed.json'),
               rank_map_file=str(run.out / 'rank_map.json'), rank_map_sha256=comp['rank_map_sha256'],
               spectra_file=str(args.spectra), spectra_sha256=inputs['spectra_sha256'], anchor_map=str(args.anchor_map),
               anchor_map_sha256=a_sha, stats=inputs['stats'], heldout=inputs['heldout'], metric=metric, eps=eps,
               geometry=geo, iso=iso, phi=comp['phi'], phi_in=comp['phi_in'], phi_ho=comp['phi_ho'],
               pairs=pairs_out, complete=True)
    o = res['objective']
    run.log(f'composed: budget {res["budget"]:,}; objective {o["optimum"]:.6g} (phi_in {comp["phi_in"]:.6g}, phi_ho '
            f'{comp["phi_ho"]:.6g}); trunk {res["planned_trunk"]:,}'
            + (f' (net {res["planned_trunk_net"]:,})' if credit else '')
            + '; picks ' + ', '.join(f'{p} k{v["kappa"]}/{v["r1"]}/{v["fc2"]}' for p, v in pairs_out.items()))
    run.event('composed_done', objective=o, budget=res['budget'], planned_trunk=res['planned_trunk'])
    return res

# --------------------------------------------------------------------------------------------------------------------
# rates (exchange rates for ALG-3)
# --------------------------------------------------------------------------------------------------------------------
def rates_spec(depth: int, pair: Tuple[int, int], matrix: str, rank: int, metric: str = 'meanC',
               ps_eps: float = T.PS_EPS) -> T.TieSpec:
    """The single-matrix tie: tying.variant('P<a>-<b>') at `rank` (i3split, whitened, `metric`) with the pair's other
    three matrices untied by a rank map, so only `matrix` of pair (a, b) differs from untied L."""
    a, b = pair
    rm = {(a, b): {m: T.UNTIE for m in T.MATRICES if m != matrix}}
    return T.variant(f'P{a}-{b}', depth, rank=int(rank), mode='i3split', whiten=True, tie_metric=metric,
                     ps_eps=ps_eps if metric != 'meanC' else T.PS_EPS, rank_map=rm)


def parse_items(text: Optional[str], pairs: Sequence[Tuple[int, int]]) -> List[Tuple[Tuple[int, int], str]]:
    """'all' / '' -> every (pair, matrix) of `pairs`; else 'a-b:m,a-b:m' (each must be an item of the layout)."""
    allit = [(p, m) for p in pairs for m in T.MATRICES]
    if not text or text == 'all':
        return allit
    out = []
    for part in filter(None, (s.strip() for s in str(text).split(','))):
        p, _, m = part.partition(':')
        it = (T.parse_pairs(p)[0], m.strip())
        if it not in allit:
            raise ValueError(f'item {part!r} is not a (pair, matrix) of the layout pairs {list(pairs)}')
        if it not in out:
            out.append(it)
    return out


def nsr(c: Optional[float]) -> Optional[float]:
    """(1 - c^2) / c^2 for a mean tap cosine c > 0 (else None)."""
    if c is None or not c > 0:
        return None
    return (1.0 - c * c) / (c * c)


def loglog_slope(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Least-squares slope of log y on log x over the points with x, y > 0 (None with fewer than 2 distinct x)."""
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x is not None and y is not None and x > 0 and y > 0]
    if len({p[0] for p in pts}) < 2:
        return None
    lx, ly = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    return float(np.polyfit(lx, ly, 1)[0])


def rates_table(rows: Sequence[dict], configs: Sequence[dict], n_images: int, measure: str = 'rel_mean',
                main_rank: int = RATES_RANK, band: Tuple[float, float] = LINEARITY_BAND) -> dict:
    """Aggregate per-image fidelity rows into per-config means and the exchange rates.
    configs: dict(config, pair 'a-b', matrix, rank, rho). Per config: means over images of rel1..4, rel_mean, cos1..4;
    nsr_t = (1 - c_t^2)/c_t^2 of the mean cosine c_t, nsr_sum = sum_t nsr_t; rate = measure / rho. Only configs with
    every image are complete. rates[pair][matrix] = the rate at main_rank. linearity: per item measured at >= 2 ranks,
    the log-log slope of measure on rho (in band -> linear rate adequate)."""
    if measure not in MEASURES:
        raise ValueError(f'measure {measure!r} not in {MEASURES}')
    by: Dict[str, List[dict]] = {}
    for r in rows:
        by.setdefault(str(r['config']), []).append(r)
    table = []
    for c in configs:
        rs = by.get(c['config'], [])
        ids = {str(r['image']) for r in rs}
        rec = dict(config=c['config'], pair=c['pair'], matrix=c['matrix'], rank=int(c['rank']), rho=c['rho'],
                   n_images=len(ids), complete=len(ids) == n_images)
        for k in ('rel1', 'rel2', 'rel3', 'rel4', 'rel_mean', 'cos1', 'cos2', 'cos3', 'cos4'):
            rec[k] = _mean(float(r[k]) for r in rs) if rs else None
        n = [nsr(rec[f'cos{t}']) for t in range(1, 5)]
        for t in range(1, 5):
            rec[f'nsr{t}'] = n[t - 1]
        rec['nsr_sum'] = None if any(v is None for v in n) else float(sum(n))
        val = rec[measure]
        rec['rate'] = None if val is None or not c['rho'] or not c['rho'] > 0 else float(val) / float(c['rho'])
        table.append(rec)
    rates: Dict[str, Dict[str, Optional[float]]] = {}
    for rec in table:
        if rec['rank'] == main_rank:
            rates.setdefault(rec['pair'], {})[rec['matrix']] = rec['rate'] if rec['complete'] else None
    lin = []
    for key in sorted({(r['pair'], r['matrix']) for r in table}):
        pts = sorted((r for r in table if (r['pair'], r['matrix']) == key and r['complete']), key=lambda r: r['rank'])
        if len(pts) < 2:
            continue
        slope = loglog_slope([r['rho'] for r in pts], [r[measure] for r in pts])
        lin.append(dict(pair=key[0], matrix=key[1], ranks=[r['rank'] for r in pts], rho=[r['rho'] for r in pts],
                        measure=[r[measure] for r in pts], slope=slope,
                        in_band=None if slope is None else bool(band[0] <= slope <= band[1])))
    return dict(table=table, rates=rates, linearity=lin, measure=measure, rank=main_rank, band=list(band),
                complete=all(r['complete'] for r in table))


def run_rates(run: Run, args, device, weights: Path, weights_sha: str, deadline: float) -> dict:
    metric = args.metric
    eps = None if metric == 'meanC' else float(args.ps_eps)
    mom = load_moments(args.stats)
    frames, finfo = train_frames(args.manifest, run)
    sel = H.select_stats_frames(frames, args.n_images, args.salt)
    if args.n_images > 0 and len(sel) < args.n_images:
        raise ValueError(f'only {len(sel)} train frames for --n-images {args.n_images}')
    check_resume_inputs(run, dict(stats=moments_identity(mom), weights_l_sha256=weights_sha,
                                  frame_ids_sha256=_ids_sha([f.id for f in sel])), 'per_image.csv')
    base = T.load_dinov2(weights, 'vit_large', torch.float32, _arch(args.arch_l)).to(device)
    depth, d, hidden = len(base.blocks), int(base.embed_dim), int(base.blocks[0].mlp.fc1.out_features)
    lspec = layout_spec(args.layout, depth, f8_untie=args.f8_untie)
    items = parse_items(args.items, lspec.pairs)
    lin = parse_items(args.linearity, lspec.pairs) if args.linearity else []
    lin_ranks = [int(v) for v in str(args.linearity_ranks).split(',') if v.strip()] if lin else []
    blocks = sorted({k for (p, _) in items + lin for k in p})
    check_moments(mom, blocks, weights_sha, need_means=metric == 'psc')
    configs = []
    for p, m in items:
        for r in [args.rank] + (lin_ranks if (p, m) in lin else []):
            if any(c['item'] == (p, m) and c['rank'] == r for c in configs):
                continue
            spec = rates_spec(depth, p, m, r, metric, eps or T.PS_EPS)
            T.check_rank_map_caps(spec, d, hidden)
            configs.append(dict(item=(p, m), pair=f'{p[0]}-{p[1]}', matrix=m, rank=int(r), spec=spec,
                                config=spec.label))
    P._write_table(run.out / 'frames.csv', [dict(role='rates', id=f.id, dataset=f.dataset, group=f.group,
                                                 bucket=f.bucket, path=str(f.path)) for f in sel])
    stats_ids = set(mom['meta'].get('frame_ids') or [])
    overlap = dict(n_rate_frames=len(sel), n_in_stats_frames=sum(1 for f in sel if f.id in stats_ids),
                   note='frames shared with the construction statistics (in-sample rates when all are shared)')
    builder = T.TyingBuilder(base, stats=mom['stats'], means=mom['means'],
                             max_cached=max(128, 2 * max(c['rank'] for c in configs)))
    # rho at each measured rank, from the full spectra (the same numbers waterfill uses)
    if args.spectra:
        head, recs = load_spectra(args.spectra)
        if head.get('metric') != metric or (metric != 'meanC' and float(head.get('eps')) != eps) or \
                (head.get('stats') or {}).get('stats_sha256') != mom['meta'].get('stats_sha256'):
            raise ValueError(f'--spectra {args.spectra}: other metric, eps or statistics than this rates run')
        spectra_src = dict(file=str(args.spectra), sha256=T.sha256_file(args.spectra))
    else:
        guard = lambda: P.check_guards(run, device, args.max_rss_gb)     # noqa: E731
        pairs = sorted({c['item'][0] for c in configs})
        recs = compute_spectra(run, base, mom, pairs, metric, eps, deadline, guard, builder)
        spectra_src = dict(file=None, sha256=None, computed=True)
    spec_by = {(r['pair'], r['matrix']): r for r in recs}
    for c in configs:
        c['rho'] = rho_at(spec_by[(c['pair'], c['matrix'])], c['rank'])
    run.event('rates_start', n_configs=len(configs), n_images=len(sel), metric=metric, rank=args.rank)
    xs = {f.id: H.stats_input(f, args.tokens) for f in sel}
    L = builder.build(T.variant('L', depth))
    path = run.out / 'per_image.csv'
    rows = [dict(r) for r in P.read_csv(path)] if args.resume else []
    done = {(r['config'], r['image']) for r in rows}
    sink = run.sink('per_image.csv', RATE_FIELDS)
    complete = True
    n_img = 0
    for pair in sorted({c['item'][0] for c in configs}):
        pend = [c for c in configs if c['item'][0] == pair and any((c['config'], f.id) not in done for f in sel)]
        if not pend:
            continue
        if time.time() > deadline:
            complete = False
            break
        t0 = time.time()
        trunks = {c['config']: builder.build(c['spec']) for c in pend}
        info = {c['config']: c for c in pend}
        for f in sel:
            todo = [lab for lab in trunks if (lab, f.id) not in done]
            if not todo:
                continue
            if time.time() > deadline:
                complete = False
                break
            with torch.no_grad():
                states = P.reference_pass(L, xs[f.id].to(device))
                refs = [P.norm_tap(states[t], args.tap_norm, L.norm) for t in L.taps]
                for lab in todo:
                    tr = trunks[lab]
                    start = T.common_prefix(tr, L)
                    known = {t: states[t] for t in tr.taps if t <= start}
                    taps = T.run_apps(tr, states[start], start, known)
                    c = info[lab]
                    row = dict(config=lab, pair=c['pair'], matrix=c['matrix'], rank=c['rank'], image=f.id,
                               dataset=f.dataset, group=f.group,
                               **P.compare([P.norm_tap(t, args.tap_norm, L.norm) for t in taps], refs))
                    sink.write(row)
                    rows.append(row)
                    done.add((lab, f.id))
            del states
            n_img += 1
            if n_img % GUARD_EVERY == 0:
                P.check_guards(run, device, args.max_rss_gb)
        del trunks
        P.free(device)
        P.check_guards(run, device, args.max_rss_gb)
        run.log(f'rates pair {pair[0]}-{pair[1]}: {len(pend)} configs in {time.time() - t0:.1f}s')
        run.write_progress(phase='rates', pair=f'{pair[0]}-{pair[1]}')
        run.event('pair_done', pair=f'{pair[0]}-{pair[1]}', n_configs=len(pend), seconds=time.time() - t0)
        if not complete:
            break
    ids = {f.id for f in sel}
    rows = [r for r in rows if r['image'] in ids]
    tab = rates_table(rows, configs, len(sel), args.measure, args.rank)
    complete = complete and tab['complete']
    P._write_table(run.out / 'rates.csv', tab['table'])
    proto = rates_protocol(args, moments_identity(mom), _ids_sha([f.id for f in sel]), weights_sha)
    obj = dict(format=RATES_FORMAT, measure=args.measure, rank=args.rank, metric=metric, ps_eps=eps,
               layout=args.layout, rates=tab['rates'], linearity=tab['linearity'], band=list(LINEARITY_BAND),
               definition=f'w = {args.measure}(only that matrix tied at rank {args.rank}) / rho({args.rank})',
               stats_sha256=mom['meta'].get('stats_sha256'), protocol_sha256=protocol_sha256(proto),
               complete=complete, n_images=len(sel), frame_ids_sha256=_ids_sha([f.id for f in sel]))
    P.atomic_json(run.out / 'rates.json', obj)
    out_of_band = [x for x in tab['linearity'] if x['in_band'] is False]
    run.event('rates_done', complete=complete, out_of_band=len(out_of_band))
    return dict(complete=complete, rates_file=str(run.out / 'rates.json'),
                rates_sha256=T.sha256_file(run.out / 'rates.json'), n_configs=len(configs), n_images=len(sel),
                frames=dict(finfo, selected=len(sel), by_family=P.subset_counts(sel), salt=args.salt,
                            ids_sha256=_ids_sha([f.id for f in sel])),
                stats_frames_overlap=overlap, stats=moments_identity(mom), spectra=spectra_src,
                linearity=tab['linearity'], linearity_out_of_band=len(out_of_band), rates=tab['rates'],
                note=('rates assume additive, linear item effects; out-of-band linearity means: use measured curves'))


def rates_protocol(args, stats_id: Optional[dict], frame_ids_sha256: Optional[str], weights_sha: Optional[str]) -> dict:
    """The rates protocol (rates.json protocol_sha256 = summary.json protocol_sha256)."""
    return dict(cmd='rates', layout=args.layout, f8_untie=args.f8_untie, items=args.items, rank=args.rank,
                linearity=args.linearity, linearity_ranks=args.linearity_ranks if args.linearity else None,
                metric=args.metric, ps_eps=None if args.metric == 'meanC' else float(args.ps_eps),
                meanc_eps=MEANC_EPS if args.metric == 'meanC' else None, measure=args.measure, tokens=args.tokens,
                tap_norm=args.tap_norm, n_images=args.n_images, salt=args.salt, frame_ids_sha256=frame_ids_sha256,
                device=args.device,
                stats=stats_id, weights_l_sha256=weights_sha,
                construction='tying.variant P<a>-<b> i3split+w at --rank, the other three matrices untied')


# --------------------------------------------------------------------------------------------------------------------
# stats
# --------------------------------------------------------------------------------------------------------------------
def _disk_check(path: Path, extra: int, min_free_gb: float) -> None:
    """Before the statistics file is written (heal's checkpoint rule): the campaign footprint cap (assets.footprint over
    the campaign scratch) when `path` is inside it, and the free-space floor. Either shortfall stops the run (status
    'stopped', exit 3, nothing written)."""
    if Path(os.path.realpath(path.parent if not path.exists() else path)).is_relative_to(
            Path(os.path.realpath(H.SCRATCH))):
        from research_reset.vodepth import assets as A
        try:
            A.footprint(A.SCRATCH, A.DISK_CAP, extra=extra, min_free=A.MIN_FREE)
        except A.CapExceeded as e:
            raise Stopped(f'disk cap: {e}') from None
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    free = shutil.disk_usage(p).free
    if free - extra < min_free_gb * 1e9:
        raise Stopped(f'disk: {free} B free, {extra} B to write, keep >= {min_free_gb} GB')


def stats_bytes(blocks: Sequence[int], d: int, hidden: int) -> int:
    """fp32 C (in^2 x 4 B) + float64 mu (in x 8 B) for every listed block (file overhead not included)."""
    ins = [i for _, i in T.matrix_shapes(d, hidden).values()]
    return len(blocks) * sum(i * i * 4 + i * 8 for i in ins)


def stats_selection(frames: Sequence[P.Frame], n: int, salt: str, exclude: Optional[dict], scope: str,
                    all_frames_by_id: Dict[str, P.Frame]) -> Tuple[List[P.Frame], dict]:
    """heal.select_stats_frames over the train frames minus the excluded frames / groups."""
    rest, ex_rec = list(frames), None
    if exclude is not None:
        ids = list(exclude['meta'].get('frame_ids') or [])
        if not ids:
            raise ValueError(f'--exclude-stats {exclude["path"]}: its meta lists no frame ids')
        recorded = {f['id']: (f['dataset'], f['group']) for f in (exclude['meta'].get('frames') or [])}
        groups = []
        for i in ids:
            if i in recorded:
                groups.append(recorded[i])
            elif i in all_frames_by_id:
                groups.append((all_frames_by_id[i].dataset, all_frames_by_id[i].group))
            elif scope == 'groups':
                raise ValueError(f'--exclude-scope groups: frame {i} of {exclude["path"]} is not in the manifest')
        if scope == 'frames':
            drop = set(ids)
            rest = [f for f in frames if f.id not in drop]
        elif scope == 'groups':
            gs = {(str(a), str(b)) for a, b in groups}
            rest = [f for f in frames if (str(f.dataset), str(f.group)) not in gs]
        else:
            raise ValueError(f'--exclude-scope {scope!r}')
        ex_rec = dict(file=exclude['path'], file_sha256=exclude['file_sha256'], scope=scope, n_excluded_ids=len(ids),
                      frame_ids_sha256=_ids_sha(ids), n_candidates_left=len(rest), groups=groups)
    sel = H.select_stats_frames(rest, None if n < 0 else n, salt)
    if n > 0 and len(sel) < n:
        raise ValueError(f'only {len(sel)} train frames left for --n-images {n} (after --exclude-stats)')
    if ex_rec is not None:
        groups = ex_rec.pop('groups')
        ex_rec['frames_shared'] = len({f.id for f in sel} & set(exclude['meta'].get('frame_ids') or []))
        ex_rec['group_overlap'] = group_overlap(sel, groups)
    return sel, ex_rec


def run_stats(run: Run, args, device, weights: Path, weights_sha: str, deadline: float) -> dict:
    frames, finfo = train_frames(args.manifest, run)
    every = {f.id: f for f in P.load_frames(Path(args.manifest), None, None, (), None, P.SALT, None, [])}
    exclude = load_moments(args.exclude_stats) if args.exclude_stats else None
    sel, ex_rec = stats_selection(frames, args.n_images, args.salt, exclude, args.exclude_scope, every)
    del exclude
    P._write_table(run.out / 'frames.csv', [dict(role='stats', id=f.id, dataset=f.dataset, group=f.group,
                                                 bucket=f.bucket, path=str(f.path)) for f in sel])
    base = T.load_dinov2(weights, 'vit_large', torch.float32, _arch(args.arch_l)).to(device)
    depth, d, hidden = len(base.blocks), int(base.embed_dim), int(base.blocks[0].mlp.fc1.out_features)
    blocks = parse_blocks(args.blocks, depth, args.f8_untie)
    out_dir = Path(args.out_dir) if args.out_dir else P.SCRATCH / 'alloc' / run.out.name
    path = out_dir / STATS_FILE
    ids = [f.id for f in sel]
    want = dict(frame_ids=ids, blocks=blocks, tokens=int(args.tokens), salt=args.salt, weights_l_sha256=weights_sha)
    prev = None
    if path.exists():
        try:
            prev = load_moments(path)
        except Exception as e:      # noqa: BLE001
            raise ValueError(f'{path} exists and is not a readable statistics file ({e}); remove it or pass another '
                             '--out-dir') from None
        diff = [k for k in want if prev['meta'].get(k) != want[k]]
        if diff or not args.resume:
            raise ValueError(f'{path} already holds statistics' + (f' that differ in {diff}' if diff else '') +
                             ('' if args.resume else ' (pass --resume to reuse them)'))
    est = stats_bytes(blocks, d, hidden)
    run.log(f'stats: {len(sel)} train frames {P.subset_counts(sel)} (salt {args.salt!r}), blocks {blocks[0]}..'
            f'{blocks[-1]} ({len(blocks)}), {args.tokens} tokens, ~{est / 1e9:.2f} GB -> {path}')
    run.event('stats_start', n_frames=len(sel), blocks=blocks, estimate_bytes=est, path=str(path))
    t0 = time.time()
    if prev is not None:
        mom, source = prev, 'loaded: recorded file (--resume)'
    else:
        _disk_check(path, int(est * 1.05), args.min_disk_free_gb)

        def images():
            for i, f in enumerate(sel):
                if time.time() > deadline:
                    raise Stopped(f'--max-minutes reached after {i} of {len(sel)} statistics images (nothing saved)')
                if i % GUARD_EVERY == 0:
                    P.check_guards(run, device, args.max_rss_gb)
                    run.write_progress(phase='stats', images_done=i)
                yield H.stats_input(f, args.tokens).to(device)

        stats, means, counts = T.collect_input_stats(base, images(), blocks, with_means=True)
        P.check_guards(run, device, args.max_rss_gb)
        meta = dict(want, stats_sha256=H.stats_sha256(stats), means_sha256=H.means_sha256(means), device=str(device),
                    time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), tool='research_reset.vodepth.alloc stats',
                    experiment=run.out.name, n_images_requested=args.n_images, roles=['train'],
                    buckets=list(H.TRAIN_BUCKETS),
                    frames=[dict(id=f.id, dataset=f.dataset, group=f.group) for f in sel],
                    exclude=None if ex_rec is None else {k: v for k, v in ex_rec.items() if k != 'group_overlap'},
                    statistic='C_u = E[x x^T] (fp32 accumulation), mu_u = E[x] (float64), every token incl. CLS')
        out_dir.mkdir(parents=True, exist_ok=True)
        H.save_stats(path, stats, meta, means, counts)        # heal's v2 format (atomic, fsynced)
        del stats, means, counts
        mom, source = load_moments(path), 'computed'            # digests re-checked on the written file
    secs = time.time() - t0
    del base
    P.free(device)
    meta = mom['meta']
    rec = dict(path=str(path), bytes=mom['bytes'], sha256=mom['file_sha256'], format=mom['format'],
               source=source, destination=str(out_dir), purpose='ALG-2 / ALG-3 input statistics (alloc)',
               download=False, cleanup='campaign scratch; delete after the ALG-2 / ALG-3 analyses that use it')
    return dict(complete=True, file=rec, stats_sha256=meta['stats_sha256'], means_sha256=meta.get('means_sha256'),
                blocks=blocks, tokens=int(args.tokens), n_frames=len(ids), by_family=P.subset_counts(sel),
                salt=args.salt, ids_sha256=_ids_sha(ids), frame_ids=ids, exclude=ex_rec, train_frames=finfo,
                estimate_bytes=est, seconds=secs, device=str(device),
                tokens_per_block=({str(k): int(next(iter(v.values()))) for k, v in sorted(mom['counts'].items())}
                                  if mom['counts'] else None))


# --------------------------------------------------------------------------------------------------------------------
# Protocol, CLI
# --------------------------------------------------------------------------------------------------------------------
def _arch(text: Optional[str]) -> Optional[dict]:
    return json.loads(text) if text else None


def make_protocol(args, result: dict, weights_sha: Optional[str]) -> dict:
    """Every knob and input identity that determines the numbers of this subcommand (protocol_sha256 hashes it)."""
    cmd = args.cmd
    if cmd == 'stats':
        return dict(cmd=cmd, n_images=args.n_images, salt=args.salt, exclude_scope=args.exclude_scope if
                    args.exclude_stats else None, exclude=(result.get('exclude') or {}).get('file_sha256') if
                    args.exclude_stats else None, blocks=result.get('blocks', args.blocks), tokens=args.tokens,
                    frame_ids_sha256=result.get('ids_sha256'), roles=['train'], buckets=list(H.TRAIN_BUCKETS),
                    collector='tying.collect_input_stats(with_means=True) on heal.stats_input',
                    device=args.device, weights_l_sha256=weights_sha)
    if cmd == 'psgate':
        return dict(cmd=cmd, layout=args.layout, f8_untie=args.f8_untie, pairs=args.pairs, rank=str(args.rank),
                    eps_grid=sorted(float(e) for e in str(args.eps_grid).split(',') if e.strip()),
                    meanc_eps=args.meanc_eps, gate_h=args.gate_h, psc_margin=args.psc_margin, no_psc=args.no_psc,
                    construction='tying.build_tie (2r split, I3-aligned), tying.pair_objective (no ridge)',
                    stats_in=result.get('stats_in'), stats_ho=result.get('stats_ho'), weights_l_sha256=weights_sha)
    if cmd == 'waterfill':
        return dict(cmd=cmd, layout=args.layout, f8_untie=args.f8_untie, metric=args.metric,
                    ps_eps=None if args.metric == 'meanC' else float(args.ps_eps), meanc_eps=MEANC_EPS,
                    uniform_rank=args.uniform_rank, budget=args.budget, trunk_cap=args.trunk_cap,
                    granularity=args.granularity, stats=result.get('stats'), spectra_sha256=result.get(
                        'spectra_sha256') if args.spectra else None, rates=result.get('rates'),
                    weights_l_sha256=weights_sha, solver='exact DP over gcd parameter units',
                    # VOD-E023: in the protocol (and its hash) only when it acts, so E020's protocol is unchanged
                    **({'width_credit': int(args.width_credit)} if getattr(args, 'width_credit', 0) else {}),
                    **({'iso_phi': float(args.iso_phi), 'iso_grid': ISO_GRID}
                       if getattr(args, 'iso_phi', None) is not None else {}))
    if cmd == 'composed':
        return dict(cmd=cmd, layout=args.layout, f8_untie=args.f8_untie, metric=args.metric,
                    ps_eps=float(args.ps_eps), pairs=[f'{a}-{b}' for a, b in T.parse_pairs(args.pairs)],
                    kappas=_parse_grid(args.kappas, False), r1_grid=_parse_grid(args.r1_grid),
                    r2_grid=_parse_grid(args.r2_grid), ridge_eps=float(args.ridge_eps), obs_damp=float(args.obs_damp),
                    group_error=args.group_error, uniform_rank=args.uniform_rank, budget=args.budget,
                    trunk_cap=args.trunk_cap, width_credit=int(args.width_credit or 0), granularity=args.granularity,
                    iso_phi=None if args.iso_phi is None else float(args.iso_phi), iso_grid=ISO_GRID,
                    gh_nodes=GH_NODES, stats=result.get('stats'), heldout=result.get('heldout'),
                    spectra_sha256=result.get('spectra_sha256'), anchor_map_sha256=result.get('anchor_map_sha256'),
                    weights_l_sha256=weights_sha,
                    construction=('joint OBS (widthprune.obs_path_joint) on --stats fc2 covariances; ridge targets '
                                  '(widthprune.ridge_targets_pair); fc2 PSc on Sigma_KK and fc1 PS of the kept rows '
                                  '(tying.ps_tie_ranks); errors: fc2 exact, fc1 K-FAC GELU transfer; rho = rho_wf '
                                  'e / e_wf'),
                    solver='exact DP over gcd parameter units with per-group cost shifts')
    return rates_protocol(args, result.get('stats'), (result.get('frames') or {}).get('ids_sha256'), weights_sha)


def _early_checks(args) -> None:
    """Argument errors are refused before any directory or record is created."""
    try:
        if getattr(args, 'metric', None) is not None:
            eps = float(args.ps_eps)
            if not (math.isfinite(eps) and eps > 0):
                raise ValueError(f'--ps-eps must be a finite number > 0, got {args.ps_eps}')
            if args.metric == 'meanC' and eps != T.PS_EPS:
                raise ValueError('--ps-eps applies to --metric ps / psc only')
        f8 = getattr(args, 'f8_untie', None)           # review fix: it was silently ignored (yet hashed) elsewhere
        if f8 and (getattr(args, 'layout', None) or str(getattr(args, 'blocks', '')).strip()) != 'F8':
            raise ValueError(f'--f8-untie {f8} applies to --layout F8 (stats: --blocks F8) only')
        if args.cmd == 'stats':
            if args.n_images == 0:
                raise ValueError('--n-images must be >= 1 (or -1 for every train frame)')
        if args.cmd == 'psgate':
            grid = [float(e) for e in str(args.eps_grid).split(',') if e.strip()]
            if not grid or any(not (math.isfinite(e) and e > 0) for e in grid):
                raise ValueError(f'--eps-grid {args.eps_grid!r}: finite values > 0 needed')
            if str(args.rank) != 'full' and int(args.rank) < 0:
                raise ValueError('--rank must be >= 0 or full')
            if not args.meanc_eps > 0:
                raise ValueError('--meanc-eps must be > 0')
        if args.cmd == 'waterfill':
            if bool(args.stats) == bool(args.spectra):
                raise ValueError('give exactly one of --stats (compute the spectra) or --spectra (reuse spectra.json)')
            if args.budget not in ('uniform', 'cap') and int(args.budget) < 0:
                raise ValueError(f'--budget {args.budget!r}: uniform | cap | an integer >= 0')
            if args.uniform_rank < 0 or (args.granularity or 0) < 0:
                raise ValueError('--uniform-rank and --granularity must be >= 0')
            if (args.width_credit or 0) < 0:
                raise ValueError(f'--width-credit {args.width_credit} must be >= 0')
            if getattr(args, 'iso_phi', None) is not None and args.budget != 'uniform':
                raise ValueError('--iso-phi sets the budget (the smallest grid trunk at the target): leave --budget')
        if args.cmd in ('waterfill', 'composed') and getattr(args, 'iso_phi', None) is not None and \
                not (math.isfinite(args.iso_phi) and args.iso_phi >= 0):
            raise ValueError(f'--iso-phi {args.iso_phi}: a finite target >= 0')
        if args.cmd == 'composed':
            if args.metric == 'meanC':
                raise ValueError('a composed pair MLP needs --metric ps or psc (the E020 spectra are ps)')
            if args.iso_phi is not None and args.budget != 'cap':
                raise ValueError('--iso-phi sets the budget (the smallest grid trunk at the target): leave --budget')
            if args.budget not in ('uniform', 'cap'):
                int(args.budget)            # any integer Lambda: composed options can cost less than rank 0
            if args.uniform_rank < 0 or (args.granularity or 0) < 0 or (args.width_credit or 0) < 0:
                raise ValueError('--uniform-rank, --granularity and --width-credit must be >= 0')
            ks = _parse_grid(args.kappas, False)
            _parse_grid(args.r1_grid), _parse_grid(args.r2_grid)          # refuse malformed grids early
            if any(k < 1 for k in ks) or not T.parse_pairs(args.pairs):
                raise ValueError('--kappas must be >= 1 and --pairs non-empty')
            if not (math.isfinite(args.ridge_eps) and args.ridge_eps >= 0 and math.isfinite(args.obs_damp)
                    and args.obs_damp > 0):
                raise ValueError('--ridge-eps must be >= 0 and --obs-damp > 0')
        if args.cmd == 'rates':
            if args.rank < 0 or args.n_images == 0:
                raise ValueError('--rank must be >= 0 and --n-images >= 1 (or -1)')
            if args.linearity and not [v for v in str(args.linearity_ranks).split(',') if v.strip()]:
                raise ValueError('--linearity needs --linearity-ranks')
    except ValueError as e:
        raise SystemExit(f'alloc {args.cmd} refused: {e}')


def execute(args, argv: Sequence[str]) -> int:
    _early_checks(args)
    base_env = _base_env()
    if args.threads:
        torch.set_num_threads(int(args.threads))
    torch.manual_seed(args.seed)
    if args.resume:
        _check_resume_config(args.experiments_root / f'{args.exp_id}_{args.name}', vars(args))
    out = P.allocate_dir(args.exp_id, args.name, args.resume, args.experiments_root)
    run = Run(out, argv, dict(vars(args)), args.resume)
    status, result, rc = 'failed', {}, 1
    deadline = run.t0 + args.max_minutes * 60 if args.max_minutes else float('inf')
    use = lambda v: None if v is None or v < 0 else v     # noqa: E731
    run.limits.update(min_free_pct=use(args.min_free_pct), max_swap_growth_mib=use(args.max_swap_growth_mib),
                      swap0_mib=P.mac_memory()[0])
    weights_sha, code = None, None
    device = torch.device('cpu')
    run.event('start', cmd=args.cmd, resume=bool(args.resume))
    try:
        # psgate / waterfill are CPU float64 maths; stats / rates: an unavailable MPS raises (no silent fallback)
        device = backend.select_device(args.device) if args.cmd in ('stats', 'rates') else torch.device('cpu')
        run.log(f'device {device} ({"requested with --device" if args.cmd in ("stats", "rates") else "CPU subcommand"}'
                f'), torch threads {torch.get_num_threads()}')
        weights = P.find_weights(args.weights_l, P.DEFAULT_L, 'VOD_DINOV2_L')
        need = not (args.cmd == 'waterfill' and args.spectra)
        if weights is None and (need or args.weights_l):
            raise FileNotFoundError(f'DINOv2-L weights not found (--weights-l {args.weights_l}, $VOD_DINOV2_L, '
                                    f'{[str(d) for d in P.DEFAULT_L]}); this tool never downloads')
        env_path = out / ('environment.json' if not (args.resume and (out / 'environment.json').exists())
                          else f'environment.resume{int(run.t0)}.json')
        env = P.environment(device, {'dinov2_vitl14': weights} if weights else {}, [],
                            dict(dtype='float32 model; float64 CPU maths', **_code_extra()), base_env)
        P.atomic_json(env_path, env)
        weights_sha = (env.get('weights', {}).get('dinov2_vitl14') or {}).get('sha256')
        rec = env.get('vodepth_sha256_recursive')
        code = rec.get('combined') if isinstance(rec, dict) else None
        if args.cmd == 'stats':
            result = run_stats(run, args, device, weights, weights_sha, deadline)
        elif args.cmd == 'psgate':
            result = run_psgate(run, args, weights, weights_sha, deadline)
        elif args.cmd == 'waterfill':
            result = run_waterfill(run, args, weights, weights_sha, deadline)
        elif args.cmd == 'composed':
            result = run_composed(run, args, weights, weights_sha, deadline)
        else:
            result = run_rates(run, args, device, weights, weights_sha, deadline)
        status = 'complete' if result.get('complete') else 'partial'
    except Stopped as e:
        status = 'stopped'
        result = dict(error=str(e), progress=dict(run.progress_state))
        print(f'STOP: {e}', file=sys.stderr, flush=True)
    except P.GuardError as e:
        status = 'aborted'
        result = dict(error=str(e), progress=dict(run.progress_state))
        print(f'GUARD: {e}', file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        status = 'interrupted'
        result = dict(error='KeyboardInterrupt', progress=dict(run.progress_state))
    except ResumeRefused as e:      # review fix: the earlier invocation's records stay as they were
        status = 'resume_refused'
        result = dict(error=f'{type(e).__name__}: {e}')
        print(f'REFUSED: {e}', file=sys.stderr, flush=True)
    except Exception as e:      # noqa: BLE001  (status and traceback recorded, non-zero exit)
        status = 'failed'
        result = dict(error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        rc = STATUS_RC[status]
        try:
            proto = make_protocol(args, result, weights_sha)
        except Exception as e:  # noqa: BLE001
            proto = dict(error=f'{type(e).__name__}: {e}')
        summary = dict(status=status, exit_code=rc, command=args.cmd, experiment=out.name,
                       elapsed_s=time.time() - run.t0, registration=('NOT REGISTERED: unregistered diagnostic until a '
                                                                     'VOD-PREREG amendment registers it'),
                       protocol=proto, protocol_sha256=protocol_sha256(proto), vodepth_sha256=code,
                       memory=backend.memory_report(device), result=result)
        P.atomic_json(out / (f'summary.refused{int(run.t0)}.json' if status == 'resume_refused' else 'summary.json'),
                      summary)
        run.event('end', status=status, exit_code=rc, protocol_sha256=summary['protocol_sha256'])
        run.write_progress(status=status)
        run.log(f'alloc {args.cmd} {status}: {out}')
        run.close()
    return rc


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python -m research_reset.vodepth.alloc', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p, name):
        p.add_argument('--exp-id', required=True, help='VOD-E### (explicit: the campaign assigns experiment IDs)')
        p.add_argument('--name', default=name)
        p.add_argument('--resume', action='store_true')
        p.add_argument('--weights-l', default=None, help='DINOv2-L .pth (default $VOD_DINOV2_L, then p1.DEFAULT_L)')
        p.add_argument('--max-minutes', type=float, default=None)
        p.add_argument('--max-rss-gb', type=float, default=24.0, help='RSS and MPS driver cap (memory guard)')
        p.add_argument('--min-free-pct', type=float, default=P.MIN_FREE_PCT)
        p.add_argument('--max-swap-growth-mib', type=float, default=P.MAX_SWAP_GROWTH_MIB)
        p.add_argument('--threads', type=int, default=None, help='torch CPU threads (default: torch default)')
        p.add_argument('--seed', type=int, default=0, help='torch seed (nothing here is random; recorded)')
        p.add_argument('--experiments-root', type=Path, default=P.EXPERIMENTS, help=argparse.SUPPRESS)
        p.add_argument('--arch-l', default=None, help=argparse.SUPPRESS)    # JSON DinoVisionTransformer kwargs (tests)

    def layout(p):
        p.add_argument('--layout', default='F9', choices=LAYOUTS)
        p.add_argument('--f8-untie', default=None, help='F8 untied pair "a-b"')

    def metric(p, default='meanC'):
        p.add_argument('--metric', default=default, choices=METRICS,
                       help='construction metric: meanC (the whitened split, eps 1e-6) | ps | psc (tying.ps_tie)')
        p.add_argument('--ps-eps', type=float, default=T.PS_EPS, help='ps / psc ridge eps tr(C)/d (default 1e-4)')

    s = sub.add_parser('stats', help='per-block input statistics C and mu on train frames (MPS or CPU)')
    common(s, 'alloc_stats')
    s.add_argument('--manifest', type=Path, required=True, help='cohort frames.jsonl')
    s.add_argument('--n-images', type=int, default=H.STATS_DEFAULT_IMAGES, help='train frames (-1 = all)')
    s.add_argument('--salt', default=H.STATS_SALT, help="balanced-subset salt ('vod1-fid120' = the E006a frames)")
    s.add_argument('--exclude-stats', default=None, help='a statistics file whose frames (or groups) are excluded')
    s.add_argument('--exclude-scope', default='frames', choices=('frames', 'groups'))
    s.add_argument('--blocks', default='all', help='all | F9 | F8 | T24 (tied blocks) | 1-18 | 1,2,5')
    s.add_argument('--f8-untie', default=None)
    s.add_argument('--tokens', type=int, default=1200)
    s.add_argument('--device', default='mps', choices=('mps', 'cpu'))
    s.add_argument('--out-dir', default=None, help='default <campaign scratch>/vod/alloc/<experiment>')
    s.add_argument('--min-disk-free-gb', type=float, default=20.0)

    g = sub.add_parser('psgate', help='ALG-2 Stage A: J_meanC vs J_PS / J_PSc in-sample and held-out (CPU)')
    common(g, 'psgate')
    layout(g)
    g.add_argument('--stats', required=True, help='in-sample statistics (construction), e.g. alloc stats output')
    g.add_argument('--heldout', required=True, help='held-out statistics (frame-disjoint train frames)')
    g.add_argument('--pairs', default=None, help='subset of the layout pairs "1-2,3-4" (default: all)')
    g.add_argument('--rank', default=str(GATE_RANK), help='LoRA rank r (T2: 101)')
    g.add_argument('--eps-grid', default=','.join(f'{e:g}' for e in EPS_GRID))
    g.add_argument('--meanc-eps', type=float, default=MEANC_EPS, help=argparse.SUPPRESS)
    g.add_argument('--gate-h', type=float, default=GATE_H)
    g.add_argument('--psc-margin', type=float, default=PSC_MARGIN)
    g.add_argument('--no-psc', action='store_true', help='skip psc (it is skipped anyway without input means)')

    w = sub.add_parser('waterfill', help='ALG-3: exact MCKP rank / untie allocation from full spectra (CPU)')
    common(w, 'waterfill')
    layout(w)
    metric(w, 'meanC')
    w.add_argument('--stats', default=None, help='construction statistics (spectra are computed)')
    w.add_argument('--spectra', default=None, help='a spectra.json of an earlier waterfill run (reused)')
    w.add_argument('--rates', default=None, help='rates.json of an alloc rates run (w_pm); default w = 1')
    w.add_argument('--uniform-rank', type=int, default=UNIFORM_RANK, help='the comparison point and default_rank')
    w.add_argument('--budget', default='uniform', help='uniform | cap | integer LoRA + untie parameters')
    w.add_argument('--trunk-cap', type=int, default=TRUNK_CAP, help='refuse a planned trunk above this (<0: off)')
    w.add_argument('--granularity', type=int, default=0, help='DP parameter unit (0 = gcd of the option costs)')
    w.add_argument('--width-credit', type=int, default=0,
                   help='VOD-E023: parameters removed outside the tied matrices (TB0 block-0 width: 7,343,616), '
                        'credited against --trunk-cap (planned - credit <= cap; budget cap = cap + credit - rank-0 '
                        'trunk); recorded; default 0 (unchanged)')
    w.add_argument('--iso-phi', type=float, default=None,
                   help='VOD-E024: the budget of the smallest trunk on a 1,000,000 grid (net of --width-credit) whose '
                        'exact MCKP objective is <= this target (replaces --budget); default off')

    c = sub.add_parser('composed', help='VOD-E024: composed pair-MLP options + one exact MCKP with the rank items (CPU)')
    common(c, 'composed')
    layout(c)
    metric(c, 'ps')
    c.add_argument('--spectra', required=True, help='the waterfill spectra.json of the rank items (E020: metric ps)')
    c.add_argument('--anchor-map', required=True, help='rank_map.json giving each pair\'s wf fc1 / fc2 ranks (E020)')
    c.add_argument('--stats', required=True, help='fit statistics (keep sets, ridge targets, PS fits; E020 in48)')
    c.add_argument('--heldout', required=True, help='error statistics (E020 ho48)')
    c.add_argument('--pairs', default=COMPOSED_PAIRS, help='composed pairs (the others keep fc1 / fc2 rank items)')
    c.add_argument('--kappas', default=','.join(str(k) for k in COMPOSED_KAPPAS))
    c.add_argument('--r1-grid', default=','.join(str(r) for r in COMPOSED_R1))
    c.add_argument('--r2-grid', default=','.join(str(r) for r in COMPOSED_R2))
    c.add_argument('--ridge-eps', type=float, default=T.COMPOSED_RIDGE_EPS, help='fc2 ridge / Schur eps (0.1)')
    c.add_argument('--obs-damp', type=float, default=T.COMPOSED_OBS_DAMP, help='joint OBS damping (0.01)')
    c.add_argument('--group-error', default='ho', choices=('ho', 'in'),
                   help='the error set of the composed groups in the MCKP objective (Amendment 23: ho)')
    c.add_argument('--uniform-rank', type=int, default=UNIFORM_RANK, help='default_rank of the rank map')
    c.add_argument('--budget', default='cap', help='cap | uniform | integer Lambda (signed option costs)')
    c.add_argument('--trunk-cap', type=int, default=T0_TRUNK, help='trunk bound (default T0 220,908,544; <0: off)')
    c.add_argument('--width-credit', type=int, default=0, help='parameters removed outside the tied matrices (TB0)')
    c.add_argument('--granularity', type=int, default=0, help='DP parameter unit (0 = gcd of the option costs)')
    c.add_argument('--iso-phi', type=float, default=None,
                   help='the budget of the smallest trunk on a 1,000,000 grid with objective <= target (HYBiso)')

    r = sub.add_parser('rates', help='exchange rates: one matrix tied at --rank, tap error vs L (MPS or CPU)')
    common(r, 'rates')
    layout(r)
    metric(r, 'meanC')
    r.add_argument('--stats', required=True, help='construction statistics of the whitened ties')
    r.add_argument('--manifest', type=Path, required=True)
    r.add_argument('--rank', type=int, default=RATES_RANK)
    r.add_argument('--items', default='all', help="all | 'a-b:m,...'")
    r.add_argument('--linearity', default='', help="items also measured at --linearity-ranks: 'a-b:m,...'")
    r.add_argument('--linearity-ranks', default=','.join(str(v) for v in LINEARITY_RANKS))
    r.add_argument('--measure', default='rel_mean', choices=MEASURES)
    r.add_argument('--n-images', type=int, default=48)
    r.add_argument('--salt', default=H.STATS_SALT, help="'vod1-fid120' with 48 = the E006a frames")
    r.add_argument('--tokens', type=int, default=1200)
    r.add_argument('--tap-norm', default='ln', choices=('ln', 'none', 'final'))
    r.add_argument('--device', default='mps', choices=('mps', 'cpu'))
    r.add_argument('--spectra', default=None, help='a waterfill spectra.json with the same metric and statistics')
    return ap


def main(argc: int, *argv: str) -> int:
    args = build_parser().parse_args(list(argv[1:]))
    return execute(args, list(argv[1:]))


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
