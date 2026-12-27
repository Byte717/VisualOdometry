"""VOD-E028 (VOD-PREREG Amendment 26 section 7): GT-free scale-path refit (SPR) of the MoGe-2 scale head's LAST Linear
toward the frozen teacher's log metric scale; VOD-E029 (section 8, descriptive): R1's re-fit heads composed scale-only
and dense-only; their registered analyses. Design record VOD-E022_diag/DESIGN_E022_next.md sections 4.3 / 4.4 / 5.2
with the VERIFY.md corrections (VERIFY overrides the design where they differ).

Notation (per train frame f = 0..n-1 in id order, view v = 0..V-1; n = 132 registered, V = 8)
  cls_S(f, v)  the class token the MoGe-2 scale head reads from subject trunk S: the LAST tapped layer's final-normed
               CLS of DinoVisionTransformer.get_intermediate_layers(n = tapped, return_class_token = True), i.e. exactly
               what headfit (moge_adapter.encode_layers' 'cls') and heal (heads_inputs) feed the scale head.
  view 0       the harness input: harness.rgb_input(path, teacher_eval.MAX_AREA) through moge_adapter.encode_layers on
               the device (the teacher-harness read path; resize and normalisation on the device).
  views 1..V-1 heal.augment_moge(heal.moge_rgb01(path), tokens, rng, heal.AugConfig()) (crop area U(0.5, 1), flip 0.5,
               brightness / contrast / saturation 0.1; CPU, as heal's TrainStream for --trunk-source moge-vitl) with
               rng = np.random.default_rng([seed, 0x5CA1E, f, v]) (VERIFY: augment_moge is called directly; TrainStream
               keys its rng by sample index), then the backbone lines of encode_layers on the device.
  phi_S(f, v)  = scale_head[:-1](cls_S) (h values; MoGe-2: Lin-ReLU-Lin-ReLU-Lin, scale_head[-1] = Linear(h, 1)).
  l_T(f, v)    = the frozen teacher's scale_head(cls_T) on the same view (log metric scale; the target; fp32 output).
  w0, b0       the teacher's scale_head[-1] weight (h) and bias.
Fit (float64, CPU, numpy; train frames only, all V views; no GT, no dev frame):
  SPR   (w, b) = argmin_{w, b} sum (l_T - b - w . phi_S)^2 + lam ||w - w0||^2, b free. Closed form with the columns
        centred on the fitting set: w = w0 + (Pc^T Pc + lam I)^-1 Pc^T (yc - Pc w0), b = mean(y) - mean(phi) . w.
        lam in {10^k tr(Pc^T Pc) / h : k = -4..2} (Pc centred over ALL train views; the absolute grid is fixed once),
        chosen by leave-one-group-out CV over the train groups (registered 33; every view of a (dataset, group) is held
        out together): CV rms = sqrt(mean over every held-out view of (l_T - b_fold - w_fold . phi_S)^2). Lowest CV rms
        wins; ties go to the larger lam.
  SPRb  (control) w = w0, b = mean(l_T - w0 . phi_S) (closed form); its CV rms by the same folds.
  G28   (train only, recorded in gates.json before any dev read of any subject): CV rms(SPR) <= 0.90 x CV rms(SPRb).
        Failed -> the +SPR row is not read (recorded 'not_read: G28 failed'); the frozen and +SPRb rows are read.
        vitl is the pipeline control: its +SPR row is always read (G28 recorded, not applied).
  fold  scale_head[-1].weight <- w, .bias <- b, cast to fp32; every other head tensor is the teacher's: asserted by the
        state digest of the heads minus scale_head[-1] and by the parameter count (zero added parameters).

run (VOD-E028)
  subjects: headfit's grammar (vitl | width:<plan dir>[:<plan name>] | tied:<plan dir>:<metric>[:rank=][:map=] |
            heal:<heal exp>[@u<update>]), built by headfit's module builders (build_vitl / build_width / build_tied /
            build_heal), tags as headfit's; plus the optional TB0 form
            tied:<plan dir>:<metric>[:rank=][:map=]:wplan=<width plan dir>[:wname=<plan name>]:wblocks=<blocks>
            = headfit.build_tied's tied build with harness's VOD-E023 width splice (harness.load_width_splice /
            spliced_apps, exactly the `eval --tied-width-plan DIR:NAME --tied-width-blocks B` construction), tag
            '<tied tag>+wb<blocks>'. A spliced subject needs --ref TAG=<harness row> and is ADMITTED only if its frozen
            read reproduces that row bit for bit (every scored column of per_image.csv; its recorded backbone sha256 is
            checked first, before any read): otherwise its +SPR / +SPRb rows are not read (recorded).
            HYB form (VOD-PREREG Amendment 27 section 3, VOD-E024's HYB221):
            tied:<plan dir>:<metric>[:rank=<r>]:mlp=<composed.json>[:wplan=<width plan dir>[:wname=<name>]:wblocks=<b>]
            = harness eval --tied --tied-metrics <metric> [--tied-rank r] --tied-mlp-plan <composed.json>
            [--tied-width-plan DIR:NAME --tied-width-blocks B] built from harness's functions (build_hyb). map= and
            mlp= are mutually exclusive (the composed file carries the rank map of the remaining items); a file whose
            allocation took the width credit needs the splice keys and a file without credit refuses them (harness
            splices a HYB row iff its file took the credit). Tag 'ST-<harness HYB label without vitl->' (E024 inputs:
            ST-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0). Everything is parsed and validated before any directory is
            written or model loaded (check_run_args: grammar, composed file, credit / splice, the tag and its --ref).
            A HYB subject needs --ref TAG=<the E024 HYB row> and is ADMITTED only if (fits phase, before any feature
            extraction) its built backbone sha256 equals the one the reference row records, and (reads) its frozen read
            equals the reference in every scored column; otherwise it is 'not_admitted' (recorded) and H28e is not run.
            Its fc2-input moments (ViT-L 3.76 GB float64) and tie statistics are released right after each build.
  phase 1 (train only; GT never read): firewall (headfit.load_train_frames: role train, train buckets, no group / id
            shared with dev_select); teacher features (vitl's are taken from the same pass, as headfit's S_L trunk cache,
            spot-checked bit for bit on frame 0 views 0-1 through the subject backbone); each subject built, checked
            against subjects/<tag>/subject.json and its features cached (features/<tag>.npz, sha256 in .json); then every
            fit, its CV table (subjects/<tag>/cv.csv, fit.json, fit.npz) and gates.json. --fits-only stops here (exit 0).
            vitl phi check: its view-0 l_T vs the E003 L<tokens>_train per_image.csv log_metric_scale (--e003 DIR),
            max |diff| <= PHI_TOL (else the run is void; not run without --e003: a deviation).
  phase 2 (dev reads, harness.read_model, E003 settings): harness.controls once; per subject the frozen row
            '<exp>-<tag>' (the teacher's own heads), '<exp>-<tag>+SPR' (gated), '<exp>-<tag>+SPRb'. dump_root
            <teacher_eval DUMP_ROOT>/scalefit/<exp>. Checks (summary.json result.pipeline / result.subjects):
              P1 vitl+SPR == L: max |diff raw_absrel| <= 1e-6 over every (frame, mode) of per_image.csv, else VOID.
              P2 every +SPR / +SPRb row: U oracle_absrel within 1e-6 relative of its frozen row's on per_image.csv
                 (frames ok in both; the per-image optimal scale absorbs any per-image factor), else VOID.
                 (VERIFY: dump-based analyses rebuild metrics from float16 dumps: 1e-4 there; not a gate here.)
              G2-like: each frozen row equals its reference row (--ref TAG=DIR; vitl: the in-run L control) in every
                 scored column (per_image.csv minus model / timing / memory columns), else that subject is descriptive
                 (a spliced subject is not admitted).
              phi dev check: l_S on view 0 of the first --phi-dev-frames dev_select frames (RGB only) vs the frozen row's
                 log_metric_scale (max |diff| <= PHI_TOL, else the subject is descriptive).
  identities: every read row's identity.json carries this module's identity (code identity, config sha256, subject
            identity and sha256, arm, fitted (w, b) sha256, lam, k, heads sha256). --resume refuses another config or
            code identity, a changed subject identity, features cache or fit; complete reads are skipped (read_model).
  memory / disk: no gradients; heal.GuardLimits after every 20 frames and every read; disk cap (assets.footprint over
            the campaign scratch, before the features and before every read's dumps) and --min-disk-free-gb.

compose (VOD-E029; --headfit-exp <R1 dir> --take scale|dense|scale,dense)
  For each completed R1 subject (default every non-vitl subject; --subject TAG restricts): its R1 heads checkpoint at
  the final update (u%04d.pt of R1's checkpoints.csv, sha256 checked, torch.load weights_only, format / subject / update
  / heads digest / subject digest checked) and its trunk rebuilt by headfit's builders from R1's recorded spec (backbone
  sha256 must equal R1's subject.json). Rows: '<exp>-<tag>@u0000' (teacher heads) and '<exp>-<tag>@u<U>' (R1 heads),
  re-read in-run so every row shares one code identity (--rereads off skips them; each re-read is compared with R1's
  own row, recorded), and '<exp>-<tag>@u<U>+scale' (teacher neck / dense heads + R1's re-fit scale head) and
  '+dense' (R1's re-fit encoder.output_projections, neck, points / normal / mask heads + the teacher's scale head;
  encoder.output_projections counts as dense). Composition asserted by digest.

analyze
  --h28: harness analyze machinery on the run's rows (harness.resolve_row_dirs: --rows/--controls the run's reads;
         teacher_eval.Analysis common mask, frame weighting, seed 20261224, 10,000 draws; harness.compare_table, paired
         family-mean log ratios, group bootstrap within family, one-sided 95 %). H28a (primary) T0+SPR < T0; H28b
         T0+SPR < T0+SPRb; H28c on b2; H28d on W-ridge; TB0 (secondary, if admitted); UB < 0 supported, LB > 0
         refuted, else inconclusive; U raw primary, with K, Kc raw, U oracle and dev l differences (rms dl vs L, frame-
         pooled x 100 as the design record's table; family-equal too; paired bootstrap of the change in mean |dl|).
         Falsifier: G28 passed but dev rms dl(+SPR) >= 0.95 x the frozen row's. A void run, a non-registered analysis
         or a subject whose frozen check failed makes the reads descriptive.
         With a HYB subject (role HYB; Amendment 27 section 3): H28e HYB221+SPR < HYB221 in U raw, co-primary with
         H28a (the two primaries are read without multiplicity correction: disclosed in the record), estimated only if
         HYB221 was admitted, its G28 passed and the run is not void (else 'not_run' with the reason). Runs without a
         HYB subject give exactly the outputs of before (no HYB role, no H28e).
  --h29: per subject d(x) = lp(x) - lp(X@u0000) in U / K / Kc raw and U oracle for x = X@u<U>, +scale, +dense
         ('scale path dominant' iff |d(scale)| > |d(dense)| in U; the two need not add up); optional --e028-exp: the
         E028 +SPR row vs the E029 +scale row (separate analysis on those rows only).

CLI (repository root, after `source /Users/Shared/Code/Globals/globalEnv/bin/activate`; X = the experiments folder):
  python -m research_reset.vodepth.scalefit run --exp-dir $X/VOD-E028_spr --manifest <frames.jsonl> --subject vitl
      --subject tied:$X/VOD-E014_harness_plan:ps:map=$X/VOD-E020_wf_ps/rank_map.json
      --subject heal:$X/VOD-E022_b2_heal_width_heads@u0250 --subject width:$X/VOD-E018_wridge_plan
      --ref ST-F9r101w+ps+rma7b4c1693e=$X/VOD-E018_wbc_eval/vitl-F9r101w+ps+rma7b4c1693e_dev ... --e003
      $X/VOD-E003_teacher_baselines --device mps
  python -m research_reset.vodepth.scalefit analyze --exp-dir $X/VOD-E028_spr --h28
  python -m research_reset.vodepth.scalefit compose --exp-dir $X/VOD-E029_compose --headfit-exp $X/VOD-E021_r1_headfit
      --manifest <frames.jsonl> --device mps
  python -m research_reset.vodepth.scalefit analyze --exp-dir $X/VOD-E029_compose --h29 [--e028-exp $X/VOD-E028_spr]
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import gc
import hashlib
import json
import math
import os
import re
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import harness as HA  # noqa: E402
from research_reset.vodepth import headfit as HF  # noqa: E402
from research_reset.vodepth import teacher_eval as TE  # noqa: E402
from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import widthprune as WP  # noqa: E402
from research_reset.models import moge_adapter as ma  # noqa: E402
from depthModelMax.v5 import backend  # noqa: E402

EXPERIMENT = 'VOD-E028'
EXPERIMENT_COMPOSE = 'VOD-E029'
VERSION = 'scalefit-1 (2026-12-25, track SF)'
REGISTRATION = 'VOD-PREREG Amendment 26 section 7 (VOD-E028 scale-path refit, SPR)'
REGISTRATION_COMPOSE = 'VOD-PREREG Amendment 26 section 8 (VOD-E029 R1 decomposition, descriptive)'
USE_ASSETS = True               # assets.setup() / environment() (tests switch this off)
RNG_TAG = 0x5CA1E               # view rng: np.random.default_rng([seed, RNG_TAG, frame index, view])
LAMBDA_EXPS = (-4, -3, -2, -1, 0, 1, 2)
G28_RATIO = 0.90                # CV rms(SPR) <= 0.90 x CV rms(SPRb)
FALSIFIER_RATIO = 0.95          # dev rms dl(+SPR) >= 0.95 x the frozen row's: no dev transfer
PIPELINE_RAW_TOL = 1e-6         # P1: vitl+SPR vs L, max |diff raw_absrel| on per_image.csv
ORACLE_REL_TOL = 1e-6           # P2: U oracle_absrel relative difference on per_image.csv
DUMP_ORACLE_REL_TOL = 1e-4      # VERIFY: float16-dump analyses (not a gate here; recorded)
PHI_TOL = 1e-5                  # |l (this module) - log_metric_scale (row)|, natural-log units
DUMP_BYTES_EST = 90_000_000     # one read's float16 dumps (VERIFY F7: 82,070,100 B per row) + margin
REGISTERED = dict(views=8, lambda_exps=list(LAMBDA_EXPS), g28_ratio=G28_RATIO, seed=0, tokens=HA.TOKENS, n_train=132,
                  n_groups=33)
FEATURE_FORMAT = 'vod-scalefit-features-v1'
FIT_FORMAT = 'vod-scalefit-fit-v1'
RESUME_FREE = ('resume', 'fits_only')
VOLATILE = frozenset({'model', 'forward_s', 'readout_s', 'mps_current_peak', 'mps_driver_peak', 'rss_max'})
ARMS = ('frozen', 'SPR', 'SPRb')
ARM_SUFFIX = {'frozen': '', 'SPR': '+SPR', 'SPRb': '+SPRb'}
TAKES = ('scale', 'dense')
SPLICE_KEYS = ('wplan', 'wname', 'wblocks')
HYB_KEY = 'mlp'                 # tied:...:mlp=<composed.json> (VOD-E024 HYB row; Amendment 27 section 3)
REGISTRATION_HYB = 'VOD-PREREG Amendment 27 section 3 (E028 adds HYB221; H28e co-primary with H28a)'
# The registered HYB221 = the E024 row VOD-E024_eval/vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0_dev (its
# harness_row.json identity; VOD-E024_eval/summary.json result.hyb): T0's ps tie of F9 r101 i3split+w with the cap
# composed file's rank map and pair MLPs, the E018 W-ridge block-0 splice, E024's 48 statistics frames and the E018
# fit/val split (VOD-E018_wridge_plan = E024's --plan; VOD-E014_harness_plan lists the same 48 ids but records no split)
HYB221_LABEL = 'vitl-F9r101w+ps+rm1d9abaa5e2+mp4236ae27d8+wb0'
HYB221_COMPOSED_SHA256 = '568c469d74110630446f8804ba23c4d07c7eece6030b7b406b7f4ac1a490420a'   # VOD-E024_composed_cap
HYB221_MLP_PLAN_DIGEST = '4236ae27d8790c90e569f772cce632eca4f53f7a0822d83b045d6b933d20b318'
HYB221_RANK_MAP_DIGEST = '1d9abaa5e22eba94f5b613bc2139662b797a035504c446617c0a109997330e15'
HYB221_STATS_IDS_SHA256 = '68046efa095e29999580d0b1f6998eaf6d9f80ca4e5d74a0ffbb9f8eeec12dfe'
HYB221_SPLIT_SHA256 = 'f49d26ff5b20f634310bad9af7f2d857245a117201899ec54680aa0c6581a499'
HYB221_BACKBONE_SHA256 = '13b3f2688ee528382194c60b1d0fd984818c563230b3cb7e07a3df1f9cfddda2'   # record only (--ref decides)
# harness eval's identity fields of a HYB row (run_eval), compared with the reference row before any read (recorded;
# the admission itself is the backbone sha256, then the frozen read; 'teacher' and the G24 'gate' are not compared)
HYB_REF_KEYS = ('label', 'spec', 'stats_sha256', 'stats_ids_sha256', 'compressed_backbone', 'backbone_sha256', 'tokens',
                'tie_metric', 'ps_eps', 'means_sha256', 'rank_map_digest', 'rank_map_file_sha256', 'width_plan_sha256',
                'width_plan_name', 'width_plan_digest', 'width_blocks', 'width_keep', 'width_comp_digest',
                'mlp_plan_digest', 'composed_sha256', 'hyb_role', 'hyb_moments_sha256', 'hyb_ridge')
MULTIPLICITY_H28 = ('H28a and H28e are co-primary (VOD-PREREG Amendment 27 section 3); the two primaries are read '
                    'without multiplicity correction, each one-sided 95 % (disclosed)')
READ_FIELDS = ['time', 'subject', 'arm', 'label', 'row_dir', 'n_ok', 'seconds', 'status', 'heads_sha256', 'error']
CV_FIELDS = ['arm', 'k', 'lambda', 'cv_rms', 'cv_rms_lp', 'chosen']
GROUP_FIELDS = ['group', 'n_views', 'rms_frozen', 'rms_sprb', 'rms_spr']


class Stop(Exception):
    """A registered stop (memory guard, disk cap): state saved, exit 3."""

    def __init__(self, kind: str, msg: str):
        super().__init__(msg)
        self.kind = kind


class Refused(SystemExit):
    """A --resume or configuration that would mix two different experiments."""


def _now() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=P._jsonable).encode()).hexdigest()


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=P._jsonable))


def _arr_sha(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f'{a.dtype.str}:{list(a.shape)}\n'.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def parse_lambda_exps(text) -> List[int]:
    vals = [int(v) for v in str(text).split(',') if v.strip()]
    if not vals or len(set(vals)) != len(vals):
        raise ValueError(f'--lambda-exps {text!r}: a comma list of distinct integers')
    return sorted(vals)


# --------------------------------------------------------------------------------------------------------------------
# Subjects (headfit grammar + the optional TB0 block splice)
# --------------------------------------------------------------------------------------------------------------------
def parse_subject(text: str) -> dict:
    """headfit.parse_subject, plus tied:...:wplan=<dir>[:wname=<name>]:wblocks=<blocks> (VOD-E023 width splice) and
    tied:<plan dir>:<metric>[:rank=<r>]:mlp=<composed.json>[:wplan=...] (VOD-E024 HYB row, key 'mlp_plan'; map= and
    mlp= are mutually exclusive: the composed file carries the rank map)."""
    t = str(text).strip()
    if t.startswith('tied:') and any(f':{k}=' in t for k in SPLICE_KEYS + (HYB_KEY,)):
        base, sp, mlp = [], {}, []
        for part in t.split(':'):
            k, eq, v = part.partition('=')
            if eq and k in SPLICE_KEYS:
                if not v or k in sp:
                    raise ValueError(f'--subject {t!r}: splice option {k!r} empty or repeated')
                sp[k] = v
            elif eq and k == HYB_KEY:
                if not v or mlp:
                    raise ValueError(f'--subject {t!r}: {HYB_KEY}=<composed.json> empty or repeated')
                mlp.append(v)
            else:
                base.append(part)
        if sp and ('wplan' not in sp or 'wblocks' not in sp):
            raise ValueError(f'--subject {t!r}: a width splice needs wplan=<width plan dir> and wblocks=<blocks>')
        s = HF.parse_subject(':'.join(base))
        if mlp and s.get('rank_map'):
            raise ValueError(f'--subject {t!r}: map= and {HYB_KEY}= are mutually exclusive (the composed file carries '
                             'the rank map of the remaining items)')
        s.update(spec=t, base_spec=s['spec'])
        if sp:
            s['splice'] = dict(dir=sp['wplan'], name=sp.get('wname', 'selected'), blocks_text=sp['wblocks'],
                               control=False)
        if mlp:
            s['mlp_plan'] = mlp[0]
        return s
    return HF.parse_subject(t)


def is_hyb(s: dict) -> bool:
    return bool(s.get('mlp_plan'))


def needs_admission(s: dict) -> bool:
    """A spliced (TB0) or HYB subject is admitted only if its frozen read reproduces its --ref row bit for bit."""
    return bool(s.get('splice') or s.get('mlp_plan'))


def hyb_namespace(s: dict, tokens: int, manifest, device: str):
    """harness eval's options of the subject's HYB row (headfit._tied_namespace + --tied-mlp-plan, and the width splice
    as --tied-width-plan DIR:NAME --tied-width-blocks B), checked by harness.check_eval_tied_args (exactly one tie
    metric, ps or psc; no --tied-label; the composed file parsed by tied_mlp_plans: format, recorded digests,
    default_rank == --tied-rank; the splice syntax)."""
    argv = ['eval', '--manifest', str(manifest), '--plan', str(s['plan_dir']), '--device', str(device), '--tokens',
            str(int(tokens)), '--tied', '--tied-metrics', s['metric']]
    if s.get('rank') is not None:
        argv += ['--tied-rank', str(int(s['rank']))]
    argv += ['--tied-mlp-plan', str(s['mlp_plan'])]
    if s.get('splice'):
        argv += ['--tied-width-plan', f'{s["splice"]["dir"]}:{s["splice"]["name"]}', '--tied-width-blocks',
                 str(s['splice']['blocks_text'])]
    ns = HA.build_parser().parse_args(argv)
    HA.check_eval_tied_args(ns)
    return ns


def hyb_plan(s: dict, ns) -> dict:
    """The subject's one composed file (harness.tied_mlp_plans) and harness eval's splice rule: a file whose allocation
    took the width credit needs the width splice (eval refuses it otherwise); a file without credit is an unspliced HYB
    row (eval never splices it), so splice keys are refused with it."""
    hps = HA.tied_mlp_plans(ns)
    if len(hps) != 1:
        raise ValueError(f'--subject {s["spec"]!r}: {HYB_KEY}= takes exactly one composed.json ({len(hps)} given)')
    hp = hps[0]
    if hp['width_credit'] and not s.get('splice'):
        raise ValueError(f'{hp["path"]}: width credit {hp["width_credit"]:,} needs the width splice (wplan=<width plan '
                         'dir>[:wname=<name>]:wblocks=<blocks>; harness eval: --tied-width-plan / --tied-width-blocks)')
    if s.get('splice') and not hp['width_credit']:
        raise ValueError(f'{hp["path"]}: no width credit, so harness eval reads it as an unspliced HYB row; drop '
                         'wplan / wname / wblocks')
    return hp


def hyb_names(s: dict, ns, hp: dict, depth: int) -> dict:
    """harness.hyb_spec / hyb_label of the HYB row (+ '+wb<blocks>' when spliced) and the subject tag
    'ST-<label without vitl->' (headfit.subject_tag of the tied label, then the splice suffix as TB0's)."""
    spec = HA.hyb_spec(ns, int(depth), s['metric'], hp)
    base = HA.hyb_label(spec)
    blocks, suffix = None, ''
    if s.get('splice'):
        blocks = [int(k) for k in WP._blocks_arg(s['splice']['blocks_text'], int(depth))]
        suffix = HA.WIDTH_SPLICE_PREFIX + WP.blocks_text(blocks)
    return dict(spec=spec, base_label=base, label=base + suffix,
                tag=HF.subject_tag(dict(kind='tied', tied_label=base)) + suffix, blocks=blocks)


def plan_dims(plan_dir) -> dict:
    """The backbone geometry a harness plan run records (summary.json result.dims / backbone), for the checks made
    before any model is loaded (the build re-checks everything on the loaded teacher)."""
    p = Path(plan_dir) / 'summary.json'
    try:
        res = json.loads(p.read_text()).get('result') or {}
    except (OSError, ValueError) as e:
        raise ValueError(f'{plan_dir}: no readable harness plan record ({type(e).__name__}: {e})') from None
    dims, bbr = res.get('dims') or {}, res.get('backbone') or {}
    if not dims.get('depth'):
        raise ValueError(f'{plan_dir}: the plan run records no backbone depth (summary.json result.dims)')
    pe = bbr.get('pos_embed') or []
    return dict(depth=int(dims['depth']), d=dims.get('d'), hidden=dims.get('hidden'),
                n_pos=int(pe[1]) if len(pe) > 1 else None, patch=bbr.get('patch_size'))


def preflight_hyb(s: dict, tokens: int, manifest, device: str) -> dict:
    """Everything of a HYB subject that needs no model, before any directory is written: harness's option checks and
    composed-file parsing (hyb_namespace), the credit / splice rule (hyb_plan), the label and tag at the plan run's
    recorded depth (hyb_names), and harness.hyb_checks on the plan's recorded geometry (the width credit there is
    taken as the splice's: its real removed-parameter count is checked at the build)."""
    try:
        ns = hyb_namespace(s, tokens, manifest, device)
        hp = hyb_plan(s, ns)
        dm = plan_dims(s['plan_dir'])
        nm = hyb_names(s, ns, hp, dm['depth'])
        if all(dm.get(k) for k in ('d', 'hidden', 'n_pos', 'patch')):
            HA.hyb_checks([dict(hyb=hp, spec=nm['spec'], width=dict(removed_params=hp['width_credit'])
                                if s.get('splice') else None)], int(dm['d']), int(dm['hidden']), int(dm['n_pos']),
                          int(dm['patch']))
    except (OSError, KeyError, TypeError) as e:
        raise ValueError(f'--subject {s["spec"]!r}: {type(e).__name__}: {e}') from None
    return dict(nm, hp=hp, dims=dm)


def hyb_deviations(ns, spec, hp: dict, splice: Optional[dict], stats_ids_sha256: str, split: dict) -> List[str]:
    """A HYB subject that is not the registered HYB221 construction (Amendment 27 section 3: the E024 HYB221 = the ps
    tie of F9 r101 i3split+w, VOD-E024_composed_cap/composed.json, the E018 W-ridge Wobs-global+ridge block-0 splice,
    E024's 48 statistics frames and the E018 fit/val split recorded by the plan run): one labelled deviation each."""
    out = []
    if (spec.tie_metric != 'ps' or int(ns.tied_rank) != HA.WF_PS_MAP_DEFAULT_RANK
            or ns.tied_layout != HA.TIED_DEFAULT['layout'] or ns.tied_init != HA.TIED_DEFAULT['init']
            or float(ns.tied_ps_eps) != T.PS_EPS):
        out.append('HYB221 is the ps tie of F9 r101 i3split+w (tied:<plan>:ps:mlp=...; Amendment 27 section 3)')
    if hp['file_sha256'] != HYB221_COMPOSED_SHA256:
        out.append(f'composed file {hp["path"]} (sha256 {hp["file_sha256"][:12]}): registered is '
                   f'VOD-E024_composed_cap/composed.json (sha256 {HYB221_COMPOSED_SHA256[:12]})')
    if splice is None or (splice['plan_sha256'] != HA.E018_WRIDGE_PLAN_SHA256 or splice['name'] !=
                          HA.E018_WRIDGE_PLAN_NAME or tuple(splice['blocks']) != tuple(HA.E023_WIDTH_BLOCKS)):
        out.append(('no width splice' if splice is None else
                    f'width splice {splice["dir"]}:{splice["name"]} blocks {splice["blocks"]}') +
                   f': registered is VOD-E018_wridge_plan (plan.npz sha256 {HA.E018_WRIDGE_PLAN_SHA256[:12]}) '
                   f'{HA.E018_WRIDGE_PLAN_NAME} block 0 (the E024 HYB221 splice)')
    if stats_ids_sha256 != HYB221_STATS_IDS_SHA256:
        out.append(f'statistics frames (ids sha256 {stats_ids_sha256[:12]}): registered are E024\'s 48 (ids sha256 '
                   f'{HYB221_STATS_IDS_SHA256[:12]})')
    if split.get('split_sha256') != HYB221_SPLIT_SHA256:
        out.append(f'HYB fit/val split sha256 {str(split.get("split_sha256"))[:12]}: E024\'s is '
                   f'{HYB221_SPLIT_SHA256[:12]}')
    elif split.get('matches_plan') is not True:
        out.append('the HYB fit/val split is not checked against the plan run\'s recorded split (' +
                   ('the plan run records none: E024\'s --plan was VOD-E018_wridge_plan' if
                    split.get('matches_plan') is None else 'it differs') + ')')
    return out


def _base_subject(s: dict) -> dict:
    b = {k: v for k, v in s.items() if k not in ('splice', 'base_spec', 'tag')}
    if s.get('splice'):
        b['spec'] = s['base_spec']
    return b


def resolve_subject(s: dict, teacher, tokens: int, manifest: Path, device: str) -> dict:
    """headfit.resolve_subject; a spliced subject's tag adds harness's '+wb<blocks>' suffix; a HYB subject's tag is
    hyb_names' at the teacher's depth."""
    if is_hyb(s):
        ns = hyb_namespace(s, tokens, manifest, device)
        nm = hyb_names(s, ns, hyb_plan(s, ns), len(HA.teacher_backbone(teacher).blocks))
        out = dict(s, tied_label=nm['base_label'], harness_label=nm['label'], tag=nm['tag'])
        if s.get('splice'):
            out['splice'] = dict(s['splice'], blocks=nm['blocks'])
        return out
    if not s.get('splice'):
        return HF.resolve_subject(s, teacher, tokens, manifest, device)
    r = HF.resolve_subject(_base_subject(s), teacher, tokens, manifest, device)
    depth = len(HA.teacher_backbone(teacher).blocks)
    blocks = WP._blocks_arg(s['splice']['blocks_text'], depth)
    out = dict(s, **{k: v for k, v in r.items() if k not in ('spec', 'tag')})
    out['splice'] = dict(s['splice'], blocks=list(blocks))
    out['tag'] = r['tag'] + HA.WIDTH_SPLICE_PREFIX + WP.blocks_text(blocks)
    return out


def build_spliced(teacher, s: dict, tokens: int, manifest: Path, device: str) -> Tuple[nn.Module, dict]:
    """headfit.build_tied (the zero-shot tied build of the subject's plan statistics) with harness's VOD-E023 width
    splice: harness.load_width_splice (plan of THIS teacher, plan.npz / ridge file sha256 and digests, fc2 bias and comp
    digest checks) and harness.spliced_apps (only an untied application, the teacher's own block, takes the plan's
    block). Count: tied trunk - sum_k (m - keep_k)(2d + 1) == spec_trunk_params - removed; ViT-L: the registered E023
    trunk (harness.expected_spliced_vitl: TB0 213,564,928)."""
    base = _base_subject(s)
    sbb0, ident0 = HF.build_tied(teacher, base, int(tokens), Path(manifest), device)
    HF.check_resolved(base, ident0)
    bb = HA.teacher_backbone(teacher)
    dm = WP.dims(bb)
    ns = HF._tied_namespace(base, tokens, manifest, device)
    spec = HA.tied_spec(ns, dm['depth'], base['metric'], HA.tied_rank_map(ns))
    if spec.label != ident0['spec']:
        raise AssertionError(f'spliced subject: rebuilt spec {spec.label} != tied build {ident0["spec"]}')
    wdir = Path(s['splice']['dir'])
    wpid = HF._plan_identity(teacher, wdir)
    sp = HA.load_width_splice(dict(dir=str(wdir), name=s['splice']['name'], blocks_text=s['splice']['blocks_text'],
                                   control=False), bb, wpid, [spec])
    base_blocks = list(T._blocks(bb))
    rapps = HA.spliced_apps(list(sbb0.blocks), spec, sp, base_blocks)
    sbb = HF.backbone_with_blocks(bb, rapps)
    measured = HA.count_params(sbb)
    cut = int(sp['removed_params'])
    pred = T.spec_trunk_params(spec, dm['d'], dm['hidden'], n_pos=int(bb.pos_embed.shape[1]),
                               patch=int(getattr(bb, 'patch_size', 14))) - cut
    if not (measured == pred == int(ident0['backbone_params']) - cut):
        raise AssertionError(f'spliced {spec.label}{sp["suffix"]}: backbone params {measured:,} != spec_trunk_params - '
                             f'removed {pred:,} / tied build - removed {int(ident0["backbone_params"]) - cut:,}')
    rep = HA.backbone_report(bb)
    reg = HA.expected_spliced_vitl(spec, sp)
    if rep['is_vitl'] and reg is not None and measured != reg:
        raise AssertionError(f'spliced {spec.label}{sp["suffix"]}: backbone {measured:,} != registered {reg:,}')
    rec = HA.splice_record(sp)
    dev = list(ident0.get('deviations') or [])
    if not (Path(rec['dir']).name == 'VOD-E018_wridge_plan' and rec['name'] == 'Wobs-global+ridge'
            and rec['blocks'] == [0] and spec.rank_map_digest == HA.WF_PS_MAP_DIGEST):
        dev.append(f'width splice {rec["dir"]}:{rec["name"]} blocks {rec["blocks"]} on rank map '
                   f'{str(spec.rank_map_digest)[:12]}: the registered TB0 is VOD-E018_wridge_plan:Wobs-global+ridge '
                   'block 0 on the VOD-E020_wf_ps map')
    ident = dict(ident0, harness_label=ident0['harness_label'] + sp['suffix'],
                 base_harness_label=ident0['harness_label'], base_backbone_sha256=ident0['backbone_sha256'],
                 base_backbone_params=ident0['backbone_params'],
                 width_splice={k: v for k, v in rec.items() if k not in ('stats_frames', 'fid_frames')},
                 width_stats_frames_sha256=HA._ids_sha(rec.get('stats_frames') or []),
                 compressed_backbone=measured, backbone_sha256=HA.backbone_digest(sbb), backbone_params=measured,
                 registered_backbone=reg, deviations=dev)
    del sbb0, sp
    return sbb, ident


def build_hyb(teacher, s: dict, tokens: int, manifest: Path, device: str, guard=None) -> Tuple[nn.Module, dict]:
    """VOD-E024's HYB row construction (harness eval --tied --tied-metrics <metric> [--tied-rank r] --tied-mlp-plan
    <composed.json> [--tied-width-plan DIR:NAME --tied-width-blocks B]) into a new backbone object, from harness's own
    functions in run_eval's order: tied_mlp_plans (hyb_plan), hyb_spec / hyb_label (hyb_names), load_width_splice (iff
    the file took the width credit), hyb_checks (R4 before the build), the tie statistics on the plan run's statistics
    frames (eval's get_tstats: prepare_items + collect_tie_stats on the spec's tied blocks), hyb_split (the E018 fit/val
    split, checked against the plan run's moments_meta.json) and hyb_statistics on the same frames (eval's get_hstats:
    the composed blocks' fc2-input moments; ViT-L 14 blocks x 2 splits x 4096^2 x 8 B = 3.76 GB float64),
    build_tied(stats=, hyb=), spliced_apps, the count checks (spec_trunk_params - removed == the trunk == hyb_expected:
    the file's planned_trunk_net) and headfit.backbone_with_blocks. The fc2-input moments and the tie statistics are
    released right after the build (eval releases the moments once every HYB spec is built); guard(where) (the run's
    memory guard, heal.GuardLimits) is called after the moments are collected and after their release. The identity
    carries harness eval's identity of the row (harness_identity: what the reference row records), the composed /
    rank-map / mlp-plan digests, the split and moments records, the statistics frame ids digest, the splice record and
    the deviations from the registered HYB221 (hyb_deviations)."""
    plan_dir = Path(s['plan_dir'])
    model = teacher.m
    bb = HA.teacher_backbone(teacher)
    rep = HA.backbone_report(bb)
    dm = WP.dims(bb)
    n_pos, patch = int(bb.pos_embed.shape[1]), int(getattr(bb, 'patch_size', 14))
    pid = HF._plan_identity(teacher, plan_dir)
    _, _, pinfo, _ = HA.load_plan(plan_dir, bb, pid)
    ns = hyb_namespace(s, tokens, manifest, device)
    hp = hyb_plan(s, ns)
    nm = hyb_names(s, ns, hp, dm['depth'])
    spec = nm['spec']
    sp = None
    if s.get('splice'):
        wdir = Path(s['splice']['dir'])
        sp = HA.load_width_splice(HA.tied_width_arg(ns), bb, HF._plan_identity(teacher, wdir), [spec])
    HA.hyb_checks([dict(hyb=hp, spec=spec, width=sp)], dm['d'], dm['hidden'], n_pos, patch)
    ids = list(pinfo.get('stats_frames') or [])
    sframes = HA._plan_train_frames(ns, ids, 'tied statistics')
    HF.check_firewall(sframes, P.load_frames(Path(manifest), None, None, ['dev_select'], None, P.SALT, None, []))
    hsplit = HA.hyb_split(ns, HA._plan_train_frames(ns, ids, 'HYB statistics'), plan_dir)
    # eval's get_tstats (statistics of the tied matrices' inputs on the plan's statistics frames)
    sitems, sfail = HA.prepare_items(sframes, int(tokens), TE.MAX_AREA)
    if sfail:
        raise RuntimeError(f'tied statistics frames failed to load: {sfail}')
    need_means = spec.tie_metric == 'psc'
    t0 = time.time()
    got = HA.collect_tie_stats(model, (it.x.to(device) for it in sitems), int(tokens), H.tied_blocks(spec),
                               with_means=need_means)
    C, mu, cnt = got if need_means else (got, None, None)
    tstats = (C, mu, cnt, dict(n_stats_frames=len(sitems), stats_seconds=time.time() - t0))
    del sitems, got
    # eval's get_hstats (the composed blocks' fc2-input moments on the same frames, per split of the E018 split)
    hitems, hfail = HA.prepare_items(HA._plan_train_frames(ns, ids, 'HYB statistics'), int(tokens), TE.MAX_AREA)
    if hfail:
        raise RuntimeError(f'HYB statistics frames failed to load: {hfail}')
    hblocks = sorted({int(k) for e in spec.mlp_plan for k in e.pair})
    hyb = HA.hyb_statistics(model, hitems, int(tokens), device, hblocks, hsplit)
    del hitems
    if guard is not None:
        guard('HYB fc2-input moments')
    apps, tinfo = HA.build_tied(model, spec, None, int(tokens), device, stats=tstats, hyb=hyb)
    hrec = {k: v for k, v in tinfo['hyb_statistics'].items() if k != 'seconds'}     # (harness: the row's record)
    hyb.clear()                 # the moments (ViT-L ~3.8 GB) and the tie statistics: released right after the build
    del hyb, tstats, C, mu, cnt
    P.free(torch.device(device))
    if guard is not None:
        guard('HYB build (moments released)')
    if sp is not None:
        apps = HA.spliced_apps(apps, spec, sp, list(T._blocks(bb)))
    sbb = HF.backbone_with_blocks(bb, apps)
    del apps
    measured = HA.count_params(sbb)
    cut = 0 if sp is None else int(sp['removed_params'])
    pred = T.spec_trunk_params(spec, dm['d'], dm['hidden'], n_pos=n_pos, patch=patch) - cut
    if not (measured == pred == int(tinfo['trunk_unique_params']) - cut):
        raise AssertionError(f'HYB {nm["label"]}: backbone params {measured:,} != spec_trunk_params - removed {pred:,} / '
                             f'trunk - removed {int(tinfo["trunk_unique_params"]) - cut:,}')
    want = HA.hyb_expected(hp, measured, rep['is_vitl'])
    if measured != want:
        raise AssertionError(f'HYB {nm["label"]}: backbone {measured:,} != planned_trunk_net {want:,} of {hp["path"]}')
    sha = HA.backbone_digest(sbb)
    ids_sha = HA._ids_sha(ids)
    rec = None if sp is None else {k: v for k, v in HA.splice_record(sp).items() if k not in ('stats_frames',
                                                                                             'fid_frames')}
    hridge = dict(grid=hrec['grid'], val_frac=hrec['val_frac'], salt=hrec['salt'], split_sha256=hrec['split_sha256'],
                  dtype=hrec['dtype'])
    teacher_id = (getattr(teacher, 'harness_record', None) or {}).get('identity')
    hid = dict(compressor='T', label=nm['label'], teacher=teacher_id, spec=spec.label, stats_sha256=tinfo['stats_sha256'],
               stats_ids_sha256=ids_sha, compressed_backbone=measured, backbone_sha256=sha, tokens=int(tokens))
    if spec.tie_metric != 'meanC':                  # run_eval's identity of the row, field for field
        hid.update(tie_metric=spec.tie_metric, ps_eps=spec.ps_eps)
    if spec.tie_metric == 'psc':
        hid['means_sha256'] = tinfo['means_sha256']
    if spec.rank_map:
        hid.update(rank_map_digest=spec.rank_map_digest, rank_map_file_sha256=hp['file_sha256'])
    if sp is not None:
        hid.update(width_plan_sha256=sp['plan_sha256'], width_plan_name=sp['name'], width_plan_digest=sp['plan_digest'],
                   width_blocks=sp['blocks'], width_keep={str(k): v for k, v in sp['keep'].items()},
                   width_comp_digest=sp['block_comp_digest'])
    hid.update(mlp_plan_digest=spec.mlp_plan_digest, composed_sha256=hp['file_sha256'], hyb_role=hp['role'],
               hyb_moments_sha256=hrec['moments_sha256'], hyb_ridge=hridge)
    dev = hyb_deviations(ns, spec, hp, rec, ids_sha, hsplit)
    if pinfo['summary_status'] != 'complete':
        dev.append(f'plan run status {pinfo["summary_status"]}')
    ident = dict(kind='tied', hyb=True, plan_dir=str(plan_dir), plan_sha256=pinfo['sha256'], plan_teacher_identity=pid,
                 spec=spec.label, tie_spec=spec.label, harness_label=nm['label'], base_harness_label=nm['base_label'],
                 layout=ns.tied_layout, rank=int(ns.tied_rank), init=ns.tied_init, tie_metric=spec.tie_metric,
                 ps_eps=spec.ps_eps, rank_map=dict(path=hp['path'], file_sha256=hp['file_sha256'],
                                                   default_rank=hp['default_rank'], digest=hp['digest'],
                                                   source='composed.json rank_map (alloc composed)'),
                 rank_map_digest=spec.rank_map_digest,
                 composed=dict(path=hp['path'], sha256=hp['file_sha256'], role=hp['role'], label=hp['label'],
                               mlp_plan_digest=hp['mlp_plan_digest'], planned_trunk=hp['planned_trunk'],
                               planned_trunk_net=hp['planned_trunk_net'], width_credit=hp['width_credit'],
                               budget=hp['budget'], group_error=hp['group_error'], iso=hp['iso']),
                 composed_sha256=hp['file_sha256'], mlp_plan_digest=spec.mlp_plan_digest, hyb_role=hp['role'],
                 hyb_moments_sha256=hrec['moments_sha256'], hyb_ridge=hridge,
                 hyb_split={k: v for k, v in hsplit.items() if k != 'split'}, hyb_statistics=hrec,
                 stats_sha256=tinfo['stats_sha256'], means_sha256=tinfo.get('means_sha256'),
                 stats_blocks=[int(k) for k in tinfo['stats_blocks']], stats_ids_sha256=ids_sha, n_stats_frames=len(ids),
                 width_splice=rec, width_stats_frames_sha256=None if sp is None else HA._ids_sha(
                     HA.splice_record(sp).get('stats_frames') or []),
                 compressed_backbone=measured, tied_spec_backbone=pred + cut, registered_backbone=want,
                 backbone_sha256=sha, backbone_params=measured, tokens=int(tokens), harness_identity=hid,
                 registration=REGISTRATION_HYB, deviations=dev,
                 notes=['G24 (the E024 train gate) is not re-run here: HYB221 passed it in VOD-E024_eval (gate.json); '
                        'admission is the bit-for-bit reproduction of the reference row'])
    del sp
    return sbb, ident


def build_subject(s: dict, teacher, tokens: int, manifest: Path, device: torch.device,
                  record_dir: Path, guard=None) -> Tuple[nn.Module, dict]:
    """headfit's module builders (HeadFit.build is a method; this is its dispatch, VERIFY) + the spliced form + the HYB
    form (guard: the run's memory guard, used by the HYB build only)."""
    dev_str = device.type
    if is_hyb(s):
        sbb, ident = build_hyb(teacher, s, tokens, manifest, dev_str, guard=guard)
        if ident['harness_label'] != s.get('harness_label'):
            raise AssertionError(f'subject {s["spec"]}: built {ident["harness_label"]!r}, tag names '
                                 f'{s.get("harness_label")!r}')
    elif s.get('splice'):
        sbb, ident = build_spliced(teacher, s, tokens, manifest, dev_str)
        if ident['base_harness_label'] != s.get('tied_label'):
            raise AssertionError(f'subject {s["spec"]}: built {ident["base_harness_label"]!r}, tag names '
                                 f'{s.get("tied_label")!r}')
    elif s['kind'] == 'vitl':
        sbb, ident = HF.build_vitl(teacher)
    elif s['kind'] == 'width':
        sbb, ident = HF.build_width(teacher, s, int(tokens))
    elif s['kind'] == 'tied':
        sbb, ident = HF.build_tied(teacher, s, int(tokens), Path(manifest), dev_str)
    else:
        sbb, ident = HF.build_heal(s, dev_str, Path(record_dir) / Path(s['exp_dir']).name)
    ident = dict(ident, spec=s['spec'])
    if not s.get('splice') and not is_hyb(s):
        HF.check_resolved(s, ident)
    return sbb.to(device).eval().requires_grad_(False), ident


# --------------------------------------------------------------------------------------------------------------------
# The scale head and the class-token features
# --------------------------------------------------------------------------------------------------------------------
def scale_head_info(model) -> dict:
    """MoGe-2's scale head is an nn.Sequential ending in Linear(h, 1): names of that last layer's tensors (the MoGe
    model's own names), h, w0 (float64), b0."""
    sh = getattr(model, 'scale_head', None)
    if not isinstance(sh, nn.Sequential) or len(sh) < 2:
        raise ValueError('the scale head must be an nn.Sequential of at least two modules '
                         '(MoGe-2: Lin-ReLU-Lin-ReLU-Lin)')
    last = sh[-1]
    if not isinstance(last, nn.Linear) or last.out_features != 1 or last.bias is None:
        raise ValueError(f'scale_head[-1] must be Linear(h, 1) with a bias; found {last}')
    i = len(sh) - 1
    return dict(index=i, weight=f'scale_head.{i}.weight', bias=f'scale_head.{i}.bias', h=int(last.in_features),
                w0=last.weight.detach().cpu().double().numpy().reshape(-1).copy(),
                b0=float(last.bias.detach().cpu().double().numpy().reshape(-1)[0]),
                modules=[type(m).__name__ for m in sh])


def view_inputs(path: Path, tokens: int, frame_index: int, views: int, seed: int,
                aug: Optional[H.AugConfig] = None):
    """Yield (view, kind, x, params): view 0 ('harness', the capped RGB in [0, 1], CPU, None); views 1..V-1
    ('pre', heal.augment_moge's normalised input, CPU, its draws) with rng [seed, RNG_TAG, frame_index, view]."""
    aug = H.AugConfig() if aug is None else aug
    x01 = H.moge_rgb01(Path(path))          # == harness.rgb_input(path, teacher_eval.MAX_AREA)
    yield 0, 'harness', x01, None
    for v in range(1, int(views)):
        x, params = H.augment_moge(x01, int(tokens), np.random.default_rng([int(seed), RNG_TAG, int(frame_index), v]),
                                   aug)
        yield v, 'pre', x, params


@torch.no_grad()
def view_cls(model, bb: nn.Module, kind: str, x: torch.Tensor, tokens: int, device) -> torch.Tensor:
    """The scale head's input with `bb` as the encoder backbone: kind 'harness' = moge_adapter.encode_layers(model, x on
    the device)['cls'] (headfit.trunk_outputs' class token); kind 'pre' = the same backbone call on an already
    resized and normalised input (encode_layers' lines after its preprocessing; heal's moge-vitl path)."""
    with HF.backbone_in(model, bb):
        if kind == 'harness':
            return ma.encode_layers(model, x.to(device), int(tokens))['cls']
        enc = model.encoder
        tapped = HF.tapped_layers(enc)
        want = sorted(set(tapped))
        outs = enc.backbone.get_intermediate_layers(x.to(device), n=want, return_class_token=True)
        return outs[want.index(tapped[-1])][1]


@torch.no_grad()
def scale_phi(model, cls: torch.Tensor) -> torch.Tensor:
    """scale_head[:-1](cls): the modules of the scale head before its last Linear, applied in order (moge's MLP cannot
    be sliced: nn.Sequential.__getitem__(slice) re-instantiates the subclass with an OrderedDict)."""
    x = cls
    for mod in list(model.scale_head)[:-1]:
        x = mod(x)
    return x


@torch.no_grad()
def head_features(model, cls: torch.Tensor) -> Tuple[np.ndarray, float]:
    """(phi = scale_head[:-1](cls) as float32 numpy (h,), l = scale_head(cls) as a Python float of the fp32 output; the
    full head is run on its own, so l is exactly the read path's log_scale)."""
    phi = scale_phi(model, cls)
    ell = model.scale_head(cls)
    return phi.reshape(-1).float().cpu().numpy(), float(ell.reshape(-1)[0].float().cpu().item())


def aug_record(aug: H.AugConfig) -> dict:
    return dict(dataclasses.asdict(aug), function='heal.augment_moge', rng=f'np.random.default_rng([seed, {RNG_TAG:#x}, '
                'frame index, view])', view0='harness.rgb_input + moge_adapter.encode_layers (device)')


# --------------------------------------------------------------------------------------------------------------------
# The fit (float64, CPU)
# --------------------------------------------------------------------------------------------------------------------
def logo_folds(groups: Sequence[str]) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Leave-one-group-out folds: (group, held-out indices, fitting indices); every index is held out exactly once and
    no group is on both sides of a fold (asserted)."""
    g = np.asarray([str(x) for x in groups])
    out = []
    seen = np.zeros(len(g), int)
    for grp in sorted(set(g.tolist())):
        test = np.flatnonzero(g == grp)
        train = np.flatnonzero(g != grp)
        if set(g[test].tolist()) & set(g[train].tolist()):
            raise AssertionError(f'fold {grp}: a group on both sides')
        seen[test] += 1
        out.append((grp, test, train))
    if len(out) < 2 or not (seen == 1).all():
        raise AssertionError(f'LOGO-CV needs >= 2 groups and every view held out once ({len(out)} groups)')
    return out


def lambda_grid(Phi: np.ndarray, exps: Sequence[int]) -> Tuple[float, List[float]]:
    """lam_k = 10^k tr(Pc^T Pc) / h over ALL fitting rows (the absolute grid, fixed before CV)."""
    Pc = Phi - Phi.mean(0)
    base = float(np.einsum('ij,ij->', Pc, Pc)) / Phi.shape[1]
    return base, [float(10.0 ** int(k)) * base for k in exps]


def ridge_fit(Phi: np.ndarray, y: np.ndarray, w0: np.ndarray, lam: float) -> Tuple[np.ndarray, float]:
    """argmin_{w, b} sum (y - b - Phi w)^2 + lam ||w - w0||^2 (b free): centred closed form, float64."""
    Phi = np.asarray(Phi, np.float64)
    y = np.asarray(y, np.float64)
    mu, my = Phi.mean(0), float(y.mean())
    Pc, yc = Phi - mu, y - my
    A = Pc.T @ Pc + float(lam) * np.eye(Phi.shape[1])
    d = np.linalg.solve(A, Pc.T @ (yc - Pc @ w0))
    w = np.asarray(w0, np.float64) + d
    return w, my - float(mu @ w)


def bias_fit(Phi: np.ndarray, y: np.ndarray, w0: np.ndarray) -> float:
    """SPRb: w = w0, b = mean(y - Phi w0) (the least-squares bias)."""
    return float(np.mean(np.asarray(y, np.float64) - np.asarray(Phi, np.float64) @ np.asarray(w0, np.float64)))


def _rms(r: np.ndarray) -> float:
    r = np.asarray(r, np.float64)
    return float(np.sqrt(np.mean(r * r))) if r.size else float('nan')


def cross_validate(Phi: np.ndarray, y: np.ndarray, groups: Sequence[str], w0: np.ndarray, lambdas: Sequence[float]
                   ) -> dict:
    """LOGO-CV residuals of SPR at every lam and of SPRb; pooled rms over every held-out view."""
    folds = logo_folds(groups)
    res = np.zeros((len(lambdas), len(y)))
    res_b = np.zeros(len(y))
    for _, test, train in folds:
        for i, lam in enumerate(lambdas):
            w, b = ridge_fit(Phi[train], y[train], w0, lam)
            res[i, test] = y[test] - b - Phi[test] @ w
        bb = bias_fit(Phi[train], y[train], w0)
        res_b[test] = y[test] - bb - Phi[test] @ w0
    return dict(folds=[dict(group=g, n_test=int(len(te)), n_train=int(len(tr))) for g, te, tr in folds],
                rms=[_rms(r) for r in res], rms_b=_rms(res_b), res=res, res_b=res_b)


def choose_lambda(cv_rms: Sequence[float]) -> int:
    """Index of the lowest CV rms; ties (exactly equal) go to the larger lam (the later index of an ascending grid)."""
    best = min(cv_rms)
    return max(i for i, v in enumerate(cv_rms) if v == best)


def g28_decision(cv_spr: float, cv_sprb: float, ratio: float = G28_RATIO) -> dict:
    passed = bool(cv_spr <= float(ratio) * cv_sprb)
    return dict(rule=f'CV rms(SPR) <= {float(ratio):g} x CV rms(SPRb) (train only, LOGO over groups)',
                ratio_threshold=float(ratio), cv_rms_spr=float(cv_spr), cv_rms_sprb=float(cv_sprb),
                ratio=float(cv_spr / cv_sprb) if cv_sprb > 0 else None, passed=passed)


def fit_subject(phi: np.ndarray, ell_t: np.ndarray, ell_s: np.ndarray, groups: Sequence[str], w0: np.ndarray,
                b0: float, exps: Sequence[int], ratio: float = G28_RATIO) -> Tuple[dict, dict]:
    """The registered SPR / SPRb fit of one subject from its features. phi (n, V, h) float32, ell_t / ell_s (n, V),
    groups per frame (n). Returns (record, arrays)."""
    n, V, h = phi.shape
    Phi = phi.reshape(n * V, h).astype(np.float64)
    y = ell_t.reshape(n * V).astype(np.float64)
    gv = [str(groups[i]) for i in range(n) for _ in range(V)]
    w0 = np.asarray(w0, np.float64)
    base, lambdas = lambda_grid(Phi, exps)
    cv = cross_validate(Phi, y, gv, w0, lambdas)
    i = choose_lambda(cv['rms'])
    w, b = ridge_fit(Phi, y, w0, lambdas[i])
    bb = bias_fit(Phi, y, w0)
    g28 = g28_decision(cv['rms'][i], cv['rms_b'], ratio)
    w32, b32 = w.astype(np.float32), np.float32(b)
    bb32 = np.float32(bb)
    r_frozen = y - b0 - Phi @ w0
    r_s = y - ell_s.reshape(n * V).astype(np.float64)
    r_b = y - bb - Phi @ w0
    r_spr = y - b - Phi @ w
    v0 = np.arange(n) * V
    # the fold's own shift of l on the train views, l_fold - l_frozen = (b - b0) + Phi (w - w0): in sample and for the
    # LOGO fold fits on their held-out views (= r_frozen - CV residual). For vitl (target = the teacher's own l, exact up
    # to fp32 rounding) the held-out shift forecasts the P1 margin before any dev read.
    sh_in = (b - b0) + Phi @ (w - w0)
    sh_cv = r_frozen - cv['res'][i]
    sh_b = np.full(len(y), bb - b0)
    by_group = []
    for grp in sorted(set(gv)):
        m = np.asarray(gv) == grp
        by_group.append(dict(group=grp, n_views=int(m.sum()), rms_frozen=_rms(r_frozen[m]),
                             rms_sprb=_rms(cv['res_b'][m]), rms_spr=_rms(cv['res'][i][m])))
    arrays = dict(w64=w, b64=np.array([b]), w32=w32, b32=np.array([b32], np.float32), sprb_b64=np.array([bb]),
                  sprb_b32=np.array([bb32], np.float32), w0=w0, b0=np.array([b0]))
    rec = dict(format=FIT_FORMAT, n_frames=int(n), n_views=int(V), n=int(n * V), h=int(h), n_groups=len(set(gv)),
               lambda_exps=[int(k) for k in exps], lambda_base=base, lambdas=lambdas,
               cv=[dict(k=int(k), **{'lambda': lam}, cv_rms=r, cv_rms_lp=100 * r)
                   for k, lam, r in zip(exps, lambdas, cv['rms'])],
               cv_sprb_rms=cv['rms_b'], cv_sprb_rms_lp=100 * cv['rms_b'], folds=cv['folds'],
               chosen=dict(k=int(exps[i]), index=int(i), **{'lambda': lambdas[i]}), g28=g28,
               w_sha256=_arr_sha(w32), b32=float(b32), w64_sha256=_arr_sha(w), b64=float(b), sprb_b64=float(bb),
               sprb_b32=float(bb32), dw_norm=float(np.linalg.norm(w - w0)), w0_norm=float(np.linalg.norm(w0)),
               db=float(b - b0), db_sprb=float(bb - b0),
               in_sample=dict(rms_frozen=_rms(r_frozen), rms_frozen_fp32=_rms(r_s), rms_sprb=_rms(r_b),
                              rms_spr=_rms(r_spr), rms_frozen_view0=_rms(r_frozen[v0]), rms_sprb_view0=_rms(r_b[v0]),
                              rms_spr_view0=_rms(r_spr[v0]), bias_frozen=float(np.mean(r_frozen))),
               fold_shift=dict(max_abs_in_sample=float(np.max(np.abs(sh_in))), rms_in_sample=_rms(sh_in),
                               max_abs_cv=float(np.max(np.abs(sh_cv))), rms_cv=_rms(sh_cv),
                               sprb_abs=float(np.abs(sh_b[0])), n_over_h=float(n * V / h)),
               by_group=by_group, solver='numpy.linalg.solve on (Pc^T Pc + lam I), float64, centred per fitting set',
               tie_rule='lowest CV rms; exact ties -> larger lambda')
    rec['fit_sha256'] = _sha_json(dict(arrays={k: _arr_sha(v) for k, v in arrays.items()},
                                       record={k: v for k, v in rec.items() if k != 'by_group'}))
    return rec, arrays


# --------------------------------------------------------------------------------------------------------------------
# Folding into the heads state and composing R1 heads (pure tensor bookkeeping, checked by digest)
# --------------------------------------------------------------------------------------------------------------------
def check_only_changed(new: Dict[str, torch.Tensor], base: Dict[str, torch.Tensor], allowed: Sequence[str]) -> dict:
    """Same names, shapes and dtypes; the state digest of every tensor outside `allowed` equal to the base's; the
    parameter count unchanged. Returns digests and the names that actually differ."""
    if set(new) != set(base):
        raise AssertionError(f'heads names differ: {sorted(set(new) ^ set(base))[:5]}')
    bad = [k for k in base if tuple(new[k].shape) != tuple(base[k].shape) or new[k].dtype != base[k].dtype]
    if bad:
        raise AssertionError(f'heads shape / dtype changed for {bad[:5]}')
    allowed = set(allowed)
    rest_new = HA.state_digest({k: v for k, v in new.items() if k not in allowed})
    rest_old = HA.state_digest({k: v for k, v in base.items() if k not in allowed})
    if rest_new != rest_old:
        diff = sorted(k for k in base if k not in allowed and not torch.equal(new[k].cpu(), base[k].cpu()))
        raise AssertionError(f'heads tensors outside {sorted(allowed)} changed: {diff[:5]}')
    n_new, n_old = sum(v.numel() for v in new.values()), sum(v.numel() for v in base.values())
    if n_new != n_old:
        raise AssertionError(f'parameter count {n_new:,} != {n_old:,}')
    changed = sorted(k for k in allowed if not torch.equal(new[k].cpu(), base[k].cpu()))
    return dict(params=int(n_new), rest_sha256=rest_new, heads_sha256=HA.state_digest(new), changed=changed,
                allowed=sorted(allowed))


def fold_state(base: Dict[str, torch.Tensor], info: dict, w, b) -> Tuple[Dict[str, torch.Tensor], dict]:
    """The teacher heads state with scale_head[-1].weight <- w and .bias <- b cast to fp32 (exact fold)."""
    wn, bn = info['weight'], info['bias']
    new = dict(base)
    new[wn] = torch.from_numpy(np.asarray(w, np.float64).astype(np.float32).reshape(tuple(base[wn].shape))).to(
        base[wn].dtype)
    new[bn] = torch.from_numpy(np.asarray([b], np.float64).astype(np.float32).reshape(tuple(base[bn].shape))).to(
        base[bn].dtype)
    rec = check_only_changed(new, base, (wn, bn))
    rec['last_sha256'] = HA.state_digest({wn: new[wn], bn: new[bn]})
    return new, rec


def take_names(names: Sequence[str], take: str) -> List[str]:
    """The heads tensors a composition takes from the re-fit: 'scale' = scale_head.*; 'dense' = everything else
    (encoder.output_projections, neck, points / normal / mask heads)."""
    if take not in TAKES:
        raise ValueError(f'--take {take!r}: one of {TAKES}')
    sc = [n for n in names if n.startswith('scale_head.')]
    if not sc or len(sc) == len(names):
        raise ValueError('heads state without a scale head or with nothing else')
    return sc if take == 'scale' else [n for n in names if not n.startswith('scale_head.')]


def compose_state(teacher_state: Dict[str, torch.Tensor], refit_state: Dict[str, torch.Tensor], take: str
                  ) -> Tuple[Dict[str, torch.Tensor], dict]:
    if set(refit_state) != set(teacher_state):
        raise ValueError(f're-fit heads names differ from the teacher\'s ({len(set(refit_state) ^ set(teacher_state))} '
                         'mismatches)')
    names = list(teacher_state)
    src = set(take_names(names, take))
    new = {k: (refit_state[k] if k in src else teacher_state[k]) for k in names}
    rec = check_only_changed(new, teacher_state, src)
    got = HA.state_digest({k: new[k] for k in src})
    want = HA.state_digest({k: refit_state[k] for k in src})
    if got != want:
        raise AssertionError(f'composed {take}: the re-fit tensors are not the checkpoint\'s')
    rec.update(take=take, from_refit=sorted(src), from_refit_sha256=got,
               from_teacher_sha256=rec['rest_sha256'], n_from_refit=int(sum(new[k].numel() for k in src)))
    return new, rec


# --------------------------------------------------------------------------------------------------------------------
# Row comparisons on per_image.csv
# --------------------------------------------------------------------------------------------------------------------
def row_table(row_dir: Path) -> Tuple[List[str], Dict[Tuple[str, str], dict]]:
    p = Path(row_dir) / 'per_image.csv'
    with p.open() as fh:
        r = csv.DictReader(fh)
        rows = list(r)
        return list(r.fieldnames or []), {(x['id'], x['mode']): x for x in rows}


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def compare_rows(a: Path, b: Path) -> dict:
    """Every scored column (per_image.csv minus VOLATILE) of two rows, by (frame, mode): identical iff the same keys and
    the same text in every scored cell. Records the mismatching columns and their max |diff|."""
    fa, ra = row_table(a)
    fb, rb = row_table(b)
    cols = [c for c in fa if c not in VOLATILE]
    mism: Dict[str, int] = {}
    mx: Dict[str, float] = {}
    for key in sorted(set(ra) & set(rb)):
        for c in cols:
            va, vb = ra[key].get(c), rb[key].get(c)
            if va == vb:
                continue
            mism[c] = mism.get(c, 0) + 1
            x, y = _f(va), _f(vb)
            d = abs(x - y) if math.isfinite(x) and math.isfinite(y) else float('inf')
            mx[c] = max(mx.get(c, 0.0), d)
    same_cols = set(cols) == {c for c in fb if c not in VOLATILE}
    keys_equal = set(ra) == set(rb)
    return dict(a=str(a), b=str(b), identical=bool(keys_equal and same_cols and not mism), keys_equal=keys_equal,
                columns_equal=same_cols, n_a=len(ra), n_b=len(rb), mismatched_columns=mism, max_abs_diff=mx)


def raw_gate(a: Path, b: Path, tol: float = PIPELINE_RAW_TOL) -> dict:
    """P1: max |raw_absrel(a) - raw_absrel(b)| over every (frame, mode) both rows hold; statuses must agree."""
    _, ra = row_table(a)
    _, rb = row_table(b)
    mx, n, bad = 0.0, 0, []
    for key in sorted(set(ra) | set(rb)):
        if key not in ra or key not in rb or ra[key]['status'] != rb[key]['status']:
            bad.append(list(key))
            continue
        if ra[key]['status'] != 'ok':
            continue
        x, y = _f(ra[key]['raw_absrel']), _f(rb[key]['raw_absrel'])
        d = abs(x - y) if math.isfinite(x) and math.isfinite(y) else float('inf')
        mx = max(mx, d)
        n += 1
    return dict(a=str(a), b=str(b), max_abs_raw_absrel=mx, n=n, status_mismatch=bad[:10], n_status_mismatch=len(bad),
                tol=tol, passed=bool(not bad and n > 0 and mx <= tol))


def oracle_gate(a: Path, b: Path, tol: float = ORACLE_REL_TOL, mode: str = 'U') -> dict:
    """P2: max |oracle_absrel(a) - oracle_absrel(b)| / |oracle_absrel(b)| over the frames ok in both, mode U; the
    frames ok must be the same."""
    _, ra = row_table(a)
    _, rb = row_table(b)
    ka = {k for k, r in ra.items() if k[1] == mode and r['status'] == 'ok'}
    kb = {k for k, r in rb.items() if k[1] == mode and r['status'] == 'ok'}
    mx, n = 0.0, 0
    for key in sorted(ka & kb):
        x, y = _f(ra[key]['oracle_absrel']), _f(rb[key]['oracle_absrel'])
        d = abs(x - y) / abs(y) if math.isfinite(x) and math.isfinite(y) and y != 0 else float('inf')
        mx = max(mx, d)
        n += 1
    return dict(a=str(a), b=str(b), mode=mode, max_rel_oracle_absrel=mx, n=n, n_only_a=len(ka - kb),
                n_only_b=len(kb - ka), tol=tol, passed=bool(ka == kb and n > 0 and mx <= tol))


def ref_backbone_sha(row_dir: Path) -> Optional[str]:
    """The backbone sha256 a reference row records: harness eval rows (harness_row.json identity.backbone_sha256) or
    read_backbone / read_model rows (identity.json student_sha256); None if neither is recorded."""
    d = Path(row_dir)
    if (d / 'harness_row.json').is_file():
        return ((json.loads((d / 'harness_row.json').read_text()).get('identity') or {}).get('backbone_sha256'))
    if (d / 'identity.json').is_file():
        return json.loads((d / 'identity.json').read_text()).get('student_sha256')
    return None


def identity_vs_reference(ident: dict, row_dir: Path) -> dict:
    """A HYB subject's harness eval identity (build_hyb's harness_identity) against the reference row's recorded one
    (harness_row.json identity), field by field over HYB_REF_KEYS present in either (JSON-normalised values)."""
    p = Path(row_dir) / 'harness_row.json'
    ref = (json.loads(p.read_text()).get('identity') or {}) if p.is_file() else None
    if ref is None:
        return dict(available=False, note='the reference row has no harness_row.json')
    mine = _jsonable(ident.get('harness_identity') or {})
    ref = _jsonable(ref)
    fields = {}
    for k in HYB_REF_KEYS:
        if k in mine or k in ref:
            fields[k] = dict(subject=mine.get(k), reference=ref.get(k), equal=mine.get(k) == ref.get(k))
    return dict(available=True, all_equal=all(v['equal'] for v in fields.values()),
                mismatched=sorted(k for k, v in fields.items() if not v['equal']), fields=fields,
                teacher=dict(subject=mine.get('teacher'), reference=ref.get('teacher')))


def log_scales(row_dir: Path, mode: str = 'U') -> Dict[str, float]:
    _, rows = row_table(row_dir)
    return {k[0]: _f(r['log_metric_scale']) for k, r in rows.items() if k[1] == mode}


# --------------------------------------------------------------------------------------------------------------------
# Small caches and records
# --------------------------------------------------------------------------------------------------------------------
def save_npz(path: Path, arrays: Dict[str, np.ndarray]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part.npz')
    np.savez(tmp, **arrays)
    with open(tmp, 'rb') as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return H.sha256_file(path)


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


class FeatureStore:
    """features/<name>.npz (phi (n, V, h) float32, ell (n, V) float32, ids) + <name>.json {format, identity, sha256,
    complete}. Reuse needs the same identity and the recorded sha256 (refused otherwise)."""

    def __init__(self, root: Path, name: str, identity: dict):
        self.npz, self.meta_path = Path(root) / f'{name}.npz', Path(root) / f'{name}.json'
        self.identity = _jsonable(identity)

    def load(self) -> Optional[Dict[str, np.ndarray]]:
        if not self.meta_path.is_file():
            if self.npz.exists():
                raise Refused(f'{self.npz} exists without its record {self.meta_path.name}')
            return None
        meta = json.loads(self.meta_path.read_text())
        if meta.get('format') != FEATURE_FORMAT or meta.get('identity') != self.identity:
            diff = sorted(k for k in set(meta.get('identity') or {}) | set(self.identity)
                          if (meta.get('identity') or {}).get(k) != self.identity.get(k))
            raise Refused(f'{self.meta_path}: features of another identity (differs in {diff}); refusing to reuse them')
        if not meta.get('complete') or self.npz.is_symlink() or not self.npz.is_file() or \
                H.sha256_file(self.npz) != meta.get('sha256'):
            raise Refused(f'{self.npz}: features missing or changed (sha256 {str(meta.get("sha256"))[:12]} recorded)')
        return load_npz(self.npz)

    def save(self, arrays: Dict[str, np.ndarray], extra: dict) -> dict:
        sha = save_npz(self.npz, arrays)
        meta = dict(format=FEATURE_FORMAT, identity=self.identity, identity_sha256=_sha_json(self.identity), sha256=sha,
                    bytes=self.npz.stat().st_size, complete=True, time=_now(), **_jsonable(extra))
        P.atomic_json(self.meta_path, meta)
        return meta


class Run(P.Run):
    """p1.Run with this module's name in command.txt (as headfit.Run)."""

    def __init__(self, out: Path, argv: Sequence[str], config: dict, resume: bool = False):
        super().__init__(out, argv, config, resume)
        path = out / 'command.txt'
        text = path.read_text().rstrip('\n')
        head, sep, last = text.rpartition('\n')
        last = re.sub(r'(-m )research_reset\.vodepth\.p1(?=\s|$)', r'\1research_reset.vodepth.scalefit', last, count=1)
        path.write_text(head + sep + last + '\n')


def parse_refs(items: Optional[Sequence[str]]) -> Dict[str, str]:
    out = {}
    for it in items or []:
        tag, eq, d = str(it).partition('=')
        if not eq or not tag or not d:
            raise ValueError(f'--ref {it!r}: TAG=<row dir>')
        if tag in out:
            raise ValueError(f'--ref {tag}: given twice')
        if not (Path(d) / 'per_image.csv').is_file():
            raise ValueError(f'--ref {it!r}: no per_image.csv in {d}')
        out[tag] = d
    return out


def core_config(args) -> dict:
    """Every knob of a run (config.json; --resume refuses any difference outside RESUME_FREE)."""
    cfg = {k: v for k, v in vars(args).items() if k not in ('cmd',)}
    cfg['subject'] = list(args.subject or [])
    cfg['ref'] = sorted(args.ref or [])
    cfg.update(experiment=EXPERIMENT, version=VERSION, registration=REGISTRATION, rng_tag=RNG_TAG,
               pipeline_raw_tol=PIPELINE_RAW_TOL, oracle_rel_tol=ORACLE_REL_TOL, phi_tol=PHI_TOL,
               falsifier_ratio=FALSIFIER_RATIO, augmentation=aug_record(H.AugConfig()), precision='fit float64 CPU; '
               'features fp32 on the device; fold cast to fp32', manifest_sha256=T.sha256_file(Path(args.manifest)),
               code=HA.code_identity())
    return _jsonable(cfg)


def deviations_of(args) -> List[str]:
    out = []
    if int(args.views) != REGISTERED['views']:
        out.append(f'--views {args.views} (registered {REGISTERED["views"]})')
    if parse_lambda_exps(args.lambda_exps) != REGISTERED['lambda_exps']:
        out.append(f'--lambda-exps {args.lambda_exps} (registered {",".join(map(str, REGISTERED["lambda_exps"]))})')
    if float(args.g28_ratio) != REGISTERED['g28_ratio']:
        out.append(f'--g28-ratio {args.g28_ratio} (registered {REGISTERED["g28_ratio"]})')
    for k in ('seed', 'tokens'):
        if int(getattr(args, k)) != REGISTERED[k]:
            out.append(f'--{k} {getattr(args, k)} (registered {REGISTERED[k]})')
    return out


# --------------------------------------------------------------------------------------------------------------------
# Shared machinery of run / compose
# --------------------------------------------------------------------------------------------------------------------
class _Base:
    experiment = EXPERIMENT

    def __init__(self, args, run: Run, config: dict):
        self.a, self.run = args, run
        self.out = Path(args.exp_dir)
        self.name = self.out.name
        self.device = backend.select_device(args.device)       # raises if MPS is unavailable: never a fallback
        self.dev_str = self.device.type
        self.reads_dir = self.out / 'reads'
        self.subj_dir = self.out / 'subjects'
        self.config = config
        self.config_sha = _sha_json({k: v for k, v in config.items() if k not in RESUME_FREE})
        self.limits = H.GuardLimits(
            abort_driver_bytes=None if args.abort_gb is None or args.abort_gb < 0 else args.abort_gb * 1e9,
            abort_before_update=1,
            max_mem_bytes=None if args.max_mem_gb is None or args.max_mem_gb < 0 else args.max_mem_gb * 1e9,
            min_free_pct=None if args.min_free_pct < 0 else args.min_free_pct,
            max_swap_growth_mib=None if args.max_swap_growth_mib < 0 else args.max_swap_growth_mib,
            swap0_mib=P.mac_memory()[0])
        self.teacher = None
        self.memory: List[dict] = []
        self.timings: Dict[str, float] = {}

    def log(self, msg: str) -> None:
        self.run.log(msg)

    def row_opts(self) -> dict:
        return dict(dump_root=str(Path(TE.DUMP_ROOT) / 'scalefit' / self.name))

    def guard(self, where: str) -> dict:
        rd = H.memory_reading(self.device)
        self.memory.append(dict(where=where, time=_now(), mps_driver_bytes=rd.get('mps_driver_allocated_bytes'),
                                rss_max_bytes=rd.get('process_max_rss_bytes'),
                                phys_footprint_bytes=rd.get('phys_footprint_bytes')))
        dec = H.guard_decision(rd, self.limits, 1)
        if dec is not None:
            raise Stop(dec[0], f'{where}: {dec[1]}')
        return rd

    def memory_peaks(self) -> dict:
        def mx(k):
            v = [m[k] for m in self.memory if m.get(k) is not None]
            return max(v) if v else None
        return dict(mps_driver_bytes=mx('mps_driver_bytes'), rss_max_bytes=mx('rss_max_bytes'),
                    phys_footprint_bytes=mx('phys_footprint_bytes'), readings=len(self.memory))

    def disk_check(self, extra: int, where: Path) -> None:
        """The campaign disk cap (assets.footprint over the campaign scratch) when `where` lies inside it, and
        --min-disk-free-gb on its volume, before writing about `extra` bytes."""
        if extra <= 0:
            return
        from research_reset.vodepth import assets as A
        if Path(os.path.realpath(where)).is_relative_to(Path(os.path.realpath(A.SCRATCH))):
            try:
                A.footprint(A.SCRATCH, A.DISK_CAP, extra=int(extra), min_free=A.MIN_FREE)
            except A.CapExceeded as e:
                raise Stop('stopped', f'disk cap: {e}')
        p = Path(where)
        while not p.exists() and p != p.parent:
            p = p.parent
        if shutil.disk_usage(p).free - extra < float(self.a.min_disk_free_gb) * 1e9:
            raise Stop('stopped', f'disk: keep >= {self.a.min_disk_free_gb} GB free')

    def load_teacher(self) -> None:
        self.teacher = HA.load_teacher(self.a.device)
        m = self.teacher.m
        self.sh = scale_head_info(m)
        self.t_state = HF.Heads(m, copy_modules=False).state()
        self.t_heads_sha = HA.state_digest(self.t_state)
        rec = self.teacher.harness_record
        self.teacher_id = dict(identity=rec.get('identity'), backbone_sha256=rec.get('backbone_sha256'),
                               heads_sha256=self.t_heads_sha, scale_head=dict(
                                   modules=self.sh['modules'], h=self.sh['h'], weight=self.sh['weight'],
                                   bias=self.sh['bias'], w0_sha256=_arr_sha(self.sh['w0']), b0=self.sh['b0']))

    def controls(self) -> None:
        tok = int(self.a.tokens)
        if all(((self.reads_dir / HA.ROW_DIRS[k].format(tokens=tok)) / 'per_image.csv').is_file() and
               any(r['label'] == f'controls:{k}' and r['status'] == 'complete'
                   for r in P.read_csv(self.out / 'reads.csv')) for k in ('vitl', 'vitb')):
            return
        t0 = time.time()
        self.disk_check(2 * DUMP_BYTES_EST, Path(self.row_opts()['dump_root']))
        res = HA.controls(self.teacher, self.reads_dir, str(self.a.manifest), self.dev_str, tokens=tok,
                          **self.row_opts())
        for k in sorted(res):
            r = dict(res[k] or {})
            self.run.sink('reads.csv', READ_FIELDS).write(dict(
                time=_now(), subject='controls', arm='', label=f'controls:{k}', row_dir=r.get('row_dir'),
                n_ok=r.get('n_ok'), seconds=r.get('seconds'), status=r.get('status'), heads_sha256='',
                error=r.get('error') or r.get('detail')))
            if r.get('status') != 'complete':
                raise RuntimeError(f'control {k}: {r.get("status")}')
        self.log(f'controls vitl / vitb ({time.time() - t0:.0f}s)')

    def l_row(self) -> Path:
        return self.reads_dir / HA.ROW_DIRS['vitl'].format(tokens=int(self.a.tokens))

    def read(self, tag: str, arm: str, label: str, sbb: nn.Module, ident: dict, heads_state: Dict[str, torch.Tensor],
             identity: dict) -> dict:
        """harness.read_model of one row (the scored trunk must be the subject's recorded one); reads.csv."""
        hsha = HA.state_digest(heads_state)
        identity = dict(identity, heads_sha256=hsha, teacher_heads_sha256=self.t_heads_sha,
                        heads_are_teacher=hsha == self.t_heads_sha, config_sha256=self.config_sha,
                        code=HA.code_identity())
        self.disk_check(DUMP_BYTES_EST, Path(self.row_opts()['dump_root']))
        t0 = time.time()
        row = dict(time=_now(), subject=tag, arm=arm, label=label, heads_sha256=hsha)
        try:
            res = dict(HA.read_model(sbb, teacher=self.teacher, label=label, out_dir=self.reads_dir,
                                     manifest=str(self.a.manifest), device=self.dev_str, tokens=int(self.a.tokens),
                                     identity=identity, heads_state=heads_state, **self.row_opts()) or {})
        except KeyboardInterrupt as e:
            self.run.sink('reads.csv', READ_FIELDS).write(dict(row, status='interrupted', seconds=time.time() - t0,
                                                               error=f'{type(e).__name__}: {e}'))
            raise
        except P.GuardError as e:
            self.run.sink('reads.csv', READ_FIELDS).write(dict(row, status='stopped', seconds=time.time() - t0,
                                                               error=f'{type(e).__name__}: {e}'))
            raise Stop('stopped', f'read {label}: {e}') from e
        except Exception as e:  # noqa: BLE001
            self.run.sink('reads.csv', READ_FIELDS).write(dict(row, status='failed', seconds=time.time() - t0,
                                                               error=f'{type(e).__name__}: {e}'))
            raise
        row.update(row_dir=res.get('row_dir'), n_ok=res.get('n_ok'), seconds=time.time() - t0,
                   status=res.get('status'), error=res.get('error') or res.get('detail'))
        drift = None
        if res.get('status') == 'complete' and res.get('student_sha256') != ident.get('backbone_sha256'):
            drift = (f'read {label}: the read backbone sha256 {str(res.get("student_sha256"))[:12]} != the subject\'s '
                     f'recorded {str(ident.get("backbone_sha256"))[:12]}')
            row.update(status='failed', error=drift)
        self.run.sink('reads.csv', READ_FIELDS).write(row)
        self.log(f'read {label}: {row.get("status")} (n_ok {res.get("n_ok")}, {time.time() - t0:.0f}s'
                 f'{", skipped: complete" if res.get("skipped") else ""})')
        if drift is not None:
            raise AssertionError(drift)
        if res.get('status') != 'complete':
            raise RuntimeError(f'read {label}: status {res.get("status")} ({row.get("error")}); --resume repeats it')
        self.guard(f'read {label}')
        P.free(self.device)
        return res

    def check_subject(self, tag: str, ident: dict) -> None:
        path = self.subj_dir / tag / 'subject.json'
        stable = _jsonable(ident)
        if path.is_file():
            old = json.loads(path.read_text())
            if old.get('identity') != stable:
                diff = sorted(k for k in set(old.get('identity') or {}) | set(stable)
                              if (old.get('identity') or {}).get(k) != stable.get(k))
                raise Refused(f'subject {tag}: identity differs from the recorded one in {diff}')
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        P.atomic_json(path, dict(tag=tag, identity=stable, identity_sha256=_sha_json(stable), time=_now()))

    def recorded_identity(self, tag: str) -> Optional[dict]:
        p = self.subj_dir / tag / 'subject.json'
        return json.loads(p.read_text()).get('identity') if p.is_file() else None


# --------------------------------------------------------------------------------------------------------------------
# run (VOD-E028)
# --------------------------------------------------------------------------------------------------------------------
class ScaleFit(_Base):
    experiment = EXPERIMENT

    def __init__(self, args, run: Run, config: dict):
        super().__init__(args, run, config)
        self.feat_dir = self.out / 'features'
        self.refs = parse_refs(args.ref)
        self.exps = parse_lambda_exps(args.lambda_exps)
        self.views = int(args.views)
        self.aug = H.AugConfig()
        self.result: dict = dict(experiment=EXPERIMENT, registration=REGISTRATION, version=VERSION, subjects={},
                                 deviations=deviations_of(args), stops=[], pipeline={}, phase=None)

    # -- setup -----------------------------------------------------------------------------------------------------
    def setup(self) -> None:
        a = self.a
        self.frames, self.frame_info = HF.load_train_frames(Path(a.manifest))      # the firewall, before any model
        self.ids = [f.id for f in self.frames]
        self.groups = [f'{f.dataset}/{f.group}' for f in self.frames]
        n_g = len(set(self.groups))
        if len(self.frames) != REGISTERED['n_train']:
            self.result['deviations'].append(f'{len(self.frames)} train frames (registered {REGISTERED["n_train"]})')
        if n_g != REGISTERED['n_groups']:
            self.result['deviations'].append(f'{n_g} train groups (registered {REGISTERED["n_groups"]})')
        P._write_table(self.out / 'frames.csv', [dict(frame_index=i, id=f.id, dataset=f.dataset, group=f.group,
                                                      bucket=f.bucket, role=f.role, path=str(f.path))
                                                 for i, f in enumerate(self.frames)])
        self.log(f'train frames {len(self.frames)} in {n_g} groups {self.frame_info["by_family"]} (firewall passed; '
                 f'{self.frame_info["dev_groups"]} dev_select groups)')
        self.load_teacher()
        self.result.update(train_frames=self.frame_info, teacher=self.teacher_id, n_groups=n_g)
        self.specs = [resolve_subject(parse_subject(t), self.teacher, int(a.tokens), Path(a.manifest), self.dev_str)
                      for t in a.subject]
        tags = [s['tag'] for s in self.specs]
        if len(set(tags)) != len(tags):
            raise ValueError(f'subject tags collide: {tags}')
        unknown = sorted(set(self.refs) - set(tags))
        if unknown:
            raise ValueError(f'--ref names tags {unknown} that are not subjects ({tags})')
        missing = [s['tag'] for s in self.specs if s.get('splice') and s['tag'] not in self.refs]
        if missing:
            raise ValueError(f'spliced subjects {missing} need --ref TAG=<harness row>: they are admitted only if their '
                             'frozen read reproduces it bit for bit')
        missing = [s['tag'] for s in self.specs if is_hyb(s) and s['tag'] not in self.refs]
        if missing:         # (check_run_args refuses this before anything is written; kept for the resolved tags)
            raise ValueError(f'HYB subjects {missing} need --ref TAG=<harness eval HYB row>: they are admitted only if '
                             'their frozen read reproduces it bit for bit')
        self.result['subject_tags'] = tags
        if not any(s['kind'] == 'vitl' for s in self.specs):
            self.result['deviations'].append('no vitl subject: the P1 pipeline control (vitl+SPR == L) is not run')
        self.base_deviations = list(self.result['deviations'])     # the run-level deviations every read records
        P.atomic_json(self.out / 'setup.json', dict(frames=self.frame_info, teacher=self.teacher_id, tags=tags,
                                                    groups=sorted(set(self.groups)), config_sha256=self.config_sha))

    # -- features --------------------------------------------------------------------------------------------------
    def feature_identity(self, kind: str, subject: Optional[dict] = None) -> dict:
        return dict(kind=kind, teacher=self.teacher_id, tokens=int(self.a.tokens), frames=self.frame_info['ids_sha256'],
                    views=self.views, seed=int(self.a.seed), augmentation=aug_record(self.aug), max_area=TE.MAX_AREA,
                    code=HA.code_identity(), subject=subject)

    def compute_features(self, bb: nn.Module, what: str) -> Tuple[Dict[str, np.ndarray], List[dict]]:
        """phi / ell of every (train frame, view) through backbone bb (train frames only)."""
        m = self.teacher.m
        n, V, h = len(self.frames), self.views, self.sh['h']
        phi = np.zeros((n, V, h), np.float32)
        ell = np.zeros((n, V), np.float32)
        params: List[dict] = []
        t0 = time.time()
        for i, f in enumerate(self.frames):
            for v, kind, x, prm in view_inputs(f.path, int(self.a.tokens), i, V, int(self.a.seed), self.aug):
                cls = view_cls(m, bb, kind, x, int(self.a.tokens), self.device)
                phi[i, v], ell[i, v] = head_features(m, cls)
                params.append(dict(frame_index=i, id=f.id, view=v, kind=kind, params=prm))
            if (i + 1) % 20 == 0:
                self.log(f'{what} features {i + 1}/{n} ({time.time() - t0:.0f}s)')
                self.guard(f'{what} features')
        self.timings[f'features_{what}_s'] = time.time() - t0
        return dict(phi=phi, ell=ell, ids=np.array(self.ids)), params

    def teacher_features(self) -> Dict[str, np.ndarray]:
        store = FeatureStore(self.feat_dir, 'teacher', self.feature_identity('teacher'))
        got = store.load()
        if got is not None:
            self.log('teacher features reused (sha256 verified)')
            return got
        est = int(len(self.frames) * self.views * (self.sh['h'] + 1) * 4 * 1.1) + 4096
        self.disk_check(est, self.feat_dir)
        arrays, params = self.compute_features(HA.teacher_backbone(self.teacher), 'teacher')
        self.feat_dir.mkdir(parents=True, exist_ok=True)
        P.atomic_json(self.feat_dir / 'views.json', dict(augmentation=aug_record(self.aug), views=params,
                                                         sha256=_sha_json(params)))
        store.save(arrays, dict(views_sha256=_sha_json(params), n=int(arrays['ell'].size)))
        return arrays

    def vitl_spot_check(self, sbb: nn.Module, tf: Dict[str, np.ndarray]) -> dict:
        """vitl's features are the teacher pass's (as headfit's S_L cache); frame 0 views 0-1 through the vitl subject
        backbone must give the same phi and l bit for bit."""
        m = self.teacher.m
        f = self.frames[0]
        out = []
        for v, kind, x, _ in view_inputs(f.path, int(self.a.tokens), 0, min(2, self.views), int(self.a.seed), self.aug):
            phi, ell = head_features(m, view_cls(m, sbb, kind, x, int(self.a.tokens), self.device))
            out.append(dict(view=v, phi_equal=bool(np.array_equal(phi, tf['phi'][0, v])),
                            ell_equal=bool(np.float32(ell) == tf['ell'][0, v]),
                            max_abs_phi=float(np.max(np.abs(phi - tf['phi'][0, v])))))
        return dict(frame=f.id, views=out, equal=all(o['phi_equal'] and o['ell_equal'] for o in out))

    def subject_features(self, s: dict, admit=None) -> Tuple[Optional[Dict[str, np.ndarray]], dict]:
        """Build (unless the cache of the recorded identity is complete), check the identity, cache the features.
        admit(identity) (HYB subjects): the admission check before any feature extraction, on the recorded identity
        (no rebuild) or right after the build; False -> (None, identity), no feature is computed."""
        tag = s['tag']
        rec = self.recorded_identity(tag)
        if rec is not None:
            if admit is not None and not admit(rec):
                return None, rec
            store = FeatureStore(self.feat_dir, tag, self.feature_identity('subject', dict(
                tag=tag, identity_sha256=_sha_json(rec))))
            got = store.load()
            if got is not None:
                self.log(f'{tag}: features reused (sha256 verified; identity as recorded)')
                return got, rec
        t0 = time.time()
        sbb, ident = build_subject(s, self.teacher, int(self.a.tokens), Path(self.a.manifest), self.device,
                                   self.subj_dir / '_heal_build', guard=self.guard)
        self.timings[f'build_{tag}_s'] = time.time() - t0
        self.check_subject(tag, ident)
        self.log(f'subject {tag}: {s["spec"]} backbone {ident["backbone_params"]:,} params, sha256 '
                 f'{ident["backbone_sha256"][:12]} ({time.time() - t0:.0f}s)' +
                 (f'; deviations {ident["deviations"]}' if ident.get('deviations') else ''))
        if admit is not None and not admit(_jsonable(ident)):
            del sbb
            gc.collect()
            P.free(self.device)
            return None, _jsonable(ident)
        store = FeatureStore(self.feat_dir, tag, self.feature_identity('subject', dict(
            tag=tag, identity_sha256=_sha_json(_jsonable(ident)))))
        est = int(len(self.frames) * self.views * (self.sh['h'] + 1) * 4 * 1.1) + 4096
        self.disk_check(est, self.feat_dir)
        arrays, params = self.compute_features(sbb, tag)
        store.save(arrays, dict(views_sha256=_sha_json(params), n=int(arrays['ell'].size)))
        del sbb
        gc.collect()
        P.free(self.device)
        return arrays, _jsonable(ident)

    def hyb_admit(self, s: dict, ident: dict) -> bool:
        """HYB admission, fits phase (Amendment 27 section 3; before any feature extraction or read): the built (or
        recorded) backbone sha256 must equal the one the --ref row records; harness eval's identity fields of the row
        are compared too (recorded: identity_vs_reference). Not admitted -> status 'not_admitted', no feature, fit or
        read of the subject, H28e not run."""
        tag = s['tag']
        ref = Path(self.refs[tag])
        rsha = ref_backbone_sha(ref)
        passed = rsha is not None and rsha == ident.get('backbone_sha256')
        rec = self.result['subjects'].setdefault(tag, {})
        rec['admission'] = dict(stage='fits (before any feature extraction or read)', reference=str(ref),
                                reference_backbone=rsha, subject_backbone=ident.get('backbone_sha256'), passed=passed,
                                identity_vs_reference=identity_vs_reference(ident, ref),
                                rule='built backbone sha256 == the reference row\'s, then (reads) the frozen read == the '
                                     'reference row in every scored column of per_image.csv')
        if passed:
            return True
        reason = ('the reference row records no backbone sha256' if rsha is None else
                  f'reference backbone {rsha[:12]} != built {str(ident.get("backbone_sha256"))[:12]}')
        rec.update(status='not_admitted', stage='fits', reason=reason, reference=str(ref), reads={},
                   checks=dict(reference_backbone=dict(reference=rsha, subject=ident.get('backbone_sha256'),
                                                       passed=False if rsha is not None else None)))
        self.log(f'{tag}: NOT admitted ({reason}); no feature, fit or read of it; H28e is not run')
        return False

    def e003_phi_check(self, tf: Dict[str, np.ndarray]) -> dict:
        """vitl phi check (VERIFY): the teacher's view-0 l on the train frames vs E003 L<tokens>_train's
        log_metric_scale (a model output; no GT is read)."""
        if not self.a.e003:
            return dict(status='not_run', note='no --e003 (VOD-E003_teacher_baselines)')
        p = Path(self.a.e003) / f'L{int(self.a.tokens)}_train'
        if not (p / 'per_image.csv').is_file():
            return dict(status='missing', path=str(p))
        ref = log_scales(p)
        d, missing, exact = [], [], 0
        for i, fid in enumerate(self.ids):
            if fid not in ref or not math.isfinite(ref[fid]):
                missing.append(fid)
                continue
            x = float(tf['ell'][i, 0])
            d.append(abs(x - ref[fid]))
            exact += int(np.float32(ref[fid]) == np.float32(x))
        mx = max(d) if d else float('inf')
        return dict(status='passed' if (d and not missing and mx <= PHI_TOL) else 'failed', path=str(p), n=len(d),
                    n_exact=exact, missing=missing[:10], n_missing=len(missing), max_abs=mx, tol=PHI_TOL)

    # -- phase 1: train only ---------------------------------------------------------------------------------------
    def phase1(self) -> None:
        t0 = time.time()
        feats: Dict[str, Dict[str, np.ndarray]] = {}
        for s in self.specs:    # HYB subjects first: built and admitted (or not) before any feature extraction of the
            if is_hyb(s):       # run (Amendment 27 section 3); only an admitted one has its features computed
                got, _ = self.subject_features(s, admit=lambda ident, s=s: self.hyb_admit(s, ident))
                if got is not None:         # None: not admitted (no feature, fit or read of it)
                    feats[s['tag']] = got
                self.guard(f'{s["tag"]} features')
        tf = self.teacher_features()
        if tf['ell'].shape != (len(self.frames), self.views) or list(tf['ids']) != self.ids:
            raise Refused('teacher features: shape or frame ids differ from this run')
        self.result['pipeline']['phi_train_e003'] = self.e003_phi_check(tf)
        for s in self.specs:
            if is_hyb(s):
                continue
            if s['kind'] == 'vitl' and not s.get('splice'):
                sbb, ident = build_subject(s, self.teacher, int(self.a.tokens), Path(self.a.manifest), self.device,
                                           self.subj_dir / '_heal_build')
                self.check_subject(s['tag'], ident)
                spot = self.vitl_spot_check(sbb, tf)
                self.result['pipeline']['vitl_features_spot_check'] = spot
                if not spot['equal']:
                    self.log(f'WARNING: vitl subject features differ from the teacher pass: {spot}')
                del sbb
                feats[s['tag']] = dict(tf, source=np.array('teacher pass'))
            else:
                feats[s['tag']], _ = self.subject_features(s)
            self.guard(f'{s["tag"]} features')
        gates = {}
        for s in self.specs:
            tag = s['tag']
            if tag not in feats:            # HYB not admitted (fits phase): recorded in gates.json, nothing fitted
                r = self.result['subjects'][tag]
                gates[tag] = dict(subject=tag, status='not_admitted', reason=r.get('reason'), passed=None, applies=True)
                continue
            f = feats[tag]
            rec, arrays = fit_subject(f['phi'], tf['ell'], f['ell'], self.groups, self.sh['w0'], self.sh['b0'],
                                      self.exps, float(self.a.g28_ratio))
            rec.update(subject=tag, ids_sha256=self.frame_info['ids_sha256'], groups=sorted(set(self.groups)),
                       train_only=True, features='teacher pass' if 'source' in f else f'features/{tag}.npz',
                       pipeline_control=s['kind'] == 'vitl')
            rec['g28']['applies'] = s['kind'] != 'vitl'
            d = self.subj_dir / tag
            fj = d / 'fit.json'
            if fj.is_file():
                old = json.loads(fj.read_text())
                if old.get('fit_sha256') != rec['fit_sha256']:
                    raise Refused(f'{fj}: the recomputed fit differs from the recorded one '
                                  f'({str(old.get("fit_sha256"))[:12]}'
                                  f' != {rec["fit_sha256"][:12]})')
                # review fix: fit.npz (what phase 2 folds) must hold exactly the recomputed arrays (fit.json's
                # fit_sha256 does not cover the file; phase 2 checked only w32)
                fz = d / 'fit.npz'
                got = load_npz(fz) if fz.is_file() and not fz.is_symlink() else {}
                if set(got) != set(arrays) or any(_arr_sha(got[k]) != _arr_sha(v) for k, v in arrays.items()):
                    raise Refused(f'{fz}: missing or differs from the recomputed fit (fit.json unchanged)')
            else:
                d.mkdir(parents=True, exist_ok=True)
                rec['fit_npz_sha256'] = save_npz(d / 'fit.npz', arrays)
                rows = [dict(arm='SPR', k=c['k'], cv_rms=c['cv_rms'], cv_rms_lp=c['cv_rms_lp'],
                             chosen=int(c['k'] == rec['chosen']['k']), **{'lambda': c['lambda']}) for c in rec['cv']]
                rows.append(dict(arm='SPRb', k='', cv_rms=rec['cv_sprb_rms'], cv_rms_lp=rec['cv_sprb_rms_lp'], chosen='',
                                 **{'lambda': ''}))
                _write_rows(d / 'cv.csv', rows, CV_FIELDS)
                _write_rows(d / 'cv_by_group.csv', rec['by_group'], GROUP_FIELDS)
                P.atomic_json(fj, dict(rec, time=_now()))
            g = dict(rec['g28'], subject=tag, chosen_k=rec['chosen']['k'], fit_sha256=rec['fit_sha256'],
                     fold_shift=rec['fold_shift'])
            if s['kind'] == 'vitl':     # P1 forecast (train only): the fold's held-out l shift vs the 1e-6 raw tolerance
                g['p1_forecast'] = dict(max_abs_dl_cv=rec['fold_shift']['max_abs_cv'], tol_raw=PIPELINE_RAW_TOL,
                                        at_risk=bool(rec['fold_shift']['max_abs_cv'] > 0.25 * PIPELINE_RAW_TOL),
                                        note='|d raw_absrel| ~ |dl| (1 + AbsRel); n/h = '
                                             f'{rec["fold_shift"]["n_over_h"]:.2f} (n views / h)')
                if g['p1_forecast']['at_risk']:
                    self.log(f'WARNING vitl: the fold moves l by up to {rec["fold_shift"]["max_abs_cv"]:.3g} on held-out '
                             'train views; P1 (vitl+SPR == L within 1e-6 raw) may fail on fp32 rounding alone')
            gates[tag] = g
            self.result['subjects'].setdefault(tag, {}).update(
                fit=dict(chosen=rec['chosen'], cv_sprb_rms=rec['cv_sprb_rms'], g28=rec['g28'],
                         in_sample=rec['in_sample'], w_sha256=rec['w_sha256'], b32=rec['b32'],
                         sprb_b32=rec['sprb_b32'], fit_sha256=rec['fit_sha256']))
            self.log(f'{tag}: lambda 10^{rec["chosen"]["k"]} x base, CV rms SPR {100 * rec["g28"]["cv_rms_spr"]:.3f} lp vs '
                     f'SPRb {100 * rec["cv_sprb_rms"]:.3f} lp (ratio {rec["g28"]["ratio"]}); G28 '
                     f'{"passed" if rec["g28"]["passed"] else "FAILED"}' +
                     ('' if rec['g28']['applies'] else ' (vitl pipeline control: not applied)'))
        gp = self.out / 'gates.json'
        body = dict(rule=f'G28: CV rms(SPR) <= {float(self.a.g28_ratio):g} x CV rms(SPRb); train only, before any dev '
                         'read', subjects=gates, config_sha256=self.config_sha)
        if gp.is_file():
            old = json.loads(gp.read_text())
            if {k: v for k, v in old.items() if k != 'time'} != _jsonable(body):
                raise Refused(f'{gp}: the G28 decisions differ from the recorded ones')
        else:
            P.atomic_json(gp, dict(body, time=_now()))
        self.result['g28'] = gates
        self.timings['phase1_s'] = time.time() - t0

    # -- phase 2: dev reads ----------------------------------------------------------------------------------------
    def label(self, tag: str, arm: str) -> str:
        return f'{self.name}-{tag}{ARM_SUFFIX[arm]}'

    def phi_dev_check(self, sbb: nn.Module, frozen_row: Path) -> dict:
        """l_S on view 0 of dev_select frames (RGB only, no label) vs the frozen read's log_metric_scale."""
        n = int(self.a.phi_dev_frames)
        if n <= 0:
            return dict(status='not_run')
        dev = sorted(P.load_frames(Path(self.a.manifest), None, None, ['dev_select'], None, P.SALT, None, []),
                     key=lambda f: f.id)[:n]
        ref = log_scales(frozen_row)
        m = self.teacher.m
        d, exact, missing = [], 0, []
        for f in dev:
            if f.id not in ref or not math.isfinite(ref[f.id]):
                missing.append(f.id)
                continue
            _, ell = head_features(m, view_cls(m, sbb, 'harness', HA.rgb_input(f.path, TE.MAX_AREA),
                                               int(self.a.tokens), self.device))
            d.append(abs(ell - ref[f.id]))
            exact += int(np.float32(ell) == np.float32(ref[f.id]))
        mx = max(d) if d else float('inf')
        return dict(status='passed' if d and mx <= PHI_TOL else 'failed', n=len(d), n_exact=exact, max_abs=mx,
                    tol=PHI_TOL, missing=missing)

    def read_identity(self, s: dict, ident: dict, arm: str, fit: Optional[dict], fold: Optional[dict]) -> dict:
        return dict(experiment=EXPERIMENT, exp=self.name, subject=s['tag'], subject_kind=s['kind'],
                    subject_spec=s['spec'], subject_identity=ident, subject_identity_sha256=_sha_json(ident), arm=arm,
                    fit=None if fit is None else dict(fit_sha256=fit['fit_sha256'], chosen=fit['chosen'],
                                                      w_sha256=fit['w_sha256'], b32=fit['b32'],
                                                      sprb_b32=fit['sprb_b32'], g28=fit['g28']),
                    fold=fold, views=self.views, seed=int(self.a.seed),
                    deviations=list(self.base_deviations) + list(ident.get('deviations') or []))

    def phase2(self) -> None:
        t0 = time.time()
        self.controls()
        for s in self.specs:
            tag = s['tag']
            rec = self.result['subjects'].setdefault(tag, {})
            if is_hyb(s) and rec.get('status') == 'not_admitted':     # HYB: not admitted in the fits phase
                self.log(f'{tag}: not admitted (fits phase: {rec.get("reason")}); no row read')
                self.write_state()
                continue
            fit = json.loads((self.subj_dir / tag / 'fit.json').read_text())
            arr = load_npz(self.subj_dir / tag / 'fit.npz')
            if _arr_sha(arr['w32']) != fit['w_sha256']:
                raise Refused(f'{tag}: fit.npz differs from fit.json')
            ref = self.refs.get(tag) or (str(self.l_row()) if s['kind'] == 'vitl' else None)
            rec.update(reference=ref, reads={}, checks={})
            # the reference row must name this backbone (recorded for every subject with a reference; a spliced
            # subject whose reference names another backbone is not admitted and nothing of it is read)
            want_sha = self.recorded_identity(tag)['backbone_sha256']
            rsha = ref_backbone_sha(Path(ref)) if ref is not None else None
            if ref is not None:
                rec['checks']['reference_backbone'] = dict(reference=rsha, subject=want_sha,
                                                           passed=None if rsha is None else rsha == want_sha)
            if needs_admission(s) and ((rsha is not None and rsha != want_sha) or (is_hyb(s) and rsha is None)):
                rec.update(status='not_admitted', reason=f'reference backbone {rsha[:12]} != {want_sha[:12]}' if
                           rsha is not None else 'the reference row records no backbone sha256')
                self.log(f'{tag}: NOT admitted (reference row backbone differs); no row read')
                self.write_state()
                continue
            tb = time.time()
            sbb, ident = build_subject(s, self.teacher, int(self.a.tokens), Path(self.a.manifest), self.device,
                                       self.subj_dir / '_heal_build', guard=self.guard)
            self.timings[f'rebuild_{tag}_s'] = time.time() - tb
            self.check_subject(tag, ident)
            ident = _jsonable(ident)
            # frozen row (the teacher's own heads)
            lab = self.label(tag, 'frozen')
            res = self.read(tag, 'frozen', lab, sbb, ident, self.t_state, self.read_identity(s, ident, 'frozen', None,
                                                                                           None))
            frozen = Path(res['row_dir'])
            rec['reads']['frozen'] = dict(label=lab, row_dir=str(frozen), status='read')
            rec['checks']['phi_dev'] = self.phi_dev_check(sbb, frozen)
            if ref is not None:
                cmp_ = compare_rows(frozen, Path(ref))
                rec['checks']['frozen_vs_reference'] = cmp_
            else:
                rec['checks']['frozen_vs_reference'] = dict(identical=None, note='no --ref for this subject')
                self.result['deviations'].append(f'{tag}: frozen row not checked against a reference (no --ref)')
            ok_ref = rec['checks']['frozen_vs_reference'].get('identical')
            if is_hyb(s):
                rec.setdefault('admission', {})['frozen_vs_reference_identical'] = ok_ref
            if needs_admission(s) and not ok_ref:
                rec.update(status='not_admitted', reason='the frozen read does not reproduce the reference row bit for '
                                                          'bit')
                self.log(f'{tag}: NOT admitted (frozen read != reference row); +SPR / +SPRb not read')
                del sbb
                P.free(self.device)
                self.write_state()
                continue
            descriptive = []
            if ok_ref is False:
                descriptive.append('frozen row != reference row')
            if (rec['checks'].get('reference_backbone') or {}).get('passed') is False:
                descriptive.append('reference row backbone sha256 != subject backbone sha256')
            if rec['checks']['phi_dev'].get('status') == 'failed':
                descriptive.append('phi dev check failed')
            # +SPR (gated) and +SPRb
            for arm in ('SPR', 'SPRb'):
                lab = self.label(tag, arm)
                if arm == 'SPR' and fit['g28']['applies'] and not fit['g28']['passed']:
                    rec['reads'][arm] = dict(label=lab, status='not_read', reason='G28 failed (train gate)')
                    self.log(f'{tag}: +SPR not read (G28 failed)')
                    continue
                w = arr['w64'] if arm == 'SPR' else arr['w0']
                b = float(arr['b64'][0]) if arm == 'SPR' else float(arr['sprb_b64'][0])
                hs, fold = fold_state(self.t_state, self.sh, w, b)
                if arm == 'SPRb' and fold['changed'] not in ([self.sh['bias']], []):
                    raise AssertionError(f'{tag}: SPRb changed {fold["changed"]} (only the bias may change)')
                if arm == 'SPR' and _arr_sha(hs[self.sh['weight']].numpy().reshape(-1)) != fit['w_sha256']:
                    raise AssertionError(f'{tag}: the folded weight is not the fitted fp32 weight')
                res = self.read(tag, arm, lab, sbb, ident, hs, self.read_identity(s, ident, arm, fit, fold))
                row = Path(res['row_dir'])
                og = oracle_gate(row, frozen)
                rec['reads'][arm] = dict(label=lab, row_dir=str(row), status='read', fold=fold)
                rec['checks'][f'oracle_{arm}'] = og
                if not og['passed']:
                    self.log(f'WARNING {tag}+{arm}: U oracle differs from the frozen row (max rel '
                             f'{og["max_rel_oracle_absrel"]:.3g}): E028 VOID (P2)')
            if s['kind'] == 'vitl' and rec['reads'].get('SPR', {}).get('status') == 'read':
                p1g = raw_gate(Path(rec['reads']['SPR']['row_dir']), self.l_row())
                rec['checks']['vitl_spr_vs_L'] = p1g
                self.result['pipeline']['vitl_spr_equals_L'] = p1g
                if not p1g['passed']:
                    self.log(f'WARNING vitl+SPR != L (max |diff raw| {p1g["max_abs_raw_absrel"]:.3g}): E028 VOID (P1)')
            rec.update(status='descriptive' if descriptive else 'read', descriptive_reasons=descriptive)
            del sbb
            gc.collect()
            P.free(self.device)
            self.write_state()
        self.timings['phase2_s'] = time.time() - t0

    def verdict_pipeline(self) -> dict:
        pl = self.result['pipeline']
        reasons = []
        p1g = pl.get('vitl_spr_equals_L')
        if p1g is not None and not p1g['passed']:
            reasons.append('P1: vitl+SPR != L')
        for tag, rec in self.result['subjects'].items():
            for arm in ('SPR', 'SPRb'):
                og = (rec.get('checks') or {}).get(f'oracle_{arm}')
                if og is not None and not og['passed']:
                    reasons.append(f'P2: {tag}+{arm} U oracle != frozen')
        if (pl.get('phi_train_e003') or {}).get('status') == 'failed':
            reasons.append('phi check: vitl view-0 l != E003 L_train log_metric_scale')
        if (pl.get('phi_train_e003') or {}).get('status') in ('not_run', 'missing'):
            self.result['deviations'].append('vitl phi check against E003 L_train not run')
        if p1g is None and self.result.get('phase') == 'reads':
            self.result['deviations'].append('P1 (vitl+SPR == L) not checked')
        return dict(void=bool(reasons), reasons=reasons)

    def write_state(self) -> None:
        P.atomic_json(self.out / 'state.json', dict(time=_now(), result=_jsonable(self.result)))

    def execute(self) -> dict:
        self.setup()
        self.phase1()
        self.result['phase'] = 'fits'
        self.write_state()
        if self.a.fits_only:
            self.log('--fits-only: stopped after the fits (G28 recorded); --resume reads the rows')
        else:
            self.phase2()
            self.result['phase'] = 'reads'
            v = self.verdict_pipeline()
            self.result['pipeline'].update(v)
            if v['void']:
                self.log(f'E028 VOID: {v["reasons"]}')
        self.result['labels'] = {s['tag']: {arm: self.label(s['tag'], arm) for arm in ARMS} for s in self.specs}
        self.result.update(timings=self.timings, memory=self.memory_peaks())
        return self.result


def _write_rows(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='') as fh:
        w = csv.DictWriter(fh, list(fields), extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------------------------------
# compose (VOD-E029)
# --------------------------------------------------------------------------------------------------------------------
def load_refit_heads(path: Path, sha_recorded: str, tag: str, update: int, subject_sha: Optional[str]
                     ) -> Tuple[Dict[str, torch.Tensor], dict]:
    """A headfit read checkpoint, weight-only, its sha256 equal to checkpoints.csv's; format, subject, update, heads
    digest and (when recorded) the subject identity digest checked."""
    sha = H.sha256_file(path)
    if sha != sha_recorded:
        raise ValueError(f'{path}: sha256 {sha[:12]} != recorded {sha_recorded[:12]}')
    obj = torch.load(str(path), map_location='cpu', weights_only=True)
    if obj.get('format') != HF.CKPT_FORMAT:
        raise ValueError(f'{path}: not a headfit checkpoint ({obj.get("format")})')
    meta = obj.get('meta') or {}
    heads = {k: v.detach().cpu() for k, v in obj['heads'].items()}
    if meta.get('subject') != tag or int(meta.get('update', -1)) != int(update):
        raise ValueError(f'{path}: checkpoint of {meta.get("subject")}@u{meta.get("update")}, wanted {tag}@u{update}')
    if meta.get('heads_sha256') != HA.state_digest(heads):
        raise ValueError(f'{path}: heads digest differs from its meta')
    if subject_sha is not None and meta.get('subject_sha256') != subject_sha:
        raise ValueError(f'{path}: subject identity digest {str(meta.get("subject_sha256"))[:12]} != R1\'s '
                         f'{subject_sha[:12]}')
    return heads, dict(path=str(path), sha256=sha, meta=_jsonable(meta))


class Compose(_Base):
    experiment = EXPERIMENT_COMPOSE

    def __init__(self, args, run: Run, config: dict):
        super().__init__(args, run, config)
        self.r1 = Path(args.headfit_exp)
        self.takes = parse_takes(args.take)
        self.result: dict = dict(experiment=EXPERIMENT_COMPOSE, registration=REGISTRATION_COMPOSE, version=VERSION,
                                 subjects={}, deviations=[], stops=[])

    def setup(self) -> None:
        cfg = json.loads((self.r1 / 'config.json').read_text())
        self.r1_cfg = cfg
        if int(cfg['tokens']) != int(self.a.tokens):
            raise ValueError(f'R1 ran at {cfg["tokens"]} tokens; compose at {self.a.tokens}')
        if cfg.get('manifest_sha256') and cfg['manifest_sha256'] != T.sha256_file(Path(self.a.manifest)):
            raise ValueError('--manifest differs from R1\'s (sha256)')
        self.update = int(self.a.update) if self.a.update is not None else int(cfg['updates'])
        recorded = {}
        sj = self.r1 / 'subjects'
        for p in (sorted(sj.iterdir()) if sj.is_dir() else []):
            if (p / 'subject.json').is_file():
                recorded[p.name] = json.loads((p / 'subject.json').read_text())
        if self.a.subject:
            tags = list(self.a.subject)
            bad = [t for t in tags if t not in recorded]
            if bad:
                raise ValueError(f'--subject {bad}: not R1 subjects ({sorted(recorded)})')
        else:
            tags = [t for t in recorded if recorded[t]['identity'].get('kind') != 'vitl']
        rows = P.read_csv(self.r1 / 'checkpoints.csv')
        self.items = []
        for tag in tags:
            ident = recorded[tag]['identity']
            hits = [r for r in rows if r['subject'] == tag and r['kind'] == 'read' and int(r['update']) == self.update]
            if not hits:
                raise ValueError(f'R1 {tag}: no read checkpoint at u{self.update} in checkpoints.csv')
            st = self.r1 / 'subjects' / tag / 'status.json'
            done = st.is_file() and json.loads(st.read_text()).get('status') == 'complete'
            if not done:
                self.result['deviations'].append(f'R1 subject {tag} is not complete (status.json)')
            self.items.append(dict(tag=tag, identity=ident, identity_sha256=recorded[tag].get('identity_sha256'),
                                   ckpt=hits[-1], complete=done))
        self.load_teacher()
        self.result.update(teacher=self.teacher_id, r1=dict(dir=str(self.r1), name=self.r1.name, update=self.update,
                                                            config_sha256=_sha_json(cfg), code=cfg.get('code')),
                           takes=self.takes, subject_tags=tags)

    def label(self, tag: str, what: str) -> str:
        return f'{self.name}-{tag}@u{0 if what == "zero" else self.update:04d}' + (
            '' if what in ('zero', 'final') else f'+{what}')

    def execute(self) -> dict:
        self.setup()
        self.controls()
        for it in self.items:
            tag = it['tag']
            rec = self.result['subjects'].setdefault(tag, dict(reads={}, checks={}))
            heads, ck = load_refit_heads(Path(it['ckpt']['path']), it['ckpt']['sha256'], tag, self.update,
                                         it['identity_sha256'])
            names = HA.head_param_names(self.teacher.m)
            if set(heads) != set(names):
                raise ValueError(f'{tag}: checkpoint heads names differ from the teacher\'s head parameters')
            spec_text = it['identity'].get('spec')
            s = resolve_subject(parse_subject(spec_text), self.teacher, int(self.a.tokens), Path(self.a.manifest),
                                self.dev_str)
            if s['tag'] != tag:
                raise ValueError(f'R1 subject {tag}: its spec resolves to tag {s["tag"]}')
            t0 = time.time()
            sbb, ident = build_subject(s, self.teacher, int(self.a.tokens), Path(self.a.manifest), self.device,
                                       self.subj_dir / '_heal_build')
            ident = _jsonable(ident)
            if ident['backbone_sha256'] != it['identity'].get('backbone_sha256'):
                raise AssertionError(f'{tag}: rebuilt backbone {ident["backbone_sha256"][:12]} != R1\'s '
                                     f'{str(it["identity"].get("backbone_sha256"))[:12]}')
            self.check_subject(tag, ident)
            rec.update(identity_matches_r1=ident == _jsonable(it['identity']), ckpt=ck, build_s=time.time() - t0)
            base_id = dict(experiment=EXPERIMENT_COMPOSE, exp=self.name, subject=tag, subject_spec=spec_text,
                           subject_identity=ident, subject_identity_sha256=_sha_json(ident),
                           r1=dict(dir=str(self.r1), update=self.update, ckpt_sha256=ck['sha256']))
            arms = []
            if self.a.rereads == 'on':
                arms += [('zero', self.t_state, None), ('final', heads, None)]
            for take in self.takes:
                st, info = compose_state(self.t_state, heads, take)
                arms.append((take, st, info))
            for what, st, info in arms:
                lab = self.label(tag, what)
                res = self.read(tag, what, lab, sbb, ident, st, dict(base_id, arm=what, compose=info))
                rec['reads'][what] = dict(label=lab, row_dir=res['row_dir'], compose=info)
                if what in ('zero', 'final'):
                    r1row = self.r1 / 'reads' / f'{self.r1.name}-{tag}@u{0 if what == "zero" else self.update:04d}_dev'
                    rec['checks'][f'reread_{what}'] = (compare_rows(Path(res['row_dir']), r1row)
                                                      if (r1row / 'per_image.csv').is_file() else
                                                      dict(identical=None, note=f'{r1row} missing'))
            del sbb
            gc.collect()
            P.free(self.device)
            P.atomic_json(self.out / 'state.json', dict(time=_now(), result=_jsonable(self.result)))
        self.result['labels'] = {it['tag']: {w: self.label(it['tag'], w) for w in ('zero', 'final', *self.takes)}
                                 for it in self.items}
        self.result.update(timings=self.timings, memory=self.memory_peaks())
        return self.result


def parse_takes(text) -> List[str]:
    out = [t.strip() for t in str(text).split(',') if t.strip()]
    if not out or any(t not in TAKES for t in out) or len(set(out)) != len(out):
        raise ValueError(f'--take {text!r}: scale, dense or scale,dense')
    return out


# --------------------------------------------------------------------------------------------------------------------
# analyze (harness analyze machinery; no new estimator except the |dl| change, which mirrors harness.paired_diff)
# --------------------------------------------------------------------------------------------------------------------
def _analysis(rows_arg: str, controls: Optional[str], allow_mixed: bool):
    argv = ['analyze', '--rows', rows_arg] + (['--controls', controls] if controls else []) + (
        ['--allow-mixed-code'] if allow_mixed else [])
    ns = HA.build_parser().parse_args(argv)
    paths, subjects, src = HA.resolve_row_dirs(ns)
    rows = TE.read_rows(paths)
    meta = TE.run_meta(paths)
    bucket = TE.check_buckets(rows, 'error')
    if sorted({r['split'] for r in rows}) != ['dev_select']:
        raise ValueError('scalefit analyze reads dev_select rows only')
    toks = sorted({r['tokens'] for r in rows})
    if len(toks) != 1:
        raise ValueError(f'rows at different token counts {toks}')
    protocol_ok = all(v['protocol'].get('decode_grid') == 'image' and v['protocol'].get('max_area') == TE.MAX_AREA
                      and v['protocol'].get('min_pixels') == TE.MIN_PIXELS for v in meta.values())
    A = TE.Analysis(rows, None, meta, 'common', 'frame', min_pixels=TE.MIN_PIXELS, need_curve=lambda key, mode: False)
    labels = sorted({k[0] for k in A.keys})
    for lab in (ns.ref_l, ns.ref_b):
        if lab not in labels:
            raise ValueError(f'control row {lab!r} not among the rows {labels}')
    return dict(A=A, paths=paths, labels=labels, subjects=subjects, src=src, tok=toks[0], protocol_ok=protocol_ok, bucket=bucket)


def _km(tok: int, lab: str, mode: str):
    return ((lab, tok, 'dev_select'), mode)


def _pool(comp: dict, a: str, b: str, mode: str = 'U', metric: str = 'raw_absrel') -> dict:
    return (comp.get((a, b, mode, metric)) or {}).get('pooled', {})


def _pt(pool: dict) -> dict:
    return dict(point=pool.get('point'), lb95=pool.get('lb95'), ub95=pool.get('ub95'), status=pool.get('status'),
                point_lp=None if pool.get('point') is None else 100 * pool['point'],
                lb95_lp=None if pool.get('lb95') is None else 100 * pool['lb95'],
                ub95_lp=None if pool.get('ub95') is None else 100 * pool['ub95'])


def _by_mode(comp: dict, a: str, b: str) -> dict:
    out = {m: _pt(_pool(comp, a, b, m)) for m in TE.MODES}
    out['U_oracle'] = _pt(_pool(comp, a, b, 'U', 'oracle_absrel'))
    return out


def dl_values(A, tok: int, lab: str, ref: str) -> Dict[str, Tuple[str, str, float]]:
    """{frame: (family, group, l_lab - l_ref)} over the frames scored (common mask, U) in both rows."""
    ka, kr = _km(tok, lab, 'U'), _km(tok, ref, 'U')
    ok = set(A.ok(*ka)) & set(A.ok(*kr))
    ra, rr = A.rows.get(ka, {}), A.rows.get(kr, {})
    return {i: (ra[i]['family'], ra[i]['group'], float(ra[i]['log_metric_scale']) - float(rr[i]['log_metric_scale']))
            for i in sorted(ok)}


def dl_summary(d: Dict[str, Tuple[str, str, float]]) -> dict:
    """dev l distance to L, x 100 (lp): frame-pooled rms (the design record's 'dev rms dl'), family-equal rms, bias,
    mean |dl|."""
    if not d:
        return dict(n=0)
    v = np.array([x[2] for x in d.values()])
    fams = sorted({x[0] for x in d.values()})
    fr = [np.mean([x[2] ** 2 for x in d.values() if x[0] == f]) for f in fams]
    return dict(n=len(v), rms_lp=100 * float(np.sqrt(np.mean(v ** 2))), rms_family_equal_lp=100 * float(
        np.sqrt(np.mean(fr))), bias_lp=100 * float(np.mean(v)), mean_abs_lp=100 * float(np.mean(np.abs(v))),
        sd_lp=100 * float(np.std(v)))


def abs_dl_change(da: dict, db: dict, draws: int, seed: int, label: str) -> dict:
    """Paired change of mean |dl| (row a minus row b), per family on their shared frames, group bootstrap within
    family (teacher_eval.group_counts / stable_seed / bounds), families pooled with aligned draws (teacher_eval.pooled):
    harness.paired_diff's scheme on |l - l_L| (natural-log units; _lp = x 100)."""
    ids = sorted(set(da) & set(db))
    fams = sorted({da[i][0] for i in ids})
    fam_ok = {}
    for f in fams:
        ii = [i for i in ids if da[i][0] == f]
        g = [da[i][1] for i in ii]
        w = TE.frame_weights(g, 'frame')
        xa = np.abs(np.array([da[i][2] for i in ii]))
        xb = np.abs(np.array([db[i][2] for i in ii]))
        point = float((TE.mm(w, xa) - TE.mm(w, xb)) / w.sum())
        boot = None
        if len(set(g)) >= 2 and draws > 0:
            W = TE.group_counts(g, draws, TE.stable_seed(seed, f'absdl|{label}|{f}')) * w
            boot = (TE.mm(W, xa) - TE.mm(W, xb)) / W.sum(1)
        fam_ok[f] = (dict(status='ok', point={'diff': point}), None if boot is None else {'diff': boot})
    return TE.pooled(fam_ok, 'diff')


def _run_record(exp: Path, kind: str) -> dict:
    p = exp / 'summary.json'
    return json.loads(p.read_text()) if p.is_file() else {}


def subject_role(s: dict) -> str:
    """HYB (tied with mlp=, spliced or not), TB0 (spliced tied without mlp=), T0 (tied), B2 (heal), WR (width), L."""
    if is_hyb(s):
        return 'HYB'
    return 'TB0' if s.get('splice') else {'tied': 'T0', 'heal': 'B2', 'width': 'WR', 'vitl': 'L'}[s['kind']]


def h28_roles(exp: Path, override: Optional[str]) -> Dict[str, Optional[str]]:
    """T0 (unspliced tied), B2 (heal), WR (width), TB0 (spliced tied without mlp=), L (vitl) and, only when the run
    has a HYB subject or --roles names one, HYB (tied with mlp=) -> subject tags (the run's subjects; one per role unless
    --roles overrides)."""
    cfg = json.loads((exp / 'config.json').read_text())
    roles: Dict[str, Optional[str]] = dict(T0=None, B2=None, WR=None, TB0=None, L=None)
    kinds: Dict[str, List[str]] = {}
    for text in cfg['subject']:
        role = subject_role(parse_subject(text))
        kinds.setdefault(role, []).append(text)
    if 'HYB' in kinds:
        roles['HYB'] = None
    rec = {}
    sj = exp / 'subjects'
    for p in (sorted(sj.iterdir()) if sj.is_dir() else []):
        if (p / 'subject.json').is_file():
            rec[json.loads((p / 'subject.json').read_text())['identity'].get('spec')] = p.name
    for role, texts in kinds.items():
        if len(texts) == 1:
            roles[role] = rec.get(texts[0])
    if override:
        for part in str(override).split(','):
            k, eq, v = part.partition('=')
            if not eq or (k not in roles and k != 'HYB'):
                raise SystemExit(f'--roles {override!r}: ROLE=<tag> with ROLE in {sorted(set(roles) | {"HYB"})}')
            roles[k] = v
    return roles


def verdict_lower(pool: dict) -> str:
    return HA.verdict_lower(pool)


def analyze_h28(exp: Path, args) -> dict:
    summ = _run_record(exp, 'run')
    res_run = summ.get('result') or {}
    roles = h28_roles(exp, args.roles)
    an = _analysis(str(exp / 'reads'), str(exp / 'reads'), args.allow_mixed_code)
    A, tok, labels = an['A'], an['tok'], set(an['labels'])
    name = exp.name
    lab = lambda tag, arm: f'{name}-{tag}{ARM_SUFFIX[arm]}'  # noqa: E731
    comp: Dict[tuple, dict] = {}

    def ensure(a, b, metrics=('raw_absrel', 'oracle_absrel', 'delta1')):
        if a not in labels or b not in labels or a == b:
            return
        for mode in TE.MODES:
            for metric in metrics:
                if (a, b, mode, metric) not in comp:
                    comp[(a, b, mode, metric)] = HA.compare_table(A, _km(tok, a, mode), _km(tok, b, mode), metric,
                                                                  args.draws, args.boot_seed)
    for x in sorted(labels):
        for r in ('vitl', 'vitb'):
            ensure(x, r, ('raw_absrel', 'oracle_absrel', 'delta1', 'abs_s_i'))
    subj = {}
    for d in sorted((exp / 'subjects').iterdir()) if (exp / 'subjects').is_dir() else []:
        if (d / 'subject.json').is_file():
            subj[d.name] = dict(fit=json.loads((d / 'fit.json').read_text()) if (d / 'fit.json').is_file() else None,
                                run=(res_run.get('subjects') or {}).get(d.name) or {})
    for tag in subj:
        ensure(lab(tag, 'SPR'), lab(tag, 'frozen'))
        ensure(lab(tag, 'SPR'), lab(tag, 'SPRb'))
        ensure(lab(tag, 'SPRb'), lab(tag, 'frozen'))
        ensure(lab(tag, 'SPR'), 'vitl')
    # dev l distances to L (GT-free, the GT-valid pixel set of the common mask)
    dl = {x: dl_values(A, tok, x, 'vitl') for x in sorted(labels)}
    dls = {x: dl_summary(v) for x, v in dl.items()}
    pipeline = res_run.get('pipeline') or {}
    void = bool(pipeline.get('void')) or summ.get('status') != 'complete' or res_run.get('phase') != 'reads'
    registered = bool(an['protocol_ok'] and tok == HA.TOKENS and not an['src'].get('code_mixed') and
                      not an['src'].get('warnings') and args.draws == 10000 and args.boot_seed == TE.SEED and
                      not res_run.get('deviations') and not HA.row_deviations(an['paths']))

    def hyp(hid, role, ref_arm, statement, primary=False):
        tag = roles.get(role)
        out = dict(id=hid, role=role, subject_tag=tag, statement=statement, primary=primary,
                   rule='supported if UB(log M_a / M_b) < 0 (U raw AbsRel, paired, one-sided 95 %); refuted if LB > 0; '
                        'else inconclusive')
        if tag is None or tag not in subj:
            return dict(out, verdict='not_estimable', reason=f'no {role} subject')
        r = subj[tag]['run']
        a, b = lab(tag, 'SPR'), lab(tag, ref_arm)
        out.update(subject=a, ref=b)
        g28 = ((subj[tag]['fit'] or {}).get('g28') or {})
        out['g28'] = g28
        if r.get('status') == 'not_admitted':
            return dict(out, verdict='not_admitted', reason=r.get('reason'))
        if a not in labels:
            why = 'G28 failed: +SPR not read' if g28.get('applies', True) and g28.get('passed') is False else \
                '+SPR row not read'
            return dict(out, verdict='not_read', reason=why)
        if b not in labels:
            return dict(out, verdict='not_estimable', reason=f'{b} not read')
        p = _pool(comp, a, b)
        out.update(verdict=verdict_lower(p), **_pt(p), by_mode=_by_mode(comp, a, b))
        f_, s_ = dls.get(lab(tag, 'frozen')) or {}, dls.get(a) or {}
        if f_.get('n') and s_.get('n'):
            ch = abs_dl_change(dl[a], dl[lab(tag, 'frozen')], args.draws, args.boot_seed, f'{a}|{lab(tag, "frozen")}')
            transfer = s_['rms_lp'] < FALSIFIER_RATIO * f_['rms_lp']
            out['dev_dl'] = dict(frozen=f_, spr=s_, rms_ratio=s_['rms_lp'] / f_['rms_lp'] if f_['rms_lp'] else None,
                                 abs_dl_change_lp=_pt(ch), falsifier_rule=f'G28 passed and dev rms dl(+SPR) >= '
                                 f'{FALSIFIER_RATIO:g} x frozen: fits on train but does not transfer',
                                 falsified=bool(g28.get('passed') and not transfer))
        desc = list(r.get('descriptive_reasons') or [])
        if desc:
            out['descriptive'] = desc
        return out
    hs = [hyp('H28a', 'T0', 'frozen', 'T0+SPR < T0 in U raw AbsRel (primary)', primary=True),
          hyp('H28b', 'T0', 'SPRb', 'T0+SPR < T0+SPRb in U raw AbsRel (per-image learning, not only a bias)'),
          hyp('H28c', 'B2', 'frozen', 'b2@u0250+SPR < b2@u0250 in U raw AbsRel'),
          hyp('H28d', 'WR', 'frozen', 'W-ridge+SPR < W-ridge in U raw AbsRel'),
          hyp('H28-TB0', 'TB0', 'frozen', 'TB0+SPR < TB0 in U raw AbsRel (secondary; only if TB0 was admitted)')]
    hyb_present = 'HYB' in roles
    if hyb_present:             # Amendment 27 section 3 (absent from runs without a HYB subject)
        he = hyp('H28e', 'HYB', 'frozen', 'HYB221+SPR < HYB221 in U raw AbsRel (co-primary with H28a; Amendment 27 '
                                          'section 3)', primary=True)
        he.update(co_primary_with='H28a', multiplicity=MULTIPLICITY_H28, registration=REGISTRATION_HYB)
        cause = he['verdict']
        if cause == 'not_admitted':
            he.update(verdict='not_run', cause=cause, reason=f'HYB not admitted ({he.get("reason")}); Amendment 27 '
                                                             'section 3: H28e is not run')
        elif cause == 'not_read':
            he.update(verdict='not_run', cause=cause, reason=f'{he.get("reason")}; H28e is not run')
        elif cause == 'not_estimable' and roles.get('HYB') is None:
            he['reason'] = 'no HYB subject resolved (several HYB subjects: name one with --roles HYB=<tag>)'
        elif void and cause in ('supported', 'refuted', 'inconclusive'):
            est = {k: he.pop(k) for k in ('point', 'lb95', 'ub95', 'status', 'point_lp', 'lb95_lp', 'ub95_lp',
                                          'by_mode', 'dev_dl') if k in he}
            he.update(verdict='not_run', cause='void', descriptive_estimate=dict(est, verdict=cause),
                      reason='E028 void (a pipeline check failed) or the run is not complete: H28e is not run')
        htag = roles.get('HYB')
        sj = exp / 'subjects' / str(htag) / 'subject.json'
        hdev = (json.loads(sj.read_text()).get('identity') or {}).get('deviations') if htag and sj.is_file() else None
        if hdev:                # not the registered HYB221 construction: descriptive
            he['subject_deviations'] = list(hdev)
            he['descriptive'] = list(he.get('descriptive') or []) + ['HYB subject deviations (not the registered '
                                                                       'HYB221 construction)']
        hs[0]['co_primary_with'] = 'H28e'
        hs.append(he)
    for h in hs:
        if void:
            h['confirmatory'] = False
            h['note'] = 'E028 void (pipeline check failed) or the run is not complete: descriptive only'
        elif not registered or h.get('descriptive'):
            h['confirmatory'] = False
        else:
            h['confirmatory'] = h['verdict'] in ('supported', 'refuted', 'inconclusive')
    descr = {}
    for tag in subj:
        fr, sb = lab(tag, 'frozen'), lab(tag, 'SPRb')
        descr[tag] = dict(sprb_vs_frozen=_by_mode(comp, sb, fr) if sb in labels and fr in labels else None,
                          spr_vs_L=_by_mode(comp, lab(tag, 'SPR'), 'vitl') if lab(tag, 'SPR') in labels else None,
                          frozen_vs_L=_by_mode(comp, fr, 'vitl') if fr in labels else None,
                          parity_spr_U_abs_le_3lp=(abs(100 * _pool(comp, lab(tag, 'SPR'), 'vitl').get('point'))
                                                   <= 3.0 if _pool(comp, lab(tag, 'SPR'), 'vitl').get('point')
                                                   is not None else None),
                          dev_dl={x: dls.get(lab(tag, x)) for x in ARMS if lab(tag, x) in labels})
    out = dict(phase='scalefit-analyze-h28', experiment=EXPERIMENT, roles=roles, hypotheses=hs, descriptive=descr,
               pipeline=pipeline, void=void, registered=registered, comp=comp, analysis=an,
               note=('Amendment 26 section 9: every result reports U with K, Kc, U oracle and the GT-free distance |dl|; '
                     'a parity claim needs the confirmation cohort, read once (Amendment 23 R5).'))
    if hyb_present:
        out.update(multiplicity=MULTIPLICITY_H28, selection_disclosure=(
            'HYB221 was designated the lead candidate on dev_select readouts (oracle, K, Kc) that were not its '
            'registered primary (Amendment 27 section 2); disclosed with every HYB221 result'))
    return out


def analyze_h29(exp: Path, args) -> dict:
    summ = _run_record(exp, 'compose')
    res_run = summ.get('result') or {}
    an = _analysis(str(exp / 'reads'), str(exp / 'reads'), args.allow_mixed_code)
    A, tok, labels = an['A'], an['tok'], set(an['labels'])
    comp: Dict[tuple, dict] = {}

    def ensure(a, b, metrics=('raw_absrel', 'oracle_absrel', 'delta1')):
        if a not in labels or b not in labels or a == b:
            return
        for mode in TE.MODES:
            for metric in metrics:
                if (a, b, mode, metric) not in comp:
                    comp[(a, b, mode, metric)] = HA.compare_table(A, _km(tok, a, mode), _km(tok, b, mode), metric,
                                                                  args.draws, args.boot_seed)
    for x in sorted(labels):
        for r in ('vitl', 'vitb'):
            ensure(x, r)
    out = {}
    for tag, labs in (res_run.get('labels') or {}).items():
        z = labs.get('zero')
        rec = dict(zero=z)
        for what in ('final', 'scale', 'dense'):
            x = labs.get(what)
            if x is None:
                continue
            ensure(x, z)
            rec[what] = dict(label=x, delta=_by_mode(comp, x, z) if x in labels and z in labels else None)
        d = {w: ((rec.get(w) or {}).get('delta') or {}).get('U', {}).get('point') for w in ('final', 'scale', 'dense')}
        if d['scale'] is not None and d['dense'] is not None:
            rec['scale_path_dominant_U'] = abs(d['scale']) > abs(d['dense'])
        if d['final'] not in (None, 0.0):
            rec['share_U'] = {w: (d[w] / d['final'] if d[w] is not None else None) for w in ('scale', 'dense')}
        dl = {w: dl_summary(dl_values(A, tok, (rec.get(w) or {}).get('label') or z, 'vitl'))
              for w in ('final', 'scale', 'dense') if (rec.get(w) or {}).get('label') in labels}
        dl['zero'] = dl_summary(dl_values(A, tok, z, 'vitl')) if z in labels else None
        rec['dev_dl'] = dl
        rec['rule'] = ("d(x) = lp(x) - lp(X@u0000) (paired U raw AbsRel log ratio x 100); 'scale path dominant' iff "
                       '|d(scale)| > |d(dense)|; the two need not add up')
        out[tag] = rec
    cross = None
    if args.e028_exp:
        e28 = Path(args.e028_exp)
        rows, pairs = [], []
        for tag, labs in (res_run.get('labels') or {}).items():
            spr = e28 / 'reads' / f'{e28.name}-{tag}+SPR_dev'
            sc = exp / 'reads' / f'{labs.get("scale")}_dev'
            if (spr / 'per_image.csv').is_file() and (sc / 'per_image.csv').is_file():
                rows += [str(spr), str(sc)]
                pairs.append((tag, f'{e28.name}-{tag}+SPR', labs.get('scale')))
        if pairs:
            an2 = _analysis(','.join(rows), str(exp / 'reads'), args.allow_mixed_code)
            comp2: Dict[tuple, dict] = {}
            for _, a, b in pairs:
                for mode in TE.MODES:
                    for metric in ('raw_absrel', 'oracle_absrel'):
                        comp2[(a, b, mode, metric)] = HA.compare_table(an2['A'], _km(an2['tok'], a, mode),
                                                                       _km(an2['tok'], b, mode), metric, args.draws,
                                                                       args.boot_seed)
            cross = {tag: dict(spr=a, scale=b, spr_vs_r1_scale=_by_mode(comp2, a, b)) for tag, a, b in pairs}
            cross['_analysis'] = dict(rows=rows, code_mixed=an2['src'].get('code_mixed'))
    return dict(phase='scalefit-analyze-h29', experiment=EXPERIMENT_COMPOSE, subjects=out, e028_cross=cross,
                comp=comp, analysis=an, registered_read='descriptive (Amendment 26 section 8)')


def _comp_table(comp: dict) -> List[dict]:
    out = []
    for (s, r, mode, metric), c in comp.items():
        p = c['pooled']
        out.append(dict(subject=s, ref=r, mode=mode, metric=metric, kind=c['kind'], status=p.get('status'),
                        point=p.get('point'), lb95=p.get('lb95'), ub95=p.get('ub95'), se=p.get('se'),
                        draws=p.get('draws'), n_families=len(p.get('families', [])), families=p.get('families', []),
                        per_family={f: (v.get(c['kind']) or {}).get('point') for f, v in c['families'].items()}))
    return out


def _fmt(x) -> str:
    return 'n/a' if x is None else f'{x:+.2f}'


def report_text(res: dict) -> str:
    L = []
    if res['phase'] == 'scalefit-analyze-h28':
        L.append(f'VOD-E028 hypotheses (registered analysis: {res["registered"]}; void: {res["void"]})')
        for h in res['hypotheses']:
            line = f'  {h["id"]} [{h["verdict"]}] {h["statement"]}'
            if h.get('point_lp') is not None:
                line += (f': U {_fmt(h["point_lp"])} lp [{_fmt(h.get("lb95_lp"))}, {_fmt(h.get("ub95_lp"))}]')
                bm = h.get('by_mode') or {}
                line += '; ' + ', '.join(f'{m} {_fmt((bm.get(m) or {}).get("point_lp"))}' for m in ('K', 'Kc', 'U_oracle'))
            if h.get('reason'):
                line += f' ({h["reason"]})'
            L.append(line)
            dd = h.get('dev_dl')
            if dd:
                L.append(f'      dev rms dl vs L: frozen {dd["frozen"]["rms_lp"]:.2f} -> +SPR {dd["spr"]["rms_lp"]:.2f} lp'
                         f' (ratio {dd["rms_ratio"]:.3f}); falsified (no dev transfer): {dd["falsified"]}')
        L.append('  ' + res['note'])
        if res.get('multiplicity'):
            L.append('  ' + res['multiplicity'])
        if res.get('selection_disclosure'):
            L.append('  ' + res['selection_disclosure'])
    else:
        L.append('VOD-E029 decomposition (descriptive)')
        for tag, r in res['subjects'].items():
            parts = []
            for w in ('final', 'scale', 'dense'):
                dd = ((r.get(w) or {}).get('delta') or {}).get('U') or {}
                parts.append(f'd({w}) {_fmt(dd.get("point_lp"))}')
            L.append(f'  {tag}: ' + ', '.join(parts) + f'; scale path dominant (U): {r.get("scale_path_dominant_U")}')
    return '\n'.join(L) + '\n'


def cmd_analyze(args, argv: Sequence[str]) -> int:
    exp = Path(args.exp_dir)
    if bool(args.h28) == bool(args.h29):
        raise SystemExit('scalefit analyze: give exactly one of --h28 / --h29')
    out = Path(args.out) if args.out else exp / ('analysis_h28' if args.h28 else 'analysis_h29')
    out.mkdir(parents=True, exist_ok=True)
    cfg = _jsonable(dict(vars(args), code=HA.code_identity(), version=VERSION))
    run = Run(out, list(argv), cfg)
    status, rc, err, res = 'failed', 1, None, {}
    try:
        res = analyze_h28(exp, args) if args.h28 else analyze_h29(exp, args)
        comp = res.pop('comp')
        an = res.pop('analysis')
        P._write_table(out / 'comparisons.csv', _comp_table(comp))
        TE.write_csv(out / 'per_image.csv', an['A'].per_image())
        TE.write_csv(out / 'family_table.csv', an['A'].family_table())
        res.update(inputs=[dict(path=str(p), sha256=T.sha256_file(p)) for p in an['paths']], source=an['src'],
                   tokens=an['tok'], bucket_check=an['bucket'], settings=dict(
                       mask='common', weighting='frame', seed=args.boot_seed, draws=args.draws,
                       bound='one-sided 95%: LB = 5th, UB = 95th percentile of the group bootstrap',
                       units='log ratios in natural-log units; *_lp = x 100'),
                   common_mask=dict(excluded_frames=len(an['A'].common_excluded),
                                    examples=dict(list(an['A'].common_excluded.items())[:10])))
        (out / 'report.txt').write_text(report_text(res))
        print(report_text(res), flush=True)
        status, rc = 'complete', 0
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        status, rc, err = 'failed', 1, f'{type(e).__name__}: {e}'
        traceback.print_exc()
    finally:
        P.atomic_json(out / 'summary.json', dict(status=status, exit_code=rc, error=err, time=_now(),
                                                 result=_jsonable(res)))
        run.write_progress(status=status)
        run.close()
    return rc


# --------------------------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------------------------
def _guards(p) -> None:
    p.add_argument('--device', default='mps', choices=('mps', 'cpu'))
    p.add_argument('--tokens', type=int, default=REGISTERED['tokens'])
    p.add_argument('--abort-gb', type=float, default=12.0, help='MPS driver abort (GB; target <= 6, no gradients)')
    p.add_argument('--max-mem-gb', type=float, default=24.0)
    p.add_argument('--min-free-pct', type=float, default=20.0)
    p.add_argument('--max-swap-growth-mib', type=float, default=768.0)
    p.add_argument('--min-disk-free-gb', type=float, default=20.0)
    p.add_argument('--resume', action='store_true')


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python -m research_reset.vodepth.scalefit', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='VOD-E028: SPR / SPRb fits (train), G28, reads (dev_select)')
    r.add_argument('--exp-dir', required=True, type=str)
    r.add_argument('--manifest', required=True, type=str)
    r.add_argument('--subject', action='append', required=True,
                   help='vitl | width:<plan dir>[:<name>] | tied:<plan dir>:<metric>[:rank=][:map=][:wplan=<dir>'
                        '[:wname=<name>]:wblocks=<blocks>] | heal:<exp dir>[@u<update>] (repeat; processed in order)')
    r.add_argument('--ref', action='append', default=None,
                   help='TAG=<row dir>: the reference row the subject\'s frozen read must equal (G2; mandatory for a '
                        'spliced subject, whose admission it decides)')
    r.add_argument('--e003', default=None, help='VOD-E003_teacher_baselines (vitl phi check on L<tokens>_train)')
    r.add_argument('--views', type=int, default=REGISTERED['views'])
    r.add_argument('--lambda-exps', default=','.join(map(str, LAMBDA_EXPS)),
                   help='k of lam = 10^k tr(Pc^T Pc) / h (registered -4..2; write --lambda-exps=-2,0,2)')
    r.add_argument('--g28-ratio', type=float, default=G28_RATIO)
    r.add_argument('--seed', type=int, default=REGISTERED['seed'])
    r.add_argument('--phi-dev-frames', type=int, default=16, help='dev_select frames of the phi dev check (0: off)')
    r.add_argument('--fits-only', action='store_true', help='stop after the fits and G28 (no dev read)')
    _guards(r)
    c = sub.add_parser('compose', help='VOD-E029: R1 heads composed scale-only / dense-only')
    c.add_argument('--exp-dir', required=True, type=str)
    c.add_argument('--manifest', required=True, type=str)
    c.add_argument('--headfit-exp', required=True, type=str)
    c.add_argument('--take', default='scale,dense')
    c.add_argument('--subject', action='append', default=None, help='R1 subject tag (repeat; default every non-vitl)')
    c.add_argument('--update', type=int, default=None, help='R1 read checkpoint (default R1\'s final update)')
    c.add_argument('--rereads', default='on', choices=('on', 'off'))
    _guards(c)
    n = sub.add_parser('analyze', help='--h28 (E028) or --h29 (E029)')
    n.add_argument('--exp-dir', required=True)
    n.add_argument('--h28', action='store_true')
    n.add_argument('--h29', action='store_true')
    n.add_argument('--roles', default=None, help='h28: ROLE=<tag>,... (T0, B2, WR, TB0, L, HYB)')
    n.add_argument('--e028-exp', default=None, help='h29: the E028 run (its +SPR rows vs the +scale rows)')
    n.add_argument('--out', default=None)
    n.add_argument('--draws', type=int, default=10000)
    n.add_argument('--boot-seed', type=int, default=TE.SEED)
    n.add_argument('--allow-mixed-code', action='store_true')
    return ap


def check_run_args(args) -> None:
    if args.device not in ('mps', 'cpu'):
        raise ValueError('--device mps or cpu (never cuda)')
    if not re.fullmatch(r'[A-Za-z0-9._+=-]+', Path(args.exp_dir).name):
        raise ValueError(f'--exp-dir name {Path(args.exp_dir).name!r}: the read labels allow letters, digits and ._+=-')
    if args.cmd == 'run':
        if int(args.views) < 1:
            raise ValueError('--views >= 1')
        parse_lambda_exps(args.lambda_exps)
        if not float(args.g28_ratio) > 0:
            raise ValueError('--g28-ratio > 0')
        specs = [parse_subject(t) for t in args.subject]
        if len({s['spec'] for s in specs}) != len(specs):
            raise ValueError('a subject is listed twice')
        refs = parse_refs(args.ref)
        for s in specs:         # HYB (Amendment 27 section 3): everything checkable without a model, and its --ref
            if is_hyb(s):
                pre = preflight_hyb(s, int(args.tokens), args.manifest, args.device)
                if pre['tag'] not in refs:
                    raise ValueError(f'HYB subject {pre["tag"]} needs --ref {pre["tag"]}=<harness eval HYB row>: it is '
                                     'admitted only if its built backbone and its frozen read reproduce that row (E028: '
                                     f'VOD-E024_eval/{HYB221_LABEL}_dev)')
    else:
        parse_takes(args.take)
        if not (Path(args.headfit_exp) / 'config.json').is_file():
            raise ValueError(f'--headfit-exp {args.headfit_exp}: no headfit run')


def compose_config(args) -> dict:
    cfg = {k: v for k, v in vars(args).items() if k not in ('cmd',)}
    r1 = Path(args.headfit_exp)
    cfg.update(experiment=EXPERIMENT_COMPOSE, version=VERSION, registration=REGISTRATION_COMPOSE,
               manifest_sha256=T.sha256_file(Path(args.manifest)), code=HA.code_identity(),
               headfit_config_sha256=T.sha256_file(r1 / 'config.json'),
               headfit_checkpoints_sha256=T.sha256_file(r1 / 'checkpoints.csv') if (r1 / 'checkpoints.csv').is_file()
               else None)
    return _jsonable(cfg)


def _on_sigterm(signum, frame):
    raise KeyboardInterrupt(f'signal {signum}')


def cmd_run(args, argv: Sequence[str]) -> int:
    try:
        check_run_args(args)
    except ValueError as e:
        raise SystemExit(f'scalefit {args.cmd} refused: {e}')
    out = Path(args.exp_dir)
    make = core_config if args.cmd == 'run' else compose_config
    if (out / 'config.json').exists() and not args.resume:
        raise SystemExit(f'{out} already holds a scalefit run; pass --resume to continue it')
    if args.resume:
        if not (out / 'config.json').exists():
            raise SystemExit(f'--resume: {out} holds no run')
        old = json.loads((out / 'config.json').read_text())
        new = make(args)
        diff = sorted(k for k in set(old) | set(new) if k not in RESUME_FREE and old.get(k) != new.get(k))
        if diff:
            raise SystemExit(f'--resume with a different configuration: {diff}' + (
                ' (another code identity: --resume across code identities is refused; start a new --exp-dir)'
                if 'code' in diff else ''))
    out.mkdir(parents=True, exist_ok=True)
    env = {}
    if USE_ASSETS:
        try:
            from research_reset.vodepth import assets as A
            A.setup()
            env = A.environment()
        except Exception as e:      # noqa: BLE001
            P.scratch_env()
            env = {'assets_error': f'{type(e).__name__}: {e}'}
    config = make(args)
    run = Run(out, list(argv), config, args.resume)
    env.update(code=HA.code_identity(), torch=torch.__version__, device=args.device, time=_now(),
               mps_available=bool(torch.backends.mps.is_available()))
    P.atomic_json(out / f'environment{"" if not args.resume else "." + str(int(time.time()))}.json', env)
    job = None
    status, rc, err = 'failed', 1, None
    t0 = time.time()
    try:
        job = (ScaleFit if args.cmd == 'run' else Compose)(args, run, config)
        res = job.execute()
        status, rc = 'complete', 0
    except Stop as e:
        status, rc, err = 'stopped', 3, f'{e.kind}: {e}'
        res = job.result if job else {}
        res.setdefault('stops', []).append(dict(kind=e.kind, message=str(e), time=_now()))
    except KeyboardInterrupt as e:
        status, rc, err = 'interrupted', 130, f'KeyboardInterrupt: {e}'
        res = job.result if job else {}
    except SystemExit as e:
        status, rc, err = 'refused', 2, str(e)
        res = job.result if job else {}
        traceback.print_exc()
    except Exception as e:      # noqa: BLE001
        status, rc, err = 'failed', 1, f'{type(e).__name__}: {e}'
        res = job.result if job else {}
        traceback.print_exc()
    finally:
        if job is not None:
            res = dict(res, timings=dict(job.timings, total_s=time.time() - t0), memory=job.memory_peaks())
        summary = dict(status=status, exit_code=rc, error=err, time=_now(), result=_jsonable(res if job else {}),
                       config_sha256=None if job is None else job.config_sha)
        P.atomic_json(out / 'summary.json', summary)
        run.write_progress(status=status)
        print(f'scalefit {args.cmd} {status} (exit {rc})' + (f': {err}' if err else ''), flush=True)
        run.close()
    return rc


def main(argc: int, *argv: str) -> int:
    args = build_parser().parse_args(list(argv[1:]))
    if args.cmd == 'analyze':
        return cmd_analyze(args, list(argv[1:]))
    old = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        return cmd_run(args, list(argv[1:]))
    finally:
        signal.signal(signal.SIGTERM, old)


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
