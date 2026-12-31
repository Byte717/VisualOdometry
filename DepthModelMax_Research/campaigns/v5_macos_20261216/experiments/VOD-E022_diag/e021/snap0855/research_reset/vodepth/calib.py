"""VO-Depth VOD-E013 probe calibration (VOD-PREREG Amendment 11): the C1 null predictor and the C2 randomly initialised
ViT-L on the registered P1d probe, and the normalised-excess description of any probe rows. Never downloads anything;
never calls torch.cuda (devices through depthModelMax/v5/backend.py); loads no checkpoint at all.

Registration (VOD-PREREG Amendment 11, 2026-12-25 00:35): every number written here is a description only. No decision
is attached to it, and rule 3 holds: zero-shot probe reads are diagnostics. The motivation (the E010 width row W1) is
post hoc and is stated in the amendment.

Probe protocol: VOD-E004 P1d exactly, through the code widthprune/prune use (heal.select_probe, heal.my_protocol,
heal.load_p1d_ref, heal.protocol_hash, heal.closure_table, prune.probe_params, prune.paired_differences;
p1.extract_features, p1.RidgeProbe, p1.group_bootstrap, p1.probe_rows). Images: dev_select, buckets 80-89, hashed
subset 'vod1-p1d' (104 frames), 1200 tokens. Labels: p1.patch_targets, i.e. the mean natural-log depth of the valid
label pixels in each patch cell of the 1200-token grid (>= 1 valid pixel per cell, >= 8 labelled cells per image).
5 group folds (salt 'vod1-probe', stratified by family). Plain ridge, lambda in {1e-2, ..., 1e4}, chosen by inner
group CV. Group bootstrap by (family, group), stratified by family, 10,000 draws, seed 20261224. Every CI below is a
two-sided 95% percentile interval over the same draws (the draws depend only on the groups, the seed and the count).

Definitions (natural-log units; i indexes probe images, j the labelled patches of image i, n_i of them)
  y_ij      patch-mean log depth (p1.patch_targets); yc_ij = y_ij - mean_j y_ij  (per-image mean removal, as
            p1.RidgeProbe.fit_predict does before fitting and scoring)
  g_i(X)    SI-log RMSE of row X on image i: sqrt(mean_j e_ij^2 - (mean_j e_ij)^2), e_ij = pred_ij - yc_ij
            (p1.si_log_rmse); G(X) = mean_i g_i(X)
  C1        the zero predictor: pred_ij = 0 for every patch. Then g_i(C1) = the population standard deviation of y_ij
            over the labelled patches of image i (any constant prediction gives the same value). Labels only, CPU, no
            model and no fit (the lambda column of per_image.csv is empty). The RGB of each frame is read only because
            p1.prepare derives the patch grid from it, exactly as for every other probe row.
            Worked example: y = (0.0, 0.2, 0.4, 0.6) -> yc = (-0.3, -0.1, 0.1, 0.3), e = -yc, mean e^2 = 0.05,
            mean e = 0 -> g = sqrt(0.05) = 0.2236.
  C2        the registered P1d probe read of a randomly initialised ViT-L: the hub architecture built by the code
            path p1/tying use for L (tying.build_vit('vit_large'), the same constructor tying.load_dinov2 strict-loads
            the .pth into), with torch.manual_seed(--init-seed, default 0) immediately before construction and no
            weights loaded. Its initialisation is the DINOv2 constructor's own (init_weights: trunc-normal std 0.02
            linear weights and pos_embed, zero linear biases, cls token normal std 1e-6, LayerScale 1.0; PyTorch
            defaults for the patch convolution and LayerNorms). The model identity is the sha256 of every state_dict
            tensor (name, shape, dtype, bytes, sorted by name) taken on the CPU right after construction, recorded with
            the seed, the torch version and the DINOv2 code digest. Probe: p1.extract_features + p1.RidgeProbe on the
            probe folds (= heal.probe_g), with memory guards during the feature pass.
  L, B      reused per image from the --p1d-ref directory (VOD-E004_p1d_probe) only if heal.load_p1d_ref finds this
            run's protocol equal to its own (status 'match': tokens, tap norm, lambda grid, ridge penalty, folds and
            fold salt, min pixels / patches, the exact ordered image list with family, group, fold and labelled-patch
            count, and weights_l_sha256).
  weights_l_sha256 in this module's protocol identifies the L row the calibration is read against: the sha256 of the
            local DINOv2-L .pth (bytes hashed, never deserialised) or, if no local file is found, the value recorded in
            the reference's environment.json (l_identity.source says which). C1 and C2 load no weights; their model
            identity is recorded separately (model_identity). So protocol_hash equals the reference's hash, and
            protocol_hash_without_model (weights_l_sha256 set to None) is the protocol with the model identity removed.
  diff_vs_L       G(X) - G(L), CI over the paired draws.
  excess(X)       normalised excess (G(X) - G(L)) / (G(C2) - G(L)), the registered description: 0 for L, 1 for C2; CI
                  from the per-draw ratio (draws with a zero denominator are dropped and counted). The denominator's
                  CI is reported; if it includes 0 the ratio is not interpretable (flagged).
                  Worked example with a HYPOTHETICAL G(C2) = 0.400 (not a measurement): G(L) = 0.2309, G(B) = 0.2385
                  -> excess(B) = 0.0076 / 0.1691 = 0.045.
  excess_c1(X)    (G(X) - G(L)) / (G(C1) - G(L)): the same against the null. Not registered; descriptive only.

Rows (--rows, repeatable, comma lists): DIR[:CFG[=ALIAS][/CFG[=ALIAS]...]]. DIR is a probe directory, given as a path
or as a name under the experiments root. It must be either
  * a directory with probe_protocol.json (prune/widthprune probe, heal run, calib): its recorded hash must equal this
    run's and re-derive from the protocol stored next to it; rows come from its per_image.csv (later rows win); or
  * a p1.py p1d directory (config.json cmd 'p1d'): heal.load_p1d_ref must report 'match' with equal hashes.
Without CFG every complete row of the directory is taken whose name is free (taken names are skipped and listed); with
CFG each named row must be complete over the probe images, and its label (ALIAS, else CFG) must be new. L, B, C1 and
C2 are reserved labels (C1 / C2 rows of other runs enter through --c1 / --c2). Heal runs all name their row
'healed_u0000', so give aliases: VOD-E010_T1_f9r64w:healed_u0000=T1. A config name with '|' needs shell quoting.

Subcommands (repository root, shared env active; M = the cohort frames.jsonl, REF = .../VOD-E004_p1d_probe)
  python -m research_reset.vodepth.calib null --manifest M --p1d-ref REF [--c2 DIR_C2] [--rows ...]
      C1 on the CPU. Writes VOD-E013_C1_null.
  python -m research_reset.vodepth.calib randinit --manifest M --p1d-ref REF --device mps [--c1 DIR_C1] [--rows ...]
      C2 (MPS or CPU; one ViT-L forward per probe image). Writes VOD-E013_C2_randinit.
  python -m research_reset.vodepth.calib report --p1d-ref REF --c2 DIR_C2 [--c1 DIR_C1] [--rows ...]
      No data and no model: the protocol is the one recorded in DIR_C2 (hash re-derived) and must match REF; the
      table is computed from the per-image rows. Writes VOD-E013_calib_report.
Records (as prune/widthprune): config.json, command.txt, stdout.txt, stderr.txt, environment.json, progress.json,
frames.csv, per_image.csv (null / randinit: the computed row in prune.PROBE_FIELDS, the p1d per-image format plus
alias), probe.csv (p1.probe_rows + alias + source: G, G_ci, diff_vs_L, closure of the B->L gap), paired.csv
(prune.paired_differences of every row against L), calibration.csv (G, CIs, diff_vs_L, excess, excess_c1),
rows_per_image.csv (every per-image value behind the tables, with its source), probe_protocol.json (protocol, hash,
hash without model, reference check, l_identity, model_identity, rows) so widthprune --probe-refs can reuse C1/C2,
probe_meta.json (C2: lambdas, edges, timings, model identity) and summary.json (status complete | partial | aborted |
interrupted | failed; exit code 0 | 0 | 3 | 130 | 1). --resume --exp-id continues a run: a computed row complete in
per_image.csv is not recomputed (and C2 is then not rebuilt; C2 counts as complete only with its model identity in
probe_meta.json, which is written before the rows); --max-minutes stops before starting C2 (recorded as not run).
Memory guards (VOD-PREREG §3): --max-rss-gb (RSS and MPS driver), --min-free-pct 20, --max-swap-growth-mib 768.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import re
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research_reset.vodepth import tying as T  # noqa: E402
from research_reset.vodepth import p1 as P  # noqa: E402
from research_reset.vodepth import heal as H  # noqa: E402
from research_reset.vodepth import prune as PR  # noqa: E402
from depthModelMax.v5 import backend  # noqa: E402

USE_ASSETS = True                       # assets.setup() + environment() (tests switch this off)
EXP_ID = 'VOD-E013'
C1, C2 = 'C1', 'C2'
RESERVED = ('L', 'B', C1, C2)
INIT_SEED = 0
ARCH = 'vit_large'
GUARD_EVERY = 16                        # C2 feature pass: memory guards every this many images
REGISTRATION = ('VOD-PREREG Amendment 11, VOD-E013 probe calibration: description only, no decision attached; '
                'zero-shot probe reads are diagnostics (rule 3)')
PROBE_FIELDS = PR.PROBE_FIELDS          # config, alias, image, dataset, group, fold, lambda, g, n_patches, label_pixels
RESUME_FREE = ('resume', 'max_minutes', 'max_rss_gb', 'min_free_pct', 'max_swap_growth_mib')
LABEL_RE = re.compile(r'[^,:/=\s]+')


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
        last = re.sub(r'(-m )research_reset\.vodepth\.p1(?=\s|$)', r'\1research_reset.vodepth.calib', last, count=1)
        path.write_text(head + sep + last + '\n')


def _fmt(v):
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return json.dumps(v, default=P._jsonable)
    return v


def write_table(path: Path, rows: Sequence[dict]) -> None:
    """Atomic CSV (header = union of the row keys in first-seen order); lists as JSON, floats by repr (as p1)."""
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval='')
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})
    os.replace(tmp, path)


def _arch(text: Optional[str]) -> Optional[dict]:
    return json.loads(text) if text else None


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
    path = out / 'config.json'
    if not path.exists():
        return
    old = json.loads(path.read_text())
    new = json.loads(json.dumps(config, default=P._jsonable))
    diff = sorted(k for k in set(old) | set(new) if k not in RESUME_FREE and old.get(k) != new.get(k))
    if diff:
        raise SystemExit(f'--resume with a different configuration: {diff}')


def resolve_dir(text, root: Path) -> Path:
    """A path as given (absolute or relative to the working directory), else a name under the experiments root."""
    p = Path(str(text)).expanduser()
    if p.is_dir():
        return p
    q = Path(root) / str(text)
    if q.is_dir():
        return q
    raise FileNotFoundError(f'{text}: no such directory (also looked under {root})')


# --------------------------------------------------------------------------------------------------------------------
# C1: the null predictor
# --------------------------------------------------------------------------------------------------------------------
def null_g(y) -> float:
    """g_i(C1): SI-log RMSE of predicting 0 for the per-image mean-removed patch log depth (= its population std)."""
    y = np.asarray(y, np.float64)
    yc = y - float(np.mean(y))
    return P.si_log_rmse(np.zeros_like(yc), yc)


# --------------------------------------------------------------------------------------------------------------------
# C2: the randomly initialised ViT-L
# --------------------------------------------------------------------------------------------------------------------
def build_randinit(arch: str = ARCH, seed: int = INIT_SEED, custom: Optional[dict] = None,
                   dtype=torch.float32) -> torch.nn.Module:
    """tying.load_dinov2 without the load: the hub-default architecture (or `custom` kwargs, tiny tests only), built on
    the CPU right after torch.manual_seed(seed), so the initialisation is the constructor's own and reproducible."""
    torch.manual_seed(int(seed))
    model = T.build_vit('custom', **custom) if custom else T.build_vit(arch)
    return model.to(dtype).eval().requires_grad_(False)


def param_checksum(model: torch.nn.Module) -> dict:
    """sha256 over every state_dict tensor (sorted by name: name, shape, dtype, then the CPU bytes)."""
    h = hashlib.sha256()
    sd = model.state_dict()
    n = 0
    for name in sorted(sd):
        t = sd[name].detach().to('cpu').contiguous()
        h.update(f'{name}|{tuple(t.shape)}|{t.dtype}\n'.encode())
        h.update(t.numpy().tobytes())
        n += t.numel()
    return dict(sha256=h.hexdigest(), tensors=len(sd), elements=int(n))


def model_identity(model: torch.nn.Module, arch: str, seed: int, custom: Optional[dict]) -> dict:
    return dict(kind='random initialisation (no weights loaded)', arch='custom' if custom else arch,
                kwargs=dict(T.HUB_KW, **(custom or {})), init_seed=int(seed),
                init='DinoVisionTransformer constructor (init_weights) after torch.manual_seed(init_seed), CPU',
                weights=None, param_checksum=param_checksum(model), torch=torch.__version__,
                dinov2_code=T.dinov2_code_digest())


def probe_read(trunk: T.Trunk, probe, pa: dict, device, run: Optional[P.Run] = None,
               max_rss_gb: Optional[float] = None, every: int = GUARD_EVERY) -> dict:
    """heal.probe_g (p1.extract_features + p1.RidgeProbe.fit_predict on the probe folds), with the memory guards
    checked during the feature pass."""
    ridge = P.RidgeProbe([float(v) for v in str(pa['lambdas']).split(',') if str(v).strip()],
                         penalty=pa['ridge_penalty'])
    t0 = time.time()
    X = []
    for k, it in enumerate(probe.keep, 1):
        X.append(P.extract_features(trunk, it, device, pa['tap_norm']))
        if run is not None and (k % every == 0 or k == len(probe.keep)):
            P.check_guards(run, device, max_rss_gb)
            run.write_progress(phase='C2 features', images=k)
    fx = time.time() - t0
    res = ridge.fit_predict(X, [it.y for it in probe.keep], probe.folds)
    del X
    gc.collect()
    res['features_seconds'], res['probe_seconds'] = fx, time.time() - t0 - fx
    return res


# --------------------------------------------------------------------------------------------------------------------
# Protocol, reference and reused rows
# --------------------------------------------------------------------------------------------------------------------
@dataclass
class ProbeView:
    """The probe image list of a recorded protocol (id, family, group, fold, labelled patches), without any data;
    duck-typed for heal.closure_table and prune.paired_differences (ids, groups, fams, folds)."""
    ids: List[str]
    groups: List[str]
    fams: List[str]
    folds: List[int]
    n_patches: List[int]
    excluded: List[dict] = field(default_factory=list)

    @classmethod
    def from_protocol(cls, proto: dict) -> 'ProbeView':
        rows = proto.get('images') or []
        if not rows:
            raise ValueError('the recorded protocol lists no images')
        return cls([str(r[0]) for r in rows], [str(r[2]) for r in rows], [str(r[1]) for r in rows],
                   [int(r[3]) for r in rows], [int(r[4]) for r in rows])


def hash_without_model(proto: dict) -> str:
    """heal.protocol_hash with the model identity (weights_l_sha256) removed."""
    return H.protocol_hash(dict(proto, weights_l_sha256=None))


def l_identity(args, ref_dir: Path) -> dict:
    """The DINOv2-L identity of the reused L row: sha256 of the local .pth bytes (never deserialised) when a file is
    found (--weights-l, $VOD_DINOV2_L, p1.DEFAULT_L), else the reference's environment.json record."""
    path = P.find_weights(args.weights_l, P.DEFAULT_L, 'VOD_DINOV2_L')
    if args.weights_l and path is None:
        raise FileNotFoundError(f'--weights-l {args.weights_l} does not exist')
    if path is not None:
        return dict(sha256=T.sha256_file(path), source='file', path=str(path), bytes=path.stat().st_size,
                    deserialised=False)
    env = ref_dir / 'environment.json'
    sha = None
    if env.exists():
        sha = ((json.loads(env.read_text()).get('weights') or {}).get('dinov2_vitl14') or {}).get('sha256')
    return dict(sha256=sha, source=f'p1d_ref environment.json ({env}): no local DINOv2-L file found', path=None,
                deserialised=False)


def reference(ref_dir: Path, mine: dict) -> dict:
    ref = H.load_p1d_ref(ref_dir, mine)
    if ref['status'] != 'match' or ref.get('hash_mine') != ref.get('hash_ref'):
        raise ValueError(f'--p1d-ref {ref_dir}: {ref["status"]} ({ref["reason"]}); L and B are reused only under a '
                         'matching protocol')
    missing = [c for c in ('L', 'B') if c not in ref['per']]
    if missing:
        raise ValueError(f'--p1d-ref {ref_dir} has no complete rows for {missing}')
    return ref


@dataclass
class RowSpec:
    text: str
    dir: Path
    configs: List[Tuple[str, Optional[str]]]       # (config, alias)


def parse_rows(texts: Sequence[str], root: Path) -> List[RowSpec]:
    """'DIR[:CFG[=ALIAS][/CFG[=ALIAS]...]]' items, comma separated (module docstring)."""
    out = []
    for text in texts or []:
        for item in filter(None, (s.strip() for s in str(text).split(','))):
            d, sep, rest = item.rpartition(':')
            if not sep or Path(item).expanduser().is_dir() or (Path(root) / item).is_dir():
                d, rest = item, ''
            configs = []
            for part in filter(None, (s.strip() for s in rest.split('/'))):
                cfg, _, alias = part.partition('=')
                cfg, alias = cfg.strip(), alias.strip() or None
                if not cfg or (alias is not None and not LABEL_RE.fullmatch(alias)):
                    raise ValueError(f'--rows {item!r}: bad config/alias {part!r}')
                configs.append((cfg, alias))
            out.append(RowSpec(item, resolve_dir(d, root), configs))
    return out


def _dir_rows(d: Path, mine: dict, my_hash: str, ids: Sequence[str]) -> Tuple[Dict[str, Dict[str, float]], dict]:
    """Complete per-image rows of one probe directory, under this run's protocol (module docstring)."""
    if (d / 'probe_protocol.json').exists():
        rec = json.loads((d / 'probe_protocol.json').read_text())
        h = rec.get('hash')
        if h != my_hash or H.protocol_hash(rec.get('protocol') or {}) != h:
            raise ValueError(f'{d}: protocol hash {str(h)[:12]} != this run {my_hash[:12]} (or the recorded protocol '
                             'does not reproduce it); its rows cannot be reused')
        got: Dict[str, Dict[str, float]] = {}
        for r in P.read_csv(d / 'per_image.csv'):
            got.setdefault(r['config'], {})[r['image']] = float(r['g'])
        kind = 'probe'
    else:
        cfg = json.loads((d / 'config.json').read_text()) if (d / 'config.json').exists() else {}
        if cfg.get('cmd') != 'p1d':
            raise ValueError(f'{d}: neither a probe directory (probe_protocol.json) nor a p1.py p1d run')
        ref = H.load_p1d_ref(d, mine)
        if ref['status'] != 'match' or ref.get('hash_mine') != my_hash or ref.get('hash_ref') != my_hash:
            raise ValueError(f'{d}: {ref["status"]} ({ref["reason"]}); its rows cannot be reused')
        got, h, kind = ref['per'], ref['hash_ref'], 'p1d'
    complete = {c: {i: v[i] for i in ids} for c, v in got.items() if all(i in v for i in ids)}
    return complete, dict(dir=str(d), kind=kind, hash=h, incomplete=sorted(set(got) - set(complete)))


def load_rows(specs: Sequence[RowSpec], mine: dict, ids: Sequence[str], taken: Set[str],
              reserved: Sequence[str] = RESERVED) -> Tuple[Dict[str, Dict[str, float]], Dict[str, str], List[dict]]:
    """Per-image rows of --rows (or --c1/--c2 with reserved=()) by label; `taken` is updated with the new labels."""
    my_hash = H.protocol_hash(mine)
    per: Dict[str, Dict[str, float]] = {}
    source: Dict[str, str] = {}
    recs = []
    for spec in specs:
        complete, rec = _dir_rows(spec.dir, mine, my_hash, ids)
        used, skipped = [], []
        wanted = spec.configs or [(c, None) for c in complete]
        for cfg, alias in wanted:
            label = alias or cfg
            if cfg not in complete:
                raise ValueError(f'--rows {spec.text!r}: {spec.dir} has no complete row {cfg!r} '
                                 f'(complete: {sorted(complete)})')
            if label in taken or label in reserved:
                if spec.configs:
                    raise ValueError(f'--rows {spec.text!r}: label {label!r} is reserved or already used; give an '
                                     f'alias (CFG=ALIAS)')
                skipped.append(cfg)
                continue
            taken.add(label)
            per[label] = complete[cfg]
            source[label] = f'{spec.dir}:{cfg}'
            used.append(dict(config=cfg, label=label))
        recs.append(dict(rec, spec=spec.text, rows=used, skipped_name_taken=skipped))
    return per, source, recs


# --------------------------------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------------------------------
def calibration(per: Dict[str, Dict[str, float]], probe, labels: Sequence[str], draws: int, seed: int
                ) -> Tuple[List[dict], dict]:
    """G, its CI, G - G(L) (paired CI), excess = (G - G(L)) / (G(C2) - G(L)) and excess_c1 against C1, all over the
    same group-bootstrap draws (p1.group_bootstrap, as p1.probe_summary)."""
    ids = probe.ids
    order = [c for c in labels if c in per and all(i in per[c] for i in ids)]
    cols = {c: np.array([per[c][i] for i in ids], np.float64) for c in order}
    if not cols:
        return [], dict(draws=draws, seed=seed, denominators={})
    boot = P.group_bootstrap(probe.groups, cols, draws, seed, strata=probe.fams)
    G = {c: float(cols[c].mean()) for c in order}
    den = {}
    for anchor in (C2, C1):
        if 'L' in cols and anchor in cols:
            d = boot[anchor] - boot['L']
            ci = P.ci(d)
            den[anchor] = dict(point=G[anchor] - G['L'], ci=ci, ci_excludes_0=bool(ci[0] > 0 or ci[1] < 0))
    rows = []
    for c in order:
        r = dict(label=c, n_images=len(ids), G=G[c], G_ci=P.ci(boot[c]))
        if 'L' in cols:
            r.update(diff_vs_L=G[c] - G['L'], diff_vs_L_ci=P.ci(boot[c] - boot['L']))
            for anchor, key in ((C2, 'excess'), (C1, 'excess_c1')):
                if anchor not in den:
                    continue
                with np.errstate(divide='ignore', invalid='ignore'):
                    rb = (boot[c] - boot['L']) / (boot[anchor] - boot['L'])
                fin = np.isfinite(rb)
                pt = den[anchor]['point']
                r[key] = (G[c] - G['L']) / pt if pt != 0 else float('nan')
                r[f'{key}_ci'] = P.ci(rb[fin]) if fin.any() else None
                r[f'{key}_dropped_draws'] = int((~fin).sum())
                r[f'{key}_denominator_ci_excludes_0'] = den[anchor]['ci_excludes_0']
        rows.append(r)
    return rows, dict(draws=draws, seed=seed, denominators=den,
                      registered='excess (against C2); excess_c1 is an unregistered description')


def finish(run: P.Run, probe, per: Dict[str, Dict[str, float]], source: Dict[str, str], labels: Sequence[str],
           pa: dict) -> dict:
    """probe.csv, paired.csv, calibration.csv and rows_per_image.csv from the complete rows."""
    ids = probe.ids
    complete = {c: per[c] for c in labels if c in per and all(i in per[c] for i in ids)}
    table = H.closure_table(complete, probe, pa)
    rows = [dict(r, alias=r['config'], source=source.get(r['config'], ''))
            for r in P.probe_rows(dict(table, n_images=len(ids)))]
    write_table(run.out / 'probe.csv', rows)
    paired = PR.paired_differences(complete, probe, [(c, 'L') for c in complete if c != 'L'], pa['draws'],
                                   pa['boot_seed'])
    for p in paired:
        p.update(x_alias=p['x'], y_alias=p['y'])
    write_table(run.out / 'paired.csv', paired)
    cal, info = calibration(complete, probe, list(complete), pa['draws'], pa['boot_seed'])
    write_table(run.out / 'calibration.csv', [dict(r, source=source.get(r['label'], '')) for r in cal])
    fold = dict(zip(ids, probe.folds))
    meta = dict(zip(ids, zip(probe.fams, probe.groups)))
    write_table(run.out / 'rows_per_image.csv',
                [dict(label=c, source=source.get(c, ''), image=i, dataset=meta[i][0], group=meta[i][1], fold=fold[i],
                      g=v[i]) for c, v in complete.items() for i in ids])
    return dict(table=table, paired=paired, calibration=cal, calibration_info=info,
                G={c: float(np.mean([v[i] for i in ids])) for c, v in complete.items()})


# --------------------------------------------------------------------------------------------------------------------
# null / randinit
# --------------------------------------------------------------------------------------------------------------------
def _extra_rows(args, mine, ids, taken, own: str):
    per, source, recs = {}, {}, []
    root = args.experiments_root
    for label, text in ((C1, args.c1), (C2, args.c2)):
        if not text or label == own:
            continue
        p, s, r = load_rows([RowSpec(f'{text}:{label}', resolve_dir(text, root), [(label, None)])], mine, ids, taken,
                            reserved=())
        per.update(p)
        source.update(s)
        recs += r
    p, s, r = load_rows(parse_rows(args.rows, root), mine, ids, taken)
    per.update(p)
    source.update(s)
    return per, source, recs + r


def run_calib(run: P.Run, args, device, deadline: float) -> dict:
    own = C1 if args.cmd == 'null' else C2
    if args.cmd == 'null' and args.c1:
        raise ValueError('null computes C1; --c1 is for randinit and report')
    if args.cmd == 'randinit' and args.c2:
        raise ValueError('randinit computes C2; --c2 is for null and report')
    pa = PR.probe_params(args)
    probe = H.select_probe(Path(args.manifest), pa)
    ids = probe.ids
    kept = set(ids)
    run.log(f'probe: {len(probe.keep)} kept of {len(probe.items)} prepared ({probe.frames_eligible} eligible '
            f'dev_select; {len(probe.failures)} failed to load)')
    write_table(run.out / 'frames.csv', [dict(role='probe', id=it.frame.id, dataset=it.frame.dataset,
                                              group=it.frame.group, bucket=it.frame.bucket, path=str(it.frame.path),
                                              grid=list(it.grid), kept=int(it.frame.id in kept))
                                         for it in probe.items])
    ref_dir = resolve_dir(args.p1d_ref, args.experiments_root)
    lid = l_identity(args, ref_dir)
    mine = H.my_protocol(pa, probe, {'l': lid['sha256']})
    my_hash = H.protocol_hash(mine)
    ref = reference(ref_dir, mine)
    per: Dict[str, Dict[str, float]] = {c: ref['per'][c] for c in ('L', 'B')}
    source = {c: f'p1d_ref:{ref_dir}' for c in ('L', 'B')}
    run.log(f'p1d reference: {ref["status"]} ({ref["reason"]}); L identity from {lid["source"]}')
    taken = {'L', 'B', own}
    xper, xsource, recs = _extra_rows(args, mine, ids, taken, own)
    meta_path = run.out / 'probe_meta.json'
    meta: Dict[str, dict] = dict((json.loads(meta_path.read_text()).get('meta') or {})
                                 if run.resume and meta_path.exists() else {})
    ident = (meta.get(own) or {}).get('model_identity') if own == C2 else None

    def protocol_record():
        P.atomic_json(run.out / 'probe_protocol.json', dict(
            protocol=mine, hash=my_hash, hash_without_model=hash_without_model(mine), computed=own,
            model_identity=ident if own == C2 else 'none: zero predictor (no model, no fit)', l_identity=lid,
            ref={k: v for k, v in ref.items() if k != 'per'}, rows=recs, excluded=probe.excluded,
            load_failures=probe.failures, manifest_records_not_ok=probe.skipped, registration=REGISTRATION))

    protocol_record()
    prior = P.read_csv(run.out / 'per_image.csv') if run.resume else []
    mine_rows: Dict[str, float] = {}
    for r in prior:
        if r['config'] == own:
            mine_rows[r['image']] = float(r['g'])
    if own == C2 and ident is None:
        # Review fix: C2 rows are reused only together with their model identity (probe_meta.json, written before the
        # rows below); rows without it are recomputed (later rows win in every reader), never reported unidentified.
        mine_rows = {}
    not_run: List[str] = []
    sink = run.sink('per_image.csv', PROBE_FIELDS)
    if all(i in mine_rows for i in ids):
        run.log(f'{own}: complete rows found in per_image.csv (resume); not recomputed')
    elif time.time() > deadline:
        not_run.append(own)
    else:
        t0 = time.time()
        if own == C1:
            g = np.array([null_g(it.y) for it in probe.keep])
            lam = {f: '' for f in set(probe.folds)}
            meta[own] = dict(predictor='zero (mean-removed patch log depth)', model=None, fit=None,
                             seconds=time.time() - t0)
        else:
            custom = _arch(args.arch_l)
            base = build_randinit(ARCH, args.init_seed, custom)
            ident = model_identity(base, ARCH, args.init_seed, custom)
            protocol_record()
            run.log(f'C2: random {ident["arch"]} (seed {args.init_seed}), param sha256 '
                    f'{ident["param_checksum"]["sha256"][:16]}, {ident["param_checksum"]["elements"]:,} elements')
            base = base.to(device)
            depth = len(base.blocks)
            trunk = T.TyingBuilder(base).build(T.variant('L', depth))
            info = T.describe(trunk)
            res = probe_read(trunk, probe, pa, device, run, args.max_rss_gb)
            del trunk, base
            P.free(device)
            g, lam = res['g'], res['lam']
            meta[own] = dict(model_identity=ident, unique_params=info['unique_params'], taps=info['taps'],
                             lambdas=res['lam'], lambda_at_grid_edge=res['lam_at_grid_edge'], inner=res['inner'],
                             features_seconds=res['features_seconds'], probe_seconds=res['probe_seconds'],
                             seconds=time.time() - t0, device=str(device))
        P.atomic_json(meta_path, dict(meta=meta))        # before the rows (review fix): complete rows imply the meta
        for it, f, gi in zip(probe.keep, probe.folds, g):
            mine_rows[it.frame.id] = float(gi)
            sink.write(dict(config=own, alias=own, image=it.frame.id, dataset=it.frame.dataset, group=it.frame.group,
                            fold=f, **{'lambda': lam[f]}, g=float(gi), n_patches=len(it.y),
                            label_pixels=it.label_pixels))
        run.log(f'{own}: G = {float(np.mean(g)):.5f} ({time.time() - t0:.0f}s)')
    P.check_guards(run, device, args.max_rss_gb)
    if all(i in mine_rows for i in ids):
        per[own], source[own] = mine_rows, 'computed'
    per.update(xper)
    source.update(xsource)
    labels = ['L', 'B', C1, C2] + [c for c in xper if c not in RESERVED]
    run.write_progress(phase='tables', done=sorted(per))
    out = finish(run, probe, per, source, labels, pa)
    return dict(phase=f'VOD-E013 {own}', registration=REGISTRATION, diagnostic_only=True, computed=own,
                n_images=len(ids), n_groups=len(set(zip(probe.fams, probe.groups))), excluded=probe.excluded,
                load_failures=probe.failures, frames_eligible=probe.frames_eligible, protocol_hash=my_hash,
                protocol_hash_without_model=hash_without_model(mine), l_identity=lid,
                model_identity=ident if own == C2 else None, p1d_ref={k: v for k, v in ref.items() if k != 'per'},
                rows=recs, sources=source, meta=meta, not_run=not_run, complete=not not_run and own in per, **out)


# --------------------------------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------------------------------
def run_report(run: P.Run, args) -> dict:
    root = args.experiments_root
    c2_dir = resolve_dir(args.c2, root)
    rec = json.loads((c2_dir / 'probe_protocol.json').read_text())
    mine = rec.get('protocol') or {}
    my_hash = H.protocol_hash(mine)
    if rec.get('hash') != my_hash:
        raise ValueError(f'--c2 {c2_dir}: the recorded protocol does not reproduce its hash')
    probe = ProbeView.from_protocol(mine)
    ids = probe.ids
    write_table(run.out / 'frames.csv', [dict(role='probe', id=i, dataset=f, group=g, fold=k, n_patches=n, kept=1)
                                         for i, f, g, k, n in zip(ids, probe.fams, probe.groups, probe.folds,
                                                                  probe.n_patches)])
    ref_dir = resolve_dir(args.p1d_ref, root)
    ref = reference(ref_dir, mine)
    per: Dict[str, Dict[str, float]] = {c: ref['per'][c] for c in ('L', 'B')}
    source = {c: f'p1d_ref:{ref_dir}' for c in ('L', 'B')}
    taken = {'L', 'B'}
    recs = []
    for label, text in ((C2, args.c2), (C1, args.c1)):
        if not text:
            continue
        p, s, r = load_rows([RowSpec(f'{text}:{label}', resolve_dir(text, root), [(label, None)])], mine, ids, taken,
                            reserved=())
        per.update(p)
        source.update(s)
        recs += r
    p, s, r = load_rows(parse_rows(args.rows, root), mine, ids, taken)
    per.update(p)
    source.update(s)
    recs += r
    pa = dict(draws=args.draws, boot_seed=args.boot_seed)
    P.atomic_json(run.out / 'probe_protocol.json', dict(
        protocol=mine, hash=my_hash, hash_without_model=hash_without_model(mine), computed=None,
        protocol_from=str(c2_dir), model_identity={C2: rec.get('model_identity')}, l_identity=rec.get('l_identity'),
        ref={k: v for k, v in ref.items() if k != 'per'}, rows=recs, registration=REGISTRATION))
    labels = ['L', 'B', C1, C2] + [c for c in p if c not in RESERVED]
    run.write_progress(phase='tables', done=sorted(per))
    out = finish(run, probe, per, source, labels, pa)
    return dict(phase='VOD-E013 report', registration=REGISTRATION, diagnostic_only=True, computed=None,
                n_images=len(ids), n_groups=len(set(zip(probe.fams, probe.groups))), protocol_hash=my_hash,
                protocol_hash_without_model=hash_without_model(mine), protocol_from=str(c2_dir),
                c2_model_identity=rec.get('model_identity'), l_identity=rec.get('l_identity'),
                p1d_ref={k: v for k, v in ref.items() if k != 'per'}, rows=recs, sources=source,
                not_run=[], complete=True, **out)


# --------------------------------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------------------------------
def execute(args, argv: Sequence[str]) -> int:
    base_env = _base_env()
    torch.manual_seed(args.seed)          # global seed; C2's initialisation seed is set just before construction
    if args.resume and args.exp_id:
        _check_resume_config(args.experiments_root / f'{args.exp_id}_{args.name}', vars(args))
    out = P.allocate_dir(args.exp_id, args.name, args.resume, args.experiments_root)
    run = Run(out, argv, dict(vars(args)), args.resume)
    status, result, rc = 'failed', {}, 1
    deadline = run.t0 + args.max_minutes * 60 if args.max_minutes else float('inf')
    use = lambda v: None if v is None or v < 0 else v     # noqa: E731
    run.limits.update(min_free_pct=use(args.min_free_pct), max_swap_growth_mib=use(args.max_swap_growth_mib),
                      swap0_mib=P.mac_memory()[0])
    try:
        # null and report never touch an accelerator; randinit: an unavailable MPS raises (no silent fallback)
        device = backend.select_device(args.device) if args.cmd == 'randinit' else torch.device('cpu')
        if device.type == 'cpu':
            run.log('device cpu')
        env_path = out / ('environment.json' if not (args.resume and (out / 'environment.json').exists())
                          else f'environment.resume{int(run.t0)}.json')
        P.atomic_json(env_path, P.environment(device, {}, [], dict(dtype='float32', weights_loaded=False,
                                                                   **_code_extra()), base_env))
        if args.cmd == 'report':
            result = run_report(run, args)
        else:
            result = run_calib(run, args, device, deadline)
        status = 'complete' if result.get('complete') and not result.get('not_run') else 'partial'
        rc = 0
    except P.GuardError as e:
        status, rc = 'aborted', 3
        result = dict(error=str(e), progress=dict(run.progress_state))
        print(f'GUARD: {e}', file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        status, rc = 'interrupted', 130
        result = dict(error='KeyboardInterrupt', progress=dict(run.progress_state))
    except Exception as e:      # noqa: BLE001  (status and traceback recorded, non-zero exit)
        status, rc = 'failed', 1
        result = dict(error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        if not (out / 'environment.json').exists():
            try:
                P.atomic_json(out / 'environment.json',
                              P.environment(torch.device('cpu'), {}, [], {'early_exit': status}, base_env))
            except Exception as e:      # noqa: BLE001
                print(f'environment.json not written: {e}', file=sys.stderr, flush=True)
        summary = dict(status=status, command=args.cmd, experiment=out.name, elapsed_s=time.time() - run.t0,
                       memory=backend.memory_report(torch.device('cpu')), result=result)
        P.atomic_json(out / 'summary.json', summary)
        run.write_progress(status=status)
        run.log(f'calib {args.cmd} {status}: {out}')
        run.close()
    return rc


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog='python -m research_reset.vodepth.calib', description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p, name):
        p.add_argument('--p1d-ref', required=True, help='VOD-E004_p1d_probe directory (L and B reused if it matches)')
        p.add_argument('--c1', default=None, help='a calib null directory (its C1 row, under an equal protocol)')
        p.add_argument('--c2', default=None, help='a calib randinit directory (its C2 row, under an equal protocol)')
        p.add_argument('--rows', action='append', default=[],
                       help="DIR[:CFG[=ALIAS][/CFG[=ALIAS]...]], comma separated, repeatable (module docstring)")
        p.add_argument('--exp-id', default=EXP_ID, help=f'VOD-E### (default {EXP_ID}, the registered ID)')
        p.add_argument('--name', default=name)
        p.add_argument('--resume', action='store_true')
        p.add_argument('--max-minutes', type=float, default=None, help='stop before starting C2 after this')
        p.add_argument('--max-rss-gb', type=float, default=24.0)
        p.add_argument('--min-free-pct', type=float, default=P.MIN_FREE_PCT)
        p.add_argument('--max-swap-growth-mib', type=float, default=P.MAX_SWAP_GROWTH_MIB)
        p.add_argument('--seed', type=int, default=0, help='global torch seed (not the C2 initialisation seed)')
        p.add_argument('--draws', type=int, default=10000)
        p.add_argument('--boot-seed', type=int, default=P.BOOT_SEED)
        p.add_argument('--experiments-root', type=Path, default=P.EXPERIMENTS, help=argparse.SUPPRESS)

    def protocol(p):
        p.add_argument('--manifest', type=Path, required=True, help='cohort frames.jsonl')
        p.add_argument('--tokens', type=int, default=1200)
        p.add_argument('--tap-norm', default='ln', choices=('ln', 'none', 'final'))
        p.add_argument('--weights-l', default=None,
                       help='DINOv2-L .pth whose sha256 identifies the reused L row (hashed, never loaded; default '
                            '$VOD_DINOV2_L, then p1.DEFAULT_L, else the reference environment.json record)')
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

    n = sub.add_parser('null', help='C1: zero predictor on the registered P1d probe labels (CPU, no model)')
    common(n, 'C1_null')
    protocol(n)
    r = sub.add_parser('randinit', help='C2: registered P1d probe read of a randomly initialised ViT-L')
    common(r, 'C2_randinit')
    protocol(r)
    r.add_argument('--device', default='mps', choices=('mps', 'cpu'))
    r.add_argument('--init-seed', type=int, default=INIT_SEED, help='torch.manual_seed before construction (0)')
    r.add_argument('--arch-l', default=None, help=argparse.SUPPRESS)   # JSON DinoVisionTransformer kwargs (tests)
    s = sub.add_parser('report', help='calibration table from recorded rows (no data, no model)')
    common(s, 'calib_report')
    return ap


def main(argc: int, *argv: str) -> int:
    args = build_parser().parse_args(list(argv[1:]))
    if args.cmd == 'report' and not args.c2:
        raise SystemExit('calib report needs --c2 (its recorded protocol is the report protocol)')
    return execute(args, list(argv[1:]))


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
