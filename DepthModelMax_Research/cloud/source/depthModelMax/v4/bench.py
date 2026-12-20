"""Registry-aware loading, exclusion handling, pretrained benchmark and ranking.

``load_candidate`` turns a registry id into a ready estimator or an explicit exclusion (missing/mismatched checkpoint, import
failure, failed forward pass) with the reason: a candidate that cannot be loaded safely is excluded, never substituted.
Verified hashes are cached in ``runs/_v4/verified_checkpoints.json`` keyed by (path, size, mtime) so a 1.5 GB file is
hashed once.
"""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import registry
from .common import Paths, read_json, write_json


@dataclass
class Loaded:
    id: str
    estimator: Any = None
    exclusion: Optional[str] = None
    status: Optional[Dict[str, Any]] = None
    load_seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.estimator is not None


def verified_status(P: Paths, candidate_id: str) -> registry.Status:
    """Checkpoint status with the SHA-256 computed once per (path, size, mtime)."""
    cache_path = P.state / 'verified_checkpoints.json'
    cache = read_json(cache_path, {}) or {}
    quick = registry.verify(candidate_id, P.hf, compute_hash=False)
    if not quick.path:
        return quick
    p = Path(quick.path)
    key = f'{p}:{p.stat().st_size}:{int(p.stat().st_mtime)}'
    if cache.get(candidate_id, {}).get('key') == key:
        return registry.Status(candidate_id, 'verified', 'SHA-256 matches the official file (cached)', str(p), cache[candidate_id]['sha256'],
                               registry.get(candidate_id).sha256)
    st = registry.verify(candidate_id, P.hf, compute_hash=True)
    if st.ok:
        cache[candidate_id] = {'key': key, 'sha256': st.sha256}
        write_json(cache_path, cache)
    return st


def module_available(name: str, extra_path: Optional[Path] = None) -> Tuple[bool, str]:
    import sys
    if extra_path is not None and extra_path.is_dir() and str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))
    try:
        importlib.import_module(name)
        return True, ''
    except Exception as error:  # noqa: BLE001  any import failure (missing dependency, CUDA extension) excludes the candidate
        return False, f'{type(error).__name__}: {error}'


def load_candidate(P: Paths, candidate_id: str, device: Any, **kw: Any) -> Loaded:
    """Estimator for a registry id, or an exclusion with the reason."""
    registry.require_enabled(candidate_id)
    from . import estimators
    spec = registry.get(candidate_id)
    st = verified_status(P, candidate_id)
    if not st.ok:
        return Loaded(candidate_id, exclusion=f'checkpoint {st.state}: {st.reason}', status=st.to_dict())
    code_dir = P.third_party / 'Metric3D' if spec.family == 'metric3d' else None
    ok, why = module_available(spec.module, code_dir)
    if not ok:
        return Loaded(candidate_id, exclusion=f'official code not importable ({why}); install: {spec.pip_hint}', status=st.to_dict())
    t0 = time.time()
    try:
        if spec.family == 'moge':
            est = estimators.build_adapter('moge', device, checkpoint=Path(st.path), version=spec.version, name=candidate_id, **kw)
        elif spec.family in ('da3', 'unidepth'):
            est = estimators.build_adapter(spec.family, device, repo_or_dir=str(Path(st.path).parent), name=candidate_id, **kw)   # local snapshot: no hub lookup offline
        else:
            est = estimators.build_adapter('metric3d', device, checkpoint=Path(st.path), code_dir=code_dir, name=candidate_id, **kw)
    except Exception as error:  # noqa: BLE001
        return Loaded(candidate_id, exclusion=f'load failed: {type(error).__name__}: {error}', status=st.to_dict())
    return Loaded(candidate_id, estimator=est, status=st.to_dict(), load_seconds=time.time() - t0)


def load_student(P: Paths, cfg: Any, checkpoint: Optional[Path], device: Any, num_tokens: Optional[int] = None):
    """GPSD estimator from a V4 checkpoint (``best.pt``). No teacher is touched."""
    registry.require_enabled(cfg.model.student)
    if cfg.teacher:
        registry.require_enabled(cfg.teacher)
    import torch
    from moge.model.v2 import MoGeModel
    from .gpsd import GPSDEstimator, GPSDStudent
    st = verified_status(P, cfg.model.student)
    if not st.ok:
        raise RuntimeError(f'{cfg.model.student}: {st.reason}')
    base = MoGeModel.from_pretrained(st.path).to(device)
    student = GPSDStudent(base, cfg.model)
    meta: Dict[str, Any] = {'pretrained': st.to_dict()}
    if checkpoint is not None:
        from .common import sha256_file
        checksum = checkpoint.with_name(checkpoint.name + '.sha256')
        if not checksum.is_file() or checksum.read_text().strip() != sha256_file(checkpoint):
            raise RuntimeError(f'{checkpoint}: checkpoint checksum is missing or mismatched')
        blob = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if blob.get('config_digest') != cfg.digest() or blob.get('best_step', 0) <= 0 or not blob.get('optimization_occurred'):
            raise RuntimeError(f'{checkpoint}: wrong config or checkpoint is an untrained parent fallback')
        missing, unexpected = student.load_state_dict(blob['model'], strict=False)
        if unexpected or missing:
            raise RuntimeError(f'{checkpoint}: state mismatch (missing {missing[:3]}, unexpected {unexpected[:3]})')
        meta['checkpoint'] = {'path': str(checkpoint), 'step': blob.get('step'), 'config_digest': blob.get('config_digest')}
    est = GPSDEstimator(student, device, num_tokens=num_tokens or cfg.train.tokens_eval, name=cfg.id)
    return est, meta


def eval_matrix(spec: registry.CandidateSpec) -> List[Tuple[str, str]]:
    """(protocol, camera) combinations a model can honestly be evaluated under."""
    cams = ['known'] if spec.requires_intrinsics else ['unknown', 'known']
    return [(p, c) for p in ('common', 'native') for c in cams]


def rank(results: Dict[str, Dict[str, Any]], protocol: str = 'common', camera: str = 'unknown') -> List[Tuple[str, float]]:
    """Candidates sorted by development-validation selection score (lower is better) under one protocol. Models that were
    not evaluated under it (or have an infinite/missing score) are left out; nothing is imputed."""
    rows = []
    for cid, r in results.items():
        e = (r.get('evals') or {}).get(f'{protocol}/{camera}')
        if e and e.get('score') is not None and e['score'] < float('inf'):
            rows.append((cid, float(e['score'])))
    return sorted(rows, key=lambda x: x[1])


def strongest_eligible(results: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """The baseline fallback: best common/unknown score among models that support an unknown camera."""
    ranked = rank(results, 'common', 'unknown')
    return ranked[0][0] if ranked else None


def sanity(pred: Any) -> List[str]:
    """Output validity checks of one prediction (empty list = passed)."""
    import torch
    errs = []
    d = pred.depth
    if d.ndim != 2:
        errs.append(f'depth has {d.ndim} dims')
    if not bool(torch.isfinite(d).all()):
        errs.append('non-finite depth')
    v = pred.valid
    if float(v.float().mean()) < 0.3:
        errs.append(f'only {float(v.float().mean()):.0%} of pixels valid')
    elif not (0.05 < float(d[v].median()) < 500):
        errs.append(f'median depth {float(d[v].median()):.3f} m is implausible (unit problem?)')
    return errs


def benchmark_candidate(P: Paths, candidate_id: str, dev_sets: Sequence[Any], device: Any, max_images: Optional[int] = None,
                        combos: Optional[Sequence[Tuple[str, str]]] = None, profile: bool = True) -> Dict[str, Any]:
    """Evaluate one registry candidate under every honest (protocol, camera) combination + compute profile."""
    import numpy as np
    from .evaluation import evaluate_sets, profile_estimator
    spec = registry.get(candidate_id)
    ld = load_candidate(P, candidate_id, device)
    out: Dict[str, Any] = {'id': candidate_id, 'spec': spec.to_dict(), 'checkpoint': ld.status, 'load_seconds': ld.load_seconds}
    if not ld.ok:
        out['excluded'] = ld.exclusion
        return out
    est = ld.estimator
    out['evals'] = {}
    # one forward pass sanity check on a real dev image
    es0 = dev_sets[0]
    rgb_arr, _ = es0.open()
    K = es0.intrinsics() if spec.requires_intrinsics else None
    errs = sanity(est.predict(np.asarray(rgb_arr[int(es0.rows[0])]), K))
    out['forward_pass_check'] = errs or 'passed'
    if errs:
        out['excluded'] = f'forward pass produced invalid output: {errs}'
        return out
    for protocol, camera in (combos or eval_matrix(spec)):
        out['evals'][f'{protocol}/{camera}'] = evaluate_sets(est, dev_sets, protocol, camera, device, max_images)
    if profile:
        out['profile'] = profile_estimator(est, (384, 512), device, es0.intrinsics() if spec.requires_intrinsics else None)
    return out
