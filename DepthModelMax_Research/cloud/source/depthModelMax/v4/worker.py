"""Worker for every non-training job: ``python -m depthModelMax.v4.worker RUN/_v4/jobs/<id>/job.json``.

Kinds: bench (one registry candidate on development validation), eval (A0 / A0S official student, or a learned checkpoint,
on development validation), teacher (one shard of the teacher cache), test (ONE-SHOT held-out evaluation after the
selection is frozen), export. Each writes ``result.json`` atomically in its job directory and exits with a classified
exit code (``common``). The worker owns its GPU through ``gpu.acquire`` for its lifetime.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

from .common import (EXIT_BAD_USAGE, EXIT_DATA, EXIT_FAILED, EXIT_OK, DataIntegrityError, Paths, classify_exception, git_identity, now,
                     read_json, register_worker_launch, sha256_file, write_json)


def compact_eval(ev: Dict[str, Any]) -> Dict[str, Any]:
    """Summary of ``evaluate_sets`` output without per-image rows."""
    keep = ('abs_rel', 'rmse', 'd1', 'aligned_abs_rel', 'scale_bias', 'scale_spread_log', 'edge_abs_rel', 'edge_f1', 'normal_err_deg', 'normal_11',
            'abs_rel_by_distance', 'abs_rel_by_range', 'images', 'skipped_images', 'scenes', 'pred_valid_fraction',
            'model_mask_valid_fraction', 'per_scene_abs_rel', 'status', 'why',
            'abs_rel_zoe_cap', 'rmse_zoe_cap', 'd1_zoe_cap', 'identity', 'depth_range_m', 'coverage', 'validity_policy')
    return {'score': ev.get('score'), 'abs_rel_by_domain': ev.get('abs_rel_by_domain'), 'protocol': ev.get('protocol'), 'camera': ev.get('camera'),
            'seconds': ev.get('seconds'), 'sets': {k: {kk: vv for kk, vv in v.items() if kk in keep} for k, v in ev['sets'].items()}}


def per_image_by_domain(ev: Dict[str, Any], sets: List[Any]) -> Dict[str, Any]:
    out = {}
    for es in sets:
        result = ev['sets'][es.name]
        out[es.score_key] = {'expected_ids': result.get('expected_ids', []), 'identity': result.get('identity'),
                             'records': result.get('per_image', []), 'failures': result.get('coverage', {}).get('failures', [])}
    return out


def selection_sets(sets: List[Any]) -> List[Any]:
    from .selection import SELECTION_DOMAINS
    out = [s for s in sets if s.score_key in SELECTION_DOMAINS]
    if {s.score_key for s in out} != set(SELECTION_DOMAINS):
        raise DataIntegrityError(f'evaluation sets lack selection domains: have {sorted(s.score_key for s in out)}, need {list(SELECTION_DOMAINS)}')
    return out


# ---------------------------------------------------------------------------

def run_bench(P: Paths, job: Dict[str, Any], jd: Path, device: Any, ctx: Dict[str, Any]) -> Dict[str, Any]:
    from . import bench, config as C, registry
    registry.require_enabled(job['spec']['model'], C.campaign_from_dict(ctx['campaign']).enabled_models)
    from .config import DataSpec
    from .datasets import dev_sets
    sets = selection_sets(dev_sets(P.data, DataSpec()))
    res = bench.benchmark_candidate(P, job['spec']['model'], sets, device)
    out: Dict[str, Any] = {k: res.get(k) for k in ('id', 'excluded', 'forward_pass_check', 'load_seconds', 'profile', 'checkpoint')}
    out['spec'] = {k: res['spec'][k] for k in ('id', 'name', 'license', 'camera', 'output', 'unit', 'version', 'code_commit', 'sha256', 'params_documented')}
    out['evals'] = {}
    for key, ev in (res.get('evals') or {}).items():
        out['evals'][key] = compact_eval(ev)
        if ev.get('sets'):
            path = jd / f'per_image_{key.replace("/", "_")}.json'
            write_json(path, per_image_by_domain(ev, sets))
            out['evals'][key]['per_image_path'] = str(path)
    out['dev_score_common_unknown'] = (out['evals'].get('common/unknown') or {}).get('score')
    return out


def official_student(P: Paths, student: str, tokens: int, device: Any):
    from . import bench
    ld = bench.load_candidate(P, student, device, num_tokens=tokens)
    if not ld.ok:
        raise DataIntegrityError(f'{student}: {ld.exclusion}')
    return ld.estimator, {'pretrained': ld.status}


def gate_diagnostics(est: Any, sets: List[Any], device: Any, per_set: int = 40) -> Dict[str, Any]:
    """Does the learned gate predict where the local residual helps? Reliability + error-vs-coverage on dev images."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from . import losses as L
    from .evaluation import feed_image
    from .gpsd import cam_features_batch
    from .selection import error_vs_coverage, reliability
    from .integrity import gate_collapsed
    probs, outs, benefit_px, err_px, gate_all, correction_all = [], [], [], [], [], []
    stu = est.student
    for es in sets:
        rgb_arr, depth_arr = es.open()
        rows = es.rows[np.linspace(0, len(es.rows) - 1, min(per_set, len(es.rows))).astype(int)]
        lo, hi = es.depth_range
        for r in rows:
            gt = torch.from_numpy(np.asarray(depth_arr[int(r)], dtype=np.float32)).to(device)
            img, _ = feed_image(np.asarray(rgb_arr[int(r)]), 'common', es.intrinsics(), device)
            with torch.no_grad():
                cam, _ = cam_features_batch([None], img.shape[-2], img.shape[-1], device)
                o = stu(img[None], est.num_tokens, fov_x=None, cam=cam, autocast_dtype=torch.float16 if est.use_fp16 else None)
            if o.get('delta_local') is None:
                return {'available': False}
            size = gt.shape
            up = lambda t: F.interpolate(t.float(), size, mode='bilinear', align_corners=False)[:, 0]
            lb = up((o['log_depth_base'] + o['delta_global'][:, None, None])[:, None])
            dl, gate = up(o['delta_local']), up(o['gate'])
            m = (gt >= lo) & (gt <= hi)
            if bool(m.any()):
                gate_all.append(gate[0][m].cpu().numpy())
                correction_all.append((gate[0] * dl[0]).abs()[m].cpu().numpy())
            tgt, w = L.risk_target(lb, dl[:, None], gt[None], m[None])
            sel = (w[:, 0] > 0.5) & m[None]
            if bool(sel.any()):
                probs.append(gate[sel].cpu().numpy())
                outs.append(tgt[:, 0][sel].cpu().numpy())
                lg = torch.log(gt.clamp_min(1e-3))
                gain = ((lb[0] - lg).abs() - (lb[0] + dl[0] - lg).abs())[sel[0]]
                benefit_px.append(gain.cpu().numpy())
                err_px.append(((lb[0] + gate[0] * dl[0] - lg).abs())[sel[0]].cpu().numpy())
    if not probs:
        return {'available': False, 'collapsed': True, 'note': 'no pixels where the local residual is non-trivial'}
    p, y, gain, err = (np.concatenate(x) for x in (probs, outs, benefit_px, err_px))
    gate_mean = float(np.concatenate(gate_all).mean())
    correction = float(np.concatenate(correction_all).mean())
    corr = float(np.corrcoef(p, gain)[0, 1]) if p.std() > 1e-6 and gain.std() > 1e-9 else None
    return {'available': True, 'pixels': int(p.size), 'reliability': reliability(p, y), 'corr_gate_vs_benefit': corr,
            'error_vs_coverage_by_gate_confidence': error_vs_coverage(p, err), 'gate_mean': gate_mean,
            'mean_abs_log_correction': correction, 'collapsed': gate_collapsed(gate_mean, correction),
            'positive_rate': float(y.mean())}


def run_eval(P: Paths, job: Dict[str, Any], jd: Path, device: Any, ctx: Dict[str, Any]) -> Dict[str, Any]:
    from . import bench, config as C
    from .config import DataSpec
    from .datasets import dev_sets
    from .evaluation import evaluate_sets, profile_estimator
    cid = job['spec']['cid']
    cfg = None
    sets = selection_sets(dev_sets(P.data, DataSpec()))
    if job['spec'].get('official'):
        est, meta = official_student(P, job['spec']['student'], 1800, device)
    else:
        cfg = C.load_frozen(Path(ctx['candidates'][cid]['config_path']))
        ck = Path(job['spec']['checkpoint'])
        est, meta = bench.load_student(P, cfg, ck, device)
        meta['checkpoint_sha256'] = sha256_file(ck)
        meta['config_digest'] = cfg.digest()
    ev = evaluate_sets(est, sets, 'common', 'unknown', device)
    out: Dict[str, Any] = {'cid': cid, 'score': ev['score'], 'abs_rel_by_domain': ev['abs_rel_by_domain'], 'provenance': meta,
                           'primary': compact_eval(ev), 'git': git_identity()}
    pi = jd / 'per_image.json'
    write_json(pi, per_image_by_domain(ev, sets))
    out['per_image_path'] = str(pi)
    kn = evaluate_sets(est, sets, 'common', 'known', device, keep_per_image=False)
    out['known_camera'] = compact_eval(kn)
    out['profile'] = profile_estimator(est, (384, 512), device)
    if cfg is not None and cfg.model.local == 'gated':
        out['gate_diagnostics'] = gate_diagnostics(est, sets, device)
    return out


def run_teacher(P: Paths, job: Dict[str, Any], jd: Path, device: Any, ctx: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    from . import bench, teacher as T
    from .config import DataSpec
    from .config import campaign_from_dict
    from ..v3 import data as v3data
    spec = DataSpec()
    tid, shard, shards = job['spec']['teacher'], job['spec']['shard'], job['spec']['shards']
    ccfg = campaign_from_dict(ctx['campaign'])
    from . import registry
    registry.require_enabled(tid, ccfg.enabled_models)
    train, val, _, _ = v3data.build(P.data, spec.datasets, spec.split_seed, spec.max_val, spec.nyu_guard, 0)
    expected = T.expected_shards(P, tid, train, val, spec, shards)
    ld = bench.load_candidate(P, tid, device)
    if not ld.ok:
        raise DataIntegrityError(f'teacher {tid} cannot be loaded: {ld.exclusion}')
    alloc = {s.name: sum(len(i['row_selection']) for i in expected[s.name].values()) for s in train}
    est_gb = sum(alloc[s.name] * int(s.meta['height']) * int(s.meta['width']) * 5 for s in train) / 2**30
    if est_gb > ccfg.max_teacher_cache_gb:
        raise OSError(28, f'declared teacher subset needs {est_gb:.2f} GiB, exceeding the cache limit; do not silently change the subset')
    from .storage import require_space
    require_space(P.teacher_cache, int(est_gb * 2**30))
    summary = {}
    from .teacher import build_shard
    for s in train:
        key = f'shard{shard}of{shards}'
        identity = expected[s.name][key]
        rows = np.asarray(identity['row_selection'], dtype=np.int64)
        out_dir = P.teacher_cache / tid / s.name / key
        if (out_dir / 'COMPLETE').exists():
            T.verify_shard(out_dir, identity)
            summary[s.name] = {'status': 'already complete', 'entries': len(rows)}
            continue
        summary[s.name] = build_shard(ld.estimator, s, rows, out_dir, identity, device)
        if summary[s.name]['status'] != 'ok':
            raise RuntimeError(f'teacher shard interrupted: {summary[s.name]}')
    return {'status': 'ok', 'teacher': tid, 'shard': shard, 'summary': summary, 'estimated_gb': round(est_gb, 2)}


def run_test(P: Paths, job: Dict[str, Any], jd: Path, device: Any, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Held-out evaluation. One shot: refuses without a frozen selection with the same digest, refuses to run twice."""
    from . import bench, config as C, registry
    from .datasets import test_sets
    from .evaluation import evaluate_sets, profile_estimator
    tag = job['spec']['tag']
    if tag in registry.REGISTRY:
        registry.require_enabled(tag, C.campaign_from_dict(ctx['campaign']).enabled_models)
    if tag in ('A0S', 'A7'):
        raise DataIntegrityError(f'{tag}: EXCLUDED by the initial campaign model scope')
    sel = read_json(P.state / 'selection.json')
    if not sel or sel['selection'].get('digest') != job['spec']['selection_digest']:
        raise DataIntegrityError('held-out test is locked: no frozen selection with this digest')
    done = P.state / 'test_done' / f'{tag}.json'
    prior = read_json(done)
    if prior is not None:
        previous = prior.get('result')
        if previous is not None and previous.get('selection_digest') == job['spec']['selection_digest']:
            return previous  # replay the one-shot result, even if an earlier attempt also wrote result.json
        raise DataIntegrityError(f'{tag}: existing held-out result does not match the frozen selection: {done}')
    sets = selection_sets(test_sets(P.data))
    if tag in registry.REGISTRY:
        ld = bench.load_candidate(P, tag, device)
        if not ld.ok:
            raise DataIntegrityError(f'{tag}: {ld.exclusion}')
        est, meta = ld.estimator, {'pretrained': ld.status}
    elif tag in ('A0', 'A0S'):
        est, meta = official_student(P, 'moge2_vits_normal' if tag == 'A0S' else 'moge2_vitb_normal', 1800, device)
    else:
        cfg = C.load_frozen(Path(ctx['candidates'][tag]['config_path']))
        ck = Path(ctx['candidates'][tag]['best_ckpt'])
        est, meta = bench.load_student(P, cfg, ck, device)
        meta.update(checkpoint_sha256=sha256_file(ck), config_digest=cfg.digest())
    spec = registry.REGISTRY.get(tag)
    needs_k = bool(spec and spec.requires_intrinsics)
    cams = ['known'] if needs_k else ['unknown', 'known']
    out: Dict[str, Any] = {'tag': tag, 'label': 'official held-out test splits, internal reproduction (not a leaderboard submission); evaluated once',
                           'provenance': meta, 'evals': {}, 'git': git_identity(), 'selection_digest': job['spec']['selection_digest']}
    for protocol in ('native', 'common'):
        for cam in cams:
            ev = evaluate_sets(est, sets, protocol, cam, device)
            import math
            if not math.isfinite(ev['score']):
                raise DataIntegrityError(f'held-out {protocol}/{cam}: missing domain, invalid output, or incomplete image coverage')
            out['evals'][f'{protocol}/{cam}'] = compact_eval(ev)
            if protocol == 'native' and cam == cams[0]:
                write_json(jd / 'per_image.json', per_image_by_domain(ev, sets))
                out['per_image_path'] = str(jd / 'per_image.json')
    out['profile'] = profile_estimator(est, (480, 640), device)
    out['primary'] = f'native/{cams[0]}'
    write_json(done, {'time': now(), 'tag': tag, 'result': out})
    return out


def run_export(P: Paths, job: Dict[str, Any], jd: Path, device: Any, ctx: Dict[str, Any]) -> Dict[str, Any]:
    from . import export
    from .integrity import export_is_verified
    result = export.export_candidate(P, job['spec']['tag'], job['spec']['role'], ctx, device)
    if not result.get('verify', {}).get('passed') or not result.get('path') or not export_is_verified(Path(result['path'])):
        raise DataIntegrityError('export is missing or its clean-process verification failed')
    return result


KINDS = {'bench': run_bench, 'eval': run_eval, 'teacher': run_teacher, 'test': run_test, 'export': run_export}


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return EXIT_BAD_USAGE
    register_worker_launch()
    spec_path = Path(argv[0])
    ctx = json.loads(spec_path.read_text())
    job = ctx['job']
    jd = spec_path.parent
    P = Paths()
    try:
        import torch
        from . import gpu
        lock, ginfo = gpu.acquire(P)
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        t0 = time.time()
        result = KINDS[job['kind']](P, job, jd, device, ctx)
        result.setdefault('status', 'ok')
        result.update(job=job['id'], seconds=round(time.time() - t0, 1), gpu=ginfo, finished_at=now(),
                      launch_token=os.environ.get('V4_LAUNCH_TOKEN'))
        write_json(jd / 'result.json', result)
        if lock is not None:
            lock.release()
        return EXIT_OK
    except BaseException as error:  # noqa: BLE001
        code = classify_exception(error) if isinstance(error, Exception) else EXIT_FAILED
        try:
            write_json(jd / 'failure.json', {'time': now(), 'type': type(error).__name__, 'message': str(error),
                                             'traceback': traceback.format_exc(), 'exit_code': code,
                                             'launch_token': os.environ.get('V4_LAUNCH_TOKEN')})
            if code == EXIT_DATA:
                write_json(jd / 'result.json', {'status': 'data_integrity', 'message': str(error), 'launch_token': os.environ.get('V4_LAUNCH_TOKEN')})
        except OSError as state_error:
            print(f'could not persist failure state: {state_error}', file=sys.stderr, flush=True)
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        return code


if __name__ == '__main__':
    sys.exit(main())
