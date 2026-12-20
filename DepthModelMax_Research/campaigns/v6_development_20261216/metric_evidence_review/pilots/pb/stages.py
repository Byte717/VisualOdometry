"""Pilot PB stage drivers: focal-arms hand-off, detect, audit, measure-fuse, evaluate. Each stage has a stable id (runs/<id>/), writes incrementally (fsync'd JSONL, atomic files),
records stage_state.json and the source-snapshot identity, and resumes where it stopped. A completed stage is never recomputed unless its inputs changed (then it refuses).
Deployment vs evaluation: `detect` and `measure_fuse` use only RGB, dense depth maps from PREDICTED focals, calibrator outputs and fold-fitted parameters; `audit` and `evaluate` read GT
and are diagnostics/evaluation. K-regime arms use the dataset intrinsics because that regime is, by definition, known-camera operation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ..common import aggregate as AG, backends, gate as G, geometry as GEO, records, runtime as RT, stage as ST, stats, units, v6io
from ..common.deploy_geometry import to_np
from . import audit as AU, detect_segment as DS, evaluate as PE, folds as FD, fuse as FU, measure_fuse as MF, pipeline as PL, priors as PR, tier1 as T1

TIER1_GROUPS = 24
H_ELAST = 0.03
CONS_SET = {'A.vitl': 'L+G', 'A.vitb': 'L+G', 'foundationgeo': 'FG+G'}
EST_NAME = {'A.vitl': 'A.vitl', 'A.vitb': 'A.vitl', 'foundationgeo': 'foundationgeo'}


def _th():
    return json.loads((v6io.PILOTS / 'thresholds.json').read_text())


def _rows(buckets=('train', 'dev'), families=''):
    rows = units.read_view_table(RT.campaign() / 'manifests', buckets=buckets)
    return [r for r in rows if not families or r['family'] in families.split(',')]


def _smoke(rows, n):
    return rows[::max(1, len(rows) // n)][:n] if n else rows


def balanced_subset(rows, n_groups):
    """Predeclared scene-balanced audit sample: per family the first `n_groups` scene groups in CRC32(group key) order, one view per group (the first by CRC32(view id)). Deterministic, label-free,
    independent of any model output."""
    import zlib
    by = {}
    for r in rows:
        by.setdefault(r['family'], {}).setdefault(r['gkey'], []).append(r)
    out = []
    for fam in sorted(by):
        for g in sorted(by[fam], key=lambda k: zlib.crc32(k.encode()))[:n_groups]:
            out.append(min(by[fam][g], key=lambda r: zlib.crc32(r['id'].encode())))
    return out


def _select(rows, smoke=0, balanced=0):
    return balanced_subset(rows, balanced) if balanced else _smoke(rows, smoke)


def _suffix(smoke=0, balanced=0):
    return f'_bal{balanced}' if balanced else (f'_smoke{smoke}' if smoke else '')


# ---------------------------------------------------------------- focal-arms hand-off to the dense pass
def focal_arms_json(rows, consensus, cons_key, h=H_ELAST, known_focals=None, geocalib_focals=None):
    """{arm: {view: focal}} + '__relative__'. PA arms (cons_<set>) are passed through; 'cons' = the set matching the foundation; finite-difference arms are RELATIVE to the arm's own focal
    (solver / consensus / known), so the elasticity is measured around the focal actually used."""
    arms = {}
    if consensus:
        arms.update(consensus)
        if cons_key in consensus:
            arms['cons'] = consensus[cons_key]
    if known_focals:
        arms['known'] = known_focals
    if geocalib_focals:
        arms['geocalib'] = geocalib_focals                              # A1: the foundation re-solved at GeoCalib's RAW focal (failed views are absent -> flagged solver fallback)
    rel = {'solver_lo': {'base': 'solver', 'delta': -h}, 'solver_hi': {'base': 'solver', 'delta': h}}
    if known_focals:
        rel.update({'known_lo': {'base': 'known', 'delta': -h}, 'known_hi': {'base': 'known', 'delta': h}})
    if 'cons' in arms:
        rel.update({'cons_lo': {'base': 'cons', 'delta': -h}, 'cons_hi': {'base': 'cons', 'delta': h}})
    arms['__relative__'] = rel
    return arms


def focal_arms_stage(foundation, smoke=0, force=False, families=''):
    pa = RT.runs_dir() / 'pa_analysis' / 'consensus_focals.json'
    gcf = RT.runs_dir() / 'pa_geocalib' / 'geocalib.jsonl'
    h = ST.begin(f'pb_focal_arms_{foundation}', {'pa_consensus': pa if pa.exists() else None, 'geocalib': gcf if gcf.exists() else None, 'smoke': smoke, 'families': families}, force=force, config={'kind': 'pb_focal_arms'})
    if h.skip:
        return h
    try:
        rows = _smoke(_rows(families=families), smoke)
        cons = json.loads(pa.read_text()) if pa.exists() else None
        known = {r['id']: v6io.true_focal_norm(r) for r in rows}                   # K regime = user-supplied intrinsics (documented as such)
        gc = {r['view_id']: r['f_norm'] for r in records.read_latest(gcf) if not r.get('failed') and np.isfinite(r.get('f_norm', np.nan))} if gcf.exists() else {}
        arms = focal_arms_json(rows, cons, 'cons_' + CONS_SET[foundation], H_ELAST, known, {r['id']: gc[r['id']] for r in rows if r['id'] in gc})
        ST.atomic_write_text(h.path / 'focal_arms.json', json.dumps(arms))
        h.finish(arms=[k for k in arms if k != '__relative__'], relative=list(arms['__relative__']), n_views=len(rows))
    except BaseException as e:
        h.fail(e)
        raise
    return h


# ---------------------------------------------------------------- detect (RGB only)
def detect_stage(detector_dir, segmenter_dir, device, smoke=0, force=False, families='', retry_failed=False, balanced=0, segmenter_device=None):
    segmenter_device = segmenter_device or device
    rows = _select(_rows(families=families), smoke, balanced)
    h = ST.begin('pb_detect' + _suffix(smoke, balanced), {'detector': detector_dir, 'segmenter': segmenter_dir, 'views': [r['id'] for r in rows]}, force=force,
                 config={'kind': 'pb_detect', 'device': device, 'segmenter_device': segmenter_device, 'vocab': DS.VOCAB, 'prompts': DS.prompts(), 'mock': RT.is_mock()})
    if h.skip:
        return h
    (h.path / 'detections').mkdir(exist_ok=True)
    log = h.run.jsonl('detect_log.jsonl')
    if retry_failed:
        log.done -= {r['view_id'] for r in records.read_jsonl(h.path / 'detect_log.jsonl') if r.get('failed')}
    det = seg = None
    brk = ST.FailureBreaker()
    try:
        for i, r in enumerate(rows):
            if r['id'] in log.done:
                continue
            p = h.path / 'detections' / f"{r['id']}.npz"
            if not p.exists() and not balanced:                                  # a view already detected by the scene-balanced audit tier is reused, never recomputed
                q = RT.runs_dir() / f'pb_detect{_suffix(0, TIER1_GROUPS)}' / 'detections' / f"{r['id']}.npz"
                if q.exists():
                    ST.atomic_copy(q, p)
            if not p.exists() and det is None:
                det, seg = ST.guarded(lambda: (backends.detector(detector_dir, device), backends.segmenter(segmenter_dir, segmenter_device)), 'GroundingDINO/SAM 2.1')
            try:
                if p.exists():                                                     # finished before a crash: re-log without inference
                    log.write({'view_id': r['id'], 'family': r['family'], 'n_det': int(len(np.load(p)['scores'])), 'recovered_from_checkpoint': True})
                    continue
                rgb = v6io.load_rgb(r)
                dets = sorted([d for d in det.detect(rgb) if d['label'] in DS.VOCAB], key=lambda d: -d['score'])[:12]
                masks = seg.segment(rgb, [d['box_xyxy'] for d in dets])
                ST.atomic_savez(p, boxes=np.array([d['box_xyxy'] for d in dets]).reshape(-1, 4), scores=np.array([d['score'] for d in dets]), labels=np.array([d['label'] for d in dets]),
                                masks=np.packbits(np.asarray(masks, bool).reshape(len(dets), rgb.shape[0] * rgb.shape[1]), axis=1), mask_hw=np.array(rgb.shape[:2]))     # explicit shape: zero detections is a normal outcome
                log.write({'view_id': r['id'], 'family': r['family'], 'n_det': len(dets)})
                brk.ok()
            except Exception as e:
                log.write({'view_id': r['id'], 'family': r['family'], 'failed': True, 'reason': f'{type(e).__name__}: {e}'})
                brk.fail(f'{type(e).__name__}: {e}')
            if (i + 1) % 25 == 0:
                h.progress(i + 1, len(rows))
        h.finish(n_views=len(rows))
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    finally:
        log.close()
    return h


# ---------------------------------------------------------------- audit (GT diagnostic)
def audit_stage(smoke=0, force=False, families='', balanced=0):
    suf = _suffix(smoke, balanced)
    det_dir = RT.runs_dir() / f'pb_detect{suf}' / 'detections'
    rows = [r for r in _select(_rows(families=families), smoke, balanced) if (det_dir / f"{r['id']}.npz").exists()]
    table = PR.load_table()
    by_label = {e['id']: e for e in table['entries']}
    th = _th()['HB1']
    h = ST.begin(f'pb_audit{suf}', {'detections': det_dir, 'size_table': PR.PB / 'size_table.sha256', 'views': [r['id'] for r in rows]}, force=force, config={'kind': 'pb_audit', 'diagnostic': 'reads GT', 'balanced_groups': balanced})
    if h.skip:
        return h
    out = h.run.jsonl('audit_instances.jsonl')
    try:
        for r in rows:
            if r['id'] in out.done:
                continue
            try:
                depth = v6io.load_eval_depth(r)
                up, frac = AU.gt_floor_up(depth, r['K'])
                insts = []
                for d in MF.load_detections(det_dir / f"{r['id']}.npz"):
                    eid = DS.VOCAB[d['label']]
                    ori = 'vertical' if by_label[eid]['orientation'] == 'vertical' else 'horizontal'
                    if up is None:
                        insts.append({'entry_id': eid, 'valid': False, 'reasons': ['no_gt_floor_for_up']})
                        continue
                    m = AU.measure_gt_extent(depth, r['K'], d['mask_full'], up, ori)
                    insts.append({'entry_id': eid, 'score': d['score'], **{k: m[k] for k in m if k in ('valid', 'reasons', 'extent', 'log_extent')}, 'up_source': 'gt_floor'})
                out.write({'view_id': r['id'], 'family': r['family'], 'gkey': r['gkey'], 'bucket': r['bucket'], 'instances': insts})
            except Exception as e:
                out.write({'view_id': r['id'], 'family': r['family'], 'failed': True, 'reason': f'{type(e).__name__}: {e}'})
        flat = audit_records(h.path / 'audit_instances.jsonl')
        if balanced:                                                           # Tier 1: pre-registered go/no-go (pb/tier1.py)
            dec = T1.decide([{'view_id': r['id'], 'family': r['family']} for r in rows], flat, table, th)
            ST.atomic_write_text(h.path / 'tier1_decision.json', json.dumps(dec, indent=1, default=float))
            res = AU.audit([x for x in flat if x['valid']], table, dict(th, min_instances=T1.MIN_INSTANCES_TIER1))
            ST.atomic_write_text(h.path / 'audit.json', json.dumps(res, indent=1, default=float))
            h.finish(n_instances=len(flat), tier1=dec['decision'], availability=dec['availability_point'], n_categories_pass=dec['n_categories_pass'])
        else:
            res = AU.audit([x for x in flat if x['bucket'] == 'train' and x['valid']], table, th)
            ST.atomic_write_text(h.path / 'audit.json', json.dumps(res, indent=1, default=float))
            h.finish(n_instances=len(flat), n_pass_external=res['n_pass_external'], n_pass_measured_only=res['n_pass_measured_only'])
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    finally:
        out.close()
    return h


def audit_records(path):
    flat = []
    for v in records.read_latest(path):
        if v.get('failed'):
            continue
        for ins in v['instances']:
            flat.append({'view_id': v['view_id'], 'family': v['family'], 'bucket': v['bucket'], 'entry_id': ins['entry_id'], 'valid': bool(ins.get('valid')),
                         'log_extent': ins.get('log_extent', float('nan'))})
    return flat


# ---------------------------------------------------------------- measure + fuse (deployment-valid inputs only)
def _arm_names(regime, arm):
    return ('known', 'known_K') if regime == 'K' else (arm, arm)


def measure_fuse_stage(foundation, variant, regime, arm='solver', smoke=0, force=False, families='', params=None, instance_meas_sd=0.05):
    dense = RT.runs_dir() / f'dense_{foundation}'
    det_dir = RT.runs_dir() / 'pb_detect' / 'detections'
    gpath = RT.runs_dir() / 'pa_geocalib' / 'geocalib.jsonl'
    cpath = RT.runs_dir() / 'pa_analysis' / 'consensus_params.json'
    apath = RT.runs_dir() / 'pb_audit' / 'audit_instances.jsonl'
    prefix, ys_arm = _arm_names(regime, arm)
    sid = f'pb_fuse_{foundation}_{variant}_{regime}_{prefix}'.replace('+', 'p')
    ev = {r['view_id']: r for r in records.read_latest(dense / 'eval_arms.jsonl') if not r.get('failed')}
    rows = [r for r in _smoke(_rows(families=families), smoke) if r['id'] in ev]
    table, th = PR.load_table(), _th()
    if variant != 'P-phys' and not apath.exists():                      # check prerequisites BEFORE creating stage state, so a missing input leaves no half-initialised stage behind
        raise FileNotFoundError(f'variant {variant} needs the pb_audit output: {apath}')
    h = ST.begin(sid, {'eval_arms': dense / 'eval_arms.jsonl', 'geocalib': gpath if gpath.exists() else None, 'consensus_params': cpath if cpath.exists() else None,
                       'audit': apath if (variant != 'P-phys' and apath.exists()) else None, 'size_table': PR.PB / 'size_table.sha256', 'views': [r['id'] for r in rows]},
                 force=force, config={'kind': 'pb_measure_fuse', 'foundation': foundation, 'variant': variant, 'regime': regime, 'arm': prefix, 'instance_meas_sd': instance_meas_sd,
                                      'instance_meas_sd_provenance': 'preset constant (not fitted)', 'fuse_params': vars(params or FU.FuseParams()), 'mock': RT.is_mock()})
    if h.skip:
        return h
    gc = {r['view_id']: r for r in records.read_latest(gpath) if not r.get('failed')} if gpath.exists() else {}
    cons = json.loads(cpath.read_text()) if cpath.exists() else {}
    arec = audit_records(apath) if apath.exists() else []
    ys = [{'family': ev[r['id']]['family'], 'bucket': ev[r['id']]['bucket'], 'ystar': ev[r['id']]['arms'].get(ys_arm, {}).get('ystar', float('nan'))} for r in rows]
    cache = {}
    out = h.run.jsonl('fused.jsonl')
    est = EST_NAME[foundation]

    def fold(fam):
        if fam not in cache:
            pri, excl = FD.fold_priors(table, arec, variant, fam, th['HB1'])
            yb, sb, n = FD.baseline_constant(ys, fam)
            cache[fam] = (pri, excl, yb, sb, n)
        return cache[fam]
    try:
        for i, r in enumerate(rows):
            vid = r['id']
            if vid in out.done:
                continue
            try:
                a = ev[vid]['arms'].get(prefix)
                if not a or not a.get('ok'):
                    out.write({'view_id': vid, 'family': r['family'], 'gkey': r['gkey'], 'bucket': r['bucket'], 'skipped': True, 'reason': f'arm {prefix} unavailable'})
                    continue
                pri, excl, yb, sb, n_base = fold(r['family'])
                f0 = a['focal']
                dp = dense / 'dense' / f'{vid}.npz'
                g_cam, up_src = (gc[vid]['g_cam'], 'geocalib') if vid in gc else (None, None)
                if g_cam is None:
                    maps, _ = MF.load_depth_arms(dp, [prefix])
                    up, _ = GEO.floor_up_from_depth(maps[prefix], f0) if maps[prefix] is not None else (None, 0.0)
                    g_cam, up_src = ((-up).tolist(), 'depth_floor_ransac') if up is not None else ([0.0, 1.0, 0.0], 'none_assumed_level')
                bf = sf = 0.0
                fc = []
                if regime == 'U':
                    pf = cons.get(f'{CONS_SET[foundation]}', {}).get(r['family'])
                    if prefix == 'solver' and pf:
                        bf, sf = pf['bias'][est], pf['estimator_sd'][est]
                        if vid in gc and 'geocalib' in pf['bias']:
                            fc = [FU.FocalCue(float(math.log(f0) - math.log(gc[vid]['f_norm']) + pf['bias']['geocalib']), float(pf['estimator_sd']['geocalib']), 'geocalib')]
                    elif prefix == 'cons' and pf:
                        bf, sf = 0.0, float(math.sqrt(pf['predicted_var']))
                    else:
                        bf, sf = 0.0, 0.15
                rec = MF.run_view(vid, dp, det_dir / f'{vid}.npz', g_cam, prefix, f0, H_ELAST, pri, regime, yb, sb, bf, sf, fc, params, instance_meas_sd)
                rec.update({'family': r['family'], 'gkey': r['gkey'], 'bucket': r['bucket'], 'foundation': foundation, 'variant': variant, 'arm': prefix, 'up_source': up_src, 'focal_assumed': f0,
                            'n_baseline_views': n_base, 'prior_exclusions': excl, 'n_focal_cues': len(fc)})
                out.write(rec)
            except Exception as e:
                out.write({'view_id': vid, 'family': r['family'], 'gkey': r['gkey'], 'bucket': r['bucket'], 'failed': True, 'reason': f'{type(e).__name__}: {e}'})
            if (i + 1) % 25 == 0:
                h.progress(i + 1, len(rows))
        h.finish(n_views=len(rows))
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    finally:
        out.close()
    return h


# ---------------------------------------------------------------- evaluation (EVALUATION: reads y*, AbsRel, GT pixels)
def evaluate_stage(foundation, variant, regime, arm='solver', force=False, n_boot=1000):
    dense = RT.runs_dir() / f'dense_{foundation}'
    prefix, ys_arm = _arm_names(regime, arm)
    fused_path = RT.runs_dir() / f'pb_fuse_{foundation}_{variant}_{regime}_{prefix}'.replace('+', 'p') / 'fused.jsonl'
    apath = RT.runs_dir() / 'pb_audit' / 'audit.json'
    h = ST.begin(f'pb_eval_{foundation}_{variant}_{regime}_{prefix}'.replace('+', 'p'), {'fused': fused_path, 'eval_arms': dense / 'eval_arms.jsonl', 'audit': apath if apath.exists() else None},
                 force=force, config={'kind': 'pb_evaluate', 'n_boot': n_boot})
    if h.skip:
        return h
    try:
        res = evaluate(foundation, variant, regime, prefix, ys_arm, fused_path, dense, apath, n_boot)
        ST.atomic_write_text(h.path / 'evaluation.json', json.dumps(res, indent=1, default=float))
        h.finish(verdict=res['session2_gate_vs_foundation']['verdict'])
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    return h


def evaluate(foundation, variant, regime, prefix, ys_arm, fused_path, dense_dir, audit_path, n_boot=1000):
    th = _th()
    fused = [r for r in records.read_latest(fused_path) if not r.get('failed') and not r.get('skipped')]
    ev = {r['view_id']: r for r in records.read_latest(Path(dense_dir) / 'eval_arms.jsonl') if not r.get('failed')}
    ab, af, an, ystar, yb, yf, avail, tt, fam, gk, bk = ([] for _ in range(11))
    for r in fused:
        z = np.load(Path(dense_dir) / 'arms_logD' / f"{r['view_id']}.npz")
        ld, gt = z[ys_arm if ys_arm in z.files else prefix].astype(float), z['gt'].astype(float)
        ab.append(stats.absrel(ld, gt, 0.0)); af.append(stats.absrel(ld, gt, r['y_base'])); an.append(stats.absrel(ld, gt, r['y_final']))
        ystar.append(ev[r['view_id']]['arms'][ys_arm]['ystar']); yb.append(r['y_base']); yf.append(r['y_final']); tt.append(r['t_hat'])
        avail.append(r['n_inliers'] >= 1); fam.append(r['family']); gk.append(r['gkey']); bk.append(r['bucket'])
    A = lambda x: np.array(x)
    ab, af, an, ystar, yb, tt, avail, fam, gk = map(A, (ab, af, an, ystar, yb, tt, avail, fam, gk))
    out = {'foundation': foundation, 'variant': variant, 'regime': regime, 'arm': prefix, 'n_views': len(fused), 'protocol': f'{regime} intrinsics, raw (no alignment), sampled-pixel AbsRel, train+dev views of each held-out family'}
    fr = AG.family_table(ab, an, fam, gk, n_boot)
    agg = AG.aggregate(ab, an, fam, gk, n_boot)
    frc = AG.family_table(af, an, fam, gk, n_boot)
    aggc = AG.aggregate(af, an, fam, gk, n_boot)
    out['vs_foundation'] = {'families': [vars(f) | {'adequate': f.adequate} for f in fr], 'aggregate': agg[:3], 'n_adequate': agg[3]}
    out['vs_constant_baseline'] = {'families': [vars(f) | {'adequate': f.adequate} for f in frc], 'aggregate': aggc[:3], 'n_adequate': aggc[3]}
    out['session2_gate_vs_foundation'] = G.session2_gate(G.GateInputs(fr, agg[0], (agg[1], agg[2]), (aggc[1], aggc[2]), None, 'deterministic', None))
    out['availability'] = PE.availability(fused)
    part = PE.partial_by_family(tt, ystar, yb, fam, gk, avail, n_boot=n_boot)
    out['partial_corr_by_family'] = part
    out['tau_total'] = PE.tau_total(tt, ystar, avail)
    sh = PE.shuffled_within_family(tt, fam)
    of = PE.other_frame_same_visit(tt, gk, avail)
    ok_of = np.isfinite(of)
    out['controls'] = {'shuffled_within_family': PE.partial_by_family(sh, ystar, yb, fam, gk, avail, n_boot=200),
                       'other_frame_same_visit': PE.partial_by_family(np.where(ok_of, of, np.nan), ystar, yb, fam, gk, avail & ok_of, n_boot=200)}
    # provenance: which prior variant/field produced the applied corrections
    prov = {}
    for r in fused:
        for o in r['objects']:
            if o.get('used'):
                k = f"{o['prior_variant']}|centre={o['prior_centre_provenance']}|spread={o['prior_spread_provenance']}"
                prov[k] = prov.get(k, 0) + 1
    out['prior_provenance_counts'] = prov
    out['n_refusals'] = {k: int(sum(k in r['flags'] for r in fused)) for k in sorted({f for r in fused for f in r['flags']})}
    # pilot criteria (None = not measured here)
    t3, hb1 = th['HB3'], th['HB1']
    ad = [v for v in part.values() if v.get('adequate')]
    n_ok = sum(1 for v in ad if v['partial'] >= t3['partial_corr_min'] and v['ci_lo'] >= t3['partial_corr_ci_lo_min'])
    tau_lim = t3['tau_total_max_vitl'] if foundation == 'A.vitl' else t3['tau_total_max_other']
    audit = json.loads(Path(audit_path).read_text()) if Path(audit_path).exists() else None
    pooled = lambda d: float(np.nanmean([v['partial'] for v in d.values() if v.get('adequate')])) if any(v.get('adequate') for v in d.values()) else float('nan')
    real_p, of_p = pooled(part), pooled(out['controls']['other_frame_same_visit'])
    worst, frac = AG.worst_and_fraction(fr)
    av = out['availability']
    n_all = sum(v['n'] for v in av.values())
    out['pilot_criteria'] = G.pilot_pb({
        'n_external_pass': audit['n_pass_external'] if audit else None, 'n_measured_only_pass': audit['n_pass_measured_only'] if audit else None,
        'avail_ge1': sum(v['ge1'] for v in av.values()) / n_all, 'avail_ge2cat': sum(v['ge2cat'] for v in av.values()) / n_all,
        'n_fam_partial_ok': n_ok, 'tau_tot_ok': bool(out['tau_total'] <= tau_lim) if np.isfinite(out['tau_total']) else False,
        'agg_vs_foundation': agg[0], 'agg_vs_best_control': aggc[0], 'agg_hi': aggc[2], 'frac_improved': frac, 'worst_family': worst,
        'recognition_flag': bool(np.isfinite(of_p) and np.isfinite(real_p) and of_p >= 0.5 * real_p) if np.isfinite(real_p) else None, 'tau_g': None})
    out['not_measured'] = ['tau_g (irreducible common error) is not estimated by this evaluation', 'full-map metrics (gate criterion 5)', 'seeds (deterministic pipeline)', 'second foundation (criterion 7)',
                           'comparison against the V6 head (B2): only the constant baseline B1 is available here']
    return out

