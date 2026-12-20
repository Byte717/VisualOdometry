"""Tier-1 diagnostics (stage `pb_tier1_diag`; CPU): physical-extent RECONSTRUCTION accuracy on the scene-balanced audit sample, for every detected category (GT used only to score).
Per detection: extent measured on the PREDICTED dense geometry of the foundation (known-intrinsics arm, so focal error is excluded; GeoCalib gravity as the up-vector, the deployment path), raw (at the model's
own scale) and after the ORACLE log-scale y* of the view (diagnostic only), against the GT-measured extent of the same mask (pb_audit_bal24). Reports bias / spread of the log error, validity reasons
(truncation, occlusion proxies), the category x family availability, and the within-view shared error (ICC) among objects of one view. Nothing here is a deployment input."""
from __future__ import annotations

import json
import sys

import numpy as np

from ..common import records, runtime as RT, stage as ST, stats
from . import detect_segment as DS, measure_fuse as MF, objects as OB, priors as PR, stages as S

H = S.H_ELAST


def per_detection(runs, foundation='A.vitl'):
    table = PR.load_table()
    by_label = {e['id']: e for e in table['entries']}
    audit = {v['view_id']: v for v in records.read_latest(runs / 'pb_audit_bal24' / 'audit_instances.jsonl') if not v.get('failed')}
    ev = {r['view_id']: r for r in records.read_latest(runs / f'dense_{foundation}' / 'eval_arms.jsonl') if not r.get('failed')}
    gc = {r['view_id']: r for r in records.read_latest(runs / 'pa_geocalib' / 'geocalib.jsonl') if not r.get('failed')}
    out = []
    for vid, a in audit.items():
        if vid not in ev or vid not in gc:
            continue
        dets = MF.load_detections(runs / 'pb_detect_bal24' / 'detections' / f'{vid}.npz')
        maps, grid = MF.load_depth_arms(runs / f'dense_{foundation}' / 'dense' / f'{vid}.npz', ['known_lo', 'known', 'known_hi'])
        f0 = ev[vid]['arms']['known']['focal']
        focals = {'lo': f0 * np.exp(-H), 'mid': f0, 'hi': f0 * np.exp(H)}
        depths = {'lo': maps['known_lo'], 'mid': maps['known'], 'hi': maps['known_hi']}
        up = -np.asarray(gc[vid]['g_cam'], float)
        up /= np.linalg.norm(up)
        ystar = ev[vid]['arms']['known']['ystar']
        inst = MF.instances_on_grid(dets, grid)
        for i, (d, ins, gi) in enumerate(zip(dets, inst, a['instances'])):
            e = by_label[ins['entry_id']]
            ori = 'vertical' if e['orientation'] == 'vertical' else 'horizontal'
            m = OB.measure(depths, focals, ins['mask'], up, ori)
            rec = {'view_id': vid, 'family': ev[vid]['family'], 'entry_id': ins['entry_id'], 'label': ins['label'], 'score': ins['score'], 'external': e['status'] != 'excluded_no_verified_source',
                   'gt_valid': bool(gi.get('valid')), 'gt_reasons': gi.get('reasons', []), 'pred_valid': bool(m['valid']), 'pred_reasons': m['reasons'], 'ystar': ystar}
            if gi.get('valid') and np.isfinite(m.get('extent', np.nan)):
                rec |= {'log_gt': gi['log_extent'], 'log_pred_raw': float(np.log(m['extent'])), 'log_pred_aligned': float(np.log(m['extent']) + ystar), 'a': m['a']}
                rec['err_raw'], rec['err_aligned'] = rec['log_pred_raw'] - rec['log_gt'], rec['log_pred_aligned'] - rec['log_gt']
            out.append(rec)
    return out


def summarize(recs):
    cats = {}
    for c in sorted({r['entry_id'] for r in recs}):
        rs = [r for r in recs if r['entry_id'] == c]
        both = [r for r in rs if 'err_aligned' in r]
        valid_both = [r for r in both if r['pred_valid'] and r['gt_valid']]
        reasons = {}
        for r in rs:
            for k in set(r['gt_reasons'] + r['pred_reasons']):
                reasons[k] = reasons.get(k, 0) + 1
        ea = np.array([r['err_aligned'] for r in valid_both])
        er = np.array([r['err_raw'] for r in valid_both])
        cats[c] = {'n_detected': len(rs), 'external_source': rs[0]['external'], 'n_gt_valid': sum(r['gt_valid'] for r in rs), 'n_pred_valid': sum(r['pred_valid'] for r in rs), 'n_both_valid': len(valid_both),
                   'reconstruction_error_oracle_scale': {'median': float(np.median(ea)) if len(ea) else None, 'robust_sd': float(1.4826 * np.median(np.abs(ea - np.median(ea)))) if len(ea) else None},
                   'raw_extent_error_model_scale': {'median': float(np.median(er)) if len(er) else None, 'robust_sd': float(1.4826 * np.median(np.abs(er - np.median(er)))) if len(er) else None},
                   'invalid_reason_counts': reasons}
    # shared error within a view (one-way ICC of the aligned error among valid objects of the same view)
    vb = [r for r in recs if 'err_aligned' in r and r['pred_valid'] and r['gt_valid']]
    per_view = {}
    for r in vb:
        per_view.setdefault(r['view_id'], []).append(r['err_aligned'])
    multi = {v: e for v, e in per_view.items() if len(e) >= 2}
    icc = stats.icc_oneway(np.concatenate([e for e in multi.values()]), np.concatenate([[v] * len(e) for v, e in multi.items()])) if len(multi) >= 3 else None
    fam_av = {}
    for r in recs:
        f = fam_av.setdefault(r['family'], {})
        f[r['entry_id']] = f.get(r['entry_id'], 0) + 1
    return {'n_detections': len(recs), 'categories': cats, 'n_views_with_ge2_valid_objects': len(multi), 'within_view_icc_aligned_error': icc, 'detections_by_family_and_category': fam_av}


def main(argc, *argv):
    sys.dont_write_bytecode = True
    from ..launch import preflight as PF
    ok, rep = PF.preflight(['cpu_analysis'])
    if not ok:
        print(json.dumps(rep, indent=1)); print('PREFLIGHT FAILED'); return 2
    runs = RT.runs_dir()
    srcs = {'audit': runs / 'pb_audit_bal24' / 'audit_instances.jsonl', 'dets': runs / 'pb_detect_bal24' / 'detect_log.jsonl', 'dense': runs / 'dense_A.vitl' / 'eval_arms.jsonl'}
    h = ST.begin('pb_tier1_diag', srcs, force='--force' in argv, config={'kind': 'pb_tier1_diag', 'foundation': 'A.vitl', 'arm': 'known (focal error excluded)', 'diagnostic': 'reads GT extents + oracle scale'})
    if h.skip:
        print('already complete; nothing recomputed')
        return 0
    try:
        recs = per_detection(runs)
        ST.atomic_write_text(h.path / 'detections_scored.jsonl', '\n'.join(json.dumps(r, default=float) for r in recs) + '\n')
        res = summarize(recs)
        ST.atomic_write_text(h.path / 'summary.json', json.dumps(res, indent=1, default=float))
        h.finish(n_detections=len(recs))
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
