"""Full-map comparison of the surviving / reference candidates (stage `pa_fullmap`; CPU; EVALUATION; no model).

Maps: the deployment depth maps the dense pass saved for each arm (half the foundation's output resolution, float16 depth, `dense/<view>.npz`), sampled bilinearly at the GT-valid pixel centres of the
ground-truth map (0.1 m <= gt <= 200 m, finite) of the view's own grid, strided so that at most MAX_PIX pixels per view are used. All candidates of a view are scored on the SAME pixels (finite in every
arm). Ensembles are geometric means (log-depth means) of the two foundations' maps; '+const' variants add the leave-one-family-out training-only constant estimated by `pa_eval_ensemble`.
DEV-bucket views only (the pre-registered ranking cohort). Metrics per view: AbsRel, SqRel, RMSE (m), MAE (m), delta<1.25, invalid-pixel fraction (GT-valid pixels where an arm has no depth), catastrophic view
(AbsRel > 1). Aggregation per family (mean of views) and the session-2 composite (geometric mean over adequate families)."""
from __future__ import annotations

import json
import sys

import numpy as np

from ..common import aggregate as AG, records, runtime as RT, sampling, stage as ST, v6io
from . import evaluate_ensemble as EE

MAX_PIX = 150_000
CANDIDATES = {                     # name -> (arm of ViT-L, arm of FoundationGeo); None = member not used
    'vitl_raw': ('solver', None), 'fg_raw': (None, 'solver'), 'E0_ensemble_raw': ('solver', 'solver'), 'E1_ensemble_ownset': ('cons_L+G', 'cons_FG+G'),
    'E2_ensemble_cons3': ('cons_L+FG+G', 'cons_L+FG+G'), 'E_known_ORACLE': ('known', 'known'), 'vitl_cons': ('cons_L+G', None), 'fg_cons': (None, 'cons_FG+G'),
}


def metrics(p_log, gt):
    p, g = np.exp(p_log), gt
    d = np.abs(p - g)
    return {'absrel': float(np.mean(d / g)), 'sqrel': float(np.mean(d ** 2 / g)), 'rmse': float(np.sqrt(np.mean(d ** 2))), 'mae': float(np.mean(d)), 'delta1': float(np.mean(np.maximum(p / g, g / p) < 1.25))}


def view_scores(r, dense, consts):
    gt = v6io.load_eval_depth(r).astype(np.float64)
    H, W = gt.shape
    ok = np.isfinite(gt) & (gt >= 0.1) & (gt <= 200.0)
    idx = np.flatnonzero(ok.ravel())
    if len(idx) > MAX_PIX:
        idx = idx[::int(np.ceil(len(idx) / MAX_PIX))]
    yx = np.stack([((idx // W) + 0.5) / H, ((idx % W) + 0.5) / W], 1)
    g = gt.ravel()[idx]
    lds = {}
    for name, (a_l, a_f) in CANDIDATES.items():
        logs = []
        for m, arm in zip(EE.MEMBERS, (a_l, a_f)):
            if arm is not None:
                logs.append(sampling.log_depth_at(dense[m][arm].astype(np.float64), yx))
        lds[name] = np.mean(logs, axis=0)
    if consts:
        for base in ('E0_ensemble_raw', 'E2_ensemble_cons3'):
            c = consts.get({'E0_ensemble_raw': 'E0_solver', 'E2_ensemble_cons3': 'E2_cons3'}[base], {}).get(r['family'])
            if c is not None:
                lds[base + '+const'] = lds[base] + c
    common = np.isfinite(g) & (g > 0)
    for ld in lds.values():
        common &= np.isfinite(ld)
    if common.sum() < 100:
        return {'failed': True, 'reason': f'{int(common.sum())} common valid pixels'}
    out = {'n_gt_valid_sampled': int(len(g)), 'n_common': int(common.sum()), 'metrics': {}, 'invalid_frac': {}}
    for name, ld in lds.items():
        out['metrics'][name] = metrics(ld[common], g[common])
        out['invalid_frac'][name] = float(1 - np.isfinite(ld).mean())
    return out


def main(argc, *argv):
    sys.dont_write_bytecode = True
    from ..launch import preflight as PF
    from ..pb import stages as S
    ok, rep = PF.preflight(['cpu_analysis'])
    if not ok:
        print(json.dumps(rep, indent=1)); print('PREFLIGHT FAILED'); return 2
    runs = RT.runs_dir()
    ev = runs / 'pa_eval_ensemble' / 'evaluation.json'
    consts = json.loads(ev.read_text())['constants_loo'] if ev.exists() else None
    rows = [r for r in S._rows(buckets=('dev',))]
    h = ST.begin('pa_fullmap', {'eval_ensemble': ev if ev.exists() else None, 'views': [r['id'] for r in rows], 'max_pix': MAX_PIX}, force='--force' in argv,
                 config={'kind': 'pa_fullmap', 'candidates': {k: list(v) for k, v in CANDIDATES.items()}, 'bucket': 'dev'})
    if h.skip:
        print('already complete; nothing recomputed')
        return 0
    out = h.run.jsonl('fullmap_views.jsonl')
    try:
        for r in rows:
            if r['id'] in out.done:
                continue
            try:
                dense = {m: np.load(runs / f'dense_{m}' / 'dense' / f"{r['id']}.npz") for m in EE.MEMBERS}
                dense = {m: {k: z[k] for k in z.files if k != 'hw_grid'} for m, z in dense.items()}
                out.write({'view_id': r['id'], 'family': r['family'], 'gkey': r['gkey'], **view_scores(r, dense, consts)})
            except Exception as e:
                out.write({'view_id': r['id'], 'family': r['family'], 'gkey': r['gkey'], 'failed': True, 'reason': f'{type(e).__name__}: {e}'})
        recs = records.read_latest(h.path / 'fullmap_views.jsonl')
        good = [x for x in recs if not x.get('failed')]
        names = list(good[0]['metrics'])
        fam = np.array([x['family'] for x in good]); gk = np.array([x['gkey'] for x in good])
        per_family = {}
        for f in np.unique(fam):
            sel = [x for x in good if x['family'] == f]
            per_family[f] = {n: {**{k: float(np.mean([x['metrics'][n][k] for x in sel])) for k in ('absrel', 'sqrel', 'rmse', 'mae', 'delta1')}, 'invalid_frac': float(np.mean([x['invalid_frac'][n] for x in sel])),
                                 'catastrophic_rate': float(np.mean([x['metrics'][n]['absrel'] > 1 for x in sel])), 'n_views': len(sel), 'n_groups': len({x['gkey'] for x in sel})} for n in names}
        comps = {}
        for n in names:
            if n == 'E0_ensemble_raw':
                continue
            b = np.array([x['metrics']['E0_ensemble_raw']['absrel'] for x in good]); v = np.array([x['metrics'][n]['absrel'] for x in good])
            fr = AG.family_table(b, v, fam, gk, 2000)
            agg = AG.aggregate(b, v, fam, gk, 2000)
            comps[n] = {'families': [vars(x) | {'adequate': x.adequate} for x in fr], 'aggregate_vs_E0': agg}
        res = {'n_views': len(good), 'n_failed': len(recs) - len(good), 'per_family': per_family, 'vs_E0': comps, 'max_pix': MAX_PIX, 'bucket': 'dev',
               'composite_absrel': {n: float(np.exp(np.mean([np.log(per_family[f][n]['absrel']) for f in per_family if per_family[f][n]['n_groups'] >= 20]))) for n in names}}
        ST.atomic_write_text(h.path / 'fullmap_summary.json', json.dumps(res, indent=1, default=float))
        h.finish(n_views=len(good), n_failed=res['n_failed'])
    except BaseException as e:
        h.fail(f'{type(e).__name__}: {e}')
        raise
    finally:
        out.close()
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
