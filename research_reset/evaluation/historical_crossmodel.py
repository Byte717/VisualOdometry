"""Cross-model error-structure analysis of HISTORICAL Lambda per-image records (read-only inputs).

Inputs: DepthModelMax_Research/benchmarks/raw/_v5_followup_20261213/final/<model>/<mode>/<dataset>.json
(V5 follow-up closeout, RTX 3090, common protocol: image resized to short side 384 before the model sees it).
These datasets (HAMMER, DDAD) are on the AGENTS.md exposed / diagnostic-only list.  They are used here ONLY to
diagnose contemporary foundation models, never to rank research_reset candidates.

Per-image quantities used (definitions from depthModelMax/v4/evaluation.py):
  log_scale  = log median(pred) - log median(gt)       (> 0: prediction too far)
  abs_rel    = raw metric AbsRel
  aligned_abs_rel = AbsRel after per-image median scaling (shape-only diagnostic)
  edge_abs_rel, edge_f1 = boundary-band AbsRel and depth-edge F1 (tolerance 2 px, 10% log jump)

Committee scale error (approximate): for a per-pixel geometric-mean committee, the committee's log median is
approximately the mean of the members' log medians, so its per-image scale error is ~ mean(log_scale).  This is
a scale-only proxy, labelled as such; committee AbsRel cannot be computed exactly without per-pixel predictions.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'DepthModelMax_Research' / 'benchmarks' / 'raw' / '_v5_followup_20261213' / 'final'
OUT = ROOT / 'research_reset' / 'experiments' / 'H001_historical_crossmodel'

MODELS = {
    'A.vitb': 'MoGe-2 ViT-B', 'A.vitl': 'MoGe-2 ViT-L', 'moge3_vitl': 'MoGe-3 ViT-L', 'moge3_vitg': 'MoGe-3 ViT-G',
    'unidepth_v2_vitl14': 'UniDepthV2-L', 'da3_metric_large': 'DA3-Metric-L', 'metric3d_v2_vit_large': 'Metric3Dv2-L',
    'V4-A1': 'V4-A1 (project)',
}
FIELDS = ('abs_rel', 'log_scale', 'aligned_abs_rel', 'edge_abs_rel', 'edge_f1', 'd1', 'rmse', 'silog', 'scene')


def load(model: str, mode: str, dataset: str):
    p = RAW / model / mode / f'{dataset}.json'
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    cell = d.get('cell', {})
    if cell.get('status') != 'ok':
        return None
    rows = {}
    for r in cell['per_image']:
        rows[r['id']] = {k: r.get(k) for k in FIELDS}
    return rows


def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def cluster_boot_mean(vals: np.ndarray, groups: np.ndarray, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    stats = []
    for _ in range(n):
        pick = rng.choice(ug, size=len(ug), replace=True)
        sel = np.concatenate([idx[g] for g in pick])
        stats.append(vals[sel].mean())
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def analyse(mode: str, dataset: str):
    data = {m: load(m, mode, dataset) for m in MODELS}
    data = {m: v for m, v in data.items() if v}
    if len(data) < 2:
        return None
    ids = sorted(set.intersection(*[set(v) for v in data.values()]))
    models = list(data)
    scenes = np.array([data[models[0]][i]['scene'] for i in ids])
    arr = {m: {k: np.array([np.nan if data[m][i][k] is None else data[m][i][k] for i in ids], dtype=float)
               for k in FIELDS if k != 'scene'} for m in models}
    summary = {}
    for m in models:
        a = arr[m]
        ls = a['log_scale']
        summary[m] = {
            'n': len(ids), 'abs_rel': float(np.nanmean(a['abs_rel'])), 'aligned_abs_rel': float(np.nanmean(a['aligned_abs_rel'])),
            'mean_log_scale': float(np.nanmean(ls)), 'mean_abs_log_scale': float(np.nanmean(np.abs(ls))),
            'sd_log_scale': float(np.nanstd(ls)), 'edge_abs_rel': float(np.nanmean(a['edge_abs_rel'])),
            'edge_f1': float(np.nanmean(a['edge_f1'])), 'd1': float(np.nanmean(a['d1'])),
            'share_raw_error_removed_by_median_scale': float(1 - np.nanmean(a['aligned_abs_rel']) / np.nanmean(a['abs_rel'])),
        }
    # Error correlations (log scale; aligned AbsRel) across models, pooled and within-scene (scene-demeaned).
    def demean(x):
        out = x.copy()
        for s in np.unique(scenes):
            k = scenes == s
            out[k] = x[k] - np.nanmean(x[k])
        return out
    corr = {'log_scale_pearson': {}, 'log_scale_within_scene': {}, 'aligned_absrel_spearman': {}, 'edge_absrel_spearman': {}}
    for a, b in itertools.combinations(models, 2):
        key = f'{a}|{b}'
        x, y = arr[a]['log_scale'], arr[b]['log_scale']
        corr['log_scale_pearson'][key] = float(np.corrcoef(x, y)[0, 1])
        corr['log_scale_within_scene'][key] = float(np.corrcoef(demean(x), demean(y))[0, 1])
        corr['aligned_absrel_spearman'][key] = spearman(arr[a]['aligned_abs_rel'], arr[b]['aligned_abs_rel'])
        ea, eb = arr[a]['edge_abs_rel'], arr[b]['edge_abs_rel']
        ok = np.isfinite(ea) & np.isfinite(eb)
        corr['edge_absrel_spearman'][key] = spearman(ea[ok], eb[ok]) if ok.sum() > 10 else None
    # Specialisation: rank by scale error vs by shape error.
    rank_scale = sorted(models, key=lambda m: summary[m]['mean_abs_log_scale'])
    rank_shape = sorted(models, key=lambda m: summary[m]['aligned_abs_rel'])
    rank_edge = sorted(models, key=lambda m: summary[m]['edge_abs_rel'])
    # Committee scale proxy: every subset of size >= 2 (excluding the project model V4-A1).
    pool = [m for m in models if m != 'V4-A1']
    best_single = min(pool, key=lambda m: summary[m]['mean_abs_log_scale'])
    committees = []
    for k in range(2, len(pool) + 1):
        for sub in itertools.combinations(pool, k):
            c = np.mean([arr[m]['log_scale'] for m in sub], axis=0)
            med = np.median([arr[m]['log_scale'] for m in sub], axis=0)
            committees.append({'members': list(sub), 'mean_abs_log_scale_geomean': float(np.mean(np.abs(c))),
                               'mean_abs_log_scale_median': float(np.mean(np.abs(med))),
                               'rel_vs_best_single': float(np.mean(np.abs(c)) / summary[best_single]['mean_abs_log_scale'] - 1)})
    committees.sort(key=lambda r: r['mean_abs_log_scale_geomean'])
    # Oracle per-image model selection (NOT deployable): lower bound of scale error with perfect routing.
    stack = np.stack([np.abs(arr[m]['log_scale']) for m in pool])
    oracle_route = float(stack.min(0).mean())
    # Oracle per-image best scale + best shape combination: how much would "scale from one, shape from another" give?
    return {
        'mode': mode, 'dataset': dataset, 'n_images': len(ids), 'n_scenes': int(len(np.unique(scenes))),
        'models': models, 'summary': summary, 'correlations': corr,
        'rank_by_scale_error': rank_scale, 'rank_by_aligned_shape': rank_shape, 'rank_by_edge': rank_edge,
        'best_single_scale_model': best_single, 'committees_top10': committees[:10],
        'committee_all_members': next(c for c in committees if len(c['members']) == len(pool)),
        'oracle_routing_mean_abs_log_scale': oracle_route,
        'scene_ci_mean_abs_log_scale': {m: cluster_boot_mean(np.abs(arr[m]['log_scale']), scenes) for m in models},
    }


def main(argc: int, *argv: str) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for mode in ('unknown', 'known'):
        for ds in ('hammer_reserved', 'ddad_reserved'):
            r = analyse(mode, ds)
            if r:
                results.append(r)
    (OUT / 'crossmodel_results.json').write_text(json.dumps(results, indent=1))
    lines = []
    for r in results:
        lines.append(f"== {r['dataset']} / {r['mode']}  n={r['n_images']} scenes={r['n_scenes']}")
        for m in r['models']:
            s = r['summary'][m]
            lines.append(f"  {MODELS[m]:18s} absrel {s['abs_rel']:.4f} aligned {s['aligned_abs_rel']:.4f} |logs| {s['mean_abs_log_scale']:.4f}"
                         f" bias {s['mean_log_scale']:+.4f} sd {s['sd_log_scale']:.4f} edgeAR {s['edge_abs_rel']:.4f} removed {s['share_raw_error_removed_by_median_scale']:.2f}")
        c = r['committee_all_members']
        lines.append(f"  best single scale: {r['best_single_scale_model']}; all-member committee |logs| {c['mean_abs_log_scale_geomean']:.4f}"
                     f" ({c['rel_vs_best_single']:+.1%}); best committee {r['committees_top10'][0]['members']} "
                     f"{r['committees_top10'][0]['mean_abs_log_scale_geomean']:.4f} ({r['committees_top10'][0]['rel_vs_best_single']:+.1%});"
                     f" oracle routing {r['oracle_routing_mean_abs_log_scale']:.4f}")
        pc = r['correlations']['log_scale_pearson']
        vals = [v for k, v in pc.items() if 'V4-A1' not in k]
        lines.append(f"  log-scale corr across foundation pairs: median {np.median(vals):.2f} min {min(vals):.2f} max {max(vals):.2f}")
    (OUT / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
