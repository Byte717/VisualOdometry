"""Figures for FAILURE_MODE_ANALYSIS.md / FOUNDATION_MODEL_COMPARISON.md from measured data only.

Inputs: experiments/H001_historical_crossmodel/crossmodel_results.json (historical Lambda records, exposed data),
        experiments/E001_foundation_diagnostics/{records_*.jsonl, analysis.json} (new MacBook measurements).
Every figure title states its provenance.  The data behind each figure is written next to it as JSON.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RR = ROOT / 'research_reset'
FIG = RR / 'figures'
DOMAINS = ['nyu', 'diode_indoor', 'eth3d', 'kitti', 'diode_outdoor']
NAMES = {'A.vitb': 'MoGe-2 B', 'A.vitl': 'MoGe-2 L', 'moge3_vitl': 'MoGe-3 L', 'moge3_vitg': 'MoGe-3 G',
         'unidepth_v2_vitl14': 'UniDepthV2 L', 'da3_metric_large': 'DA3-Metric L', 'metric3d_v2_vit_large': 'Metric3Dv2 L',
         'V4-A1': 'V4-A1'}


def save(fig, name, data):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f'{name}.png', dpi=140, bbox_inches='tight')
    (FIG / f'{name}.json').write_text(json.dumps(data, indent=1))
    plt.close(fig)


def fig_decomposition():
    a = json.loads((RR / 'experiments/E001_foundation_diagnostics/analysis.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    data = {}
    for ax, name in zip(axes, ('moge2_vitb', 'moge2_vitl')):
        per = a[name]['t1800_U']['per_domain']; perk = a[name]['t1800_K']['per_domain']
        x = np.arange(len(DOMAINS)); w = 0.2
        raw = [per[d]['abs_rel'] for d in DOMAINS]; rk = [perk[d]['abs_rel'] for d in DOMAINS]
        opt = [per[d]['absrel_opt'] for d in DOMAINS]; al = [per[d]['aligned_abs_rel'] for d in DOMAINS]
        ax.bar(x - 1.5 * w, raw, w, label='raw, unknown K (U)')
        ax.bar(x - 0.5 * w, rk, w, label='raw, known focal (K)')
        ax.bar(x + 0.5 * w, opt, w, label='ORACLE best global scale (U)')
        ax.bar(x + 1.5 * w, al, w, label='median-aligned (U)')
        ax.set_xticks(x); ax.set_xticklabels(DOMAINS, rotation=20); ax.set_title(f'{name} (MEASURED, MacBook, 1800 tok)')
        data[name] = {'raw_U': raw, 'raw_K': rk, 'oracle_scalar_U': opt, 'median_aligned_U': al, 'domains': DOMAINS}
    axes[0].set_ylabel('mean AbsRel (200 exposed images, 40/domain)'); axes[0].legend(fontsize=8)
    fig.suptitle('Error decomposition: one global scalar removes 38-75 % of raw AbsRel (oracle = diagnostic only)')
    save(fig, 'fig_error_decomposition', data)


def fig_correlation():
    res = json.loads((RR / 'experiments/H001_historical_crossmodel/crossmodel_results.json').read_text())
    sel = [r for r in res if (r['dataset'], r['mode']) in (('hammer_reserved', 'known'), ('hammer_reserved', 'unknown'), ('ddad_reserved', 'known'))]
    fig, axes = plt.subplots(1, len(sel), figsize=(6 * len(sel), 5))
    data = {}
    for ax, r in zip(axes, sel):
        ms = [m for m in r['models'] if m != 'V4-A1']
        M = np.eye(len(ms))
        for i, a in enumerate(ms):
            for j, b in enumerate(ms):
                if i != j:
                    k = f'{a}|{b}' if f'{a}|{b}' in r['correlations']['log_scale_pearson'] else f'{b}|{a}'
                    M[i, j] = r['correlations']['log_scale_pearson'][k]
        im = ax.imshow(M, vmin=0, vmax=1, cmap='viridis')
        ax.set_xticks(range(len(ms))); ax.set_xticklabels([NAMES[m] for m in ms], rotation=60, fontsize=8)
        ax.set_yticks(range(len(ms))); ax.set_yticklabels([NAMES[m] for m in ms], fontsize=8)
        for i in range(len(ms)):
            for j in range(len(ms)):
                ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=7, color='w' if M[i, j] < .6 else 'k')
        ax.set_title(f"{r['dataset'].split('_')[0].upper()} {r['mode']} K, n={r['n_images']}")
        data[f"{r['dataset']}_{r['mode']}"] = {'models': ms, 'corr': M.tolist()}
    fig.colorbar(im, ax=axes, shrink=0.7, label='Pearson corr of per-image log-scale error')
    fig.suptitle('HISTORICAL (Lambda RTX 3090, V5 follow-up records; exposed data, diagnostic only)')
    save(fig, 'fig_model_error_correlation', data)


def fig_scale_vs_shape():
    res = json.loads((RR / 'experiments/H001_historical_crossmodel/crossmodel_results.json').read_text())
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    data = {}
    for ax, r in zip(axes, res):
        for m in r['models']:
            s = r['summary'][m]
            ax.scatter(s['mean_abs_log_scale'], s['aligned_abs_rel'], s=40)
            ax.annotate(NAMES[m], (s['mean_abs_log_scale'], s['aligned_abs_rel']), fontsize=7)
        ax.set_xlabel('mean |log scale error| (scale)'); ax.set_ylabel('median-aligned AbsRel (shape)')
        ax.set_title(f"{r['dataset'].split('_')[0].upper()} {r['mode']}")
        data[f"{r['dataset']}_{r['mode']}"] = {m: r['summary'][m] for m in r['models']}
    fig.suptitle('HISTORICAL records: scale error vs shape error per model (models good at shape are not good at scale)')
    save(fig, 'fig_scale_vs_shape', data)


def fig_zoom():
    rows = {n: [json.loads(l) for l in (RR / f'experiments/E001_foundation_diagnostics/records_{n}.jsonl').read_text().splitlines()]
            for n in ('moge2_vitb', 'moge2_vitl')}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    data = {}
    for ax, (n, rr) in zip(axes, rows.items()):
        for cam, c in (('U', 'tab:red'), ('K', 'tab:blue')):
            d = [r['zoom1.5'][cam]['delta'] for r in rr]
            ax.hist(d, bins=40, alpha=0.5, color=c, label=f'{cam}: mean {np.mean(d):+.3f}, mean|.| {np.mean(np.abs(d)):.3f}')
            data[f'{n}_{cam}'] = d
        ax.axvline(0, color='k', lw=0.8)
        ax.set_xlabel('log(metric depth after 1.5x zoom / before), same pixels; ideal = 0'); ax.set_title(f'{n} (MEASURED, MacBook)')
        ax.legend(fontsize=8)
    fig.suptitle('Zoom inconsistency of predicted metric scale (camera change only; physical depth unchanged)')
    save(fig, 'fig_zoom_consistency', data)


def fig_depth_bins():
    a = json.loads((RR / 'experiments/E001_foundation_diagnostics/analysis.json').read_text())
    edges = ['0-2', '2-5', '5-10', '10-20', '20-40', '40-80', '80+']
    fig, ax = plt.subplots(figsize=(8, 4))
    data = {}
    for name, ls in (('moge2_vitl', '-'), ('moge2_vitb', '--')):
        for d in DOMAINS:
            b = a[name]['depth_bin_residual_U1800'][d]
            ks = sorted(b, key=int)
            xs = [int(k) for k in ks if b[k]['pixels'] > 2000]
            ys = [b[str(k)]['mean_log_resid'] for k in xs]
            ax.plot(xs, ys, ls, marker='o', label=f'{name} {d}')
            data[f'{name}_{d}'] = dict(zip([edges[k] for k in xs], ys))
    ax.axhline(0, color='k', lw=0.8); ax.set_xticks(range(7)); ax.set_xticklabels(edges)
    ax.set_xlabel('GT depth bin (m)'); ax.set_ylabel('mean log(pred/GT) after per-image median scaling')
    ax.set_title('Depth-dependent residual (MEASURED, MacBook, U, 1800 tok)'); ax.legend(fontsize=6, ncol=2)
    save(fig, 'fig_depth_bin_residual', data)


def main(argc: int, *argv: str) -> int:
    fig_decomposition(); fig_correlation(); fig_scale_vs_shape(); fig_zoom(); fig_depth_bins()
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
