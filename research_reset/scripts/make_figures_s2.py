"""Session-2 figures from measured records (E020, E021, E022).  Data behind each figure saved alongside as JSON."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RR = Path(__file__).resolve().parents[1]
FIG = RR / 'figures'
A = json.loads((RR / 'experiments/E020_camera_consistency/analysis.json').read_text())
models = [m for m in ('moge2_vitb', 'moge2_vitl', 'metricanything', 'foundationgeo', 'unidepthv2', 'da3metric') if m in A]
ks = ('z1.25', 'z1.5', 'z2')

fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
data = {}
for ax, cam in zip(axes, ('U', 'K')):
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        vals = [A[m].get(f'{k}_{cam}', {}).get('mean_abs_delta', np.nan) for k in ks]
        blur = [A[m].get(f'{k}_{cam}', {}).get('mean_abs_delta_blur_control', np.nan) for k in ks]
        x = np.arange(3) + i * w
        ax.bar(x, vals, w, label=m)
        ax.scatter(x, [b if b is not None else np.nan for b in blur], color='k', marker='_', s=120, zorder=3)
        data[f'{m}_{cam}'] = {'abs_delta': vals, 'blur_control': blur}
    ax.axhline(0.07, color='r', ls='--', lw=0.8); ax.axhline(0.04, color='g', ls=':', lw=0.8)
    ax.set_xticks(np.arange(3) + 0.4 - w / 2); ax.set_xticklabels(['zoom 1.25x', '1.5x', '2x'])
    ax.set_title(f'regime {cam} ({"model focal" if cam == "U" else "true focal"})'); ax.legend(fontsize=7)
axes[0].set_ylabel('mean |Δ log metric depth| on identical pixels')
fig.suptitle('E020 (MEASURED, MacBook, 191 exposed images): zoom inconsistency; black ticks = interpolation control; red = 0.07, green = 0.04')
fig.savefig(FIG / 'fig_E020_zoom_consistency.png', dpi=130, bbox_inches='tight'); (FIG / 'fig_E020_zoom_consistency.json').write_text(json.dumps(data))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4)); data = {}
for m in models:
    for cam, mk in (('U', 'o'), ('K', 's')):
        s = A[m].get(f'z1.5_{cam}')
        if s:
            ax.scatter(s['mean_delta_S'], s['mean_delta_Z'], marker=mk, s=60, label=f'{m} {cam}')
            data[f'{m}_{cam}'] = [s['mean_delta_S'], s['mean_delta_Z']]
xs = np.linspace(-0.2, 0.45, 10); ax.plot(xs, -xs, 'k--', lw=0.8, label='perfect cancellation (ΔS + ΔZ = 0)')
ax.set_xlabel('mean Δ log scale pathway (1.5x zoom)'); ax.set_ylabel('mean Δ log relative depth pathway'); ax.legend(fontsize=6)
ax.set_title('E020 pathway decomposition (MEASURED)')
fig.savefig(FIG / 'fig_E020_pathways.png', dpi=130, bbox_inches='tight'); (FIG / 'fig_E020_pathways.json').write_text(json.dumps(data)); plt.close(fig)

P = json.loads((RR / 'experiments/E021_layer_probe/results.json').read_text())
E = json.loads((RR / 'experiments/E022_normal_consistency/results.json').read_text())
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
names = ['sum', 'l11', 'cat_tapped', 'cat4', 'rp768']
axes[0].bar(names, [P[n]['r2_rel_logdepth'] for n in names]); axes[0].set_ylim(0.8, 0.9)
axes[0].set_title('E021 linear probe R² (relative log-depth), ViT-B (MEASURED; y truncated)')
labels = ['normal head', 'point map', 'after propagation']
axes[1].bar(labels, [E['err_head'], E['err_points'], E['err_refined']]); axes[1].set_title('E022 normal error vs GT (°), ViT-L (MEASURED)')
fig.savefig(FIG / 'fig_E021_E022.png', dpi=130, bbox_inches='tight')
(FIG / 'fig_E021_E022.json').write_text(json.dumps({'probe': {n: P[n] for n in names}, 'normals': {k: E[k] for k in ('err_head', 'err_points', 'err_refined')}}))
plt.close(fig)
print('ok')
