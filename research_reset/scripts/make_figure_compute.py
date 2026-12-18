"""Compute-estimate figure (ESTIMATES from COMPUTE_BUDGET.md, not measurements)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
stages = ['P-1 ViT-B screen', 'P-2 ViT-L confirm', 'P-3 FoundationGeo', 'eval', 'fine-tune scale\n(2 arms x 2 seeds)', 'full retrain\n(2 arms)']
lo = [44, 44, 12, 5, 350, 7700]
hi = [180, 178, 44, 15, 1400, 7700]
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(range(len(stages)), hi, color='lightsteelblue', label='upper estimate')
ax.bar(range(len(stages)), lo, color='steelblue', label='lower estimate')
ax.set_yscale('log'); ax.set_xticks(range(len(stages))); ax.set_xticklabels(stages, fontsize=8)
ax.set_ylabel('A100-hours (log scale)')
ax.set_title('HYPOTHETICAL compute ESTIMATES (assumed 2-8 img/s/GPU ViT-L, 5-20 ViT-B); nothing measured on GPU')
ax.legend()
fig.savefig(ROOT / 'research_reset' / 'figures' / 'fig_compute_estimate.png', dpi=130, bbox_inches='tight')
(ROOT / 'research_reset' / 'figures' / 'fig_compute_estimate.json').write_text(json.dumps({'stages': stages, 'low': lo, 'high': hi, 'status': 'estimate'}))
