"""Figures + data: (a) per-family LOFO change vs T0 (U and K) for T3, T3o and the controls; (b) in-distribution vs LOFO gain on the same dev views (domain-specific part)."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
import s4analysis as A
from depthModelMax.v6 import cachedata as cd

S4 = A.S4
ctrl = json.loads((S4 / 'tables' / 'controls_lofo.json').read_text())
fams = A.ADEQUATE
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
data = {}
for k, reg in enumerate(('U', 'K')):
    g = {arm: json.loads((S4 / 'tables' / f'gate_S3i_{arm}.json').read_text()) for arm in ('T3', 'T3o')}
    series = {'T3 (LoRA+decoder)': [g['T3']['families'][f][reg]['vs_T0']['rel'] for f in fams], 'T3o (family-centred)': [g['T3o']['families'][f][reg]['vs_T0']['rel'] for f in fams],
              'train constant': [ctrl[reg]['families'][f]['const_rel'] for f in fams], 'T1 pooled head': [ctrl[reg]['families'][f]['T1_rel'] for f in fams],
              'ViT-L+FoundationGeo ensemble': [ctrl[reg]['families'][f]['ens_rel'] for f in fams]}
    data[reg] = series
    w = 0.16
    for i, (n, v) in enumerate(series.items()):
        ax[k].bar(np.arange(len(fams)) + (i - 2) * w, [100 * x for x in v], w, label=n)
    ax[k].axhline(0, c='k', lw=.6); ax[k].set_xticks(range(len(fams))); ax[k].set_xticklabels([f.replace('_', '\n') for f in fams])
    ax[k].set_ylabel('% change in AbsRel vs ViT-B T0'); ax[k].set_title(f'LOFO, {"unknown" if reg == "U" else "known"} intrinsics'); ax[k].set_ylim(-50, 90)
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(S4 / 'figures' / 'fig_lofo_per_family.png', dpi=110)
json.dump(data, open(S4 / 'figures' / 'fig_lofo_per_family.json', 'w'), indent=1)

# decomposition: in-distribution (T3, all families in fit) vs LOFO (T3, family held out) on the SAME dev views
rin = A.load_run('S1i_T3_indist_all_s0')
b_in = A.baseline(rin['view_id'])
rows = []
for f in fams:
    m_in = rin['family'] == f
    base = cd.absrel_rows(b_in['logD_u'][m_in], b_in['gt'][m_in]); mod = cd.absrel_rows(rin['logD_u'][m_in], b_in['gt'][m_in])
    rl = A.load_run(f'S3i_T3_lofo_{f}_s0')
    dev = rl['bucket'] == 'dev'
    bl = A.baseline(rl['view_id'][dev])
    base2 = cd.absrel_rows(bl['logD_u'], bl['gt']); mod2 = cd.absrel_rows(rl['logD_u'][dev], bl['gt'])
    r_in, r_lo = np.nanmean(mod) / np.nanmean(base) - 1, np.nanmean(mod2) / np.nanmean(base2) - 1
    rows.append({'family': f, 'dev_views': int(m_in.sum()), 'in_distribution_rel': float(r_in), 'lofo_rel_same_dev_views': float(r_lo), 'domain_specific_part': float(r_in - r_lo)})
json.dump(rows, open(S4 / 'tables' / 'decomposition_indist_vs_lofo.json', 'w'), indent=1)
print(json.dumps(rows, indent=1))
