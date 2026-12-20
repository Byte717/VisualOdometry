"""R03 — figures for the re-analysis of existing V6 outputs (reads independent_theory_review/data/r01_*.csv only)."""
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def main(argc: int, *argv: str) -> int:
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    D = HERE / 'data'
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    h = pd.read_csv(D / 'r01_head_offset_vs_within.csv')
    h = h[h.partition == 'dev']
    lab = [f'{f.replace("foundationgeo", "FG")}/{r}' for f, r in zip(h.foundation, h.regime)]
    x = np.arange(len(h))
    for i, (nm, c) in enumerate((('identity', 'gray'), ('train_constant', 'tab:blue'), ('domain_prior_PRIV', 'tab:purple'), ('V6_head', 'tab:red'))):
        ax[0].bar(x + i * 0.2 - 0.3, h[f'{nm}_within_mse'], 0.2, color=c, alpha=0.6, label=f'{nm}: within-domain')
        ax[0].bar(x + i * 0.2 - 0.3, h[f'{nm}_offset_mse'], 0.2, bottom=h[f'{nm}_within_mse'], color=c, hatch='//', edgecolor='k', label=f'{nm}: domain offset')
    ax[0].set_xticks(x); ax[0].set_xticklabels(lab, fontsize=8); ax[0].set_ylabel('mean squared log-scale error (dev)')
    ax[0].set_title('In-domain V6 gain is mostly WITHIN-domain (R01-4)'); ax[0].legend(fontsize=5, ncol=2)
    for k, (tag, reg) in enumerate((('V604noaug', 'U'), ('V604', 'U'))):
        p = pd.read_csv(D / f'r01_crop_pairs_vitb_{tag}_{reg}.csv')
        p = p[p.bucket == 'dev']
        ax[1 + k].scatter(p.ystar - p.ystar_orig, p.yhat - p.yhat_orig, s=5, alpha=0.4)
        lim = [-0.6, 0.6]
        ax[1 + k].plot(lim, lim, 'k--', lw=0.8); ax[1 + k].axhline(0, c='gray', lw=0.5); ax[1 + k].set_xlim(lim); ax[1 + k].set_ylim(lim)
        ax[1 + k].set_xlabel('required change  y*(crop) - y*(orig)'); ax[1 + k].set_ylabel('head change  y_hat(crop) - y_hat(orig)')
        r = np.corrcoef(p.ystar - p.ystar_orig, p.yhat - p.yhat_orig)[0, 1]
        ax[1 + k].set_title(f'ViT-B {"no-aug (final recipe)" if tag.endswith("noaug") else "crop-aug"} head, regime {reg}, dev pairs: r={r:.2f}', fontsize=9)
    plt.tight_layout(); plt.savefig(HERE / 'figures' / 'r01_existing_evidence.png', dpi=130)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
