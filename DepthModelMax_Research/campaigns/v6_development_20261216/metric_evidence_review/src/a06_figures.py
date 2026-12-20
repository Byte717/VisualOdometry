"""A06: figure from the saved A01-A04 tables (data are the CSVs in ../data). CPU only."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = HERE.parent / 'data'
F = HERE.parent / 'figures'


def main():
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    h = pd.read_csv(D / 'a01_headroom_by_family.csv')
    h = h[(h.regime == 'U') & (h.family == 'arkit_ipad')]
    x = np.arange(len(h))
    ax[0].bar(x - 0.2, h.absrel_base, 0.4, label='raw AbsRel (unknown K)')
    ax[0].bar(x + 0.2, h.absrel_oracle_scale, 0.4, label='with oracle global scale')
    ax[0].set_xticks(x); ax[0].set_xticklabels(h.foundation)
    ax[0].set_title('ARKitScenes: scale headroom (train+dev, 669 views)'); ax[0].set_ylabel('AbsRel'); ax[0].legend(fontsize=8)
    p = pd.read_csv(D / 'a04_power_sim_arkit.csv')
    for f, c in zip(('A.vitb', 'A.vitl', 'foundationgeo'), ('C0', 'C1', 'C2')):
        for sh, ls in ((0.0, '-'), (0.5, '--')):
            q = p[(p.foundation == f) & (p.shared_cue_error_within_visit == sh)]
            ax[1].plot(q.rho_cue_ystar, 100 * q.mean_rel_change, ls, color=c, marker='o', ms=3, label=f'{f}' + (' (shared visit noise)' if sh else ''))
    ax[1].axhline(0, color='k', lw=0.5); ax[1].set_xlabel('corr(cue, y*) (synthetic cue, ARKit, baseline = identity)'); ax[1].set_ylabel('relative AbsRel change vs identity (%)')
    ax[1].set_title('A04: cross-validated gain of a linear cue (analysis power study)'); ax[1].legend(fontsize=7)
    for f, c in zip(('A.vitb', 'A.vitl', 'foundationgeo'), ('C0', 'C1', 'C2')):
        q = p[(p.foundation == f) & (p.shared_cue_error_within_visit == 0.0)]
        ax[2].plot(q.rho_cue_ystar, q.power_ci_excludes_0, color=c, marker='o', ms=3, label=f)
    ax[2].axhline(0.8, color='gray', ls=':'); ax[2].set_xlabel('corr(cue, y*)'); ax[2].set_ylabel('P(95% cluster CI of AbsRel change excludes 0)')
    ax[2].set_title('A04: power of the AbsRel gate (223 visits)'); ax[2].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(F / 'f1_headroom_and_power.png', dpi=130)
    print('saved')


if __name__ == '__main__':
    main()
