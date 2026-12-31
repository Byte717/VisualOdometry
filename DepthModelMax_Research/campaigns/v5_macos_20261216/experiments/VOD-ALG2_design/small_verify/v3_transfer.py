"""Verifier V3 (SMALL check 2): DINOv2-L -> MoGe transfer of Lambda from the E018 tie_log (MoGe statistics) vs the
E020 spectra (DINOv2-L in48). Read-only, CPU, no GT."""
import json, sys
import numpy as np

sys.path.insert(0, '/Users/Shared/Code/Projects/VisualOdometry')
from research_reset.vodepth import alloc as A  # noqa: E402

EXP = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'


def main(argc, *argv):
    s = json.load(open(EXP + 'VOD-E020_wf_ps/spectra.json'))
    dino = {(it['pair'], it['matrix']): it for it in s['items']}
    rows = {'ps r101': 'VOD-E018_ladder_eval/vitl-F9r101w+ps_dev/harness_row.json',
            'ps+wf': 'VOD-E018_wbc_eval/vitl-F9r101w+ps+rma7b4c1693e_dev/harness_row.json',
            'psc r101': 'VOD-E018_ladder_eval/vitl-F9r101w+psc_dev/harness_row.json'}
    for lab, p in rows.items():
        h = json.load(open(EXP + p))
        tl = h['counts']['tie_log']
        sJ = 0.0; sJd = 0.0; rat_tot = []; rat_J = []
        for r in tl:
            it = dino[(r['pair'], r['matrix'])]
            sJ += r['J'] / it['N']
            rank = r['rank']
            rho = A.rho_at(it, rank)
            sJd += rho
            t0 = float(np.sum(it['sigma2']))
            rat_tot.append(r['J_total'] / t0)
            if rho > 0:
                rat_J.append(r['J'] / (rho * it['N']))
        rat_tot = np.array(rat_tot); rat_J = np.array(rat_J)
        print('%-9s items %d  sum J_MoGe/N_DINO %.4f  Lambda_DINO %.4f  ratio %.3f | J_total ratio median %.3f '
              '(min %.3f max %.3f) | per-item J ratio median %.3f (IQR %.3f-%.3f, min %.3f max %.3f)' % (
                  lab, len(tl), sJ, sJd, sJ / sJd, np.median(rat_tot), rat_tot.min(), rat_tot.max(),
                  np.median(rat_J), *np.percentile(rat_J, [25, 75]), rat_J.min(), rat_J.max()))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
