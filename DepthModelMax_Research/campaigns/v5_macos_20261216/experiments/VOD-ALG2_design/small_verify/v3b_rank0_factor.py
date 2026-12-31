"""Verifier V3b: budget dependence of the DINO->MoGe Lambda factor (rank-0 end, from tie_log J_total). CPU, no GT."""
import json
import numpy as np
EXP = '/Users/Shared/Code/Projects/VisualOdometry/DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/'


def main(argc, *argv):
    s = json.load(open(EXP + 'VOD-E020_wf_ps/spectra.json'))
    dino = {(it['pair'], it['matrix']): it for it in s['items']}
    h = json.load(open(EXP + 'VOD-E018_ladder_eval/vitl-F9r101w+ps_dev/harness_row.json'))
    num = sum(r['J_total'] / dino[(r['pair'], r['matrix'])]['N'] for r in h['counts']['tie_log'])
    den = sum(float(np.sum(it['sigma2'])) / it['N'] for it in s['items'])
    print('rank-0 Lambda: MoGe J_total / N_DINO %.4f ; DINO %.4f ; factor %.3f' % (num, den, num / den))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
