"""Verifier V5 (SMALL): late-block weighting evidence. Per-plan CLS-tap infidelity per unit D (E018/E014 plans.csv,
train fid frames) and the per-block distribution of D (ridge in-sample / E_k). Read-only, CPU, no GT."""
import csv
import numpy as np
import v2_w_route as V2


def main(argc, *argv):
    E = np.array([float(r['energy']) for r in V2.rows(V2.EXP + 'VOD-E018_wridge_plan/obs_blocks.csv')])
    pl18 = {r['name']: r for r in csv.DictReader(open(V2.EXP + 'VOD-E018_wridge_plan/plans.csv'))}
    pl14 = {r['name']: r for r in csv.DictReader(open(V2.EXP + 'VOD-E014_harness_plan/plans.csv'))}
    for name, src, key, plan in (('Wobs-global+ridge', pl18, 'insample_err', 'Wobs-global+ridge'),
                                 ('Wobs-uniform+ridge', pl18, 'insample_err', 'Wobs-uniform+ridge'),
                                 ('Wflap-uniform+ridge', pl18, 'insample_err', 'Wflap-uniform+ridge'),
                                 ('Wflap-global+ridge', pl18, 'insample_err', 'Wflap-global+ridge'),
                                 ('Wflap-uniform+bc', pl14, 'insample_ref', 'Wflap-uniform+ridge'),
                                 ('Wflap-global+bc', pl14, 'insample_ref', 'Wflap-global+ridge')):
        d = np.zeros(24)
        for r in V2.rows(V2.EXP + 'VOD-E018_wridge_plan/ridge_blocks.csv', plan=plan):
            d[int(r['block'])] = float(r[key]) / E[int(r['block'])]
        D = d.sum()
        cls4 = float(src[name]['cls4']); rel4 = float(src[name]['rel4']); relm = float(src[name]['rel_mean'])
        print('%-20s D %.4f  late(19-23) share %.3f  B22+B23 share %.3f  B0 share %.3f | (1-cls4)/D %.4f  rel4/D %.4f '
              'rel_mean/D %.4f' % (name, D, d[19:].sum() / D, d[22:].sum() / D, d[0] / D, (1 - cls4) / D, rel4 / D,
                                   relm / D))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
