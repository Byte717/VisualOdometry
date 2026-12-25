# Over-sets pair counts (line 733): size pairs and pairs among seven newer large models, cut photos, U.
import importlib.util
import itertools
import json
import numpy as np
from scipy import stats

HERE = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/D11_new/recompute/N7_tableS8_a'
spec = importlib.util.spec_from_file_location('core', HERE + '/core.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
SETS = core.SETS


def main(argc, *argv):
    D = core.load()
    U = [r for r in D['runs'] if not r.endswith('_withK')]
    per = {}
    for r in U:
        pm = core.place_means(D, np.abs(D['cols']['cut:' + r]))
        per[r] = np.array([pm[s].mean() for s in SETS])
    t6 = stats.t.ppf(.975, 6)

    def over(a, b):
        d = np.log(per[a] / per[b])
        m, sd = d.mean(), d.std(ddof=1)
        lo, hi = m - t6 * sd / np.sqrt(7), m + t6 * sd / np.sqrt(7)
        g = 100 * (1 - per[a] / per[b])
        gm, gs = g.mean(), g.std(ddof=1)
        glo, ghi = gm - t6 * gs / np.sqrt(7), gm + t6 * gs / np.sqrt(7)
        return dict(a=a, b=b, gain_log=100 * (1 - np.exp(m)), lo_log=100 * (1 - np.exp(hi)), hi_log=100 * (1 - np.exp(lo)),
                    decided_log=bool(lo > 0 or hi < 0), larger_better_log=bool(hi < 0),
                    gain_arith=gm, lo_arith=glo, hi_arith=ghi, decided_arith=bool(glo > 0 or ghi < 0), larger_better_arith=bool(glo > 0))

    # 13 size pairs (X29b R5 list): (larger, smaller)
    def size_pairs(moge2_L):
        fam = {'MoGe-2': [moge2_L, 'moge2_vitb', 'moge2_vits'],
               'UniDepthV2': ['unidepth_v2', 'unidepth_v2_vitb', 'unidepth_v2_vits'],
               'UniK3D': ['unik3d', 'unik3d_vitb', 'unik3d_vits'],
               'DepthPro2': ['depthpro2', 'depthpro2_b', 'depthpro2_s'],
               'MoGe-3': ['moge3_vitg', 'moge3']}
        return [(f[i], f[j]) for f in fam.values() for i in range(len(f)) for j in range(i + 1, len(f))]

    out = {}
    for tag, pairs in [('13_moge2plain', size_pairs('moge2')), ('13_moge2normal', size_pairs('moge2_vitl_normal')),
                       ('16_literal_18runs', size_pairs('moge2_vitl_normal') + [('depthpro2_h', x) for x in ['depthpro2', 'depthpro2_b', 'depthpro2_s']])]:
        rs = [over(a, b) for a, b in pairs]
        out['size_' + tag] = dict(n_pairs=len(pairs), decided_log=sum(r['decided_log'] for r in rs),
                                  expected_dir_log=sum(r['larger_better_log'] for r in rs),
                                  decided_arith=sum(r['decided_arith'] for r in rs),
                                  expected_dir_arith=sum(r['larger_better_arith'] for r in rs), pairs=rs)
    for tag, seven in [('newer7_L', ['moge2', 'moge3', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2', 'unidepth_v2']),
                       ('newer7_largest', ['moge2', 'moge3_vitg', 'metricanything_pointmap', 'unik3d', 'foundationgeo', 'depthpro2_h', 'unidepth_v2'])]:
        rs = [over(a, b) for a, b in itertools.combinations(seven, 2)]
        out['large_' + tag] = dict(n_pairs=len(rs), decided_log=sum(r['decided_log'] for r in rs),
                                   decided_arith=sum(r['decided_arith'] for r in rs), pairs=rs)
    with open(HERE + '/partB.json', 'w') as f:
        json.dump(out, f, indent=1, default=float)
    for k, v in out.items():
        print(k, {a: b for a, b in v.items() if a != 'pairs'})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
