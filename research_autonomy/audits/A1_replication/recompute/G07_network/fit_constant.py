"""Constant k fitted on MoGe-2's errors (reduced setting) at the early-stopping places.

Primary reading: k minimises the average |e + k| over the stop places with the paper's
weighting (views equal within a place, places equal within a family, families equal),
full views (v = 0), all seven training families (CARLA included: 165 places).
"""
import json
import sys
import collections
import numpy as np
sys.path.insert(0, '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/audits/A1_replication/recompute/G07_network')
from common import RA, HERE, wmedian


def main(argc, *argv):
    G = [json.loads(l) for l in open(RA + 'results/r4_C1/runs/b0/gate.jsonl')]
    out = {}

    def fam(r, split_ms=False):
        return r['part'] if split_ms else r['family']

    def fit(vs=(0,), fams_excl=(), split_ms=False, crit='l1', role='stop'):
        rr = [r for r in G if r['role'] == role and r['v'] in vs and r['family'] not in fams_excl]
        F = sorted(set(fam(r, split_ms) for r in rr))
        pl = collections.defaultdict(list)
        for r in rr:
            pl[(fam(r, split_ms), r['part'], r['scene'])].append(r['e_old'])
        nplace = collections.Counter(k[0] for k in pl)
        x, w = [], []
        for k, v in pl.items():
            for e in v:
                x.append(-e)
                w.append(1.0 / (len(F) * nplace[k[0]] * len(v)))
        x, w = np.array(x), np.array(w)
        if crit == 'l1':
            k = wmedian(x, w)
        elif crit == 'wmean':
            k = float(np.sum(w * x) / np.sum(w))
        elif crit == 'median_plain':
            k = float(np.median(x))
        elif crit == 'mean_plain':
            k = float(np.mean(x))
        obj = float(np.sum(w * np.abs(-x + k)) / np.sum(w))
        return float(k), len(pl), len(F), obj

    out['primary_l1_v0_7fam'] = fit()
    out['alt_l1_v0_6fam_noCARLA'] = fit(fams_excl=('CARLA',))
    out['alt_l1_v01_7fam'] = fit(vs=(0, 1))
    out['alt_l1_v0_8groups_MSsplit'] = fit(split_ms=True)
    out['alt_negwmean_v0_7fam'] = fit(crit='wmean')
    out['alt_negmedian_plain_v0'] = fit(crit='median_plain')
    out['alt_negmean_plain_v0'] = fit(crit='mean_plain')
    out['n_stop_places_all_families'] = len(set((r['part'], r['scene']) for r in G if r['role'] == 'stop'))
    json.dump(out, open(HERE + 'out_constant.json', 'w'), indent=1)
    for k, v in out.items():
        print(k, v)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
