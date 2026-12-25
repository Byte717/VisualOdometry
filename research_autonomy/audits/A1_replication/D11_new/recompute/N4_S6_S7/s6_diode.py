"""N4_S6_S7 replicator: S6 rows (DIODE camera) from per-pair / per-photo raw files.

Reads only: X15 lens_result.json 'rows' (per-pair), X31 out/pairs.csv, X31b out_b/*_pairs.csv,
out_b/*_vs_moge.csv. Writes s6_out.json next to this file.
"""
import csv
import json
import os

import numpy as np


def main(argc: int, *argv: str) -> int:
    R = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
    out = {}

    # ---------- X15: per-pair lens rows ----------
    d = json.load(open(f'{R}/experiments/X15_benchmark_check/lens_result.json'))
    rows = [r for r in d['rows'] if r['kind'] in ('side', 'tilt')]
    def usable(r):
        return (r.get('n') is not None and r.get('matches') and r['n'] >= 50 and r['n'] / r['matches'] >= 0.4
                and r.get('cells') is not None and r['cells'] >= 6 and r.get('cand'))
    us = [r for r in rows if usable(r)]
    out['x15_pairs'] = len(rows)
    out['x15_usable'] = len(us)
    s887 = np.array([r['cand']['L887'][0] for r in us])
    s1321 = np.array([r['cand']['L1321'][0] for r in us])
    out['x15_L887_s_within5'] = int(np.sum(np.abs(s887 - 1) <= 0.05))
    out['x15_L1321_s_within5'] = int(np.sum(np.abs(s1321 - 1) <= 0.05))
    ff = np.array([r['free'][0] for r in us])
    kind = np.array([r['kind'] for r in us])
    ref887 = np.where(kind == 'side', 886.81, 927.06)
    ref1321 = np.where(kind == 'side', 1321.38, 1321.74)
    out['x15_free_within5_of_file'] = int(np.sum(np.abs(ff / ref887 - 1) <= 0.05))
    out['x15_free_within5_of_1321'] = int(np.sum(np.abs(ff / ref1321 - 1) <= 0.05))
    out['x15_free_within5_of_file_either_axis'] = int(np.sum((np.abs(ff / 886.81 - 1) <= 0.05) | (np.abs(ff / 927.06 - 1) <= 0.05)))
    out['x15_scenes'] = len(set(r['a'][:5] for r in us))
    out['x15_free_side_median'] = float(np.median(ff[kind == 'side']))
    out['x15_free_tilt_median'] = float(np.median(ff[kind == 'tilt']))
    out['x15_free_turn_median'] = float(np.median([r['free'][1] for r in us]))
    out['x15_L1321_s_side_median_x_fx'] = float(np.median(s1321[kind == 'side']) * 1321.38)
    out['x15_L1321_s_tilt_median_x_fy'] = float(np.median(s1321[kind == 'tilt']) * 1321.74)

    # ---------- X31 (MoGe copy) and X31b (makers' npy) per-pair gamma ----------
    def load(f):
        return list(csv.DictReader(open(f)))
    p31 = load(f'{R}/experiments/X31_diode_axis_ray/out/pairs.csv')
    p31b_in = load(f'{R}/experiments/X31_diode_axis_ray/out_b/indoor_pairs.csv')
    p31b_out = load(f'{R}/experiments/X31_diode_axis_ray/out_b/outdoor_pairs.csv')

    def gam(rows, col, whycol):
        g, s = [], []
        for r in rows:
            if r[whycol] == '' and r[col] != '':
                g.append(float(r[col])); s.append(r['scene'])
        return np.array(g), np.array(s)

    def boot_median(g, s, seeds, B):
        scenes = sorted(set(s))
        groups = [g[s == sc] for sc in scenes]
        S = len(scenes)
        los, his = [], []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, S, size=(B, S))
            meds = np.empty(B)
            for b in range(B):
                meds[b] = np.median(np.concatenate([groups[i] for i in idx[b]]))
            lo, hi = np.percentile(meds, [2.5, 97.5])
            los.append(lo); his.append(hi)
        return float(np.mean(los)), float(np.std(los, ddof=1)), float(np.mean(his)), float(np.std(his, ddof=1))

    def exact_median(g, s):
        import itertools
        scenes = sorted(set(s))
        groups = [g[s == sc] for sc in scenes]
        S = len(scenes)
        meds = []
        for combo in itertools.product(range(S), repeat=S):
            meds.append(np.median(np.concatenate([groups[i] for i in combo])))
        meds = np.array(meds)
        return {m: [float(np.percentile(meds, 2.5, method=m)), float(np.percentile(meds, 97.5, method=m))]
                for m in ('linear', 'lower', 'higher', 'nearest', 'midpoint')}

    seeds = list(range(1001, 1011))
    res = {}
    for name, rows_, col, why in [
            ('copy_loader_all', p31, 'gamma_ldr', 'why_ldr'),
            ('copy_raw_all', p31, 'gamma_raw', 'why_raw'),
            ('makers_indoor', p31b_in, 'gamma', 'why'),
            ('makers_outdoor', p31b_out, 'gamma', 'why')]:
        g, s = gam(rows_, col, why)
        e = dict(n=int(len(g)), scenes=sorted(set(s.tolist())), median=float(np.median(g)))
        e['boot'] = boot_median(g, s, seeds, 1000)
        e['exact'] = exact_median(g, s)
        res[name] = e
    # copy, indoor scenes only (alternative)
    io = np.array([r['io'] for r in p31])
    g, s = gam([r for r in p31 if r['io'] == 'indoors'], 'gamma_ldr', 'why_ldr')
    res['copy_loader_indoor'] = dict(n=int(len(g)), median=float(np.median(g)), boot=boot_median(g, s, seeds, 1000),
                                     exact=exact_median(g, s))
    out['gamma'] = res

    # ---------- X31b free-fit focal lengths on makers' photos ----------
    def ff_med(rows, kind):
        v = [float(r['free_f']) for r in rows if r['x15_usable'] == '1' and r['free_f'] != '' and r['kind'] == kind]
        return float(np.median(v)), len(v)
    foc = {}
    for nm, rws in [('indoor', p31b_in), ('outdoor', p31b_out), ('pooled', p31b_in + p31b_out)]:
        foc[nm] = {'side': ff_med(rws, 'side'), 'tilt': ff_med(rws, 'tilt')}
    out['makers_free_f'] = foc

    # ---------- valid pixels left out by the copy ----------
    def share(f):
        rd = list(csv.DictReader(open(f)))
        sh = np.array([100.0 * float(r['only_npy']) / (float(r['common']) + float(r['only_npy'])) for r in rd])
        sh2 = np.array([100.0 * (float(r['only_npy']) - float(r['only_png'])) / (float(r['common']) + float(r['only_npy'])) for r in rd])
        return dict(n=int(len(sh)), median=float(np.median(sh)), min=float(sh.min()), max=float(sh.max()),
                    median_net=float(np.median(sh2)), only_png_total=float(sum(float(r['only_png']) for r in rd)))
    out['left_out_indoor'] = share(f'{R}/experiments/X31_diode_axis_ray/out_b/indoor_vs_moge.csv')
    out['left_out_outdoor'] = share(f'{R}/experiments/X31_diode_axis_ray/out_b/outdoor_vs_moge.csv')

    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(out, open(os.path.join(here, 's6_out.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
