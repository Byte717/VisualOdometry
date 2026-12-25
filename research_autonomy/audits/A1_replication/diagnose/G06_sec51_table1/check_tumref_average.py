"""Diagnosis of L169.7 / L592.5 (TUM-Ref, cut photos, unknown camera: gain of the average of four over MetricAnything).
Reads the read-only iLab copies made by the blind replicator (recompute/G06_sec51_table1__a/ilab_raw).
Computes the gain in two ways, photos equal, one scene:
  (a) source method (code/x16/tumref_two_ways.py:36): mean over the four members of the per-photo signed e_med, then |.|;
  (b) averaged log-depth map (the 'ensemble/U' arm of the dry run, code/arms.py gate1: geometric mean of the four maps per pixel).
Also checks that the member arms of the dry run equal the tumref_eval records (same photos, same scores).
usage: python check_tumref_average.py <ilab_raw dir>"""
import json
import os

import numpy as np

FOUR = ('metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d')


def rd(p):
    return [json.loads(x) for x in open(p)]


def main(argc: int, *argv: str) -> int:
    raw = argv[1]
    out = {}
    for reg in 'UK':
        ev = {m: {r['id']: r['e_med'] for r in rd(os.path.join(raw, 'tumref_eval', f'{m}.jsonl')) if r['reg'] == reg} for m in FOUR}
        un = {m: {r['id']: r['e_med'] for r in rd(os.path.join(raw, 'tumref', f'{m}.jsonl')) if r['reg'] == reg} for m in FOUR}
        arms = {}
        for r in rd(os.path.join(raw, 'dry_tumref', 'arms.jsonl')):
            if r.get('fail'):
                continue
            arms.setdefault(r['arm'], {})[r['id']] = r['e_med']
        ids = sorted(set.intersection(*(set(ev[m]) for m in FOUR), *(set(un[m]) for m in FOUR)))
        E = {m: np.array([ev[m][i] for i in ids]) for m in FOUR}
        U = {m: np.array([un[m][i] for i in ids]) for m in FOUR}
        g = lambda avg, ref: 100*(1-np.abs(avg).mean()/np.abs(ref).mean())
        res = dict(n_photos=len(ids))
        res['cut_mean_of_signed_e'] = g(np.mean([E[m] for m in FOUR], 0), E['metricanything_pointmap'])
        res['uncut_mean_of_signed_e'] = g(np.mean([U[m] for m in FOUR], 0), U['metricanything_pointmap'])
        res['cut_mean_of_abs_e_members'] = g(np.mean([np.abs(E[m]) for m in FOUR], 0), E['metricanything_pointmap'])
        ens = arms.get(f'ensemble/{reg}')
        if ens is not None:
            ia = sorted(set(ens) & set(ids))
            res['dry_n_photos'] = len(ia)
            dmax = max(abs(arms[f'{m}/{reg}'][i]-ev[m][i]) for m in FOUR for i in ia)
            res['dry_member_vs_tumref_eval_max_abs_diff'] = dmax
            maD = np.array([arms[f'metricanything_pointmap/{reg}'][i] for i in ia])
            maE = np.array([ev['metricanything_pointmap'][i] for i in ia])
            ensv = np.array([ens[i] for i in ia])
            res['cut_averaged_map_vs_MA_dry'] = g(ensv, maD)
            res['cut_averaged_map_vs_MA_eval'] = g(ensv, maE)
            res['cut_mean_of_signed_e_dry_members'] = g(np.mean([[arms[f'{m}/{reg}'][i] for i in ia] for m in FOUR], 0), maD)
            mse = np.mean([[ev[m][i] for i in ia] for m in FOUR], 0)
            res['per_photo_e_map_minus_mean_e'] = dict(median_abs=float(np.median(np.abs(ensv-mse))), max_abs=float(np.abs(ensv-mse).max()), mean_signed=float(np.mean(ensv-mse)))
            res['mean_abs_e'] = dict(MA=float(np.abs(maE).mean()), averaged_map=float(np.abs(ensv).mean()), mean_of_signed_e=float(np.abs(mse).mean()))
        out[reg] = res
        print(reg, json.dumps(res, indent=1, default=float))
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'check_tumref_average.json'), 'w'), indent=1, default=float)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
