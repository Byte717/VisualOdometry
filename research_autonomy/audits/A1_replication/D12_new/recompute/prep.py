"""D12 blind recompute, step 1: per-photo signed errors e aligned to the published photo list, per config.

Inputs (raw only):
  results/dimed_errors/errors_44runs.npz   published per-photo e of 44 runs (cut photos), 7 sets, DIODE places
  results/x22/records.jsonl.gz             five models, frame W (whole) / L (loader cut), cam U/K
  results/x36/records.jsonl.gz             largest Depth Pro 2 (depthpro2_h), same fields
  results/x25/records.jsonl.gz             the five models of x22 with about 1,200 tokens (level 'low'), frames W and L
Output: data.npz in this folder: for each set s: pl_<s> place label per photo, and E_<cfg>_<s> per-photo e.
Configs: pub|<run>        published cut errors (all 7 sets)
         W|<model>|<cam>  whole photos (6 sets from records; DIODE = published run, loader changes nothing there)
         L|<model>|<cam>  our runs of the loader's cut photo (179 photos only; for the parity checks)
         lowW|<model>|<cam>, lowL|<model>|<cam>  1,200-token runs (DIODE from the x25 DIODE run)
"""
import os
import gzip
import json
import collections
import numpy as np

ROOT = '/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
HERE = os.path.dirname(os.path.abspath(__file__))
SETS7 = ['NYUv2', 'KITTI', 'ETH3D', 'iBims-1', 'DDAD', 'DIODE', 'HAMMER']
RUNMAP = {'moge2': 'moge2', 'metricanything_pointmap': 'metricanything_pointmap', 'unik3d': 'unik3d',
          'foundationgeo': 'foundationgeo', 'unidepth_v2': 'unidepth_v2', 'depthpro2_h': 'depthpro2_h'}


def main(argc: int, *argv: str) -> int:
    z = np.load(ROOT + '/results/dimed_errors/errors_44runs.npz', allow_pickle=False)
    E, runs, ds, pl, fn = z['E'], [str(r) for r in z['runs']], z['ds'].astype(str), z['pl'].astype(str), z['fn'].astype(str)
    ridx = {r: i for i, r in enumerate(runs)}
    recs = []
    for f in ('x22', 'x36'):
        recs += [json.loads(l) for l in gzip.open(ROOT + f'/results/{f}/records.jsonl.gz', 'rt')]
    low = [json.loads(l) for l in gzip.open(ROOT + '/results/x25/records.jsonl.gz', 'rt')]

    W = collections.defaultdict(dict)   # (model, cam) -> {(set,id): e}
    L = collections.defaultdict(dict)
    place = {}
    for r in recs:
        k = (r['set'], r['id'])
        if r['frame'] == 'W' and r['cam'] in ('U', 'K'):
            W[(r['model'], r['cam'])][k] = r['e']
            place[k] = str(r['place'])
        elif r['frame'] == 'L' and r['cam'] in ('U', 'K'):
            L[(r['model'], r['cam'])][k] = r['e']
    LW = collections.defaultdict(dict)
    LL = collections.defaultdict(dict)
    lowplace = {}
    for r in low:
        k = (r['set'], r['id'])
        if r['level'] == 'low':
            (LW if r['frame'] == 'W' else LL)[(r['model'], r['cam'])][k] = r['e']
            lowplace[k] = str(r['place'])
        else:
            (LW if r['frame'] == 'W' else LL)[(r['model'], r['cam'], r['level'])][k] = r['e']

    out = {}
    info = {}
    for s in SETS7:
        idx = np.where(ds == s)[0]
        keys = [(s, fn[i]) for i in idx]
        if s == 'DIODE':
            places = pl[idx]
        else:
            places = np.array([place[k] for k in keys])
            info[s + '_npz_pl_mismatch_vs_records'] = int(sum(place[k] != pl[i] for k, i in zip(keys, idx)))
        lowmis = sum(lowplace.get(k) is not None and lowplace[k] != p for k, p in zip(keys, places))
        info[s + '_x25_place_mismatch'] = int(lowmis)
        out['pl_' + s] = places
        out['fn_' + s] = fn[idx]
        for r in runs:
            out[f'E_pub|{r}_{s}'] = E[idx, ridx[r]]
        for (m, cam) in [k for k in W if k[0] in RUNMAP]:
            run = RUNMAP[m] + ('' if cam == 'U' else '_withK')
            if s == 'DIODE':
                out[f'E_W|{m}|{cam}_{s}'] = E[idx, ridx[run]]
            else:
                out[f'E_W|{m}|{cam}_{s}'] = np.array([W[(m, cam)][k] for k in keys])
        for (m, cam) in [k for k in L if k[0] in RUNMAP]:
            out[f'E_L|{m}|{cam}_{s}'] = np.array([L[(m, cam)].get(k, np.nan) for k in keys])
        for (key, d) in list(LW.items()):
            if len(key) == 2:
                m, cam = key
                if s == 'DIODE' or cam in ('U', 'K'):
                    out[f'E_lowW|{m}|{cam}_{s}'] = np.array([d.get(k, np.nan) for k in keys])
            else:
                m, cam, lev = key
                out[f'E_{lev}W|{m}|{cam}_{s}'] = np.array([d.get(k, np.nan) for k in keys])
        for (key, d) in list(LL.items()):
            if len(key) == 2:
                m, cam = key
                out[f'E_lowL|{m}|{cam}_{s}'] = np.array([d.get(k, np.nan) for k in keys])
            else:
                m, cam, lev = key
                out[f'E_{lev}L|{m}|{cam}_{s}'] = np.array([d.get(k, np.nan) for k in keys])
        info[s] = (len(idx), len(np.unique(places)))
    np.savez(HERE + '/data.npz', **out)
    print(json.dumps(info, indent=1))
    print('W configs:', sorted(W))
    print('low configs:', sorted(k for k in LW if len(k) == 2))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
