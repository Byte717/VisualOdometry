"""Diagnosis of L604.1, L604.3, L604.4 and L607.2 (Table S6 last row; KITTI gain of the constant, true camera, cut).
Loads the per-photo errors exactly as code/x16/same_photos.py does (same files, same matching), then prints
(a) the KITTI mean signed error of MoGe-2 with normals, photos equal (the source's rule) and drives equal (the paper's 3.1 rule / X17's rule);
(b) the KITTI-alone gain of the constant, true camera, cut, with the stored constant (results/r4_C1/verdict.json) and with the printed .0407.
usage: python check_s6.py     (run from anywhere; read-only)"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../..'))
sys.path.insert(0, f'{ROOT}/code/x12')
import e28_without_diode as D  # noqa: E402

E020 = f'{ROOT}/../research_reset/experiments/E020_camera_consistency/records_'
MAN = f'{ROOT}/../DepthModelMax_Research/campaigns/v5_macos_20261216/manifests/cohort_v1.json'
SET = dict(nyu='NYUv2', kitti='KITTI', eth3d='ETH3D', diode_indoor='DIODE', diode_outdoor='DIODE')
PAIR = dict(moge2_vitl='moge2_vitl_normal', metricanything='metricanything_pointmap', foundationgeo='foundationgeo', unidepthv2='unidepth_v2', moge2_vitb='moge2_vitb')


def main(argc: int, *argv: str) -> int:
    os.chdir(ROOT)
    E, ds, pl, own, _ = D.read_public(); z = np.load('results/dimed_errors/errors_44runs.npz'); fn = z['fn'].astype(str); at = {k: i for i, k in enumerate(zip(ds, fn))}
    man = json.load(open(MAN))['domains']; src = {f'{d}_{e["index"]:03d}': (SET[d], e['source']) for d in man for e in man[d]['entries']}
    rec = {m: {src[r['sample_id']]: r for r in map(json.loads, open(f'{E020}{m}.jsonl'))} for m in PAIR}
    keys = [k for k in rec['moge2_vitl'] if k in at and all(k in rec[m] for m in PAIR)]
    s = np.array([k[0] for k in keys]); p = pl[[at[k] for k in keys]]
    e = {}
    for c, suf in (('U', ''), ('K', '_withK')):
        e[c, 1] = np.array([E['moge2_vitl_normal'+suf][at[k]] for k in keys]); e[c, 2] = np.array([rec['moge2_vitl'][k]['full_'+c]['log_scale'] for k in keys])
    k = s == 'KITTI'; drives = np.unique(p[k])
    print(f'{len(keys)} photos; KITTI {k.sum()} photos, {len(drives)} drives; constant stored {D.CONST!r}')
    print('\n(a) KITTI mean signed error of MoGe-2 with normals: photos equal (source) | drives equal (3.1 rule, X17)')
    out = {}
    for c in 'UK':
        for w in (1, 2):
            x = e[c, w][k]; pe = x.mean(); de = np.mean([x[p[k] == v].mean() for v in drives])
            lab = {('U', 1): 'L604.1 unknown, cut (published)', ('U', 2): 'L604.2 unknown, uncut (ours)', ('K', 1): 'L604.3 true, cut (published)', ('K', 2): 'L604.4 true, uncut (ours)'}[c, w]
            print(f'   {lab}: {pe:+.4f} | {de:+.4f}'); out[lab.split()[0]] = dict(photos_equal=pe, drives_equal=de)
    print('   differences uncut minus cut, drives equal: unknown {:+.4f}, true {:+.4f}; photos equal: unknown {:+.4f}, true {:+.4f}'.format(
        out['L604.2']['drives_equal']-out['L604.1']['drives_equal'], out['L604.4']['drives_equal']-out['L604.3']['drives_equal'],
        out['L604.2']['photos_equal']-out['L604.1']['photos_equal'], out['L604.4']['photos_equal']-out['L604.3']['photos_equal']))

    def M(x):  # places equal within KITTI, as same_photos.mean() with the all-ones row
        return np.mean([np.abs(x[k][p[k] == v]).mean() for v in drives])
    print('\n(b) KITTI alone, true camera, cut (published): gain of MoGe-2 plus the constant over MoGe-2, % (drives equal)')
    for name, C in (('stored constant (source)', D.CONST), ('printed .0407 (replicator)', 0.0407)):
        g = 100*(1-M(e['K', 1]+C)/M(e['K', 1])); print(f'   {name} {C:.8f}: {g:+.3f}'); out[f'L607.2 {name}'] = g
    print(f'   sensitivity: d gain / d constant = {100*(M(e["K", 1]+D.CONST+1e-6)-M(e["K", 1]+D.CONST))/1e-6/M(e["K", 1]):+.1f} points per ln unit (so .0407 vs {D.CONST:.6f} moves it by {100*(M(e["K", 1]+D.CONST)-M(e["K", 1]+0.0407))/M(e["K", 1]):.3f} points)')
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'check_s6.json'), 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
