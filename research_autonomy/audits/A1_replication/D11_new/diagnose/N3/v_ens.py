"""M361.2 (.16): which statistic of the four-model average's ln size error gives .16 on the 100 photos of Table 7, and on the photos the painted
figures covered (results/r4_B/b1_stage1.jsonl 'covered'). Compared with the stored stage-1 scores (code/b_score.py: sd_ens = population SD of e_ens
over covered photos). e per photo: mean of the four signed errors (npz, seven benchmarks) or the ensemble arm (R2 gate1 records, later sets).
usage: OMP_NUM_THREADS=1 nice -n 15 ~/.venvs/orin/bin/python -I -B v_ens.py   -> v_ens.out.json"""
import glob
import gzip
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.abspath(os.path.join(HERE, '../../../../..'))
FOUR = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d']
LATER = {'ZEDD': 'zedd', 'RELLIS-3D': 'rellis', 'FIORD': 'fiord'}


def stats(e):
    e = np.asarray(e); return dict(n=len(e), mean_abs=round(float(np.abs(e).mean()), 4), rms=round(float(np.sqrt((e**2).mean())), 4), sd_pop=round(float(e.std()), 4))


def main(argc: int, *argv: str) -> int:
    z = np.load(f'{RA}/results/dimed_errors/errors_44runs.npz'); runs = [str(r) for r in z['runs']]; pos = {(str(s), str(f)): i for i, (s, f) in enumerate(zip(z['ds'], z['fn']))}
    R2 = {s: [json.loads(x) for x in gzip.open(f'{RA}/experiments/R2/gate1_records/{f}.jsonl.gz', 'rt')] for s, f in LATER.items()}
    B1 = [json.loads(x) for x in open(f'{RA}/results/r4_B/b1_stage1.jsonl')]
    e_avg, e_arm, cov = [], [], []
    for r in B1:
        s, rest = r['id'].split('/', 1)
        if s in LATER:
            a = {x['arm']: x['e_med'] for x in R2[s] if x['id'] == rest}; e_avg.append(np.mean([a[m+'/U'] for m in FOUR])); e_arm.append(a['ensemble/U'])
        else:
            i = pos[s, rest]; v = float(np.mean([z['E'][i, runs.index(m)] for m in FOUR])); e_avg.append(v); e_arm.append(v)
        cov.append(bool(r['covered']))
    e_avg, e_arm, cov = np.array(e_avg), np.array(e_arm), np.array(cov)
    stored = {os.path.basename(p)[:-5]: dict(coverage=d['coverage'], sd_ens=round(d['sd_ens'], 4)) for p in sorted(glob.glob(f'{RA}/results/r4_B/score/*.json')) for d in [json.load(open(p))]}
    out = dict(all_100_avg_of_errors=stats(e_avg), all_100_ensemble_arm_on_later_sets=stats(e_arm), b1_covered_avg_of_errors=stats(e_avg[cov]),
               b1_covered_ensemble_arm=stats(e_arm[cov]), stored_stage1_sd_ens=stored)
    print(json.dumps(out, indent=1)); json.dump(out, open(f'{HERE}/v_ens.out.json', 'w'), indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
