"""usage: python run_lines.py load <results/main> | python run_lines.py <job> | python run_lines.py merge"""
import collections, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from lines_lib import *

HERE = Path(__file__).resolve().parent
# folder run names; metric3d_v2 and metricanything_depthmap have no _withK twin but always use the true camera (DIMED README line 88, paper Table 1)
K = {'moge2': 'moge2_withK', 'moge3': 'moge3_withK', 'metricanything_pointmap': 'metricanything_pointmap_withK', 'foundationgeo': 'foundationgeo_withK',
     'unidepth_v2': 'unidepth_v2_withK', 'unik3d': 'unik3d_withK', 'depth_pro': 'depth_pro_withK', 'depthpro2': 'depthpro2_withK',
     'metricanything_depthmap': 'metricanything_depthmap', 'metric3d_v2': 'metric3d_v2_vitg_withK', 'da3_metric': 'da3_metric_withK', 'depthvlm': 'depthvlm_withK'}
U = {m: m for m in ('moge2', 'moge3', 'metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'depth_pro', 'depthpro2')}
U_NAMES = {**U, 'metricanything_depthmap': 'metricanything_depthmap', 'metric3d_v2': 'metric3d_v2'}   # not camera-free in truth
M4 = ['moge2', 'moge3', 'metricanything_pointmap', 'foundationgeo']
UNI, DP = ['unidepth_v2', 'unik3d'], ['depth_pro', 'depthpro2']
ONE = [('Metric3D', ['metric3d_v2']), ('Depth Anything 3', ['da3_metric']), ('DepthVLM', ['depthvlm'])]
FIRST = {'MoGe': 'moge2', 'Uni': 'unidepth_v2', 'Depth Pro': 'depthpro2', 'Metric3D': 'metric3d_v2', 'Depth Anything 3': 'da3_metric', 'DepthVLM': 'depthvlm', 'FoundationGeo': 'foundationgeo'}
FROZEN = ['metricanything_pointmap', 'foundationgeo', 'unidepth_v2', 'unik3d', 'moge2']
T = {  # condition -> (runs, lines)
    'K_main': (K, [('MoGe', M4), ('Uni', UNI), ('Depth Pro', DP + ['metricanything_depthmap'])] + ONE),
    'U_main': (U, [('MoGe', M4), ('Uni', UNI), ('Depth Pro', DP)]),
    'K_names': (K, [('MoGe', M4), ('Uni', UNI), ('Depth Pro', DP)] + ONE),
    'U_names': (U_NAMES, [('MoGe', M4), ('Uni', UNI), ('Depth Pro', DP + ['metricanything_depthmap']), ONE[0]]),
    'K_srcA': (K, [('MoGe', M4[:3]), ('Uni', UNI), ('Depth Pro', DP + ['metricanything_depthmap'])] + ONE + [('FoundationGeo', ['foundationgeo'])]),
    'K_srcB': (K, [('MoGe', M4[:3] + ['metricanything_depthmap']), ('Uni', UNI), ('Depth Pro', DP)] + ONE + [('FoundationGeo', ['foundationgeo'])]),
    'U_srcA': (U, [('MoGe', M4[:3]), ('Uni', UNI), ('Depth Pro', DP), ('FoundationGeo', ['foundationgeo'])]),
}
JOBS = [f'{c}:{a}' for c in T for a in ('line_average', 'one_member')] + ['K:models', 'U:models']


def load(root):
    runs = sorted(set(K.values()) | set(U_NAMES.values()))
    data, bad, count = {}, {}, {}
    for r in runs:
        data[r], bad[r] = read_run(root, r)
        count[r] = len(data[r])
    keys = sorted(set.intersection(*[set(d) for d in data.values()]))
    E = np.array([[data[r][q] for r in runs] for q in keys])
    np.savez(HERE / 'errors.npz', E=E, runs=runs, sets=[q[0] for q in keys], places=[place(*q) for q in keys], photos=[q[1] for q in keys])
    ps = collections.defaultdict(set)
    for q in keys:
        ps[q[0]].add(place(*q))
    union = set.union(*[set(d) for d in data.values()])
    info = dict(photos=len(keys), photos_in_any_run=len(union), photos_per_set={s: sum(q[0] == s for q in keys) for s in SETS}, places_per_set={s: len(ps[s]) for s in SETS},
                unusable_rows=bad, photos_per_run=count, largest_abs_error=float(np.abs(E).max()),
                mean_abs_error_per_run={r: float(np.mean([np.abs(E[[q[0] == s for q in keys], i]).mean() for s in SETS])) for i, r in enumerate(runs)},
                source_sha256={r: hashlib.sha256(b''.join((Path(root) / r / (s + '.jsonl')).read_bytes() for s in SETS)).hexdigest() for r in runs})
    json.dump(info, open(HERE / 'part_data.json', 'w'), indent=1)
    print(json.dumps({a: b for a, b in info.items() if a not in ('source_sha256', 'photos_per_run')}, indent=0))


def job(name):
    t = time.time()
    z = np.load(HERE / 'errors.npz')
    runs = z['runs'].tolist()
    des = Design(SETS, z['sets'], z['places'], draws=2000, seed=20261223)
    col = lambda m, R: z['E'][:, runs.index(R[m])]
    c, how = name.split(':')
    if how == 'models':
        R = {'K': K, 'U': U}[c]
        E = np.column_stack([col(m, R) for m in FROZEN])
        out = dict(frozen_order=analyse(des, E, FROZEN, 'cumulative'), all_subsets=analyse(des, E, FROZEN))
        out['frozen_order'].pop('q3_q4_shared')
        out['runs'] = {m: R[m] for m in FROZEN}
    else:
        R, lines = T[c]
        members = {n: (m if how == 'line_average' else [FIRST[n]]) for n, m in lines}
        E = np.column_stack([np.mean([col(m, R) for m in ms], 0) for ms in members.values()])
        out = analyse(des, E, list(members))
        out['runs'] = {n: [R[m] for m in ms] for n, ms in members.items()}
    out['seconds'] = round(time.time() - t, 1)
    json.dump(out, open(HERE / f"part_{name.replace(':', '_')}.json", 'w'), indent=1)
    print(name, out['seconds'], 's')


def main(argc, *argv):
    if argv[1] == 'load':
        load(argv[2])
    elif argv[1] == 'jobs':
        print('\n'.join(JOBS))
    elif argv[1] == 'merge':
        g = lambda n: json.load(open(HERE / f'part_{n}.json'))
        res = dict(spec='experiments/X6_claim1/LINES_SPEC.md', source='hljiang/DIMED 4e0fb8cb results/main (CC BY 4.0)', draws=2000, seed=20261223, data=g('data'))
        res['conditions'] = {j: g(j.replace(':', '_')) for j in JOBS}
        res['seed_check_K_main'] = g('seeds')
        res['extra_leave_one_set_out'] = g('leave_out')
        json.dump(res, open(HERE / 'lines_B.json', 'w'), indent=1)
        print('merged', len(JOBS))
    else:
        job(argv[1])
    return 0


if __name__ == '__main__':
    exit(main(len(sys.argv), *sys.argv))
