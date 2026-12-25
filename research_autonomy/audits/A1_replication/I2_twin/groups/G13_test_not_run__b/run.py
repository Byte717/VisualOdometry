"""Pinned twin of A1 task G13_test_not_run__b.
truck_places, wander_groups, s7_fits, loo_avg5_truecam, odds R1-R5 -> odds_aggregate -> build_recomputed.
The counts that A1 typed into build_recomputed.py are computed here (see GAPS.md)."""
import argparse
import csv
import gzip
import json
import os
import re
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _run(name, preset=None):
    path = os.path.join(HERE, name + '.py')
    ns = {'__name__': name, '__file__': path}
    ns.update(preset or {})
    exec(compile(open(path).read(), path, 'exec'), ns)
    return ns


def _odds(ra):
    o = _run('odds_sim', {'F': os.path.join(ra, 'experiments/X6_claim1/odds_exposed_errors.json.gz')})
    for which, trials in (('R1', 300), ('R4', 300), ('R2', 60), ('R3', 60)):
        recs = []
        for sd in range(10):
            rng = np.random.default_rng(20261223 + 977 * sd)
            extra = None
            if which == 'R1':
                r = o['run_pooled'](rng, trials, o['FOOT'], o['VEH'])
            elif which == 'R4':
                r = o['run_pooled'](rng, trials, o['FOOT'] + o['VEH'], o['FOOT'] + o['VEH'])
            else:
                r, extra = o['run_perset'](rng, trials, which == 'R3')
            recs.append({'reading': which, 'seed': sd, 'trials': trials, 'res': {str(t): v for t, v in r.items()},
                         'per_set': ({s: {str(t): v for t, v in x.items()} for s, x in extra.items()} if extra else None)})
        with open(f'odds_{which}_0_10.json', 'w') as f:
            json.dump(recs, f, indent=1)
        print('odds', which, 'done', flush=True)
    ns = types.SimpleNamespace(**{k: o[k] for k in ('FOOT', 'VEH', 'PL', 'TAUS', 'judge')})
    _run('odds_sim_r5', {'o': ns, 'T': 40})
    _run('odds_aggregate')


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser()
    for a in ('--root', '--bundle', '--out'):
        ap.add_argument(a, required=True)
    args = ap.parse_args(argv[1:])
    root = os.path.abspath(args.root)
    ra = os.path.join(root, 'research_autonomy')
    bundle = os.path.join(os.path.abspath(args.bundle), 'G13_test_not_run__b')
    out = os.path.abspath(args.out)
    work = os.path.join(out, 'work')
    os.makedirs(work, exist_ok=True)
    os.chdir(work)
    groups = os.path.join(ra, 'experiments/X6_claim1/groups/')

    tp = _run('truck_places', {'G': groups})
    wg = _run('wander_groups', {'G': groups})
    _run('s7_fits', {'X': os.path.join(ra, 'experiments/X14_old_truth/')})
    z = os.path.join(ra, 'results/dimed_errors/errors_44runs.npz')
    _run('loo_avg5_truecam', {'Z': z})
    _odds(ra)

    V = {}
    d = json.load(open(os.path.join(ra, 'experiments/X6_claim1/fault_hunt/readers.json')))
    verdicts = {r: {x['file']: x['verdict'] for x in d[r]['drawings']} for r in d}
    files = sorted(verdicts['one'])
    wrong = [f for f in files if all(verdicts[r][f] == 'wrong' for r in verdicts)]
    V['drawings'] = len(files)
    V['both_wrong'] = len(wrong)
    V['scenes'] = len({f.split('__')[0] for f in files})
    V['scenes_both_wrong'] = len({f.split('__')[0] for f in wrong})
    V['groups166'] = len({wg['gid'][i] for i in wg['ids']})
    V['nonhighway'] = len(tp['nm'])
    scored = {x['scene'] for x in tp['ts']}
    V['dropped'] = sum(s not in scored for s in tp['dropped'])
    V['left_list'] = sum(s['use'] in ('scored', 'not scored (D49)') for s in wg['t']) - len(wg['ids'])
    sets = {str(s) for s in np.load(z, allow_pickle=False)['ds']}
    with gzip.open(os.path.join(ra, 'results/x22/records.jsonl.gz'), 'rt') as f:
        sets |= {json.loads(line)['set'] for line in f}
    V['models_run'] = sum('wander' in s.lower() or 'truck' in s.lower() for s in sets)
    with open(os.path.join(bundle, 'moge_eval_meta.tsv')) as f:
        V['eth3d'] = sum(line.startswith('./ETH3D/') for line in f)
    endings = open(os.path.join(os.path.abspath(args.bundle), 'paper', 'PAPER_ENDINGS_d10.md')).read()  # draft-10 copy, pinned
    why = next(l for l in endings.splitlines() if l.startswith('| WHY (ending E)'))
    V['causes'] = len(re.findall(r'"[^"]+"', why.split('joined by "; and ":')[1]))
    with open(os.path.join(bundle, 'git_r2_protocol.txt')) as f:
        times = [int(l.split()[1]) for l in f if l.startswith('ct ')]
    assert len(times) == 2
    V['seconds'] = abs(times[1] - times[0])

    with open(os.path.join(bundle, 'ilab', 'ark_sfm_info.json')) as f:  # copy of iLab results/g2/ark_sparse_unusable/sfm/info.json
        sfm = json.load(f)
    V['ark_visits'] = len(sfm)
    V['ark_frames'] = sum(int(x['frames']) for x in sfm)
    V['ark_registered'] = sum(int(x.get('registered', 0)) for x in sfm)
    b = _run('build_recomputed', {'V': V, 'TASKS': os.path.join(ra, 'audits/A1_replication/recompute/TASKS.json')})
    with open(os.path.join(out, 'recomputed.json'), 'w') as f:
        json.dump({'group': 'G13_test_not_run', 'task': 'G13_test_not_run__b', 'items': b['items']}, f, indent=1)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
