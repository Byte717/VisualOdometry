"""CPU replay of a trained metric gauge with independently removed reference cues."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from .distribution_queue import verify_source
from .metric_evidence import verify_reference
from .replicate_private_pool import PrivatePoolStudy, dual_marker


HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE.parents[1]/'DepthModelMax_Research'/'.scratch'/'research_reset_extended'/'sources'
CONDITIONS = {'both': (0, 1), 'square': (0,), 'disk': (1,), 'neither': ()}


@torch.inference_mode()
def replay(prior, original):
    family = 'two_references'
    seed = prior['panels'][family]
    counterfactuals = {name: dual_marker(seed, family, 24, keep=visible) for name, visible in CONDITIONS.items()}
    rows = []
    drift = []
    for run in prior['runs']:
        path = Path(run['path'])
        if sha256_file(path) != run['sha256']:
            raise ValueError('E037 checkpoint no longer matches its receipt')
        model = PrivatePoolStudy(run['arm']).eval()
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['weights'])
        for condition, scenes in counterfactuals.items():
            for index, (rgb, changed, truth, _, _, g, dose) in enumerate(scenes):
                point, counterfactual = model(torch.from_numpy(np.stack((rgb, changed)))).numpy()
                raw = float(np.abs(np.exp(point-truth)-1.).mean())
                response = float((counterfactual-point).mean()/dose)
                if condition == 'both':
                    expected = original[run['arm'], run['seed'], index]
                    differences = [abs(raw-float(expected['abs_rel'])), abs(response-float(expected['dose_response']))]
                    if differences[0] > .0002 or differences[1] > .001:
                        raise ValueError(f'Unreconciled CPU/MPS replay difference: {run["arm"]}/{run["seed"]}/{index}: '
                                         f'{differences}')
                    drift.append(differences)
                rows.append(dict(arm=run['arm'], seed=run['seed'], scene=index, condition=condition,
                                 abs_rel=raw, dose_response=response, gauge_error=abs(float(point.mean())-g)))
    return rows, np.max(drift, axis=0).tolist()


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', required=True, type=Path)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    torch.set_num_threads(1)
    out = HERE/'experiments'/'E038'
    if (out/'done.json').exists():
        raise FileExistsError('E038 already completed')
    parent = HERE/'experiments'/'E037'
    prior = json.loads((parent/'done.json').read_text())
    if (prior['source_sha256'] != sha256_file(SOURCE_ROOT/'E037-v1.tar.gz')
            or (HERE/'logs'/'E037.exit').read_text().strip() != '0'):
        raise ValueError('Missing verified E037 source/exit')
    with (parent/'per_scene.csv').open(newline='') as handle:
        known = {(r['arm'], int(r['seed']), int(r['scene'])): r for r in csv.DictReader(handle)
                 if r['family'] == 'two_references'}
    rows, backend_drift = replay(prior, known)
    groups = defaultdict(list)
    for row in rows:
        groups[row['arm'], row['condition']].append(row)
    metrics = ('abs_rel', 'dose_response', 'gauge_error')
    summary = [dict(arm=arm, condition=condition, rows=len(group),
                    **{k: float(np.mean([r[k] for r in group])) for k in metrics})
               for (arm, condition), group in groups.items()]
    proof = verify_reference()
    write_csv(out/'per_scene.csv', rows)
    write_csv(out/'summary.csv', summary)
    save(out/'done.json', dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                              parent_receipt_sha256=sha256_file(parent/'done.json'),
                              rows=len(rows), device='cpu', analytic=proof,
                              max_cpu_mps_raw_absrel=backend_drift[0],
                              max_cpu_mps_dose_response=backend_drift[1]))
    print(f'E038 replayed {len(rows)} matched observations and verified the correlated evidence posterior', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
