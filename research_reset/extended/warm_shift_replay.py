"""Diagnose train-time versus inference-time shift in the warm RGB projection."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s12.probe import save
from research_reset.models import moge_adapter as ma
from research_reset.prep.net import sha256_file
from .distribution_queue import verify_source
from .orthogonal_depth import registered_cache
from .ray_point_readout import HERE, SCRATCH, PointReadout, samples
from .replay import score_case, summarize
from .train_natural_depth import SEEDS, TOKENS, frozen_frames


@torch.inference_mode()
def score_replay(runs, baseline_shifts, dev, initial):
    for seed in SEEDS:
        models = {}
        for arm in ('ordinary', 'candidate'):
            run = runs[arm, seed]
            path = Path(run['path'])
            if sha256_file(path) != run['sha256']:
                raise ValueError('Warm-start checkpoint digest differs')
            model = PointReadout(initial, candidate=arm == 'candidate').eval()
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'])
            models[arm] = model
        for record, truth, camera, data, baseline in dev:
            estimates = dict(baseline)
            info = {}
            for arm, model in models.items():
                points = model(data['features'], data['shift'])[None]
                recovered = ma.recover_depth(points, data['mask'], data['log_scale'])
                original = baseline_shifts[seed, record['id'], arm]
                torch.testing.assert_close(recovered['shift'], recovered['shift'].new_tensor([original]),
                                           atol=.0002, rtol=.0002)
                estimates[f'{arm}_solved'] = torch.where(recovered['valid'], recovered['depth'], 0.)[0].numpy()
                z = points[..., 2]+data['shift']
                estimates[f'{arm}_initial_shift'] = torch.where((data['mask'] > .5) & (z > 0.),
                                                                z*data['log_scale'].exp(), 0.)[0].numpy()
                info[f'{arm}_solved'] = float(recovered['shift'])
                info[f'{arm}_initial_shift'] = float(data['shift'])
            detail = dict(panel=f'shift_replay_seed_{seed}', family=record['family'], scene=record['group'],
                          id=record['id'], tokens=TOKENS, regime='U', role='development', seed=seed)
            for r in score_case(detail, truth, camera, estimates, treated=None):
                yield dict(r, used_shift=info.get(r['arm']))


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    ma.add_pinned_moge()
    torch.set_num_threads(1)
    out = HERE/'experiments'/'E048'
    if (out/'done.json').exists():
        raise FileExistsError('E048 already completed')
    parent = HERE/'experiments'/'E047'
    done = json.loads((parent/'done.json').read_text())
    if (HERE/'logs'/'E047.exit').read_text().strip() != '0' or done['rows'] != 64:
        raise ValueError('E047 must have a successful exit and complete scene coverage')
    for key, digest in done['activation_cache_sha256'].items():
        if sha256_file(SCRATCH/key) != digest:
            raise ValueError(f'Altered E047 activation file: {key}')
    with (parent/'camera_recovery.csv').open(newline='') as handle:
        shifts = {(int(r['seed']), r['id'], r['arm']): float(r['recovered_shift']) for r in csv.DictReader(handle)}
    records = [r for r in frozen_frames() if r['role'] == 'dev']
    cache, info, _ = registered_cache(records)
    _, dev = samples(records, done['weights'], cache, info)
    baseline = torch.load(SCRATCH/'point_projection.pt', map_location='cpu', weights_only=True)
    rows = list(score_replay({(r['arm'], r['seed']): r for r in done['runs']}, shifts, dev, baseline))
    summary, comparisons = summarize(rows, 'E048', extra_references=('ordinary_solved','candidate_solved'),
                                     primary_reference='R158')
    for name, data in (('per_scene',rows),('summary',summary),('paired_changes',comparisons)):
        write_csv(out/f'{name}.csv', data)
    effects = []
    keyed = {(r['seed'],r['family'],r['id'],r['arm']): r for r in rows}
    for seed in SEEDS:
        for family in ('ARKitScenes','Argoverse2'):
            for arm in ('ordinary','candidate'):
                ds = [keyed[seed,family,r['id'],f'{arm}_initial_shift']['abs_rel']
                      -keyed[seed,family,r['id'],f'{arm}_solved']['abs_rel']
                      for r in records if r['family'] == family]
                effects.append(dict(seed=seed, family=family, arm=arm, delta_raw_absrel_reused_shift=float(np.mean(ds))))
    write_csv(out/'shift_effects.csv', effects)
    save(out/'done.json', dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                              parent_sha256=sha256_file(parent/'done.json'), rows=len(rows), fit=False))
    print(f'E048 verified native solver replay and scored {len(rows)} shift-intervention rows', flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
