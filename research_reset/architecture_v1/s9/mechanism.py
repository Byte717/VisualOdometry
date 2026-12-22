"""Audit trained decoder readout fit and held-family error without refitting."""

from collections import defaultdict
import csv
import json

import cv2
import numpy as np
import torch

from . import data, experiment as ev, screen


def checkpoint_fit(samples, folder):
    records = []
    for split, held_family, held in ev.partitions(samples):
        if split != 'lodo':
            continue
        for name in ('direct','direct_pairs','graph','graph_pairs','graph_geometry'):
            use = 'geometry' if name.endswith('_geometry') else 'tokens'
            x = np.stack([s.inputs[use] for s in samples])
            for seed in (251,252,253):
                blob = torch.load(folder/f'{split}_{held_family}_{name}_{seed}.pt',
                                  map_location='cpu',weights_only=True)
                model = screen.ShapeDecoder(x.shape[-1],name.startswith('graph'))
                model.load_state_dict(blob['model'],strict=True)
                with torch.inference_mode():
                    correction = model(torch.from_numpy(x)/blob['sd'].float()).numpy()
                for is_held, cohort in ((False,'fit'),(True,'held')):
                    group = defaultdict(list)
                    for sample,d,use_sample in zip(samples,correction,held==is_held):
                        if not (use_sample and sample.supervised.any()):
                            continue
                        keep = sample.supervised
                        residual = sample.target[keep]
                        estimate = ev.centre(d[keep])
                        group[sample.domain,sample.scene].append([np.mean(abs(residual)),
                                                                 np.mean(abs(residual-estimate))])
                    domain = defaultdict(list)
                    for (key,_), values in group.items():
                        domain[key].append(np.mean(values,axis=0))
                    for key,metric in domain.items():
                        baseline,fitted = np.mean(metric,axis=0)
                        records.append(dict(holdout=held_family,cohort=cohort,arm=name,seed=seed,domain=key,
                                            baseline=float(baseline),prediction=float(fitted),groups=len(metric)))
    return records


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rows,_ = data.cohort()
    samples = ev.read_samples(rows,require_features=True)
    path = data.HERE/'results'
    rows = checkpoint_fit(samples,data.SCRATCH/'screen_checkpoints')
    ev.csv_rows(path/'fit_vs_held.csv',rows)
    totals = defaultdict(list)
    for r in rows:
        totals[r['arm'],r['cohort']].append((r['baseline'],r['prediction']))
    for (arm,cohort), metrics in sorted(totals.items()):
        b,p = np.mean(metrics,axis=0)
        print(json.dumps({'arm':arm,'cohort':cohort,'cell_residual_mae':p,'zero_correction':b,
                          'fraction_reduced':1-p/b}),flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv),*argv))
