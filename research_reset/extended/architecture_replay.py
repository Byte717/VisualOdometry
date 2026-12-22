"""Replay the trained synthetic readouts to locate their observed failure modes."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.architecture_v1.s10.score import write_csv
from research_reset.architecture_v1.s12.probe import save
from research_reset.prep.net import sha256_file
from .architecture_decision import verified_study
from .depth_distributions import DepthDecoder, mixture_nll, readout, render
from .distribution_queue import verify_source
from .relative_depth_graph import RelationalDecoder
from .train_relative_depth_graph import render as graph_scenes


HERE = Path(__file__).resolve().parent
SOURCES = HERE.parents[1] / 'DepthModelMax_Research' / '.scratch' / 'research_reset_extended' / 'sources'
CUE_RESPONSE = .10*.85/.64


def likelihoods(centres, weights, worlds, rays):
    target = torch.from_numpy(np.log(worlds.reshape(2, -1)[:, rays]))
    samples = centres.flatten(1)[:, rays].expand(2, -1, -1)
    logits = weights.expand(2, -1)
    joint = mixture_nll(samples, logits, target, joint=True).numpy()
    independent = mixture_nll(samples, logits, target, joint=False).numpy()
    return joint, independent


@torch.inference_mode()
def replay_mixture(receipt):
    rows = []
    panels = {family: render('E020', seed, family, 24) for family, seed in receipt['panels'].items()}
    for run in receipt['runs']:
        if run['arm'] == 'ordinary':
            continue
        network = DepthDecoder(3).eval()
        network.load_state_dict(torch.load(run['path'], map_location='cpu', weights_only=True)['weights'])
        for family, cases in panels.items():
            rgb = torch.from_numpy(np.stack([case[0] for case in cases]))
            _, hypotheses, logits = readout(network(rgb), 'E020', run['arm'])
            for index, (_, worlds, probability, rays, _, _, probes) in enumerate(cases):
                centres, weights = hypotheses[index], logits[index]
                p = np.array([probability, 1-probability])
                joint, independent = likelihoods(centres, weights, worlds, rays)
                truth = torch.from_numpy(np.log(worlds))
                oracle, _ = likelihoods(truth, torch.from_numpy(np.log(p)).float(), worlds, rays)
                learned_gap = np.diff(centres.flatten(1)[:, probes].numpy(), axis=0)[0]
                true_gap = np.diff(truth.flatten(1)[:, probes].numpy(), axis=0)[0]
                prior = float(weights.softmax(0)[0])
                rows.append(dict(arm=run['arm'], seed=run['seed'], family=family, scene=index,
                                 joint_nll=float(p @ joint), independent_nll=float(p @ independent),
                                 true_centres_joint_nll=float(p @ oracle),
                                 latent_covariance=float(prior*(1-prior)*np.prod(learned_gap)),
                                 truth_covariance=float(np.prod(p)*np.prod(true_gap)),
                                 opposite_signs=float(np.prod(learned_gap) < 0)))
    return rows


@torch.inference_mode()
def replay_graph(receipt):
    rows = []
    family = 'corner_gauge'
    cases = graph_scenes(receipt['panels'][family], family, 24)
    for run in receipt['runs']:
        network = RelationalDecoder(run['arm']).eval()
        network.load_state_dict(torch.load(run['path'], map_location='cpu', weights_only=True)['model'])
        for scene, (rgb, _, _, _, remote, _) in enumerate(cases):
            height, width = rgb.shape[-2:]
            windows = [(slice(y-1, y+2), slice(x-2, x+2))
                       for y in (2, height-3) for x in (3, width-4)]
            marker = max(windows, key=lambda patch: rgb[1][patch].mean())
            if rgb[1][marker].mean() <= .88 or np.any(rgb[2][marker] > .9):
                raise ValueError('Synthetic marker did not match the declared unclipped intervention')
            changed = rgb.copy()
            changed[2][marker] += .10
            before, after = network(torch.from_numpy(np.stack((rgb, changed)))).numpy()
            delta = after-before
            rows.append(dict(arm=run['arm'], seed=run['seed'], family=family, scene=scene,
                             gauge_response=float(delta.mean()/CUE_RESPONSE),
                             marker_response=float(delta[marker].mean()/CUE_RESPONSE),
                             remote_response=float(delta[remote].mean()/CUE_RESPONSE),
                             aligned_shape_drift=float(abs(delta-delta.mean()).mean())))
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['arm'], row['family']].append(row)
    skip = {'arm', 'family', 'seed', 'scene'}
    return [dict(arm=arm, family=family, rows=len(items),
                 **{key: float(np.mean([r[key] for r in items])) for key in items[0] if key not in skip})
            for (arm, family), items in groups.items()]


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    args = parser.parse_args(argv[1:])
    verify_source(args.snapshot)
    torch.set_num_threads(1)
    out = HERE/'experiments'/'E033'
    if (out/'done.json').exists():
        raise FileExistsError('E033 already has an audit receipt')
    parents = {}
    for study, replay in (('E020', replay_mixture), ('E030', replay_graph)):
        path, receipt = verified_study(study, SOURCES)
        rows = replay(receipt)
        parents[study] = dict(receipt=sha256_file(path/'done.json'), rows=len(rows))
        write_csv(out/f'{study}_cases.csv', rows)
        write_csv(out/f'{study}_summary.csv', summarize(rows))
        print(f'{study}: replayed {len(rows)} matched checkpoint-scene pairs', flush=True)
    save(out/'done.json', dict(source_sha256=sha256_file(args.snapshot), code_identity=code_identity(),
                              parent_experiments=parents, device='cpu', cue_log_change=CUE_RESPONSE))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
