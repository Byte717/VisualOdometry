"""Score trained looped or iterated models (remote/loops.py, remote/coupled.py) with other numbers of passes (PREREG stage 27: does more computation at inference keep helping?).

    python -m research_reset.match.remote.loopscan --run NAME --source TRAINED_RUN [--ks 1,2,3,4,6,8,12,16]

Loads the last weights of TRAINED_RUN, sets the pass count of the encoder's loop (`encoder.rollout`; passes beyond the trained
count reuse the last gate and embedding; an untied model cannot run more passes than it has copies, those counts are skipped and
listed) and scores the development photos with the camera guessed (U) and given (K), and NYU (U; exposed, diagnostic only).
Writes experiments/NAME/result.json with splits '<split>_<U|K>_p<passes>' and per_image_<split>_<protocol>_p<passes>.csv, and
the final gate values, so that a loop the network did not use (every gate near 0) can be told from a loop that did not help.
"""
from __future__ import annotations

import argparse
import json

import torch

from research_reset.match import bench, train, variants
from research_reset.match.remote import coupled, loops   # noqa: F401  (the models are built through variants.BUILD)

SCORED = (('arkit_dev', 'U'), ('arkit_dev', 'K'), ('hypersim_dev', 'U'), ('hypersim_dev', 'K'), ('nyu', 'U'))


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True)
    ap.add_argument('--source', required=True)
    ap.add_argument('--ks', default='1,2,3,4,6,8,12,16')
    a = ap.parse_args(argv[1:])
    variants.BUILD.update(loops.BUILDERS)
    variants.BUILD.update(coupled.BUILDERS)
    out = train.CAMPAIGN / 'experiments' / a.run
    out.mkdir(parents=True, exist_ok=True)
    trained = json.loads((train.CAMPAIGN / 'experiments' / a.source / 'result.json').read_text())
    name = trained['config']['model']
    model = variants.BUILD[name]()
    saved = torch.load(train.RUNS / a.source / 'last.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(saved['model'])
    device = bench.pick_device('cuda')
    model.to(device).eval()
    gates = model.loop_report()
    result = {'status': 'scoring', 'config': {'model': name, 'weights_of': a.source, 'seed': trained['config'].get('seed'), 'trained_passes': model.trained_passes()},
              'code_sha256': train.code_digest(), 'params': sum(p.numel() for p in model.parameters()), 'gates': gates, 'skipped_passes': [],
              'splits': {}}
    for k in [int(x) for x in a.ks.split(',')]:
        if not model.can_run(k):
            result['skipped_passes'].append(k)
            continue
        model.set_rollout(k)
        for split, protocol in SCORED:
            summary, _ = bench.score(train.predictor(model, device), split, protocol,
                                     csv_path=out / ('per_image_%s_%s_p%d.csv' % (split, protocol, k)))
            result['splits']['%s_%s_p%d' % (split, protocol, k)] = summary
            train.write(out / 'result.json', result)
            print(a.run, 'passes', k, split, protocol, {m: round(summary[m], 4) for m in ('absrel', 'absrel_si', 'size')}, flush=True)
    model.set_rollout(None)
    result['status'] = 'complete'
    train.write(out / 'result.json', result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
