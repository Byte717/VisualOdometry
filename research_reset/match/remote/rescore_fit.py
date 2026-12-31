"""Score the MoGe-2 copy's trained weights through reference_fit's camera readout: the control of reference_simple.

    python -m research_reset.match.remote.rescore_fit --run reference_fit__long
"""
from __future__ import annotations

import argparse
import json

import torch

from research_reset.match import bench, train, variants_loss

SOURCE = 'moge_s__long'


def main(argc: int, *argv: str) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True)
    ap.add_argument('--source', default=SOURCE, help='the trained MoGe-2 copy whose weights are scored')
    a = ap.parse_args(argv[1:])
    out = train.CAMPAIGN / 'experiments' / a.run
    out.mkdir(parents=True, exist_ok=True)
    model = variants_loss.ReferenceFit()
    saved = torch.load(train.RUNS / a.source / 'last.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(saved['model'])
    device = bench.pick_device('cuda')
    model.to(device).eval()
    trained = train.CAMPAIGN / 'experiments' / a.source / 'result.json'                    # absent if it was trained elsewhere
    seed = json.loads(trained.read_text())['config']['seed'] if trained.exists() else 0
    result = {'status': 'scoring', 'config': {'model': 'reference_fit', 'seed': seed, 'weights_of': a.source},
              'code_sha256': train.code_digest(), 'params': sum(p.numel() for p in model.parameters()), 'splits': {}}
    for split in train.SPLITS:
        for protocol in ('U', 'K'):
            if split == 'diode_in' and protocol == 'K':
                continue
            summary, _ = bench.score(train.predictor(model, device), split, protocol,
                                     csv_path=out / ('per_image_%s_%s.csv' % (split, protocol)))
            result['splits']['%s_%s' % (split, protocol)] = summary
            train.write(out / 'result.json', result)
            print(a.run, split, protocol, {k: round(summary[k], 4) for k in ('absrel', 'absrel_si')}, flush=True)
    result['status'] = 'complete'
    train.write(out / 'result.json', result)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
