"""Diagnostic, not used to rank anything: is a gain over `plain` only a lucky overall size?

For each saved model: predict dev / NYU / iBims on the CPU, then report the signed size bias, the error after ONE scalar fitted
on dev (the same scalar for every photo), and a paired bootstrap over places of the raw and dev-rescaled gain over `plain`.
Run from the repository root:  python -m ... is not needed;  python DepthModelMax_Research/campaigns/jepa_mac_20261227/tools/scale_check.py photo_warp ...
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research_reset.jepa import config, data                                   # noqa: E402
from research_reset.jepa.train import build                                    # noqa: E402

SPLITS = ('dev', 'nyu', 'ibims')


@torch.no_grad()
def predictions(name: str):
    """{split: (group, pred, depth) per photo} for one finished scarce run, over valid pixels."""
    arm = build(name, None, 0, torch.device('cpu'))
    state = torch.load(config.RUNS / f'{name}__scarce__s0' / 'final.pt', map_location='cpu', weights_only=True)['arm']
    missing, unexpected = arm.load_state_dict(state, strict=False)
    assert not unexpected and all(k.startswith(('target.', '_ema_')) for k in missing), (missing[:3], unexpected[:3])
    arm.eval()
    out = {}
    for split in SPLITS:
        out[split] = []
        for batch in data.eval_batches(split):
            assert arm.protocol == 'U', 'camera-aware arms belong in their own table'
            pred = arm.predict({'image': batch['image']}).float()
            for p, d, v, g in zip(pred, batch['depth'], batch['valid'], batch['group']):
                m = v & (d >= config.MIN_DEPTH) & (d <= config.MAX_DEPTH)
                if int(m.sum()) >= 100:
                    out[split].append((g, p[m].double().numpy(), d[m].double().numpy()))
    return out


def by_group(rows, value):
    groups = collections.defaultdict(list)
    for g, p, d in rows:
        groups[g].append(value(p, d))
    return {g: float(np.mean(v)) for g, v in sorted(groups.items())}


def main(argc: int, *argv: str) -> int:
    torch.set_num_threads(2)                                                    # the training queue is running
    names = ['plain', *[a for a in argv[1:] if a != 'plain']]
    out, ref = {}, {}
    for name in names:
        preds = predictions(name)
        bias_dev = float(np.mean(list(by_group(preds['dev'], lambda p, d: np.median(np.log(p / d))).values())))
        scalar = float(np.exp(-bias_dev))
        out[name] = {'dev_scalar': scalar}
        for split in SPLITS:
            raw = by_group(preds[split], lambda p, d: np.mean(np.abs(p - d) / d))
            scaled = by_group(preds[split], lambda p, d: np.mean(np.abs(p * scalar - d) / d))
            bias = by_group(preds[split], lambda p, d: np.median(np.log(p / d)))
            row = {'absrel_raw': float(np.mean(list(raw.values()))), 'absrel_dev_scalar': float(np.mean(list(scaled.values()))),
                   'signed_log_bias': float(np.mean(list(bias.values()))), 'places': len(raw)}
            if name == 'plain':
                ref[split] = {'raw': raw, 'scaled': scaled}
            else:
                for key, mine in (('raw', raw), ('scaled', scaled)):
                    gain = np.array([ref[split][key][g] - mine[g] for g in mine])
                    rng = np.random.default_rng(0)
                    boot = gain[rng.integers(0, len(gain), (10000, len(gain)))].mean(1)
                    row[f'gain_{key}'] = [float(gain.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
            out[name][split] = row
            print(name, split, {k: (np.round(v, 4).tolist() if isinstance(v, (float, list)) else v) for k, v in row.items()}, flush=True)
    dest = config.CAMPAIGN / 'experiments' / 'DIAG_scale_check' / f"{'_'.join(names[1:])}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
