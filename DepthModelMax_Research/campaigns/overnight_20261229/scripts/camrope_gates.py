"""How far the zero-started parameters of the stage 21/22 arms moved (run on the machine that holds the checkpoints; `no effect` must not be mistaken for `no benefit`).

    python camrope_gates.py RUNS_FOLDER run1 run2 ... > gates.json

Per run: mean and max of |gate| for every new parameter family (rope_gate, alibi_gate, diff_lam, deviation of mix_pre / mix_post from the identity), summed over the four modified blocks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


def main(argc: int, *argv: str) -> int:
    out = {}
    for run in argv[2:]:
        state = torch.load(Path(argv[1]) / run / 'last.pt', map_location='cpu', weights_only=True)['model']
        fam = {}
        for k, v in state.items():
            name = k.rsplit('.', 1)[-1]
            if name in ('rope_gate', 'alibi_gate', 'diff_lam'):
                dev = v.abs()
            elif name in ('mix_pre', 'mix_post'):
                dev = (v - torch.eye(v.shape[0])).abs()
            else:
                continue
            fam.setdefault(name, []).append(dev.flatten())
        out[run] = {n: {'mean_abs': float(torch.cat(v).mean()), 'max_abs': float(torch.cat(v).max()), 'values': int(sum(x.numel() for x in v))} for n, v in fam.items()}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
