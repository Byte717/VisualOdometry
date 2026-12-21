"""Uncertainty diagnostics for the trained DMC heads (no fitting, no selection).

Per cell (GT count >= 8 labelled pixels): predicted SD sqrt(v) vs |μ − mean GT log depth|; fraction of labelled pixels
inside the central 50% / 90% intervals of the cell distribution (pixel-level PIT coverage); per image: effective
sample size (Σw)²/Σw² and nominal SE √(1/Σw) of the weighted consensus vs the realized |ĝ_W − log s*|.

  python -m research_reset.architecture_v1.s7.calib  -> s7/results/uncertainty.json
"""
from __future__ import annotations

import json

import numpy as np
import torch

from . import dmc
from .assets import CACHE
from .cache import DEVICE, frames, load, log, sample
from .fit import forward
from .score import RESULTS, SEEDS


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


@torch.no_grad()
def analyse(kind, seed, roles):
    head = dmc.Head().to(DEVICE)
    head.load_state_dict(load(CACHE/'heads'/f'DMC_{kind}_{seed}.pt', DEVICE))
    head.eval()
    c = dmc.centres(DEVICE)
    out = {}
    for role in roles:
        sd, err, inside50, inside90, total, entropy = [], [], 0., 0., 0., []
        neff, se, real, cells, cov = [], [], [], [], dict(n=0, below=0, above=0)
        for r in [r for r in frames() if r['role'] == role]:
            logits, mu, var, gu, gw, extra, a = forward(head, r)
            p = logits.float().softmax(1)[0]
            ok = a['gt_cell_count'] >= 8
            sd.append(var[0][ok].sqrt().cpu().numpy())
            err.append((mu[0]-a['gt_cell_log'])[ok].abs().cpu().numpy())
            entropy.append((-(p*p.clamp_min(1e-12).log()).sum(0))[ok].cpu().numpy())
            cdf = p.cumsum(0)
            gt = sample(r['id'])[1].to(DEVICE)
            valid = torch.isfinite(gt) & (gt > 0)
            H, W = gt.shape
            h, w = mu.shape[-2:]
            idx = dmc.cell_index(H, W, h, w, DEVICE)[valid]
            z = gt[valid].log()
            k = ((z-c[0])/(c[1]-c[0])).round().long().clamp(0, len(c)-1)
            u = cdf.flatten(1)[k, idx]-p.flatten(1)[k, idx]/2      # mid-bin PIT
            inside50 += float(((u > .25) & (u < .75)).sum())
            inside90 += float(((u > .05) & (u < .95)).sum())
            total += float(valid.sum())
            for key in cov:
                cov[key] += a['coverage'][key]
            if a['log_target'] is not None:
                neff.append(float(extra['n_eff']))
                se.append(float(extra['nominal_se']))
                real.append(abs(float(gw)-a['log_target']))
                cells.append(int(a['cell_valid'].sum()))
        sd, err = np.concatenate(sd), np.concatenate(err)
        bins = np.quantile(sd, np.linspace(0, 1, 6))
        reliability = [dict(sd_lo=float(bins[i]), sd_hi=float(bins[i+1]),
                            mean_sd=float(sd[(sd >= bins[i]) & (sd <= bins[i+1])].mean()),
                            mean_abs_err=float(err[(sd >= bins[i]) & (sd <= bins[i+1])].mean()))
                       for i in range(5)]
        out[role] = dict(cells=int(len(sd)), spearman_sd_vs_abs_err=spearman(sd, err), reliability=reliability,
                         mean_entropy_nats=float(np.concatenate(entropy).mean()), uniform_entropy_nats=float(np.log(dmc.BINS)),
                         pixel_coverage_50=inside50/total, pixel_coverage_90=inside90/total,
                         median_n_eff=float(np.median(neff)), median_valid_cells=float(np.median(cells)),
                         median_nominal_se=float(np.median(se)), median_realized_abs_log=float(np.median(real)),
                         realized_over_nominal=float(np.median(np.array(real)/np.array(se))), label_range=cov)
    return out


def main(argc: int, *argv: str) -> int:
    result = {}
    for kind in ('ce', 'U', 'W'):
        for seed in SEEDS:
            if (CACHE/'heads'/f'DMC_{kind}_{seed}.pt').exists():
                result[f'DMC_{kind}_{seed}'] = analyse(kind, seed, ('dev', 'sun'))
                log('calib', head=kind, seed=seed)
    (RESULTS/'uncertainty.json').write_text(json.dumps(result, indent=1, allow_nan=False))
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
