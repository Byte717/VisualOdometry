"""HYB: the ALG-3 water-fill (VOD-E020_wf_ps spectra, ps metric, unweighted rho) re-solved at several LoRA budgets, to get
the tie-side error-vs-bytes curve sum_rho(B) and its Lagrange multiplier; plus LayerScale statistics of DINOv2-L.
Read-only inputs; uses research_reset.vodepth.alloc / tying functions unchanged (import only). Diagnostic."""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path('/Users/Shared/Code/Projects/VisualOdometry')
sys.path.insert(0, str(REPO))
SPECTRA = REPO / 'DepthModelMax_Research/campaigns/v5_macos_20261216/experiments/VOD-E020_wf_ps/spectra.json'
WEIGHTS = REPO / 'DepthModelMax_Research/.scratch/v5_macos_20261216/vod/weights/dinov2/dinov2_vitl14_pretrain.pth'
OUT = Path(__file__).resolve().parent / 'out'


def main(argc: int, *argv: str) -> int:
    import signal
    signal.alarm(880)                       # hard 15-min wall-clock limit (SIGALRM terminates)
    import torch
    torch.set_num_threads(2)
    from research_reset.vodepth import alloc as A
    from research_reset.vodepth import tying as T
    OUT.mkdir(parents=True, exist_ok=True)
    head, recs = A.load_spectra(SPECTRA)
    spec = T.variant('F9', 24)
    spec = A._with_rank(spec, 101)
    res = {}
    for B in (0, 5_000_000, 10_000_000, 15_000_000, 20_000_000, 25_000_000, 29_786_112, 35_000_000, 40_000_000,
              45_000_000, 50_000_000, 60_000_000, 75_000_000):
        out = A.waterfill_solve(recs, spec, 1024, 4096, 1370, 14, budget_arg=str(B), uniform_rank=101, trunk_cap=None,
                                granularity=2048 * 4 if B > 40_000_000 else None)
        rows = out['rows']
        by_m = {}
        for r in rows:
            by_m.setdefault(r['matrix'], 0.0)
            by_m[r['matrix']] += r['rho']
        by_pair = {}
        for r in rows:
            by_pair.setdefault(r['pair'], 0.0)
            by_pair[r['pair']] += r['rho']
        res[B] = dict(objective=out['objective']['optimum'], cost=out['dp']['cost'], n_untied=out['n_untied'],
                      trunk=out['planned_trunk'], lp_bound=out['certificates']['lp_bound'], by_matrix=by_m,
                      by_pair=by_pair,
                      choices={f"{r['pair']}|{r['matrix']}": r['choice'] for r in rows},
                      J_fc2_abs={r['pair']: r['rho'] * r['N'] for r in rows if r['matrix'] == 'fc2'})
        print(B, round(out['objective']['optimum'], 4), out['n_untied'], out['planned_trunk'], flush=True)
    # marginal value per parameter (Lagrange multiplier) around the E020 operating point, by finite differences
    Bs = sorted(res)
    lam = {f'{Bs[i]}-{Bs[i + 1]}': (res[Bs[i]]['objective'] - res[Bs[i + 1]]['objective']) / (Bs[i + 1] - Bs[i])
           for i in range(len(Bs) - 1)}
    sd = torch.load(str(WEIGHTS), map_location='cpu', weights_only=True, mmap=True)
    ls = {k: dict(ls1_ms=float((sd[f'blocks.{k}.ls1.gamma'].double() ** 2).mean()),
                  ls2_ms=float((sd[f'blocks.{k}.ls2.gamma'].double() ** 2).mean()),
                  ls1_max=float(sd[f'blocks.{k}.ls1.gamma'].double().abs().max()),
                  ls2_max=float(sd[f'blocks.{k}.ls2.gamma'].double().abs().max())) for k in range(24)}
    json.dump(dict(curve={str(k): v for k, v in res.items()}, lagrange=lam, layerscale=ls, spectra=str(SPECTRA)),
              open(OUT / 'wf_curve.json', 'w'), indent=1)
    for k, v in lam.items():
        print('lambda', k, f'{v:.3e} rho/param')
    for k in range(24):
        print('ls', k, {a: round(b, 4) for a, b in ls[k].items()})
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
