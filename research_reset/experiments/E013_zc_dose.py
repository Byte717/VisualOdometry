"""E013 — why did the zoom-consistency objective not change held-out zoom consistency in E012?

Bounded diagnostic on scene5 fold 0 (seed 0): B1 and the zoom-consistency arm at weights {0.5 (E012), 5, 50},
evaluating |Δ| (1.5x zoom) and raw AbsRel on BOTH the training images and the held-out images.
  - if |Δ| does not fall even on training images -> the objective is too weak / not optimisable in this budget;
  - if it falls on training but not held-out images -> it does not generalise from 140 images;
  - if large weights reduce |Δ| but raise AbsRel -> collapse toward content-independent scale.
Each configuration runs in its own process (MPS memory); usage: E013_zc_dose.py w=<weight>  (w=0 -> B1).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.data import interface as DI  # noqa: E402
from research_reset.experiments import screen as S  # noqa: E402


def main(argc: int, *argv: str) -> int:
    opts = dict(a.split('=', 1) for a in argv[1:] if '=' in a)
    w = float(opts.get('w', 0.0))
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    views = S.Views('moge2_vitb')
    cohort = DI.V5Cohort()
    natives = {sid: cohort.load(*views.samples[sid]) for sid in views.data}
    ids = sorted(views.data)
    fold = DI.group_kfold([natives[s].scene for s in ids], 5, 'research_reset_scene5', strata=[views.samples[s][0] for s in ids])
    test = [s for s, f in zip(ids, fold) if f == 0]
    train_ids = [s for s, f in zip(ids, fold) if f != 0]
    orig = S.zoom_consistency
    S.zoom_consistency = lambda *a, **k: (w / 0.5) * orig(*a, **k)       # screen.train applies 0.5 * L_zc
    t0 = time.time()
    m, curve = S.train('C4' if w > 0 else 'B1', 'moge2_vitb', train_ids, views, device, 0, 80, 4, 1e-5, 1e-4)
    t_train = time.time() - t0
    rng = np.random.default_rng(0)
    train_eval = sorted(rng.choice(train_ids, 50, replace=False).tolist())
    res = {'w': w, 'train_s': t_train, 'curve': curve}
    for name, sids in (('heldout', test), ('train50', train_eval)):
        per = S.evaluate(m, sids, views, natives, device)
        res[name] = {'abs_rel_U': float(np.mean([r['U']['abs_rel'] for r in per.values()])),
                     'zoom_abs_delta': float(np.mean([abs(r['zoom_delta']) for r in per.values() if 'zoom_delta' in r])),
                     'zoom_mean_delta': float(np.mean([r['zoom_delta'] for r in per.values() if 'zoom_delta' in r])),
                     'sd_log_scale_pred': float(np.std([r['log_scale_pred'] for r in per.values()])),
                     'per_image': per}
    out = ROOT / 'research_reset' / 'experiments' / 'E013_zc_dose'
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'runs.jsonl', 'a') as fh:
        fh.write(json.dumps(res) + '\n')
    print(f"w={w}: heldout absrel {res['heldout']['abs_rel_U']:.4f} |d| {res['heldout']['zoom_abs_delta']:.3f} mean d {res['heldout']['zoom_mean_delta']:+.3f} sd(logs) {res['heldout']['sd_log_scale_pred']:.3f} | "
          f"train50 absrel {res['train50']['abs_rel_U']:.4f} |d| {res['train50']['zoom_abs_delta']:.3f} mean d {res['train50']['zoom_mean_delta']:+.3f} sd(logs) {res['train50']['sd_log_scale_pred']:.3f}", flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
