"""E014 — end-to-end (partially unfrozen encoder) check of the zoom-consistency objective.

E012/E013 used cached features of a frozen encoder; the CLS token that drives MoGe-2's scale MLP then cannot learn
to respond correctly to zoom.  Here the last 4 ViT-B blocks + the encoder output projections + the decoder are
trained (same loss, data, steps, accumulation, seed and fold as E013; images re-encoded every step).
Usage: E014_e2e_zc.py w=<weight>   (w=0 -> supervised only).  One configuration per process.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_reset.data import interface as DI  # noqa: E402
from research_reset.experiments import screen as S  # noqa: E402
from research_reset.models import moge_adapter as MA  # noqa: E402
from research_reset.models.modules import ModifiedMoGe  # noqa: E402

BASE = {}


def view_of(s: DI.DepthSample, name: str):
    if name == 'flip':
        s = DI.hflip(s)
    elif name.startswith('z'):
        s = DI.zoom(s, float(name[1:]))
    f = DI.resize_short_side(s, 384)
    return {'img': torch.from_numpy(f.rgb).permute(2, 0, 1).float().div(255), 'depth': torch.from_numpy(f.depth).float(),
            'valid': torch.from_numpy(f.valid), 'K': torch.from_numpy(f.K).float(), 'hw': f.hw}


def enc_from_img(v, device):
    return MA.encode(BASE['m'], v['img'][None].to(device), 1200)


def main(argc: int, *argv: str) -> int:
    opts = dict(a.split('=', 1) for a in argv[1:] if '=' in a)
    w = float(opts.get('w', 0.0))
    steps, accum, seed = int(opts.get('steps', 80)), 4, 0
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    cohort = DI.V5Cohort()
    idx = cohort.index()
    natives = {f'{d}_{i:03d}': cohort.load(d, i) for d, i, _ in idx}
    ids = sorted(natives)
    fold = DI.group_kfold([natives[s].scene for s in ids], 5, 'research_reset_scene5', strata=[natives[s].dataset for s in ids])
    test = [s for s, f in zip(ids, fold) if f == 0]
    train_ids = [s for s, f in zip(ids, fold) if f != 0]
    views = {s: {n: view_of(natives[s], n) for n in ('orig', 'flip', 'z1.25', 'z1.5')} for s in ids}
    torch.manual_seed(seed)
    base, _ = MA.load_moge2('moge2_vitb', 'cpu')
    m = ModifiedMoGe(base, 'base').to(device)
    BASE['m'] = m.base
    S.enc_of = enc_from_img                                   # route the shared loss/eval code through the encoder
    for p in m.parameters():
        p.requires_grad_(False)
    enc_params = [p for blk in m.base.encoder.backbone.blocks[-4:] for p in blk.parameters()] + \
                 list(m.base.encoder.backbone.norm.parameters()) + list(m.base.encoder.output_projections.parameters())
    dec_params = [p for part in (m.base.neck, m.base.points_head, m.base.scale_head) for p in part.parameters()]
    for p in enc_params + dec_params:
        p.requires_grad_(True)
    # encoder 1e-6 (FoundationGeo stage-2 backbone rate), decoder 1e-5; 10 % linear warm-up then cosine.  A first
    # attempt with encoder 1e-5 and no warm-up degraded held-out AbsRel 0.173 -> 0.271 within 3 steps (logged).
    lr_enc = float(opts.get('lr_enc', 1e-6))
    opt = torch.optim.AdamW([{'params': enc_params, 'lr': lr_enc}, {'params': dec_params, 'lr': 1e-5}], weight_decay=0.0)
    wu = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / wu) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    gen = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed)
    m.train(); curve = []; t0 = time.time()
    for step in range(steps):
        opt.zero_grad(set_to_none=True); tot = 0.0
        for _ in range(accum):
            sid = train_ids[rng.integers(len(train_ids))]
            vname = ['orig', 'flip', 'z1.25', 'z1.5'][rng.integers(4)]
            out = S.view_loss(m, views[sid][vname], device, gen)
            if out is None:
                continue
            loss = out[0]
            if w > 0:
                loss = loss + w * S.zoom_consistency(m, views[sid]['orig'], views[sid]['z1.5'], 1.5, device)
            (loss / accum).backward(); tot += float(loss) / accum
        torch.nn.utils.clip_grad_norm_(enc_params + dec_params, 1.0)
        opt.step(); sched.step(); curve.append(tot)
    t_train = time.time() - t0
    m.eval()
    rng2 = np.random.default_rng(0)
    train_eval = sorted(rng2.choice(train_ids, 50, replace=False).tolist())
    vv = type('V', (), {})(); vv.data = views
    res = {'w': w, 'steps': steps, 'lr_enc': lr_enc, 'train_s': t_train, 'curve': curve}
    for name, sids in (('heldout', test), ('train50', train_eval)):
        per = S.evaluate(m, sids, vv, natives, device)
        res[name] = {'abs_rel_U': float(np.mean([r['U']['abs_rel'] for r in per.values()])),
                     'abs_rel_K': float(np.mean([r['K']['abs_rel'] for r in per.values()])),
                     'zoom_abs_delta': float(np.mean([abs(r['zoom_delta']) for r in per.values() if 'zoom_delta' in r])),
                     'zoom_mean_delta': float(np.mean([r['zoom_delta'] for r in per.values() if 'zoom_delta' in r])),
                     'per_image': per}
    out = ROOT / 'research_reset' / 'experiments' / 'E014_e2e_zc'
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'runs.jsonl', 'a') as fh:
        fh.write(json.dumps(res) + '\n')
    print(f"w={w} train {t_train:.0f}s: heldout U {res['heldout']['abs_rel_U']:.4f} K {res['heldout']['abs_rel_K']:.4f} |d| {res['heldout']['zoom_abs_delta']:.3f} mean d {res['heldout']['zoom_mean_delta']:+.3f} | "
          f"train50 U {res['train50']['abs_rel_U']:.4f} |d| {res['train50']['zoom_abs_delta']:.3f} mean d {res['train50']['zoom_mean_delta']:+.3f}", flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
