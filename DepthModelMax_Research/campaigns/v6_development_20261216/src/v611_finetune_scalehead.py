"""V611: bounded selective fine-tuning of the FOUNDATION'S OWN metric-scale head (MoGe-2 scale_head MLP on the class token) with frozen geometry.

Geometry preservation holds by construction (encoder, neck, point/mask heads, focal/shift solve untouched); only s_m = exp(scale_head(cls)) changes:
D = D0 * exp(h_ft(cls) - h_0(cls)). Trained on the cached class tokens (float16 rounding of the cache is checked against the cached metric_scale) with the pixel AbsRel
loss and early stopping on held-out scene groups. Compared with the frozen-foundation V6 head (MLP on geometry + pooled tokens) from V604 and with identity.
Usage: v611_finetune_scalehead.py FOUNDATION(A.vitb|A.vitl) [regime=U] [seeds=3] [lr=3e-4] [tag=V611]
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argc, *argv):
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    from depthModelMax.v6 import campaign as C, cachedata as cd, moge_loader as M
    from depthModelMax.v6.scale import pixel_loss
    from v604_scale import boot_rel
    fname = argv[1]
    o = dict(a.split('=', 1) for a in argv[2:argc])
    regime, seeds, lr, tag = o.get('regime', 'U'), int(o.get('seeds', 3)), float(o.get('lr', 3e-4)), o.get('tag', 'V611')
    out = C.CAMPAIGN / 'experiments' / f'{tag}_ft_scalehead_{fname}_{regime}'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    kind, path = M.PATHS[fname]
    from pathlib import Path as _P
    if _P(path).is_dir():
        path = _P(path) / json.loads((_P(path) / 'config.json').read_text())['weights']
    blob = torch.load(path, map_location='cpu', weights_only=True)
    st = blob.get('model', blob.get('student_state'))
    dims = (blob.get('model_config') or blob.get('moge_model_config'))['scale_head']['dims']
    mk = lambda: nn.Sequential(*[m for a, b in zip(dims[:-2], dims[1:-1]) for m in (nn.Linear(a, b), nn.ReLU())], nn.Linear(dims[-2], dims[-1]))
    h0 = mk()
    h0.load_state_dict({k.split('scale_head.')[1]: v for k, v in st.items() if k.startswith('scale_head.') or '.scale_head.' in k and False})
    co = cd.Cohort(fname, views=('orig', 'crop'), buckets=('train', 'dev'))
    cls = torch.from_numpy(co.enc_cls)
    with torch.no_grad():
        ls0 = h0(cls)[:, 0].numpy()
    chk = np.abs(ls0 - np.log(co.scalar('metric_scale')))
    logD = co.logD_u if regime == 'U' else co.logD_k
    ystar = cd.oracle_log_scale(logD, co.gt)
    ok = np.isfinite(ystar)
    aug = int(o.get('aug', 0))
    tr_all = (co.bucket == 'train') & ok & ((co.view == 'orig') | bool(aug))
    dev = (co.bucket == 'dev') & (co.view == 'orig') & ok
    rng = np.random.default_rng(0)
    gtr = np.unique(co.group[tr_all])
    vg = set(rng.choice(gtr, max(2, int(0.15 * len(gtr))), replace=False))
    va = tr_all & np.isin(co.group, list(vg)); tr = tr_all & ~va
    TlogD, Tgt = torch.from_numpy(logD), torch.from_numpy(co.gt)
    base_ar = cd.absrel_rows(logD, co.gt)
    comp0, per0 = cd.per_domain_composite(base_ar[dev], co.domain[dev])
    ylo, yhi = np.percentile(ystar[tr_all], [0.5, 99.5])
    rows, ars = [], {}
    for sd in range(seeds):
        torch.manual_seed(sd)
        h = mk(); h.load_state_dict(h0.state_dict())
        opt = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=1e-2)
        g = torch.Generator().manual_seed(sd)
        tri, vai = torch.as_tensor(np.nonzero(tr)[0]), torch.as_tensor(np.nonzero(va)[0])
        best, bst, bad = 1e9, None, 0
        for ep in range(60):
            h.train()
            perm = tri[torch.randperm(len(tri), generator=g)]
            for i in range(0, len(perm), 64):
                idx = perm[i:i + 64]
                d = h(cls[idx])[:, 0] - h0(cls[idx])[:, 0].detach()
                l = pixel_loss(TlogD[idx], Tgt[idx], d)
                opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(h.parameters(), 5.0); opt.step()
            h.eval()
            with torch.no_grad():
                vl = float(pixel_loss(TlogD[vai], Tgt[vai], h(cls[vai])[:, 0] - h0(cls[vai])[:, 0]))
            if vl < best - 1e-5:
                best, bad, bst = vl, 0, {k: v.clone() for k, v in h.state_dict().items()}
            else:
                bad += 1
                if bad >= 10:
                    break
        h.load_state_dict(bst); h.eval()
        with torch.no_grad():
            yh = (h(cls)[:, 0] - h0(cls)[:, 0]).numpy()
        yh = np.clip(yh, ylo, yhi)
        ar = cd.absrel_rows(logD, co.gt, yh)
        ars[sd] = ar
        comp, per = cd.per_domain_composite(ar[dev], co.domain[dev])
        pt, lo_, hi_ = boot_rel(base_ar[dev], ar[dev], co.domain[dev], co.group[dev], n=600)
        rows.append({'model': f'ft_scale_head/seed{sd}', 'composite_absrel': comp, 'rel_vs_baseline': comp / comp0 - 1, 'ci': [pt, lo_, hi_], 'worst_domain_rel': max(per[d] / per0[d] - 1 for d in per),
                     'epochs': ep + 1, 'trainable_params': int(sum(p.numel() for p in h.parameters())), 'mean_abs_delta_logscale': float(np.abs(yh[dev]).mean()),
                     'corr_with_oracle': float(np.corrcoef(yh[dev], ystar[dev])[0, 1]), 'cls_fp16_vs_cached_metric_scale_max_abs_err': float(chk.max())})
    df = pd.DataFrame(rows)
    df.to_csv(out / 'ft_results.csv', index=False)
    print(df.round(4).to_string())
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
