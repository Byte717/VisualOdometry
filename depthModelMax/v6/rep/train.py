"""Bounded, resumable representation-learning runs (arms T2/T3/T4) on the train bucket of the V6 cohort.

Usage: python -m depthModelMax.v6.rep.train arm=T3 scheme=lofo unit=arkit_ipad seed=0 [steps=200] [tag=S4] [device=mps] [eval_n=0] [deadline=<epoch s>]
  arm: T2 | T2b | T3 | T3u | T4a (T3 + camera point loss) | T4b (T3 + crop consistency) | T4 (both) | T5 (T4 + auxiliary focal head)
  scheme: indist (fit on every family's train bucket, evaluate the dev bucket) | lofo (hold out one camera family) | lodo (hold out one dataset)
Fit data: train bucket of the remaining units only. Held-out evaluation set: all train+dev views of the held-out unit (indist: dev bucket of all units).
Predeclared recipe: see session4/PREREGISTRATION.md (all hyper-parameters below are the declared defaults; nothing is tuned).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from depthModelMax.v6 import campaign as C
from depthModelMax.v6.rep import model as M, views as VW, losses as L, evaluate as EV

S4 = C.CAMPAIGN / 'session4'
DEFAULTS = dict(steps=200, views_per_step=8, n_pix=4096, lr_dec=1e-3, lr_lora=3e-4, wd=0.01, clip=1.0, warmup=10, w_rel=0.5, w_loc=0.1, w_distill=1.0, w_pts=0.0, w_cons=0.0,
                crop_lo=0.5, crop_hi=0.85, monitor_every=50, ckpt_every=25, n_monitor=48, lora_blocks=4, lora_r=8, dec_channels=64, tokens=1800, max_eval=0, eval_n=0, lr_enc=2e-5, w_cam=0.0, unfreeze_blocks=2, ckpt_minutes=15.0, deadline=0.0, drift_n=12, fullmap_n=0, center=0.0, init_from='')

ARM_TABLE = {'T2': ('T2', {}), 'T2b': ('T2b', {}), 'T3': ('T3', {}), 'T3u': ('T3u', {}), 'T4a': ('T3', {'w_pts': 1.0}), 'T4b': ('T3', {'w_cons': 0.5}),
             'T4': ('T3', {'w_pts': 1.0, 'w_cons': 0.5}), 'T5': ('T3', {'w_pts': 1.0, 'w_cons': 0.5, 'w_cam': 0.5}),
             'T2bc': ('T2b', {'w_pts': 1.0}), 'T2o': ('T2', {'center': 1.0}), 'T3o': ('T3', {'center': 1.0}),
             'T4o': ('T3', {'center': 1.0, 'w_pts': 1.0, 'w_cons': 0.5}), 'T5o': ('T3', {'center': 1.0, 'w_pts': 1.0, 'w_cons': 0.5, 'w_cam': 0.5})}
STOP = {'flag': False}


def swap_used_mb():
    try:
        out = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True).stdout
        return float(out.split('used = ')[1].split('M')[0])
    except Exception:
        return float('nan')


def mem_report(device):
    r = {'rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 'swap_mb': swap_used_mb()}
    if device.type == 'mps':
        r['mps_alloc_gb'] = torch.mps.current_allocated_memory() / 1e9
        r['mps_driver_gb'] = torch.mps.driver_allocated_memory() / 1e9
    return r


def split_units(scheme, unit):
    allr = VW.load_records(('train', 'dev'))
    key = (lambda r: r['family']) if scheme in ('lofo', 'lofosun') else (lambda r: r['dataset'])
    if scheme == 'indist':
        return [r for r in allr if r['bucket'] == 'train'], [r for r in allr if r['bucket'] == 'dev']
    fit = [r for r in allr if r['bucket'] == 'train' and key(r) != unit and (scheme != 'lofosun' or r['dataset'] == 'sunrgbd')]   # lofosun: fit on the OTHER SUN RGB-D sensors only (one dataset, one labelling style)
    ev = [r for r in allr if key(r) == unit]
    assert fit and ev and not ({r['gkey'] for r in fit} & {r['gkey'] for r in ev}), 'fit/eval scene groups must be disjoint'
    return fit, ev


def lr_at(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * p)))


def load_pair(rec, rng, cfg, pair):
    """One micro-batch of CPU tensors: a single view, or an (original, random crop) pair of the same image (same partition by construction)."""
    cropf = [None] if not pair else [None, float(rng.uniform(cfg['crop_lo'], cfg['crop_hi']))]
    rgb, depth = VW.D.load_sample(VW.D.sample_dir(rec), rec['id'])
    vs = []
    for cf in cropf:
        v = VW.fed_tensors(rgb, depth, tuple(rec['K_view']), cfg['n_pix'], rng, hi=VW.HI[rec['dataset']], crop=cf)
        if v is None:
            return None
        vs.append(v)
    return vs


def forward_loss(model, arch, vs, cfg, device, off=(0.0, 0.0)):
    parts, total = {}, 0.0
    outs, shifts = [], []
    pts_grad = cfg['w_pts'] > 0 or arch == 'T2b'
    n = len(vs)
    for v in vs:
        img = v['img'][None].to(device)
        out = model(img, cfg['tokens'], points_grad=pts_grad)
        fu, tu = M.solve_camera(out, None)
        fk, tk = M.solve_camera(out, [v['f_true']])
        if not (torch.isfinite(tu).all() and torch.isfinite(tk).all()):
            return None
        pix, gt = v['pix'].to(device), v['gt'].to(device)
        lm_, lr_ = 0.0, 0.0
        for t, reg in ((tu, 'U'), (tk, 'K')):
            d = M.RepModel.depth_map(out, t, reg)
            logD = torch.log(VW.sample_at(d, pix).clamp_min(1e-3)) + (off[0] if reg == 'U' else off[1])     # off: training-only family-mean oracle log-scale (center=1)
            a, b, e = L.metric_terms(logD, gt)
            lm_, lr_ = lm_ + 0.5 * a, lr_ + 0.5 * b
        loss_v = lm_ + cfg['w_rel'] * lr_
        parts['metric'] = parts.get('metric', 0.0) + float(lm_.detach()) / n
        parts['rel'] = parts.get('rel', 0.0) + float(lr_.detach()) / n
        if out['l'] is not None:
            ploc = (out['l'] ** 2).mean()
            loss_v = loss_v + cfg['w_loc'] * ploc
            parts['loc'] = parts.get('loc', 0.0) + float(ploc.detach()) / n
        if cfg['w_pts'] > 0:
            p = VW.sample_at_ch(out['points'], pix)
            lp = L.points_loss(p, v['uv'].to(device), gt, v['f_true'])
            loss_v = loss_v + cfg['w_pts'] * lp
            parts['pts'] = parts.get('pts', 0.0) + float(lp.detach()) / n
        if cfg['w_cam'] > 0 and out['cam'] is not None:
            lcam = (out['cam'][0] - math.log(v['f_true'])).abs()
            loss_v = loss_v + cfg['w_cam'] * lcam
            parts['cam'] = parts.get('cam', 0.0) + float(lcam.detach()) / n
        total = total + loss_v / n
        outs.append(out); shifts.append((tu, tk))
    if arch != 'T2':
        with torch.no_grad():
            tr = [model.trunk(v['img'][None].to(device), cfg['tokens'], teacher=True) for v in vs]
        ld = sum(L.distill(o['neck'], tn[:3], o['cls'], tc) for o, (tc, tn) in zip(outs, tr)) / n
        total = total + cfg['w_distill'] * ld
        parts['distill'] = float(ld.detach())
    if cfg['w_cons'] > 0 and n == 2:
        full, crop = vs
        o_f, o_c = outs
        hc, wc = crop['hw_gt']; hf, wf = full['hw_gt']
        g = torch.Generator().manual_seed(int(crop['off'][0]) * 1009 + int(crop['off'][1]))
        xs = torch.rand(2048, generator=g) * 0.9 + 0.05
        ys = torch.rand(2048, generator=g) * 0.9 + 0.05
        pc = torch.stack([xs * 2 - 1, ys * 2 - 1], 1)
        pf = torch.stack([(xs * wc + crop['off'][1]) / wf * 2 - 1, (ys * hc + crop['off'][0]) / hf * 2 - 1], 1)
        lc = 0.0
        for k, reg in ((0, 'U'), (1, 'K')):
            dc = M.RepModel.depth_map(o_c, shifts[1][k], reg)
            df = M.RepModel.depth_map(o_f, shifts[0][k], reg)
            lc = lc + 0.5 * L.consistency(torch.log(VW.sample_at(dc, pc).clamp_min(1e-3)), torch.log(VW.sample_at(df, pf).clamp_min(1e-3)))
        total = total + cfg['w_cons'] * lc
        parts['cons'] = float(lc.detach())
    return total, parts


def grad_stats(model):
    sq, gmax, nonfinite = {}, 0.0, 0
    for n, p in model.trainable().items():
        if p.grad is None:
            continue
        gn = float(p.grad.norm())
        if not np.isfinite(gn):
            nonfinite += 1
            continue
        k = model.group_of(n)
        sq[k] = sq.get(k, 0.0) + gn ** 2
        gmax = max(gmax, float(p.grad.abs().max()))
    st = {k: v ** 0.5 for k, v in sq.items()}
    st['total'] = sum(sq.values()) ** 0.5
    st['gmax'], st['nonfinite_tensors'] = gmax, nonfinite
    return st


def atomic_save(obj, path):
    tmp = str(path) + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def per_family(values, base, fam):
    out = {}
    for f in sorted(set(fam)):
        m = fam == f
        out[f] = float(np.nanmean(values[m]) / np.nanmean(base[m]) - 1)
    return out


def baseline_stats(recs):
    from depthModelMax.v6 import cachedata as cd
    b = EV.baseline_from_cache(recs)
    sc = [json.loads(str(np.load(C.SCRATCH / 'cache' / 'A.vitb' / f"{r['view_id']}.npz")['scalars'])) for r in recs]
    b['focal_true'] = np.array([s['focal_true'] for s in sc]); b['focal_u'] = np.array([s['focal_u'] for s in sc])
    return b


def view_metrics(logD_u, logD_k, gt, focal_u, focal_true):
    from depthModelMax.v6 import cachedata as cd
    au, ak = cd.absrel_rows(logD_u, gt), cd.absrel_rows(logD_k, gt)
    ystar = cd.oracle_log_scale(logD_u, gt)
    al = cd.absrel_rows(logD_u, gt, np.where(np.isfinite(ystar), ystar, 0))
    e = logD_u.astype(np.float64) - np.log(gt.astype(np.float64))
    si = np.sqrt(np.nanvar(e, axis=1))
    return {'U': au, 'K': ak, 'aligned_U': al, 'si_U': si, 'bias_U': np.nanmean(e, axis=1), 'focal_err': np.abs(np.log(focal_u / focal_true))}


def monitor(model, mon_recs, mon_base, bm, device, drift_n=12, cam=True):
    res = EV.predict(model, mon_recs, device)
    m = view_metrics(res['logD_u'], res['logD_k'], res['gt'], res['focal_u'], res['focal_true'])
    fam = np.array([r['family'] for r in mon_recs])
    out = {'absrel_U': float(np.nanmean(m['U'])), 'absrel_K': float(np.nanmean(m['K'])), 'aligned_U': float(np.nanmean(m['aligned_U'])), 'si_geom_U': float(np.nanmean(m['si_U'])),
           'rel_U': float(np.nanmean(m['U']) / np.nanmean(bm['U']) - 1), 'rel_K': float(np.nanmean(m['K']) / np.nanmean(bm['K']) - 1),
           'rel_aligned_U': float(np.nanmean(m['aligned_U']) / np.nanmean(bm['aligned_U']) - 1), 'rel_si_geom_U': float(np.nanmean(m['si_U']) / np.nanmean(bm['si_U']) - 1),
           'focal_abs_log_err': float(np.nanmean(m['focal_err'])), 'focal_abs_log_err_base': float(np.nanmean(bm['focal_err'])),
           'bias_logratio_U': float(np.nanmean(m['bias_U'])), 'bias_logratio_U_base': float(np.nanmean(bm['bias_U'])),
           'fam_rel_U': per_family(m['U'], bm['U'], fam), 'fam_rel_K': per_family(m['K'], bm['K'], fam),
           'g_mean': float(np.nanmean(res['g'][:, 0])), 'g_mean_K': float(np.nanmean(res['g'][:, 1])), 'l_std': float(np.nanmean(res['l_std'])), 'fail': int(res['fail_u'].sum() + res['fail_k'].sum())}
    out['worst_family_rel_U'] = max(out['fam_rel_U'].values())
    if res.get('cam') is not None and np.isfinite(res['cam']).any():
        out['cam_head_abs_log_err'] = float(np.nanmean(np.abs(res['cam'] - np.log(res['focal_true']))))
    if drift_n and model.arm != 'T2':
        out.update(drift(model, mon_recs[:drift_n], device))
    return out


@torch.inference_mode()
def drift(model, recs, device):
    """Adapted-vs-pretrained representation drift on the views: relative neck MSE + cls cosine, and affine-invariant z drift (median-removed mean |log z_adapted - log z_teacher|)."""
    fd, zd = [], []
    for r in recs:
        rgb, depth = VW.D.load_sample(VW.D.sample_dir(r), r['id'])
        img, _ = EV.CA.feed(rgb, depth, tuple(r['K_view']))
        img = img[None].to(device)
        o = model(img, model.num_tokens)
        t = model(img, model.num_tokens, teacher=True)
        tc, tn = model.trunk(img, model.num_tokens, teacher=True)
        fd.append(float(L.distill(o['neck'], tn[:3], o['cls'], tc)))
        dz = (torch.log(o['points'][..., 2]) - torch.log(t['points'][..., 2]))
        zd.append(float((dz - dz.median()).abs().mean()))
    return {'drift_feat': float(np.mean(fd)), 'drift_logz': float(np.mean(zd))}


def fullmap_eval(model, ev, device, n_per_family, out_path, log):
    """Full valid-GT-pixel metrics (U and K) of T0 and the adapted model on <= n_per_family dev views per held-out family (stable subset): raw/median/scalar/affine-aligned
    AbsRel, depth-ratio bias, delta1, boundary F1 and normals where the dataset allows. T0 is recomputed through the same code path."""
    sel = []
    for f in sorted({r['family'] for r in ev}):
        fr = [r for r in ev if r['family'] == f and r['bucket'] == 'dev']
        sel += VW.D.stable_pick(fr, lambda r: r['view_id'], n_per_family, 'fullmap')
    if not sel:
        return
    base, _ = M.load_base(device)
    t0 = M.RepModel(base, 'T0')
    rows = {}
    for name, mdl in (('T0', t0), ('model', model)):
        res = EV.predict(mdl, sel, device, keep_maps=True)
        rows[name] = {reg: EV.fullmap_metrics(res['maps'], reg) for reg in ('U', 'K')}
        del res
    out_path.write_text(json.dumps({'views': [r['view_id'] for r in sel], 'rows': rows}))
    log(f'full-map metrics written ({len(sel)} views)')


def append(path, row):
    with open(path, 'a') as fh:
        fh.write(json.dumps(row) + '\n')


def ident(ids):
    return hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()[:16]


def code_identity():
    try:
        h = hashlib.sha256()
        for p in sorted(Path(__file__).parent.glob('*.py')):
            h.update(p.read_bytes())
        return h.hexdigest()[:16]
    except Exception:
        return None


def _handler(sig, frm):
    STOP['flag'] = True


def main(argc, *argv):
    import signal
    signal.signal(signal.SIGTERM, _handler); signal.signal(signal.SIGINT, _handler)
    o = dict(a.split('=', 1) for a in argv[1:argc])
    arm_name, scheme, unit, seed = o['arm'], o.get('scheme', 'indist'), o.get('unit', 'all'), int(o.get('seed', 0))
    arch, flags = ARM_TABLE[arm_name]
    cfg = {**DEFAULTS, **flags, **{k: type(DEFAULTS[k])(o[k]) for k in DEFAULTS if k in o}}
    if cfg['w_cons'] > 0:
        cfg['views_per_step'] = cfg['views_per_step'] // 2          # pairs: same number of forward passes per step
    tag = o.get('tag', 'S4')
    device = torch.device(o['device']) if o.get('device') else torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    run_id = f'{tag}_{arm_name}_{scheme}_{unit}_s{seed}'
    out = S4 / 'experiments' / run_id
    out.mkdir(parents=True, exist_ok=True)
    ck = S4 / 'checkpoints' / run_id
    ck.mkdir(parents=True, exist_ok=True)
    logf = open(out / 'train_log.txt', 'a')

    def log(msg):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'
        print(line, flush=True); logf.write(line + '\n'); logf.flush()

    if (out / 'DONE').exists():
        log('already complete'); return 0
    fit, ev = split_units(scheme, unit)
    n_ev_all = len(ev)
    if cfg['max_eval'] or cfg['eval_n']:
        ev = VW.D.stable_pick(ev, lambda r: r['view_id'], cfg['max_eval'] or cfg['eval_n'], 'evalsub')
    fit_recs, mon_recs_all = VW.split_fit_monitor(fit, 0.15, seed=0)
    mon_recs = VW.D.stable_pick(mon_recs_all, lambda r: r['view_id'], cfg['n_monitor'], 'mon')
    mon_base = baseline_stats(mon_recs)
    bm = view_metrics(mon_base['logD_u'], mon_base['logD_k'], mon_base['gt'], mon_base['focal_u'], mon_base['focal_true'])
    torch.manual_seed(seed)
    base, sha = M.load_base(device)
    model = M.RepModel(base, arch, lora_blocks=cfg['lora_blocks'], lora_r=cfg['lora_r'], dec_channels=cfg['dec_channels'], checkpoint=(cfg['w_pts'] > 0),
                       with_cam=cfg['w_cam'] > 0, unfreeze_blocks=cfg['unfreeze_blocks'])
    del base
    params = model.trainable()
    gk = lambda n: 'dec' if model.group_of(n).startswith(('decoder', 'neck_adapter')) else 'lora' if model.group_of(n).startswith('lora') else 'enc'
    lrs = {'dec': cfg['lr_dec'], 'lora': cfg['lr_lora'], 'enc': cfg['lr_enc']}
    groups = [{'params': [p for n, p in params.items() if gk(n) == k], 'lr': lrs[k], 'base': lrs[k]} for k in lrs if any(gk(n) == k for n in params)]
    opt = torch.optim.AdamW(groups, weight_decay=cfg['wd'])
    mpath = out / 'metrics.jsonl'
    start, best = 0, float('inf')
    if cfg['init_from'] and not (ck / 'final.pt').exists():
        src = torch.load(S4 / 'checkpoints' / cfg['init_from'] / 'final.pt', map_location='cpu', weights_only=True)
        assert src['fit_partition_id'] == ident([r['view_id'] for r in fit_recs]), 'init_from checkpoint was trained on a different fit partition'
        model.load_train_state(src['train_state']); start = cfg['steps']
        log(f'evaluation-only run: weights from {cfg["init_from"]} (same fit partition verified)')
    elif (ck / 'final.pt').exists():
        start = cfg['steps']
        model.load_train_state(torch.load(ck / 'final.pt', map_location='cpu', weights_only=True)['train_state'])
        log('final checkpoint present: skipping training, evaluating')
    elif (ck / 'last.pt').exists():
        blob = torch.load(ck / 'last.pt', map_location='cpu', weights_only=True)
        model.load_train_state(blob['train_state']); opt.load_state_dict(blob['opt']); start = blob['step']; best = blob.get('best', best)
        torch.set_rng_state(blob['rng'])
        log(f'RESUMED from step {start}')
    if start == 0 and mpath.exists():
        mpath.unlink()
    info = {'run_id': run_id, 'arm': arm_name, 'arch': arch, 'scheme': scheme, 'unit': unit, 'seed': seed, 'cfg': cfg, 'foundation_sha256': sha, 'params': model.param_report(), 'device': str(device),
            'n_fit_views': len(fit_recs), 'n_monitor_views': len(mon_recs), 'n_eval_views': len(ev), 'n_eval_views_unit_total': n_ev_all, 'fit_families': sorted({r['family'] for r in fit_recs}),
            'n_fit_groups': len({r['gkey'] for r in fit_recs}), 'fit_partition_id': ident([r['view_id'] for r in fit_recs]), 'eval_partition_id': ident([r['view_id'] for r in ev]),
            'monitor_partition_id': ident([r['view_id'] for r in mon_recs]), 'code_identity': code_identity(), 'torch': torch.__version__, 'buckets_used': sorted({r['bucket'] for r in fit + ev})}
    (out / 'config.json').write_text(json.dumps(info, indent=1))
    log(f'{run_id}: fit {len(fit_recs)} views / {info["n_fit_groups"]} groups, monitor {len(mon_recs)}, eval {len(ev)}/{n_ev_all}; params {info["params"]}')
    offsets = {}
    if cfg['center'] > 0:
        from depthModelMax.v6 import cachedata as cd
        bfit = EV.baseline_from_cache(fit_recs)
        fam_fit = np.array([r['family'] for r in fit_recs])
        ysU, ysK = cd.oracle_log_scale(bfit['logD_u'], bfit['gt']), cd.oracle_log_scale(bfit['logD_k'], bfit['gt'])
        for f in sorted(set(fam_fit)):
            m = fam_fit == f
            offsets[f] = (float(np.nanmean(ysU[m])), float(np.nanmean(ysK[m])))
        info['family_offsets_U_K'] = offsets
        (out / 'config.json').write_text(json.dumps(info, indent=1))
        log(f'center=1: training-only family offsets (mean oracle log-scale U,K): { {k: tuple(round(x, 3) for x in v) for k, v in offsets.items()} }')
    sampler = VW.BalancedSampler(fit_recs, seed)
    pool = ThreadPoolExecutor(3)
    pair = cfg['w_cons'] > 0

    def fetch(step, slot):
        for attempt in range(8):
            rec, rng = sampler.draw(step, slot + 1000 * attempt)
            vs = load_pair(rec, rng, cfg, pair)
            if vs is not None:
                return rec, vs
        raise RuntimeError('no valid view drawn')

    def ckpt(step, final=False):
        blob = {'train_state': model.train_state(), 'step': step, 'run_id': run_id, 'cfg': cfg, 'best': best, 'foundation_sha256': sha, 'fit_partition_id': info['fit_partition_id'],
                'code_identity': info['code_identity'], 'rng': torch.get_rng_state()}
        if final:
            atomic_save({k: v for k, v in blob.items() if k != 'rng'}, ck / 'final.pt')
            if (ck / 'last.pt').exists():
                (ck / 'last.pt').unlink()
        else:
            atomic_save({**blob, 'opt': opt.state_dict()}, ck / 'last.pt')

    images = 0
    nonfinite_steps, t_run, t_ck = 0, time.time(), time.time()
    interrupted = False
    if start < cfg['steps']:
        if start == 0:
            m0 = monitor(model, mon_recs, mon_base, bm, device, cfg['drift_n'])
            append(mpath, {'step': 0, 'kind': 'monitor', **m0}); log(f'monitor step 0: rel_U {m0["rel_U"]:+.4f} rel_K {m0["rel_K"]:+.4f}')
        model.train(); model.base.eval()
    for step in range(start, cfg['steps']):
        ts = time.perf_counter()
        for g in opt.param_groups:
            g['lr'] = lr_at(step, cfg['steps'], cfg['warmup'], g['base'])
        opt.zero_grad(set_to_none=True)
        futs = [pool.submit(fetch, step, k) for k in range(cfg['views_per_step'])]
        agg, nfail = {}, 0
        for fu in futs:
            rec, vs = fu.result()
            r = forward_loss(model, arch, vs, cfg, device, offsets.get(rec['family'], (0.0, 0.0)))
            images += len(vs)
            if r is None:
                nfail += 1; continue
            loss, parts = r
            (loss / cfg['views_per_step']).backward()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v / cfg['views_per_step']
            agg['loss'] = agg.get('loss', 0.0) + float(loss.detach()) / cfg['views_per_step']
        gs = grad_stats(model)
        finite = np.isfinite(gs['total']) and gs['nonfinite_tensors'] == 0 and np.isfinite(agg.get('loss', np.nan))
        if finite:
            before = {n: p.detach().clone() for n, p in params.items()} if step % 10 == 0 else None
            torch.nn.utils.clip_grad_norm_(params.values(), cfg['clip'])
            opt.step()
            if before is not None:
                sq, wq = {}, {}
                for n, p in params.items():
                    k = model.group_of(n)
                    sq[k] = sq.get(k, 0.0) + float((p.detach() - before[n]).norm()) ** 2
                    wq[k] = wq.get(k, 0.0) + float(p.detach().norm()) ** 2
                gs['update_ratio'] = {k: (sq[k] ** 0.5) / max(wq[k] ** 0.5, 1e-12) for k in sq}
        else:
            nonfinite_steps += 1
            log(f'step {step + 1}: NON-FINITE gradient/loss, update skipped ({gs})')
            if nonfinite_steps > 5:
                raise RuntimeError('too many non-finite steps; aborting (diagnose before rerun)')
        mem = mem_report(device)
        row = {'step': step + 1, 'kind': 'train', **{k: round(v, 6) for k, v in agg.items()}, 'lr': opt.param_groups[0]['lr'], 'grad': {k: float(v) for k, v in gs.items() if not isinstance(v, dict)},
               'update_ratio': gs.get('update_ratio'), 'sec': time.perf_counter() - ts, 'images_total': images, 'optimizer_updates': step + 1 - nonfinite_steps, 'solver_failed_views': nfail,
               'applied': bool(finite), **mem}
        append(mpath, row)
        if (step + 1) % 10 == 0 or step == start:
            log(f'step {step + 1}/{cfg["steps"]} loss {agg.get("loss", float("nan")):.4f} metric {agg.get("metric", 0):.4f} rel {agg.get("rel", 0):.4f} gnorm {gs["total"]:.3f} '
                f'{row["sec"]:.1f}s {images / (time.time() - t_run):.2f} img/s mps {mem.get("mps_driver_gb", 0):.1f}GB swap {mem["swap_mb"]:.0f}MB')
        if mem['swap_mb'] == mem['swap_mb'] and mem['swap_mb'] > 8000:
            ckpt(step + 1); raise RuntimeError(f'swap usage {mem["swap_mb"]} MB exceeds the 8 GB guard; stopped safely after checkpoint')
        if (step + 1) % cfg['monitor_every'] == 0 and step + 1 < cfg['steps']:
            m = monitor(model, mon_recs, mon_base, bm, device, cfg['drift_n'])
            append(mpath, {'step': step + 1, 'kind': 'monitor', **m})
            log(f'monitor step {step + 1}: rel_U {m["rel_U"]:+.4f} rel_K {m["rel_K"]:+.4f} aligned {m["rel_aligned_U"]:+.4f} si_geom {m["rel_si_geom_U"]:+.4f} worst_fam {m["worst_family_rel_U"]:+.3f}')
            score = 0.5 * (m['rel_U'] + m['rel_K'])
            if score < best:
                best = score
                atomic_save({'train_state': model.train_state(), 'step': step + 1, 'score': score}, ck / 'best.pt')
                ckpt(step + 1)
                t_ck = time.time()
        if (step + 1) % 250 == 0 or time.time() - t_ck > 60 * cfg['ckpt_minutes']:
            ckpt(step + 1); t_ck = time.time()
        if STOP['flag'] or (cfg['deadline'] and time.time() > cfg['deadline']):
            ckpt(step + 1)
            log(f'STOP requested at step {step + 1}: checkpoint written, exiting for resume'); interrupted = True
            break
    if interrupted:
        return 75
    if start < cfg['steps'] or not (out / 'metrics.jsonl').exists():
        m = monitor(model, mon_recs, mon_base, bm, device, cfg['drift_n'])
        append(mpath, {'step': cfg['steps'], 'kind': 'monitor', **m}); log(f'monitor final: rel_U {m["rel_U"]:+.4f} rel_K {m["rel_K"]:+.4f}')
        ckpt(cfg['steps'], final=True)
    sha_final = hashlib.sha256((ck / 'final.pt').read_bytes()).hexdigest()
    train_seconds = time.time() - t_run
    log(f'training done in {train_seconds:.0f}s (non-finite steps {nonfinite_steps}); evaluating {len(ev)} held-out views')
    model.eval()
    res = EV.predict(model, ev, device, log=log)
    np.savez_compressed(out / 'predictions.npz', view_id=np.array([r['view_id'] for r in ev]), family=np.array([r['family'] for r in ev]), dataset=np.array([r['dataset'] for r in ev]),
                        gkey=np.array([r['gkey'] for r in ev]), bucket=np.array([r['bucket'] for r in ev]), **{k: v for k, v in res.items() if k != 'maps'})
    if cfg['fullmap_n']:
        fullmap_eval(model, ev if scheme != 'indist' else ev, device, cfg['fullmap_n'], out / 'fullmap.json', log)
    (out / 'summary.json').write_text(json.dumps({**info, 'final_ckpt_sha256': sha_final, 'train_seconds': train_seconds, 'nonfinite_steps': nonfinite_steps, 'eval_seconds': float(res['sec'].sum()),
                                                  'images_processed_this_session': images, 'effective_batch_views': cfg['views_per_step'] * (2 if pair else 1), 'optimizer_updates': cfg['steps'],
                                                  'eval_fail_u': int(res['fail_u'].sum()), 'eval_fail_k': int(res['fail_k'].sum()), 'peak_mem': mem_report(device)}, indent=1))
    (out / 'DONE').write_text(time.strftime('%F %T'))
    log('DONE')
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
