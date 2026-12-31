"""X38a step 5 (GPU; CPU for tests): the scale tower, adapted from train_c1.py (fit).
Model: C1's branch (train_scale.Branch's computation: a MoGe-2 encoder, its class token, its scale head) built from MoGe-2 ViT-S (moge2_vits),
for the frozen geometry of MoGe-2 ViT-B (B). Student depth = exp(c) * D_B with c the tower's log correction. Only per-photo scalars are read.
  head 'reg' (arms a-d): one output ln S, trained toward t = ln s_B + c*; c = ln S - ln s_B.
  head 'cat48' (arm c48): 48 logits over c (x38a_common: bins, two-hot label, cross-entropy); c = mean of the softmax distribution.

usage: python train_tower.py --targets DIR/targets.jsonl --root $NG --arm a|b|c|d|c48 --out RUN_DIR --exclude DEV_MANIFEST [--state-dir DIR] [--device auto] [key=value ...]
  --exclude (required): the frozen manifest (sha256 in frozen.json); stop (exit 2) if a training photo is in a family or C1 site it excludes (DEV_TIER.md rule 2),
  or if its C1 sites do not use c1_photos.jsonl's keys. --targets must come from a complete merge (summary.json: complete, its sha256).
Settings fixed before any run (RULES §6): seed=0 steps=2000 bs=32 accum=3 lr=1e-5 head_lr=1e-4 wd=.01 warm=110 hold=650 tail=90 ema=.999 tokens=1200
  web_share=.5 p_full=.5 ckpt=1 (gradient checkpointing) aug=1 (C1's photometric augmentation) workers=8 save_every=250 monitor_every=250 bias_n=2048
  limit=0 (a hard cap: never train past this step, also when resumed; timing only, never a result) overfit=0 (train on the first N photos: toy check only)
  time_from=50 (the steady speed img_s_steady counts optimiser steps after this many steps of this invocation: no loader start-up, monitor or save in it)
Batches as C1: micro-batches of bs views of one input shape (train_c1.SH, 1,200 tokens), accum of them per optimiser step. A draw: source (arm d: web
  with web_share) -> family uniform -> part by weight -> place uniform -> photo uniform -> the whole photo with p_full, else one of its usable crop
  views (box from targets.jsonl; target from the full-photo labels, x38a_common). Regression loss: C1's Gaussian-weighted square
  (w = .32 + .68 exp(-d^2 / (2 .22^2)), d = ln S - t). AdamW, backbone lr and head lr, C1's warm/hold/cosine schedule to 2%, clip 1, fp16 autocast
  with GradScaler on CUDA only (fp32 master weights). reg: before step 1 the head's last bias moves by delta = median(t - ln S0) over bias_n whole
  photos (ViT-S's own scale belongs to ViT-S's geometry). cat48: the head's last layer is replaced by a zero-initialised 48-way layer (uniform: c = 0).
Writes RUN_DIR/config.json, log.jsonl (every 20 steps; 'monitor' lines: EMA tower on C1 stop sites, whole photos, against the truth; logged only,
  never used to choose), final.pt {'ema': EMA weights at the last step (the only weights any readout uses), 'model' (fp16), 'step', 'head', 'bias0', ...},
  DONE.json. STATE_DIR/state.pt every save_every steps; a run started again with the same settings resumes there."""
import collections
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x38a_common as xc  # noqa: E402

DEFAULTS = dict(seed=0, steps=2000, bs=32, accum=3, lr=1e-5, head_lr=1e-4, wd=.01, warm=110, hold=650, tail=90, ema=.999, tokens=1200, web_share=.5, p_full=xc.P_FULL,
                ckpt=1, aug=1, workers=8, save_every=250, monitor_every=250, bias_n=2048, limit=0, overfit=0, time_from=50)
VOLATILE = ('workers', 'limit', 'save_every', 'monitor_every', 'time_from')


def lr_factor(k, o):
    """train_c1.py:129"""
    c = min(1, (k-o['hold'])/max(1, o['steps']-o['tail']-o['hold']))
    return (k+1)/o['warm'] if k < o['warm'] else 1 if k < o['hold'] else .02+.98*(.5+.5*math.cos(math.pi*c))


def flatten(rows):
    """-> V (one dict per view, with 'row'), first[i] (flat index of photo i's whole view), crops[i] (flat indices of its crops)"""
    V, first, crops = [], [], []
    for i, r in enumerate(rows):
        vs = r.get('views') or [dict(j=0, pbox=None, h=r['h'], w=r['w'], t=r['t'], cstar=r.get('cstar', 0.), ln_s_B=r.get('ln_s_B', 0.))]
        first.append(len(V)); crops.append(list(range(len(V)+1, len(V)+len(vs)))); V += [dict(v, row=r) for v in vs]
    return V, first, crops


def micro(rows, first, crops, bs, n, seed, web_share, p_full, shape_of):
    """n micro-batches of bs (flat view index, augmentation seed); each micro-batch holds one input shape, so the mixture is exact (as train_c1.micro)."""
    g = np.random.default_rng(seed); T = xc.tree(rows); S = xc.src_share(T, web_share); srcs = sorted(T); ps = np.array([S[s] for s in srcs])
    L = {s: [[(pw, [ix for _, ix in sorted(pl.items())]) for _, (pw, pl) in sorted(P.items())] for _, P in sorted(T[s].items())] for s in srcs}; Q = collections.defaultdict(list)
    while n:
        F = L[srcs[g.choice(len(srcs), p=ps)]]; parts = F[g.integers(len(F))]; w = np.array([pw for pw, _ in parts]); places = parts[g.choice(len(parts), p=w/w.sum())][1]
        idx = places[g.integers(len(places))]; i = idx[g.integers(len(idx))]; f = first[i] if not crops[i] or g.random() < p_full else crops[i][g.integers(len(crops[i]))]
        q = Q[shape_of(f)]; q.append((f, int(g.integers(2**31))))
        if len(q) == bs:
            yield list(q); q.clear(); n -= 1


class ShardReader:
    """row -> RGB uint8 from its image shard (random access; safe in data-loader workers)."""
    def __init__(self, root, shard_ids):
        import shards
        self.shards = shards; self.ix = {i: shards.ImageShard(shards.image_shard(root, i)) for i in sorted(set(shard_ids))}

    def __call__(self, r):
        return self.shards.decode_jpg(self.ix[r['shard']].read(f"{r['key']}.jpg"))


def c1_prep():
    import train_c1
    return train_c1.prep, train_c1.augment, lambda v: train_c1.shape(v['h'], v['w'])


def make_dataset(V, reader, prep, augment, aug):
    import torch

    class Views(torch.utils.data.Dataset):
        def __len__(self):
            return len(V)

        def __getitem__(self, a):
            f, s = a; v = V[f]; im = reader(v['row'])
            if v['pbox'] is not None:
                y0, y1, x0, x1 = v['pbox']; im = im[y0:y1, x0:x1]
            im = prep(np.ascontiguousarray(im)); im = augment(im, np.random.default_rng(s)) if (aug and s is not None) else im
            return torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1), f
    return Views()


def loader(ds, batches, workers):
    import torch
    return torch.utils.data.DataLoader(ds, batch_sampler=batches, num_workers=workers, **(dict(prefetch_factor=4) if workers else {}))


def tower_class():
    import torch

    class Tower(torch.nn.Module):
        """train_scale.Branch.forward without the final [:, 0]: every output of the scale head (1 for 'reg', 48 for 'cat48')."""
        def __init__(self, encoder, scale_head):
            super().__init__(); self.encoder, self.scale_head = encoder, scale_head

        def forward(self, x, tokens):
            a = x.shape[-1]/x.shape[-2]; h, w = round((tokens/a)**.5), round((tokens*a)**.5)
            return self.scale_head(self.encoder(x, h, w, return_class_token=True)[1].float())
    return Tower


def build_tower(name, dev, ckpt, head='reg'):
    import models
    from train_scale import Branch
    b = Branch(models.load(name, dev).m, bool(ckpt)); t = tower_class()(b.encoder, b.scale_head)
    return set_head(t, head)


def set_head(tower, head):
    """cat48: the scale head's last Linear -> a zero-initialised Linear with BINS outputs (in place)."""
    import torch
    tower.head = head
    if head == 'cat48':
        names = [n for n, m in tower.scale_head.named_modules() if isinstance(m, torch.nn.Linear)]; parent, _, leaf = names[-1].rpartition('.')
        old = tower.scale_head.get_submodule(names[-1]); new = torch.nn.Linear(old.in_features, xc.BINS).to(old.weight.device)
        torch.nn.init.zeros_(new.weight); torch.nn.init.zeros_(new.bias); setattr(tower.scale_head.get_submodule(parent) if parent else tower.scale_head, leaf, new)
    return tower


def correction(out, ln_s_B, head):
    """tower output (torch, (n, 1) or (n, BINS)) -> (c (n,) numpy, mode (n,) or None)"""
    import torch
    if head == 'cat48':
        p = torch.softmax(out.float(), -1).cpu().numpy(); u = xc.bin_centres(); return p @ u, u[p.argmax(-1)]
    return out.float()[:, 0].cpu().numpy()-np.asarray(ln_s_B), None


def groups(tower):
    """(backbone parameters, head parameters, used parameter count). MoGe's feature projections do not feed the class token: frozen, not counted."""
    head = list(tower.scale_head.parameters()); hid = {id(p) for p in head}; body = []
    for n, p in tower.named_parameters():
        if id(p) in hid:
            continue
        if 'output_projections' in n:
            p.requires_grad_(False)
        else:
            body.append(p)
    return body, head, sum(p.numel() for p in body+head)


def predict(tower, V, reader, prep, shape_of, dev, tokens, bs=32, workers=4):
    """correction c per view (unaugmented, eval mode, as train_c1.infer)"""
    import torch
    out = np.zeros(len(V)); G = collections.defaultdict(list); [G[shape_of(v)].append((f, None)) for f, v in enumerate(V)]; was = tower.training; tower.eval()
    with torch.no_grad():
        for x, f in loader(make_dataset(V, reader, prep, None, False), [q[k:k+bs] for q in G.values() for k in range(0, len(q), bs)], workers):
            with torch.autocast('cuda', torch.float16, enabled=xc.is_cuda(dev)):
                o = tower(x.to(dev).float()/255, tokens)
            out[f.numpy()] = correction(o, [V[q]['ln_s_B'] for q in f.tolist()], tower.head)[0]
    tower.train(was); return out


def site_mean(V, err):
    """mean |err| with places equal within a family, families equal (C1's summary)."""
    S = collections.defaultdict(lambda: collections.defaultdict(list)); [S[v['row']['family']][v['row']['place']].append(abs(e)) for v, e in zip(V, err)]
    f = {k: float(np.mean([np.mean(x) for x in s.values()])) for k, s in S.items()}; return dict(f, macro=float(np.mean(list(f.values())))) if f else {}


def fit(o, rows, stop, out, tower, reader, prep, augment, shape_of, dev, state_dir=None, meta=None):
    import torch
    os.makedirs(out, exist_ok=True); state_dir = state_dir or out; os.makedirs(state_dir, exist_ok=True); torch.manual_seed(o['seed']); cuda = xc.is_cuda(dev); head = tower.head
    key = {k: v for k, v in o.items() if k not in VOLATILE}; key['head'] = head; cfg = json.dumps(key, sort_keys=True)
    if os.path.exists(f'{out}/DONE.json'):            # review B F9: a finished run is never retrained or rewritten
        done = json.load(open(f'{out}/DONE.json'))
        if done.get('cfg') != cfg:
            raise SystemExit(f'{out}/DONE.json holds another configuration; use another run dir')
        print(f'{out} is DONE (same settings): nothing to do', flush=True); return done
    rows = rows[:o['overfit']] if o['overfit'] else rows; V, first, crops = flatten(rows); SV = flatten(stop)[0] if stop else []; tower.to(dev); body, hp, n_used = groups(tower)
    T = torch.tensor([v['t'] for v in V], dtype=torch.float32); Y = torch.tensor(xc.two_hot([v['cstar'] for v in V]), dtype=torch.float32) if head == 'cat48' else None
    opt = torch.optim.AdamW([dict(params=body, lr=o['lr']), dict(params=hp, lr=o['head_lr'])], weight_decay=o['wd']); base = [o['lr'], o['head_lr']]
    sc = torch.amp.GradScaler('cuda', enabled=cuda); sp = f'{state_dir}/state.pt'; k0 = 0
    info = dict(meta or {}, head=head, rows=len(rows), places=len({r['place'] for r in rows}), views=len(V), crop_views=len(V)-len(rows), params_used=n_used)
    if os.path.exists(sp):
        st = torch.load(sp, map_location='cpu', weights_only=True)
        if st['cfg'] != cfg:
            raise SystemExit(f'{sp} holds another configuration; remove it or use another state dir')
        tower.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sc.load_state_dict(st['scaler']); k0 = int(st['step']); ema = {k: v.to(dev) for k, v in st['ema'].items()}; bias0 = float(st['bias0'])
        info.update(json.loads(st.get('info') or '{}'), bias0=bias0); print(f'resumed at step {k0}', flush=True)       # the bias fields of the first start
    else:
        bias0 = 0.
        if head == 'reg':
            g = np.random.default_rng(o['seed']); sub = sorted(g.choice(len(rows), min(o['bias_n'], len(rows)), replace=False).tolist()); W = [V[first[i]] for i in sub]
            d0 = -predict(tower, W, reader, prep, shape_of, dev, o['tokens'], workers=min(o['workers'], 4))+np.array([v['cstar'] for v in W]); bias0 = float(np.median(d0))
            lin = [m for m in tower.scale_head.modules() if isinstance(m, torch.nn.Linear)][-1]
            with torch.no_grad():
                lin.bias += bias0
            info.update(before_bias=float(np.mean(np.abs(d0))), after_bias=float(np.mean(np.abs(d0-bias0))))
        info['bias0'] = bias0; ema = {k: v.detach().float().clone() for k, v in tower.state_dict().items()}
    json.dump(dict(o, **info), open(f'{out}/config.json', 'w'), indent=1)
    names = [k for k, v in tower.state_dict().items() if v.is_floating_point()]; live = tower.state_dict(); E = [ema[k] for k in names]; P = [live[k] for k in names]
    batches = list(micro(rows, first, crops, o['bs'], o['accum']*o['steps'], o['seed'], o['web_share'], o['p_full'], lambda f: shape_of(V[f])))[k0*o['accum']:]
    end = min(o['steps'], o['limit']) if o['limit'] else o['steps']; keep = json.dumps({a: info.get(a) for a in ('bias0', 'before_bias', 'after_bias')})
    if k0 >= end:
        print(f'LIMIT {o["limit"]} steps already reached at step {k0}: no training (a timing run never goes on)', flush=True); return None
    it = iter(loader(make_dataset(V, reader, prep, augment, o['aug']), batches, o['workers'])); acc = []; t0 = time.time(); trainable = body+hp; bad = 0
    tq = dict(steps=0, train=0., wait=0.); t_from = k0+o['time_from']          # review B F5: the steady speed counts whole optimiser steps after t_from only

    def monitor(k):
        if not SV:
            return None
        cur = {a: v.detach().clone() for a, v in tower.state_dict().items()}; tower.load_state_dict(ema)
        e = predict(tower, SV, reader, prep, shape_of, dev, o['tokens'], workers=min(o['workers'], 4))-np.array([v['cstar'] for v in SV]); tower.load_state_dict(cur)
        q = site_mean(SV, e); print('MONITOR (C1 stop sites, truth; logged only)', k, {a: round(v, 4) for a, v in q.items()}, flush=True); return q
    with open(f'{out}/log.jsonl', 'a') as f:
        if k0 == 0:
            f.write(json.dumps(dict(step=0, **{a: info.get(a) for a in ('bias0', 'before_bias', 'after_bias')}, monitor=monitor(0)))+'\n'); f.flush()
        tower.train()
        for k in range(k0, end):
            ts, wait = time.time(), 0.; q = lr_factor(k, o)
            for gr, b in zip(opt.param_groups, base):
                gr['lr'] = b*q
            for _ in range(o['accum']):
                tn = time.time(); x, i = next(it); wait += time.time()-tn
                with torch.autocast('cuda', torch.float16, enabled=cuda):
                    p = tower(x.to(dev, non_blocking=True).float()/255, o['tokens'])
                if head == 'cat48':
                    loss = -(Y[i].to(dev)*torch.log_softmax(p.float(), -1)).sum(-1).mean(); d = (torch.softmax(p.float(), -1) @ torch.tensor(xc.bin_centres(), dtype=torch.float32, device=dev))-torch.tensor([V[q]['cstar'] for q in i.tolist()], device=dev)
                else:
                    d = p.float()[:, 0]-T[i].to(dev); w = .32+.68*torch.exp(-d.detach()**2/(2*.22**2)); loss = (w*d*d).mean()
                sc.scale(loss/o['accum']).backward(); acc.append(float(d.detach().abs().mean()))
            sc.unscale_(opt); gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.)); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True)
            bad = 0 if math.isfinite(gn) else bad+1          # fp16 overflow skips a step now and then; many in a row is a failure (RULES §10)
            if bad > (50 if cuda else 0):
                raise FloatingPointError(f'gradient norm not finite for {bad} steps in a row at step {k+1}')
            with torch.no_grad():
                dk = min(o['ema'], (1+k)/(10+k)); torch._foreach_mul_(E, dk); torch._foreach_add_(E, P, alpha=1-dk)
                for a, v in live.items():
                    if not v.is_floating_point():
                        ema[a].copy_(v)
            if k >= t_from:
                tq['steps'] += 1; tq['train'] += time.time()-ts; tq['wait'] += wait
            if (k+1) % 20 == 0 or k+1 == o['steps'] or k+1 == o['limit']:
                r = dict(step=k+1, train=float(np.mean(acc)), gn=gn, lr=opt.param_groups[0]['lr'], img_s=(k+1-k0)*o['accum']*o['bs']/(time.time()-t0),
                         img_s_steady=tq['steps']*o['accum']*o['bs']/tq['train'] if tq['steps'] else None, steady_steps=tq['steps'], wait_frac=tq['wait']/tq['train'] if tq['steps'] else None,
                         mem_gb=torch.cuda.max_memory_allocated()/1e9 if cuda else None); f.write(json.dumps(r)+'\n'); f.flush(); acc = []; print({a: (float('%.4g' % v) if isinstance(v, float) else v) for a, v in r.items()}, flush=True)
            if (k+1) % o['save_every'] == 0 or k+1 == o['limit']:
                tmp = f'{sp}.tmp'; torch.save(dict(step=k+1, model=tower.state_dict(), ema=ema, opt=opt.state_dict(), scaler=sc.state_dict(), cfg=cfg, bias0=bias0, info=keep), tmp); os.replace(tmp, sp)
            if (k+1) % o['monitor_every'] == 0 and k+1 < o['steps']:
                f.write(json.dumps(dict(step=k+1, monitor=monitor(k+1)))+'\n'); f.flush()
            if k+1 == o['limit']:
                print(f'LIMIT {o["limit"]} steps reached (timing only)', flush=True); return None
        mon = monitor(o['steps']); f.write(json.dumps(dict(step=o['steps'], monitor=mon))+'\n'); f.flush()
    fin = dict(ema={a: v.detach().float().cpu() for a, v in ema.items()}, model={a: (v.half() if v.is_floating_point() else v).cpu() for a, v in tower.state_dict().items()},
               step=o['steps'], head=head, bias0=bias0, cfg=cfg, **{a: v for a, v in info.items() if isinstance(v, (int, float, str)) and a not in ('head', 'bias0')})
    tmp = f'{out}/final.pt.tmp'; torch.save(fin, tmp); os.replace(tmp, f'{out}/final.pt')
    done = dict(info, step=o['steps'], monitor_final=mon, seconds=round(time.time()-t0, 1), cfg=cfg); xc.write_atomic(f'{out}/DONE.json', json.dumps(done, indent=1)); print('DONE', json.dumps(done), flush=True)
    return done


def excluded(rows, manifest):
    """Rows that the dev tier forbids (prep_dev.py manifest: exclude_from_training.families, and .sites {part: [scene]} for C1 photos)."""
    X = json.load(open(os.path.expandvars(manifest))).get('exclude_from_training') or {}; fam = set(X.get('families') or []); sites = {(p, s) for p, v in (X.get('sites') or {}).items() for s in v}
    return [r['key'] for r in rows if r['family'] in fam or r.get('part') in fam or (r['src'] == 'c1' and (r.get('part'), r['place'].split('/', 1)[-1]) in sites)]


def site_keys_check(manifest, root):
    """Review B F6: the manifest's C1 sites must use the keys of $NG/x38a/c1_photos.jsonl (part, place); otherwise excluded() passes trivially.
    Every C1 gate/stop site of the five families must be listed. -> None, or what is wrong"""
    X = json.load(open(manifest)).get('exclude_from_training') or {}; M = {(p, s) for p, v in (X.get('sites') or {}).items() for s in v}
    H = {(r['part'], r['place']) for r in xc.read_jsonl(f'{root}/x38a/c1_photos.jsonl') if r.get('x38a_role') in ('gate', 'stop')}
    if not M or not H:
        return f'{len(M)} manifest sites, {len(H)} C1 gate/stop sites in c1_photos.jsonl'
    miss = sorted(H-M); return f'{len(miss)} of {len(H)} C1 gate/stop sites are not in the manifest\'s exclude_from_training.sites, e.g. {miss[:3]}' if miss else None


def check_targets(path):
    """Review B F4: targets.jsonl only from a complete merge (summary.json beside it says complete and holds this file's sha256). -> sha256, or STOP (exit 2)"""
    sp = os.path.join(os.path.dirname(os.path.abspath(path)), 'summary.json'); S = json.load(open(sp)) if os.path.exists(sp) else {}; h = xc.file_sha256(path)
    if S.get('complete') is not True or S.get('targets_sha256') != h:
        xc.stop(f'{path}: not the output of a complete merge ({sp}: complete {S.get("complete")}, sha256 {"matches" if S.get("targets_sha256") == h else "differs or missing"})')
    return h


def main(argc: int, *argv: str) -> int:
    import argparse
    p = argparse.ArgumentParser(prog='train_tower.py'); p.add_argument('--targets', required=True); p.add_argument('--root', required=True); p.add_argument('--arm', required=True, choices=sorted(xc.ARMS))
    p.add_argument('--out', required=True); p.add_argument('--state-dir'); p.add_argument('--device', default='auto'); p.add_argument('--exclude', required=True, help='the frozen prep_dev.py manifest (frozen.json): its exclusion lists are checked')
    p.add_argument('kv', nargs='*'); a = p.parse_args(list(argv[1:]))
    o = dict(DEFAULTS); o.update({k: type(o[k])(float(v)) for k, v in (x.split('=') for x in a.kv)}); dev = xc.pick_device(a.device)
    man = xc.pinned_manifest(a.exclude); th = check_targets(a.targets); R = xc.read_jsonl(a.targets); rows = xc.arm_rows(R, a.arm); stop = [dict(r, t=r['ln_s_B']+r['gt']['c'], cstar=r['gt']['c'], views=None) for r in R if r.get('role') == 'stop' and xc.usable(r, 'gt')]
    if not rows:
        print(f'STOP: arm {a.arm} has no training rows', flush=True); return 2
    why = site_keys_check(man, a.root)
    if why:
        print(f'STOP: {why}', flush=True); return 2
    bad = excluded(rows, man)
    if bad:
        print(f'STOP: {len(bad)} training photos belong to families or sites the dev tier excludes, e.g. {bad[:3]}', flush=True); return 2
    import torch
    import models
    digest, code = xc.code_identity(); prep, augment, shape_of = c1_prep(); reader = ShardReader(a.root, [r['shard'] for r in rows+stop]); tower = build_tower(xc.TOWER_NAME, dev, o['ckpt'], xc.ARMS[a.arm]['head'])
    tw = {os.path.basename(q): models.sha256(q) for q in models.weights(xc.TOWER_NAME)}
    meta = dict(arm=a.arm, targets=os.path.abspath(a.targets), targets_sha256=th, k_own=xc.k_own(rows, o['web_share']), stop_rows=len(stop), tower=xc.TOWER_NAME,
                tower_weights=tw, tower_weights_digest=xc.hashlib.sha256(json.dumps(tw, sort_keys=True).encode()).hexdigest()[:16], code_digest=digest, code=code, device=dev,
                gpu=torch.cuda.get_device_name() if xc.is_cuda(dev) else dev, torch=torch.__version__, slurm=os.environ.get('SLURM_JOB_ID'))
    print(f'X38a arm {a.arm} seed {o["seed"]}: {len(rows)} photos, {len({r["place"] for r in rows})} places, k_own {meta["k_own"]:.4f}, {len(stop)} stop photos; {o}', flush=True)
    fit(o, rows, stop, a.out, tower, reader, prep, augment, shape_of, dev, a.state_dir, meta); return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
