"""Block D control: a separate copy of MoGe-2's encoder + scale head, trained on real metric data; geometry stays frozen MoGe-2.
The branch predicts ln S; the target is ln S_frozen - e (e = frozen no-K log error of that view), so frozen geometry times exp(pred) is metric.

usage: python train_scale.py <targets dir[,dir]> <out dir> key=value...   seed=0 steps=6000 bs=8 lr=1e-5 head_lr=1e-4 tokens=1200 overfit=0 accum=1
Evaluation: python train_scale.py eval <ckpt or 'none'> <panel dir> <moge2 U results jsonl> <out jsonl>  -> new e per image."""
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

import models


class Branch(torch.nn.Module):
    def __init__(self, m, ckpt=False):
        super().__init__(); self.encoder, self.scale_head = m.encoder, m.scale_head
        if ckpt:
            self.encoder.enable_gradient_checkpointing()

    def forward(self, x, tokens):
        a = x.shape[-1]/x.shape[-2]; h, w = round((tokens/a)**.5), round((tokens*a)**.5)
        return self.scale_head(self.encoder(x, h, w, return_class_token=True)[1].float())[:, 0]


class Set(torch.utils.data.Dataset):
    """Images are grouped into aspect buckets by resizing to one of 5 shapes with about the same area (distortion under 13%)."""
    SH = [(616, 392), (560, 434), (490, 490), (434, 560), (392, 616)]

    def __init__(self, dirs):
        self.r = [dict(r, p=f"{d}/{r['img']}") for d in dirs for r in map(json.loads, open(f'{d}/index.jsonl')) if r['al'] < .25 and abs(r['e']) < 1]

    def __len__(self):
        return len(self.r)

    def __getitem__(self, a):
        i, aug = a; r = self.r[i]; im = cv2.imread(r['p'])[..., ::-1]; h, w = im.shape[:2]; H, W = self.SH[r['b']]; im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)/255
        if aug is not None:
            g = np.random.default_rng(aug); im = im[:, ::-1] if g.random() < .5 else im; im = np.clip(im, 1e-4, 1)**np.exp(g.uniform(-.25, .25))*g.uniform(.85, 1.15)*g.uniform(.95, 1.05, 3); m = im.mean(); im = np.clip((im-m)*g.uniform(.8, 1.2)+m, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(im, np.float32)).permute(2, 0, 1), r['t'] if 't' in r else np.nan, i


def batches(rows, bs, steps, seed):
    """family uniform -> scene uniform -> view uniform; every batch shares one aspect bucket."""
    g = np.random.default_rng(seed); T = {}
    for i, r in enumerate(rows):
        T.setdefault(r['b'], {}).setdefault(r['family'], {}).setdefault(r['scene'], []).append(i)
    p = np.array([sum(len(s) for f in T[b].values() for s in f.values()) for b in T], float); p /= p.sum(); B = list(T)
    for _ in range(steps):
        b = T[B[g.choice(len(B), p=p)]]; o = []
        for _ in range(bs):
            f = b[list(b)[g.integers(len(b))]]; s = f[list(f)[g.integers(len(f))]]; o.append((s[g.integers(len(s))], int(g.integers(2**31))))
        yield o


def evaluate(ck, panel, res, out):
    m = models.load('moge2').m; b = Branch(m); old = {}; rows = [json.loads(x) for x in open(f'{panel}/index.jsonl')]; e = {r['id']: r for r in map(json.loads, open(res)) if r['reg'] == 'U' and 'e_med' in r}
    def run():
        o = {}
        for r in rows:
            im = np.load(f"{panel}/{r['npz']}")['rgb']; x = torch.from_numpy(im).cuda().permute(2, 0, 1)[None].float()/255
            with torch.inference_mode(), torch.autocast('cuda', torch.float16):
                o[r['id']] = float(b(x, 1200))          # same token count as training: the learned quantity is new - old at 1,200 tokens
        return o
    old = run()
    if ck != 'none':
        b.load_state_dict({k: v.float() for k, v in torch.load(ck, map_location='cuda', weights_only=True).items()})
    new = run() if ck != 'none' else old
    with open(out, 'w') as f:
        for r in rows:
            if r['id'] in e:
                f.write(json.dumps(dict(id=r['id'], family=r['family'], scene=r['scene'], e_old=e[r['id']]['e_med'], e_new=e[r['id']]['e_med']+new[r['id']]-old[r['id']]))+'\n')
    v = [json.loads(x) for x in open(out)]; print(panel, len(v), 'abs e old %.4f new %.4f' % (np.mean([abs(q['e_old']) for q in v]), np.mean([abs(q['e_new']) for q in v])), flush=True)


def main(argc, *argv):
    if argv[1] == 'eval':
        evaluate(*argv[2:6]); return 0
    dirs, out = argv[1].split(','), argv[2]; o = dict(seed=0, steps=6000, bs=8, lr=1e-5, head_lr=1e-4, tokens=1200, overfit=0, wd=.01); o.update({k: type(o[k])(float(v)) for k, v in (x.split('=') for x in argv[3:])})
    os.makedirs(out, exist_ok=True); torch.manual_seed(o['seed']); D = Set(dirs); sh = np.log([w/h for h, w in Set.SH])
    m = models.load('moge2').m; b = Branch(m, True)
    for r in D.r:
        h, w = cv2.imread(r['p'], cv2.IMREAD_REDUCED_COLOR_8).shape[:2]; r['b'] = int(np.abs(sh-math.log(w/h)).argmin())
    # ln S of the frozen branch at the training input size, so the target is consistent with what the branch sees
    b.eval(); t0 = time.time(); order = sorted(range(len(D)), key=lambda i: D.r[i]['b']); cache = f'{out}/../frozen_{len(D)}_{o["tokens"]}.npy'
    if os.path.exists(cache):
        s = np.load(cache)
    else:
        s = np.zeros(len(D)); groups = [[(i, None) for i in order[k:k+16] if D.r[i]['b'] == q] for k in range(0, len(order), 16) for q in range(5)]
        for x, _, i in torch.utils.data.DataLoader(D, batch_sampler=[g for g in groups if g], num_workers=6):
            with torch.no_grad(), torch.autocast('cuda', torch.float16):
                s[i.numpy()] = b(x.cuda(), o['tokens']).cpu().numpy()
        np.save(cache, s)
    for r, v in zip(D.r, s):
        r['t'] = float(v)-r['e']
    print('views', len(D), 'scenes', len({r['scene'] for r in D.r}), 'frozen abs e on train %.4f' % np.mean([abs(r['e']) for r in D.r]), 'prep', round(time.time()-t0), 's', o, flush=True)
    if o['overfit']:
        D.r = D.r[:o['overfit']]
    b.train(); P = [dict(params=list(b.encoder.backbone.parameters()), lr=o['lr']), dict(params=list(b.scale_head.parameters()), lr=o['head_lr'])]; opt = torch.optim.AdamW(P, weight_decay=o['wd']); base = [g['lr'] for g in opt.param_groups]
    L = torch.utils.data.DataLoader(D, batch_sampler=list(batches(D.r, o['bs'], o['steps'], o['seed'])), num_workers=6); t0 = time.time(); acc = []; sc = torch.amp.GradScaler('cuda')
    with open(f'{out}/log.jsonl', 'w') as f:
        for k, (x, t, _) in enumerate(L):
            q = min(1, (k+1)/300)*(.5+.5*math.cos(math.pi*k/o['steps']))
            for g, l in zip(opt.param_groups, base):
                g['lr'] = l*q
            with torch.autocast('cuda', torch.float16):
                p = b(x.cuda(non_blocking=True), o['tokens'])
            d = p.float()-t.cuda().float(); loss = torch.nn.functional.smooth_l1_loss(d, torch.zeros_like(d), beta=.05); sc.scale(loss).backward(); sc.unscale_(opt); gn = torch.nn.utils.clip_grad_norm_(b.parameters(), 1.); sc.step(opt); sc.update(); opt.zero_grad(set_to_none=True); acc.append(float(d.abs().mean()))
            if (k+1) % 100 == 0:
                f.write(json.dumps(dict(step=k+1, abs_err=float(np.mean(acc)), gn=float(gn), it_s=(k+1)/(time.time()-t0), mem=torch.cuda.max_memory_allocated()/1e9))+'\n'); f.flush(); print(k+1, 'abs err %.4f' % np.mean(acc), '%.2f it/s' % ((k+1)/(time.time()-t0)), '%.1f GB' % (torch.cuda.max_memory_allocated()/1e9), flush=True); acc = []
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in b.state_dict().items()}, f'{out}/branch.pt'); json.dump(o, open(f'{out}/config.json', 'w')); print('SAVED', out)
    return 0


if __name__ == '__main__':
    argv = sys.argv
    exit(main(len(argv), *argv))
