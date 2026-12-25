"""X34 recipe diagnostic (post hoc, exploratory; approved by the lead on 2026-12-25 after X34's result): why did DISTILL_RECIPE 2c20b04 make
W-F worse (AbsRel_K 0.088 -> 0.118)? No held-out photo is read.
- Step 0: the recipe's loss for full and for W-F on the first 20 calibration photos, with the network in fp32 and under bf16 autocast, over
  (i) the teacher-valid pixels the recipe trains on and (ii) only the pixels with LiDAR truth (where AbsRel is scored; their mask only).
- 50 recipe steps from W-F (the first 50 of the shared order, warm-up of the 1300-step schedule) in three variants:
  A all block parameters, bf16 (the recipe); B all block parameters, fp32; C only the four weight matrices per block, bf16.
  After each: the same probe in fp32, and the relative change ||p - p0|| / ||p0|| per parameter group.
W-F is rebuilt exactly from X34's run: plan.json (kept heads and units) and saliency.npz (the compensation means).
usage (cluster): python diag_recipe.py <sample.json> <X34 main1 dir> <out dir>
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x32_copy as X  # noqa: E402
import x34 as Z  # noqa: E402

N_PROBE, N_STEPS = 20, 50
GROUPS = ('attn.qkv.weight', 'attn.proj.weight', 'mlp.fc1.weight', 'mlp.fc2.weight', 'bias', 'norm', 'ls')


def group_of(name):
    """Parameter group of a block parameter name (e.g. 'attn.qkv.weight', 'norm1.bias', 'ls1.gamma', 'mlp.fc2.bias')."""
    if name in GROUPS[:4]:
        return name
    if name.startswith('norm'):
        return 'norm'
    if name.startswith('ls'):
        return 'ls'
    return 'bias'


def main(argc: int, *argv: str) -> int:
    sample, mdir, outdir = argv[1], argv[2], argv[3]
    os.makedirs(outdir, exist_ok=True); t0 = time.time()
    log = open(os.path.join(outdir, 'diag.out.txt'), 'a'); say = lambda *a: X.say(log, *a)
    dev = 'cuda'; torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    vo = X.setup_paths(); S = json.load(open(sample)); assert X.sha(sample) == X.SAMPLE_SHA
    m = X.load_model(vo, dev); bb = m.encoder.backbone; blocks = list(bb.blocks); C, H, hd, n = Z.dims(blocks[0])
    plan = json.load(open(os.path.join(mdir, 'plan.json')))['plan']['W-F']; sal = np.load(os.path.join(mdir, 'saliency.npz'))
    mu_p, mu_f = torch.from_numpy(sal['mu_proj']), torch.from_numpy(sal['mu_fc2'])
    cal = X.load_photos(vo, S['calibration'][:N_PROBE])
    items = Z.kd_items(vo, set(S['calibration_places'])); assert len(items) == Z.KD_POOL
    order = Z.train_order(len(items), Z.KD_STEPS)[:N_STEPS]; need = sorted({i for i, _ in order})
    pool = dict(zip(need, X.load_photos(vo, [items[i] for i in need])))
    for ph in pool.values():
        del ph['depth'], ph['valid']
    say(f'diag start; W-F from {mdir}; probe {len(cal)} calibration photos; {len(need)} pool photos for {N_STEPS} steps; {time.time()-t0:.0f}s')
    st = Z.block_state(blocks)

    def kdepth(ph, bf16, fl=0):
        img = ph['image'].flip(-1) if fl else ph['image']
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
            out = m.forward(img[None].to(dev), num_tokens=X.TOKENS)
        return X.k_depth(m, out, ph, dev, implicit=torch.is_grad_enabled())[0], out

    with torch.no_grad():
        teach = []
        for ph in cal:
            d, out = kdepth(ph, False); val = (out['mask'][0].float() > 0.5) & torch.isfinite(d) & (d > 0)
            gt = torch.from_numpy(ph['valid']).to(dev) & torch.from_numpy(np.isfinite(ph['depth']) & (ph['depth'] > 0)).to(dev)
            teach.append((torch.log(torch.where(val, d, torch.ones_like(d))), val, gt))
        tpool = {}
        for i, fl in set(order):
            d, out = kdepth(pool[i], False, fl); val = (out['mask'][0].float() > 0.5) & torch.isfinite(d) & (d > 0)
            tpool[i, fl] = (torch.log(torch.where(val, d, torch.ones_like(d))), val)

    def probe(bf16):
        a, g = [], []
        with torch.no_grad():
            for ph, (tl, val, gt) in zip(cal, teach):
                d, _ = kdepth(ph, bf16); v = val & torch.isfinite(d) & (d > 0); e = (torch.log(d.clamp_min(1e-12))-tl)**2
                a.append(float(e[v].mean())); g.append(float(e[v & gt].mean()))
        return dict(teacher_valid=float(np.mean(a)), lidar_pixels=float(np.mean(g)))

    def apply_wf():
        masks = []
        for b in range(len(blocks)):
            Z.prune_block(blocks[b], plan['keep_h'][b], plan['keep_u'][b], mu_p[b], mu_f[b]); masks += Z.prune_masks(blocks[b], plan['keep_h'][b], plan['keep_u'][b])
        return masks

    R = dict(full_fp32=probe(False), full_bf16=probe(True)); masks = apply_wf()
    R.update(WF_fp32=probe(False), WF_bf16=probe(True)); Z.restore_blocks(blocks, st)
    say('step 0 (recipe loss, mean over 20 calibration photos; teacher = full in fp32): ' + json.dumps(R))
    named = [(f'{b}.{k}', p) for b, blk in enumerate(blocks) for k, p in blk.named_parameters()]
    for var, bf16, which in (('A_all_bf16', True, 'all'), ('B_all_fp32', False, 'all'), ('C_matrices_bf16', True, 'matrices')):
        masks = apply_wf(); p0 = {k: p.detach().clone() for k, p in named}
        params = [p for k, p in named if which == 'all' or group_of(k.split('.', 1)[1]) in GROUPS[:4]]
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.AdamW(params, lr=Z.KD_LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0); losses = []; ts = time.time()
        for t, (i, fl) in enumerate(order):
            for gr in opt.param_groups:
                gr['lr'] = Z.KD_LR*Z.lr_factor(t, Z.KD_STEPS)
            d, _ = kdepth(pool[i], bf16, fl); tl, val = tpool[i, fl]; v = val & torch.isfinite(d) & (d > 0)
            loss = ((torch.log(d[v])-tl[v])**2).mean(); opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, Z.CLIP); opt.step()
            with torch.no_grad():
                for p, mk in masks:
                    p.mul_(mk)
            losses.append(float(loss))
        for p in params:
            p.requires_grad_(False); p.grad = None
        rel = {}
        for k, p in named:
            g = group_of(k.split('.', 1)[1]); a = rel.setdefault(g, [0.0, 0.0])
            a[0] += float(((p.detach()-p0[k])**2).sum()); a[1] += float((p0[k]**2).sum())
        R[var] = dict(train_loss_first10=float(np.mean(losses[:10])), train_loss_last10=float(np.mean(losses[-10:])), train_losses=losses,
                      probe_fp32_after=probe(False), rel_change={g: (a[0]/max(a[1], 1e-30))**0.5 for g, a in rel.items()}, sec=time.time()-ts)
        Z.restore_blocks(blocks, st); opt = None; torch.cuda.empty_cache()
        say(f'{var}: ' + json.dumps({k: v for k, v in R[var].items() if k != 'train_losses'}))
    json.dump(R, open(os.path.join(outdir, 'diag.json'), 'w'), indent=1)
    say(f'diag end {time.time()-t0:.0f}s')
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
