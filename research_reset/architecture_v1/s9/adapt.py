"""Bounded, paired fine-tuning control on the original ViT-L point decoder."""

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import os
import resource
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from depthModelMax.v4.evaluation import feed_image
from research_reset.evaluation.metrics import to_gt_grid
from research_reset.models import moge_adapter as ma
from . import data, experiment as ev


def schedule(samples, seed, steps):
    """One group-balanced stream per held family; its order is shared by both arms."""
    rng = np.random.default_rng(seed)
    weights = ev.train_weights(samples)
    return [samples[i] for i in rng.choice(len(samples),steps,replace=False,p=weights/weights.sum())]


def encode_once(model, row, destination, device):
    path = destination/f"{row['id']}.pt"
    if not path.exists():
        with np.load(data.COHORT/row['domain']/f"{row['index']:03d}.npz",allow_pickle=False) as sample:
            rgb = sample['rgb']
        if hashlib.sha256(rgb.tobytes()).hexdigest()!=row['rgb_sha256']:
            raise ValueError(f"Input identity mismatch: {row['id']}")
        image,_ = feed_image(rgb,'common',None,torch.device('cpu'),short=192)
        with torch.no_grad():
            feat = ma.encode(model,image[None].to(device),600)
        # Compact independent of the projected feature cache. Fixed-size output
        # raster limits decoder memory on the wide KITTI frames.
        scale = 384/max(feat['image_hw'])
        feat['image_hw'] = tuple(round(s*scale) for s in feat['image_hw'])
        entry = {k:(v.cpu().half() if k=='features' else v.cpu()) if torch.is_tensor(v) else v
                 for k,v in feat.items()}
        torch.save(entry,path.with_suffix('.part'))
        path.with_suffix('.part').replace(path)
    return path


def decode(model, path, device):
    entry = torch.load(path,map_location='cpu',weights_only=True)
    feat = {k:v.float().to(device) if torch.is_tensor(v) else v for k,v in entry.items()}
    o = ma.decode(model,feat)
    return ma.recover_depth(o['points'],o['mask'],o['log_scale'])


def sample_positions(picks, shape, device):
    y,x = np.divmod(picks,shape[1])
    xy = np.stack((2*(x+.5)/shape[1]-1,2*(y+.5)/shape[0]-1),axis=-1)
    return torch.tensor(xy,dtype=torch.float32,device=device)[None,None],xy


def gather(pred,grid):
    h,w = pred.shape[-2:]
    limit = grid.new_tensor([1-1/w,1-1/h])
    grid = torch.minimum(torch.maximum(grid,-limit),limit)
    return F.grid_sample(pred[:,None].float(),grid,align_corners=False).reshape(-1)


def update_loss(pred, sample, rng, pairs):
    good_picks = np.flatnonzero(sample.valid)
    selected = rng.choice(good_picks,min(2048,len(good_picks)),replace=False)
    grid,xy = sample_positions(sample.pick[selected],sample.hw,torch.device('cpu'))
    # The gather stays differentiable through this copy; PyTorch 2.8 does not
    # implement grid_sampler_2d_backward on MPS.
    p = gather(pred['depth'].cpu(),grid)
    good = gather(pred['valid'].float().cpu(),grid)>.999
    y = torch.tensor(np.log(sample.gt[selected]),dtype=torch.float32)
    err = p.clamp_min(.001).log()-y
    n = int(good.sum())
    if n<64:
        raise ArithmeticError(f'Insufficient training support: {sample.id}')
    # A standard scale-invariant dense relative depth loss; scale head frozen.
    centered = err[good]-err[good].mean()
    loss = F.huber_loss(centered,torch.zeros_like(centered),delta=.06)
    # Prepare exactly the same sampled pairs in the two arms.
    i,j = rng.integers(0,len(selected),size=(2,1024))
    far = (np.sum((xy[i]-xy[j])**2,axis=-1)>1.) & (i!=j)
    if pairs:
        i,j = (torch.from_numpy(k[far]) for k in (i,j))
        mask = good[i]&good[j]
        if int(mask.sum())<10:
            raise ArithmeticError(f'Insufficient long-range pairs: {sample.id}')
        d = (err[i]-err[j])[mask]
        loss = .5*loss + .5*F.huber_loss(d,torch.zeros_like(d),delta=.06)
    return loss


def prediction(model,path,sample,device):
    with torch.no_grad():
        rec = decode(model,path,device)
        res,val = to_gt_grid(rec['depth'][0].cpu(),rec['valid'][0].cpu(),sample.hw)
    p = res.numpy().ravel()[sample.pick].astype(np.float64)
    valid = val.numpy().ravel()[sample.pick]
    d = torch.where(rec['valid'],rec['depth'],0).cpu().numpy()[0]
    m = cv2.resize(d,sample.maps['gt'].shape[::-1])
    return p,valid,m


def read_budget(device):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    driver = torch.mps.driver_allocated_memory() if device.type=='mps' else 0
    if rss>9_000_000_000 or driver>18_000_000_000:
        raise MemoryError(f'Adaptation ceiling rss={rss} mps={driver}')
    return rss,driver


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=24)
    parser.add_argument('--seed',type=int,default=941)
    args = parser.parse_args(argv[1:])
    if not 1<=args.steps<=48:
        raise ValueError('Bounded screen supports at most 48 steps per arm')
    os.environ.update(HF_HUB_OFFLINE='1',HF_HOME=str(data.SCRATCH/'hf'),TORCH_HOME=str(data.SCRATCH/'torch'))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    rows,_ = data.cohort()
    samples = ev.read_samples(rows)
    directory = data.SCRATCH/'adapt'
    directory.mkdir(parents=True,exist_ok=True)
    results = data.HERE/'results'
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    model,info = ma.load_moge2('moge2_vitl',str(device),verify=True)
    if info['sha256']!=data.SHA:
        raise ValueError('Unexpected adaptation checkpoint')
    model.requires_grad_(False)
    model.neck.requires_grad_(True)
    model.points_head.requires_grad_(True)
    trainable = {k:v for k,v in model.named_parameters() if v.requires_grad}
    init = {k:v.detach().cpu().clone() for k,v in trainable.items()}
    runs = []
    endpoints = []
    started = time.monotonic()
    for family in ('diode','nyu'):
        train = schedule([s for s in samples if s.family!=family],args.seed,args.steps)
        ordered_test = sorted([s for s in samples if s.family==family],key=lambda s:data.hash_order(s.id))
        unique = {}
        for s in ordered_test:
            unique.setdefault((s.domain,s.scene),s)
        test = list(unique.values())
        ids = [s.id for s in train+test]
        paths = {sid:encode_once(model,rows[sid],directory,device) for sid in ids}
        predictions = defaultdict(dict)
        for s in test:
            predictions[s.id]['adapt_base'] = prediction(model,paths[s.id],s,device)
        for arm in ('adapt_direct','adapt_pairs'):
            opt = torch.optim.AdamW(trainable.values(),lr=8e-6)
            rng = np.random.default_rng(args.seed)
            with torch.no_grad():
                for key,p in trainable.items():
                    p.copy_(init[key])
            for step,s in enumerate(train,1):
                opt.zero_grad(set_to_none=True)
                out = decode(model,paths[s.id],device)
                loss = update_loss(out,s,rng,arm=='adapt_pairs')
                if not torch.isfinite(loss):
                    raise ArithmeticError(f'{family}/{arm}/{step}: nonfinite loss')
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(trainable.values(),1.,error_if_nonfinite=True)
                opt.step()
                rss,driver = read_budget(device)
                record = dict(fold=family,arm=arm,step=step,sample=s.id,loss=float(loss.detach()),
                              gradient=float(grad),rss=rss,driver=driver)
                runs.append(record)
                print(json.dumps(record),flush=True)
                if time.monotonic()-started>360:
                    raise TimeoutError('Adaptation time ceiling')
            path = directory/f'{family}_{arm}_{args.seed}.pt'
            torch.save({k:v.detach().cpu() for k,v in trainable.items()},path)
            for s in test:
                predictions[s.id][arm] = prediction(model,paths[s.id],s,device)
            if device.type=='mps':
                torch.mps.empty_cache()
        with torch.no_grad():
            for key,p in trainable.items():
                p.copy_(init[key])
        for s in test:
            valid = s.valid.copy()
            for _,mask,_ in predictions[s.id].values():
                valid &= mask
            labels = np.logical_and.reduce([m>0 for _,_,m in predictions[s.id].values()])
            scored = replace(s,valid=valid,maps={'gt':np.where(labels,s.maps['gt'],0)})
            for arm,(p,mask,m) in predictions[s.id].items():
                endpoints.append(ev.score(scored,arm,p,m,'adapt',args.seed,support=float(mask.mean())))
    results.mkdir(parents=True,exist_ok=True)
    ev.csv_rows(results/'adapt_per_image.csv',endpoints)
    ev.csv_rows(results/'adapt_steps.csv',runs)
    data.save_json(results/'adapt.json',ev.summary(endpoints,('adapt_base','adapt_direct')))
    print(json.dumps({'arm_params':sum(p.numel() for p in trainable.values()),'device':str(device),
                      'seed':args.seed,'seconds':time.monotonic()-started,
                      'steps':len(runs),'checkpoint':info['sha256']}),flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv),*argv))
