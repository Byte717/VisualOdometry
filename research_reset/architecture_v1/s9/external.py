"""Infer and score frozen models on the fixed S9 external diagnostic."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
import time

import cv2
import numpy as np
import requests
from scipy.optimize import isotonic_regression
import torch

from research_reset.data.remote_zip import Budget
from research_reset.evaluation.metrics import to_gt_grid, weighted_median
from . import data, experiment as ev, fresh, screen


PRO_REV = '9e65e4dbe9568d23c546fcec53302b10445e109e'
PRO_SHA = '3eb35ca68168ad3d14cb150f8947a4edf85589941661fdb2686259c80685c0ce'
B_SHA = '16b8110e86d5dc5a'
SOURCE = data.SCRATCH/'pro_source'
PRED = data.SCRATCH/'external_outputs'


def stage_pro():
    names = ('__init__.py','depth_pro.py','utils.py','network/__init__.py','network/decoder.py',
             'network/encoder.py','network/fov.py','network/vit.py','network/vit_factory.py')
    SOURCE.mkdir(parents=True,exist_ok=True)
    manifest = []
    budget = Budget(SOURCE/'transfer.json',1_500_000)
    with requests.Session() as session:
        for name in names:
            url = f'https://raw.githubusercontent.com/apple/ml-depth-pro/{PRO_REV}/src/depth_pro/{name}'
            path = SOURCE/'depth_pro'/name
            if not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(fresh.fetch(session,url,budget,50_000))
            manifest.append({'path':name,'sha256':sha256(path.read_bytes()).hexdigest(),'url':url})
    data.save_json(SOURCE/'manifest.json',manifest)


def scenes():
    expected = {f'middlebury_{s}' for s in fresh.INDOOR_SCENES} | {f'boreas_{s}' for s in fresh.ROUTES}
    out = {}
    for sid in sorted(expected):
        path = fresh.FRESH/f'{sid}.json'
        if not path.exists():
            raise FileNotFoundError(f'Planned external frame missing: {sid}')
        meta = json.loads(path.read_text())
        if meta['id'] != sid or meta.get('label_units') != 'metres_planar':
            raise ValueError(f'Unvalidated external input: {sid}')
        out[sid] = meta
    return out


def load_frame(row):
    with np.load(fresh.FRESH/f"{row['id']}.npz",allow_pickle=False) as f:
        rgb,gt,camera = (f[k] for k in ('rgb','gt','camera'))
    if sha256(rgb.tobytes()).hexdigest() != row['rgb_sha256'] or sha256(gt.tobytes()).hexdigest() != row['z_sha256']:
        raise ValueError(f'Data digest mismatch {row["id"]}')
    return rgb,gt,camera


def infer(arm):
    from depthModelMax.v4.evaluation import feed_image
    from research_reset.models import moge_adapter as ma
    os.environ.update(HF_HUB_OFFLINE='1',HF_HOME=str(data.SCRATCH/'hf'),TORCH_HOME=str(data.SCRATCH/'torch'))
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    PRED.mkdir(parents=True,exist_ok=True)
    if arm == 'depthpro':
        sys.path[:0] = [str(SOURCE),str(data.SCRATCH/'pro_lib')]
        import depth_pro
        from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
        path = data.RESEARCH/'.scratch'/'research_reset_s6'/'weights'/'pro'
        digest = ma.sha256_file(path)
        if digest != PRO_SHA:
            raise ValueError(f'Unexpected Depth Pro weights: {digest}')
        model,transform = depth_pro.create_model_and_transforms(
            config=replace(DEFAULT_MONODEPTH_CONFIG_DICT,checkpoint_uri=None),device=device)
        blob = torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(blob,strict=True)
        del blob
    else:
        archive_name = 'moge2_vitb' if arm == 'vitb' else 'moge2_vitl'
        model,info = ma.load_moge2(archive_name,str(device),verify=True)
        digest = info['sha256']
        if not digest.startswith(B_SHA if arm=='vitb' else data.SHA):
            raise ValueError(f'Unexpected MoGe weights: {digest}')
    model.eval()
    start = time.monotonic()
    for sid,row in scenes().items():
        path = PRED/f'{sid}_{arm}.npz'
        if path.exists():
            continue
        rgb,g,camera = load_frame(row)
        image,k = feed_image(rgb,'common',tuple(camera),torch.device('cpu'),short=384)
        h,w = image.shape[-2:]
        values = {}
        with torch.inference_mode():
            if arm == 'depthpro':
                # Official native-resolution architecture; common-input resize
                # precedes the official transform's own internal resize.
                view = (image.permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8)
                out = model.infer(transform(view))
                p = out['depth'].float().cpu()
                values['U'] = p.numpy()
                values['K'] = (p*float(k[0])/float(out['focallength_px'])).numpy()
            else:
                for n in ((1800,3600) if arm=='vitl' else (1800,)):
                    encoded = ma.encode(model,image[None].to(device),n)
                    encoded['image_hw'] = (h,w)
                    out = ma.decode(model,encoded)
                    for regime,fov in [('U',None),('K',ma.fov_x_from_K(k,w))]:
                        result = ma.recover_depth(out['points'],out['mask'],out['log_scale'],fov_x=fov)
                        p = torch.where(result['valid'],result['depth'],0.)[0].cpu()
                        values[f'{regime}{n}'] = p.numpy()
        for key,p in values.items():
            if not np.all(np.isfinite(p)) or not np.any(p > 0):
                raise ArithmeticError(f'Invalid prediction for {sid}, {arm}, {key}')
        with path.with_suffix('.part').open('wb') as f:
            np.savez_compressed(f,**values, digest=digest, image_sha=row['rgb_sha256'])
        path.with_suffix('.part').replace(path)
        driver = torch.mps.driver_allocated_memory() if device.type=='mps' else 0
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(dict(id=sid,arm=arm,shape=[h,w],secs=time.monotonic()-start,
                              rss=rss,driver=driver,checkpoint=digest)),flush=True)
        if driver > 18_000_000_000 or rss > 9_000_000_000 or time.monotonic()-start > 400.:
            raise MemoryError(f'External inference ceiling: {arm}')
        if device.type=='mps':
            torch.mps.empty_cache()


def held_oracles(p,g,y,x):
    r = p/g
    grid = np.floor(y*4).astype(int)*4+np.floor(x*4).astype(int)
    fold = (np.floor(y*12).astype(int)+np.floor(x*12).astype(int))%2
    scores = np.zeros(4)
    rng = np.random.default_rng(data.SEED)
    strata = np.digitize(p,np.quantile(p,np.arange(1,17)/17))
    shuffled = grid.copy()
    for key in np.unique(strata*2+fold):
        take = strata*2+fold == key
        shuffled[take] = rng.permutation(grid[take])
    for half in (0,1):
        train, test = fold==half, fold!=half
        if train.sum()<100 or test.sum()<100:
            raise ValueError('Insufficient held-block support')
        s = weighted_median(1/r[train],r[train])
        t = np.flatnonzero(train)
        groups = np.array_split(t[np.argsort(p[train])],32)
        knots = [np.median(p[i]) for i in groups]
        targets = [weighted_median(g[i],1/g[i]) for i in groups]
        weight = [np.sum(1/g[i]) for i in groups]
        monotone = np.interp(p,knots,isotonic_regression(targets,weights=weight).x)
        scores[:2] += [np.sum(abs(s*r[test]-1)),np.sum(abs(monotone[test]/g[test]-1))]
        for index,regions in enumerate((grid,shuffled),2):
            multiplier = np.ones(p.size)
            for cell in np.unique(regions):
                use = (regions == cell)&train
                if use.sum() >= 32:
                    ratio = monotone[use]/g[use]
                    multiplier[regions==cell] = weighted_median(1/ratio,ratio)
            scores[index] += np.sum(abs(multiplier[test]*monotone[test]/g[test]-1))
    return (scores/p.size).tolist()


def evaluate(include_pro):
    values = []
    oracles = []
    for sid,row in scenes().items():
        rgb,gt,_ = load_frame(row)
        arms = {}
        for arm in ('vitl','vitb','depthpro') if include_pro else ('vitl','vitb'):
            with np.load(PRED/f'{sid}_{arm}.npz',allow_pickle=False) as f:
                if f['image_sha'].item()!=row['rgb_sha256']:
                    raise ValueError(f'Stale prediction {sid}')
                arms.update({f'{arm}_{key}':f[key] for key in f.files if key not in ('digest','image_sha')})
        lead,high = arms['vitl_U1800'],arms['vitl_U3600']
        # Use S9-05's 3/192 normalized width at the external score raster.
        zoom_sigma = 3*lead.shape[1]/192
        arms['detail_U'] = lead*np.exp(screen.detail_delta(lead,high,zoom_sigma))
        arms['committee_U'] = np.sqrt(lead*arms['vitb_U1800'])
        if include_pro:
            arms['pro_committee_U'] = np.sqrt(lead*arms['depthpro_U'])
        h,w = gt.shape
        label_mask = np.isfinite(gt)&(gt>0)
        labels = np.flatnonzero(label_mask)
        rng = np.random.default_rng(data.SEED)
        pick = np.sort(rng.choice(labels,min(16384,labels.size),replace=False))
        y,x = np.divmod(pick,w)
        cell = y*ev.H//h*ev.W+x*ev.W//w
        pred,coverage = {},{}
        common = np.ones(pick.size,dtype=bool)
        for name,depth in arms.items():
            p,v = to_gt_grid(torch.from_numpy(depth),torch.from_numpy(depth>0),(h,w))
            support = v.numpy().ravel()[pick]
            pred[name] = p.numpy().ravel()[pick].astype(np.float64)
            coverage[name] = float(v.numpy()[label_mask].mean())
            common &= support
        # Boundary quality at equal common-input raster; sparse LiDAR excluded.
        gt_map = cv2.resize(gt,lead.shape[::-1],interpolation=cv2.INTER_NEAREST)
        map_common = np.logical_and.reduce([d>0 for d in arms.values()])
        gt_map = np.where(map_common,gt_map,0)
        s = ev.Sample(sid,row['family'],row['family'],row['scene'],gt.ravel()[pick].astype(np.float64),
                      pred,{'gt':gt_map},pick,(h,w),common,cell,{},np.empty(0),np.empty(0),coverage)
        for arm,p in pred.items():
            values.append(ev.score(s,arm,p,arms[arm],'external'))
        for arm in ('vitl_U1800','vitl_U3600','depthpro_U') if include_pro else ('vitl_U1800','vitl_U3600'):
            a,b,c,d = held_oracles(s.pred[arm][common],s.gt[common],y[common]/h,x[common]/w)
            oracles.append(dict(id=sid,domain=row['family'],scene=row['scene'],arm=arm,global_oracle=a,
                                depth_oracle=b,plus_grid=c,plus_stratified_shuffle=d,n=int(common.sum())))
    return values,oracles


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('stage-pro','vitl','vitb','depthpro','evaluate'))
    parser.add_argument('--include-pro',action='store_true')
    parser.add_argument('--output',type=Path,default=data.HERE/'results')
    args = parser.parse_args(argv[1:])
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.stage == 'stage-pro':
        stage_pro()
    elif args.stage == 'evaluate':
        rows,oracles = evaluate(args.include_pro)
        ev.csv_rows(args.output/'external_per_image.csv',rows)
        ev.csv_rows(args.output/'external_oracles.csv',oracles)
        data.save_json(args.output/'external.json',ev.summary(rows,('vitl_U1800','vitl_U3600')))
        data.save_json(args.output/'external_manifest.json',scenes())
        print(f'External metrics: {len(rows)} rows; oracle measurements: {len(oracles)}',flush=True)
    else:
        infer(args.stage)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv),*argv))
