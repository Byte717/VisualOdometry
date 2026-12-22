"""H19: intervene on ray-registered tokens from actual camera-coordinate changes."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from research_pmcn import data
from research_reset.models import moge_adapter as ma
from ..confirm_camera import resources
from ..mediation import layers, extract, effects
from ..run import RUNS, append_event, save
from .paired_train import render
from .projective import centered_crop
from .virtual_camera import discovery_rows, model_cpu

LAYERS={'b':(2,6,11),'l':(5,13,23)}
MODES=('registered','same_index','channel_control','cls')


def correspondence(tokens,donor_hw,base_hw,ratio,align):
    dh,dw=donor_hw
    h,w=base_hw
    grid_y,grid_x=torch.meshgrid((torch.arange(h)+.5)*2/h-1,
                                 (torch.arange(w)+.5)*2/w-1,indexing='ij')
    donor_xy=torch.stack((grid_x/ratio[0], grid_y/ratio[1]),dim=-1)
    valid=(donor_xy.abs()<=1).all(-1)
    if not align:
        donor_xy=torch.stack((grid_x,grid_y),dim=-1)
    patch=tokens[:,-dh*dw:].transpose(1,2).reshape(1,-1,dh,dw)
    sampled=F.grid_sample(patch,donor_xy[None],align_corners=False,padding_mode='border')
    return sampled.flatten(2).transpose(1,2),valid.flatten()


def patch_after_layer(model,image,tokens,block,donor,donor_hw,base_hw,ratio,mode):
    count=base_hw[0]*base_hw[1]

    def intervention(module,inputs,output):
        value=output.clone()
        if mode=='cls':
            value[:,0]=donor[:,0]
            return value
        mapped,support=correspondence(donor,donor_hw,base_hw,ratio,mode!='same_index')
        old=output[:,-count:]
        changes=(mapped-old)*support[None,:,None]
        if mode=='channel_control':
            order=torch.randperm(changes.shape[-1],generator=torch.Generator().manual_seed(22))
            changes=changes[...,order]
        value[:,-count:]=old+changes
        return value

    handle=block.register_forward_hook(intervention)
    try:
        result=ma.encode(model,image,tokens)
    finally:
        handle.remove()
    return result


def tensor(rgb):
    a=np.ascontiguousarray(rgb.transpose(2,0,1))
    return torch.from_numpy(a[None]).float()/255.


def make_cases():
    cohort=data.V5Cohort()
    ids={}
    for row in discovery_rows():
        ids.setdefault(row.family,row)
    cases=[]
    for row in ids.values():
        view=cohort.load(row.domain,row.index)
        a=cv2.resize(view.rgb,(192,144),interpolation=cv2.INTER_AREA)
        cases.append((row.sample_id,row.family,a))
    for i in range(5):
        rgb,_,_=render(840001+i,'ordinary' if i%2 else 'wide')
        cases.append((f'synthetic_{i}','controlled',rgb.transpose(1,2,0)))
    return cases


def main(argc: int,*argv: str)->int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arch',choices=('b','l'),default='b')
    ap.add_argument('--tokens',type=int,default=192)
    ap.add_argument('--frame-limit',type=int,default=3)
    ap.add_argument('--seconds',type=int,default=2500)
    options=ap.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    stage='H19' if options.arch=='b' else 'H25'
    start=time.monotonic()
    deadline=start+options.seconds
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'{stage}-{source}-{options.arch}'
    out.mkdir(exist_ok=True)
    if (out/'done.json').exists():
        return 0
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    cases=make_cases()
    todo=[t for t in cases if not (cache/f'{t[0]}.json').is_file()]
    if todo:
        resources(deadline,preflight=True)
        model,base_sha=model_cpu(options.arch)
        layer_ids=LAYERS[options.arch]
        sites={j:layers(model)[j] for j in layer_ids}
        if len(todo)==len(cases):
            append_event(dict(stage=stage,status='started',source=source,epoch_s=time.time()))
        for name,family,img in todo[:options.frame_limit]:
            resources(deadline)
            report=[]
            transformed,ratio=centered_crop(img,.65)
            altered=np.clip(img.astype(np.float32)*np.array([1.3,.8,.59]),0,255).astype(np.uint8)
            # The encoder helper accepts CHW, while perturbations are stored HWC.
            with torch.inference_mode():
                rgb=tensor(img)
                base=ma.encode(model,rgb,options.tokens)
                base_hw=(base['base_h'],base['base_w'])
                pure=ma.decode(model,base)
                native=ma.recover_depth(pure['points'],pure['mask'],pure['log_scale'])
                for condition,other,sizes in (('linked_crop',transformed,ratio),('exposure',altered,(1.,1.))):
                    target,intermediates=extract(model,np.ascontiguousarray(other.transpose(2,0,1)).astype(np.float32)/255.,
                                                 options.tokens,sites)
                    donor_hw=(target['base_h'],target['base_w'])
                    for j,block in sites.items():
                        for mode in MODES:
                            mix=patch_after_layer(model,rgb,options.tokens,block,intermediates[j],
                                                  donor_hw,base_hw,sizes,mode)
                            stat=effects(model,mix,native,pure)
                            report.append(dict(case=name,family=family,condition=condition,layer=j,mode=mode,**stat))
                            if mode=='registered':
                                held=dict(mix,cls=base['cls'])
                                stat=effects(model,held,native,pure)
                                report.append(dict(case=name,family=family,condition=condition,layer=j,
                                                   mode='registered_cls_blocked',**stat))
            save(cache/f'{name}.json',report)
            print(f'{stage} {name} {len(report)} causal conditions',flush=True)
            try:
                resources(deadline)
            except MemoryError as err:
                print(f'Checkpoint committed before resource stop: {err}',flush=True)
                return 75
        if len(todo)>options.frame_limit:
            return 75
    else:
        base_sha=data.BASE_SHA if options.arch=='l' else __import__('research_pmcn.continuation.activations',fromlist=['B_SHA']).B_SHA
    fields=('case','family','condition','layer','mode','scale','camera','shape','total_log_depth','z_shift','n')
    with (out/'interventions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for name,_,_ in cases:
            writer.writerows(json.loads((cache/f'{name}.json').read_text()))
    record=dict(stage=stage,status='completed',source=source,wall_s=time.monotonic()-start,arch=options.arch,
                baseline_sha=base_sha,epoch_s=time.time(),cases=len(cases),bytes_downloaded=0,command=list(argv))
    save(out/'done.json',record)
    append_event(record)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
