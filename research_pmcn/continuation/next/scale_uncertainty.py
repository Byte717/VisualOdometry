"""H47 test held scale-interval calibration without changing depth predictions."""

import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from ..run import RUNS, append_event, save
from .decoder_adapt import guard
from .scale_confirmation import checkpoints, local_uncertainty
from .scale_votes import TOKENS, bank, predict, render_input
from .virtual_camera import model_cpu
from research_reset.models import moge_adapter as ma

INTERVALS=(.50,.90)


@torch.inference_mode()
def observations(model,heads,items,device):
    records=[]
    for name,family,(images,label) in items:
        enc,base=predict(model,images,device)
        for tag,arm,model_head,_ in heads:
            mean,local,spread=model_head(enc,base,arm)
            width=local_uncertainty(local,spread).cpu().numpy()
            residual=(base+mean.cpu()[:,None,None]).numpy()
            ground=label.numpy()
            for i in range(len(label)):
                use=ground[i]>0
                if not use.any():
                    raise ValueError(f'No metric labels for scale uncertainty {name}')
                centre=float(np.median(np.log(ground[i][use])-residual[i][use]))
                records.append(dict(tag=tag,arm=arm,group=name,family=family,view=i,error=centre,
                                    uncertainty=float(width[i])))
    return records


def calibrators(calibration):
    values=defaultdict(list)
    for r in calibration:
        # Weight only development groups and keep each endpoint separate.
        values[r['tag'],r['group']].append([abs(r['error']),abs(r['error'])/max(.025,r['uncertainty'])])
    scales=defaultdict(list)
    for (tag,_),rows in values.items():
        scales[tag].append(np.mean(rows,axis=0))
    return {tag:np.maximum(.005,np.mean(rows,axis=0)).tolist() for tag,rows in scales.items()}


def laplace_comparison(rows,scales):
    output=[]
    for row in rows:
        const,factor=scales[row['tag']]
        for mode,scale in (('constant',const),('adaptive',max(.005,float(row['uncertainty'])*factor))):
            error=abs(float(row['error']))
            half=[-scale*np.log(1-level) for level in INTERVALS]
            output.append(dict(row,mode=mode,laplace_nll=float(np.log(2*scale)+error/scale),
                               coverage_50=float(error<=half[0]),width_50=float(2*half[0]),
                               coverage_90=float(error<=half[1]),width_90=float(2*half[1])))
    return output


def summaries(rows):
    by_group=defaultdict(list)
    metrics=('laplace_nll','coverage_50','coverage_90','width_50','width_90')
    for row in rows:
        key=row['split'],row['family'],row['group'],row['arm'],row['mode']
        by_group[key].append([row[k] for k in metrics])
    avg=defaultdict(list)
    for (split,family,_,arm,mode),points in by_group.items():
        avg[split,family,arm,mode].append(np.mean(points,axis=0))
    return [dict(split=part,family=f,arm=a,mode=m,groups=len(values),
                 **dict(zip(metrics,np.mean(values,axis=0).tolist())))
            for (part,f,a,m),values in sorted(avg.items())]


def ambiguity(model,heads,device):
    data=[]
    for i in range(12):
        rgb,z=render_input(1570090+i,('close','ordinary','dark')[i%3])
        # A continuous global scaling about the camera preserves the pixel
        # image if surface textures are correspondingly scaled.
        pixels=rgb[:1].expand(2,-1,-1,-1)
        metric=z[:1]*torch.tensor([.62,1.65])[:,None,None]
        data.append((f'ambiguous_{i}','procedural', (pixels,metric)))
    return [dict(split='ambiguous',**r) for r in observations(model,heads,data,device)]


def main(argc:int,*argv:str)->int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+1000
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H47-{source}'
    out.mkdir(exist_ok=True)
    matches=list(RUNS.glob('H45-*/done.json'))
    if len(matches)!=1:
        raise ValueError('H47 requires a fixed completed H45 replay')
    stage=matches[0].parent
    ext=[]
    with (stage/'per_frame.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['tag'] in ('frozen','frozen_576'):
                continue
            ext.append(dict(tag=row['tag'],arm=row['arm'],group=row['group'],family=row['family'],
                            split=row['split'],view=row['id'],error=-float(row['log_bias']),
                            uncertainty=float(row['uncertainty_proxy'])))
    device=torch.device('cpu')
    guard(device,deadline,preflight=True)
    model,base_sha=model_cpu('b')
    _,dev,_,held=bank()
    with torch.inference_mode():
        enc=ma.encode(model,dev[0][2][0][:1],TOKENS)
    heads=checkpoints((enc['features'].shape[1],enc['cls'].shape[1]))
    calibration=observations(model,heads,dev,device)
    scales=calibrators(calibration)
    save(out/'protocol.json',dict(source=source,v5_code=code_identity(),parent_stage=stage.name,weights=base_sha,
                                  heads={tag:digest for tag,_,_,digest in heads},development=held,
                                  calibrations=scales,intervals=INTERVALS,
                                  rule='Rescale a fixed learned width using development groups. Same depth estimate under constant-width and adaptive intervals.'))
    save(out/'development.json',calibration)
    guard(device,deadline)
    rows=laplace_comparison(ext+ambiguity(model,heads,device),scales)
    result=summaries(rows)
    for filename,data in (('per_image.csv',rows),('summary.csv',result)):
        with (out/filename).open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    event=dict(stage='H47',status='completed',source=source,epoch_s=time.time(),
                wall_s=time.monotonic()-start,counts=len(rows),command=list(argv))
    save(out/'done.json',event)
    append_event(event)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
