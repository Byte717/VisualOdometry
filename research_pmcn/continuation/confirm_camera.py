"""H14: independent-cohort replay of the frozen calibrated camera bridge."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from research_pmcn import data
from research_reset.models import moge_adapter as ma
from .geometry import positive
from .resources import guard_thermal
from .run import RUNS, append_event, quality, save

ARM = 'factorized_gate'
MAX_RSS = 3_750_000_000
DATASET = data.RESEARCH/'.scratch'/'research_reset_s10'/'data'


def resources(deadline, preflight=False):
    if time.monotonic() > deadline:
        raise TimeoutError('Confirmation wall-time allowance elapsed')
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss > MAX_RSS:
        raise MemoryError('Confirmation crossed the 3.75 GB process-RSS cap')
    report = subprocess.run(['memory_pressure','-Q'],text=True,check=True,capture_output=True)
    pct = int(report.stdout.strip().split()[-1].strip('%'))
    if pct < (34 if preflight else 27):
        raise MemoryError(f'Insufficient host headroom for confirmation ({pct}%)')
    return pct, guard_thermal()


def load_model():
    path = ma.CHECKPOINTS['moge2_vitl']
    if ma.sha256_file(path) != data.BASE_SHA:
        raise ValueError('ViT-L checkpoint identity changed')
    ma.add_pinned_moge()
    from moge.model.v2 import MoGeModel
    weights = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    model = MoGeModel(**weights['model_config'])
    model.load_state_dict(weights['model'], strict=True, assign=True)
    del weights
    # Auxiliary normal head does not contribute to scale, point or mask output.
    if hasattr(model,'normal_head'):
        del model.normal_head
    return model.eval()


def rows():
    archive = data.ROOT/'research_reset'/'architecture_v1'/'s10'
    manifest = json.loads((archive/'dataset_manifest.json').read_text())
    original = json.loads((archive/'cohort_plan.json').read_text())
    if len(manifest) != 40 or len(original) != 40 or len({x['id'] for x in manifest}) != 40:
        raise ValueError('Unexpected confirmation cohort')
    for a,b in zip(manifest,original):
        if any(a[key] != v for key,v in b.items()) or not a['same_s7_depth']:
            raise ValueError(f'Confirmation frame differs from frozen historical IDs: {a["id"]}')
    return manifest


def frozen_fit():
    matches = sorted(RUNS.glob('H13-*/done.json'), key=lambda path:path.stat().st_mtime)
    if not matches:
        raise FileNotFoundError('Complete H13 before confirmation')
    result = matches[-1].parent/'fit.json'
    summary = json.loads((RUNS/'summary.json').read_text())
    selected = [r for r in summary['ranking'] if r['stage']=='H13' and r['arm']==ARM
                and r['status']=='validation_candidate']
    if not selected:
        raise ValueError('The factorized gate did not clear the predeclared replay screen')
    coeff = json.loads(result.read_text())['external'][ARM]['weights']
    return np.array(coeff).reshape(2,-1),sha256(result.read_bytes()).hexdigest()


def score_frame(model, item, tokens, coefficients):
    filename = DATASET/(item['id']+'.npz')
    if ma.sha256_file(filename) != item['staged_sha256']:
        raise ValueError(f'Replay digest changed for {item["id"]}')
    with np.load(filename, allow_pickle=False) as source:
        rgb,z,K=(source[key] for key in ('rgb','z','intrinsics'))
    h,w=z.shape
    im=torch.from_numpy(rgb[None]).float()/255.
    im=F.interpolate(im,size=(h,w),mode='bilinear',align_corners=False,antialias=True)
    fov=np.rad2deg(2*np.arctan(.5/float(K[0,0])))
    encoded=ma.encode(model,im,tokens)
    decoded=ma.decode(model,encoded)
    u=ma.recover_depth(decoded['points'],decoded['mask'],decoded['log_scale'])
    k=ma.recover_depth(decoded['points'],decoded['mask'],decoded['log_scale'],fov_x=torch.tensor([fov]))
    a,b=u['depth'][0].cpu().numpy(),k['depth'][0].cpu().numpy()
    available=u['valid'][0].cpu().numpy()&k['valid'][0].cpu().numpy()&positive(a)&positive(b)
    labels=positive(z)
    valid=labels&available
    if not np.any(valid):
        raise ArithmeticError(f'No common label support for {item["id"]}')
    grow=np.log(b[available])-np.log(a[available])
    global_delta=float(grow.mean())
    la=np.log(a[available])
    descriptor=np.asarray([1.,global_delta,abs(global_delta),grow.std(),la.mean(),la.std()])
    alpha,beta=(1/(1+np.exp(-np.einsum('ki,i->k',coefficients,descriptor)))).tolist()
    raw=a[valid]
    gt=z[valid]
    spatial=np.log(b[valid])-np.log(raw)-global_delta
    methods={'baseline':(0.,0.),'known_K':(1.,1.),'half_blend':(.5,.5),
             'only_metric_response':(1.,0.),'factorized_gate':(alpha,beta)}
    outputs={}
    for name,(x,y) in methods.items():
        r,s,d,j=quality(gt,raw,x*global_delta+y*spatial)
        outputs[name]=dict(raw_absrel=r,aligned_absrel=s,delta1=d,log_bias=j,scale_gate=x,shape_gate=y)
    return dict(scores=outputs,n=int(valid.sum()),input_count=int(labels.sum()),
                scene=item['scene'],family=item['dataset'],domain=item['dataset'],id=item['id'])


def main(argc: int,*argv: str)->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokens',type=int,default=1800)
    p.add_argument('--seconds',type=int,default=1800)
    args=p.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    start=time.monotonic()
    deadline=start+args.seconds
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H14-{source}-{args.tokens}'
    out.mkdir(exist_ok=True)
    if (out/'done.json').exists():
        return 0
    coefficients,fit_sha=frozen_fit()
    shots=rows()
    save(out/'protocol.json',dict(ids=[item['id'] for item in shots],descriptor_fit_sha=fit_sha,
                                  selected_arm=ARM,token_budget=args.tokens,baseline_sha=data.BASE_SHA,
                                  rule='no refitting on ARKitScenes or Argoverse'))
    append_event(dict(stage='H14',status='started',source=source,epoch_s=time.time()))
    resources(deadline,preflight=True)
    model=load_model()
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    for i,item in enumerate(shots):
        dst=cache/f'{item["id"]}.json'
        if not dst.exists():
            mem,thermal=resources(deadline)
            with torch.inference_mode():
                score=score_frame(model,item,args.tokens,coefficients)
            save(dst,score)
            print(f'H14 {i+1}/{len(shots)} {item["dataset"]} {item["id"]} available={mem}% thermal={thermal}',
                  flush=True)
            resources(deadline)
    with (out/'per_frame.csv').open('w',newline='') as handle:
        fields=('split','arm','id','family','domain','group','n','input_count','raw_absrel','aligned_absrel','delta1',
                'log_bias','scale_gate','shape_gate')
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        for item in shots:
            row=json.loads((cache/f'{item["id"]}.json').read_text())
            for arm,value in row.pop('scores').items():
                writer.writerow(dict(row,split='confirmation',arm=arm,group=row.pop('scene',item['scene']),**value))
    event=dict(stage='H14',status='completed',source=source,wall_s=time.monotonic()-start,
               epoch_s=time.time(),baseline_sha=data.BASE_SHA,descriptor_fit_sha=fit_sha,
               scenes=len(shots),device='cpu',tokens=args.tokens,max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               bytes_downloaded=0,command=list(argv))
    save(out/'done.json',event)
    append_event(event)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
