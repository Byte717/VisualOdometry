"""H45 replay all spatial-scale vote endpoints on frozen measured-depth cohorts."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from depthModelMax.v5.config import code_identity
from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, quality, save
from .decoder_adapt import guard
from .hope import read_hope
from .replay_decoder import METRICS, image_tensor
from .replay_rays import frames
from .scale_votes import ARMS, SEEDS, TOKENS, Gauge, predict
from .sunrgbd import read_sun
from .virtual_camera import model_cpu, recover, samples

BINS=(.15,.5,1.,2.,4.,15.,120.)


def local_uncertainty(votes, spread):
    return spread.exp().mean((1,2)) + votes.std((1,2),unbiased=False)


def checkpoints(dim):
    done=list(RUNS.glob('H43-*/done.json'))
    if len(done)!=1:
        raise ValueError('H45 needs one complete 6-arm H43 training record')
    directory=done[0].parent
    protocol=json.loads((directory/'protocol.json').read_text())
    if protocol['steps']!=1000 or tuple(protocol['seeds'])!=SEEDS or tuple(protocol['arms'])!=ARMS:
        raise ValueError('H43 endpoint protocol differs')
    results=[]
    for seed in SEEDS:
        for arm in ARMS:
            tag=f'{seed}-{arm}'
            cp=directory/f'{tag}.pt'
            detail=json.loads((directory/f'{tag}.json').read_text())
            digest=ma.sha256_file(cp)
            if digest!=detail['checkpoint_sha']:
                raise ValueError(f'Scale endpoint changed {tag}')
            loaded=torch.load(cp,weights_only=True,map_location='cpu',mmap=True)
            head=Gauge(*dim)
            head.load_state_dict(loaded['weights'])
            results.append((tag,arm,head.eval(),digest))
    return results


@torch.inference_mode()
def assess(model,heads,row,rgb,z,readout=None):
    image=image_tensor(rgb)
    before,base=predict(model,image,torch.device('cpu'))
    tokenref=recover(ma.decode(model,ma.encode(model,image,576)))[0]
    methods=[('frozen','frozen',base[0].exp().numpy(),0.,1.),
             ('frozen_576','frozen_576',tokenref,0.,1.)]
    for tag,arm,head,_ in heads:
        edit,votes,spread=head(before,base,readout or arm)
        value=float(edit[0])
        width=float(local_uncertainty(votes,spread)[0])
        methods.append((arm,tag,(base[0]+value).exp().numpy(),value,width))
    eligible=np.isfinite(z)&(z>=.15)&(z<=120.)
    yy,xx=np.where(eligible)
    if len(yy)>24000:
        rng=np.random.default_rng(int(sha256(row.sample_id.encode()).hexdigest()[:8],16))
        ids=rng.choice(len(yy),24000,False)
        yy,xx=yy[ids],xx[ids]
    truth=z[yy,xx]
    if not len(truth):
        raise ValueError(f'No measured depth for {row.sample_id}')
    all_scores=[]
    split_scores=[]
    for arm,tag,d,shift,width in methods:
        depth=samples(d.astype(np.float32),xx,yy,z.shape)
        if not np.isfinite(depth).all():
            raise FloatingPointError(f'Nonfinite scale replay: {row.sample_id}/{tag}')
        safe=np.maximum(.01,depth)
        fields=dict(arm=arm,tag=tag,log_adjustment=shift)
        all_scores.append(dict(fields,n=len(depth),nonpositive=float((depth<=0).mean()), uncertainty_proxy=width,
                               **dict(zip(METRICS,quality(truth,safe,0.)))))
        for lo,hi in zip(BINS[:-1],BINS[1:]):
            valid=(truth>=lo)&(truth<hi)
            if valid.any():
                split_scores.append(dict(fields,lower_m=lo,upper_m=hi,n=int(valid.sum()),
                                         **dict(zip(METRICS,quality(truth[valid],safe[valid],0.)))))
    return all_scores,split_scores


def main(argc:int,*argv:str)->int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+2500
    digest=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H45-{digest}'
    out.mkdir(exist_ok=True)
    cache=out/'frames'
    cache.mkdir(exist_ok=True)
    items,loaders=frames()
    for label,get in (('SUN',read_sun),('HOPE',read_hope)):
        panel,loaders[label]=get()
        items.extend((label,r) for r in panel)
    todo=[(part,row) for part,row in items if not (cache/f'{row.sample_id}.json').exists()]
    if todo:
        device=torch.device('cpu')
        guard(device,deadline,preflight=True)
        model,base_sha=model_cpu('b')
        part,row=todo[0]
        with torch.inference_mode():
            features=ma.encode(model,image_tensor(loaders[part](row)[0]),TOKENS)
        heads=checkpoints((features['features'].shape[1],features['cls'].shape[1]))
        save(out/'protocol.json',dict(source=digest,v5_code=code_identity(),native=base_sha,tokens=TOKENS,
                                      checkpoints={tag:d for tag,_,_,d in heads},
                                      cases=[dict(split=part,**vars(r)) for part,r in items],
                                      range_bins=BINS,primary='Fixed counterfactual vs votes and global on HOPE. All other panels are repeated replays.'))
        for part,r in todo[:6]:
            rgb,z,_=loaders[part](r)
            rows,by_distance=assess(model,heads,r,rgb,z)
            family=r.domain if part=='SUN' else r.family
            identity=dict(split=part,family=family,group=r.group,id=r.sample_id,sensor=r.domain)
            save(cache/f'{r.sample_id}.json',dict(overall=[dict(identity,**x) for x in rows],
                                                 bins=[dict(identity,**x) for x in by_distance]))
            print(f'H45 {part} {r.sample_id} raw AbsRel={rows[0]["raw_absrel"]:.5f}',flush=True)
            try:
                guard(device,deadline)
            except MemoryError:
                return 75
        if len(todo)>6:
            return 75
    files=sorted(cache.glob('*.json'))
    for name,key in (('per_frame.csv','overall'),('per_distance.csv','bins')):
        with (out/name).open('w',newline='') as stream:
            writer=None
            for p in files:
                rows=json.loads(p.read_text())[key]
                if writer is None and rows:
                    writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
                    writer.writeheader()
                if rows:
                    writer.writerows(rows)
    record=dict(stage='H45',status='completed',source=digest,wall_s=time.monotonic()-start,
                epoch_s=time.time(),frames=len(items),command=list(argv))
    save(out/'done.json',record)
    append_event(record)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
