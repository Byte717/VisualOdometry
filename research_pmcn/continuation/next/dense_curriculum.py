"""Learn spatial and metric corrections with online physical failure sampling."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from depthModelMax.v5.config import code_identity
from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, quality, save
from .affine_adapt import render
from .decoder_adapt import atomic_weights
from .metric_objectives import datasets, mean_for_views, source_sample
from .nearfield import CELLS, HELD
from .ray_learning import host_guard
from .replay_decoder import METRICS
from .rotation_adapt import swap_mib
from .scale_votes import TOKENS, image_gauge, predict
from .virtual_camera import model_cpu

ARMS = ('dense_raw','dense_shape','failure_driven')
VARIANTS = ('exposure','white_balance','zoom','offcentre_photometric')
SEEDS = (1487,2089)
TRAIN_START = 1890000
TEST_START = 1920000
COUNT = 4096
STEPS = 1200


class DenseResidual(nn.Module):
    def __init__(self, patch, cls):
        super().__init__()
        width = 160
        self.input = nn.Conv2d(patch+2,width,1)
        self.context = nn.Linear(cls,width)
        self.trunk = nn.Sequential(
            nn.GroupNorm(16,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),
            nn.GroupNorm(16,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),
            nn.GroupNorm(16,width),nn.SiLU(),nn.Conv2d(width,80,1))
        self.spatial = nn.Sequential(
            nn.Conv2d(84,80,3,padding=1),nn.GroupNorm(8,80),nn.SiLU(),
            nn.Conv2d(80,48,3,padding=1),nn.GroupNorm(8,48),nn.SiLU(),
            nn.Conv2d(48,1,1))
        self.scale = nn.Linear(80,1)
        for layer in (self.spatial[-1],self.scale):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, enc, log_depth, image):
        feature = enc['features']
        device = feature.device
        gh,gw = feature.shape[-2:]
        pose = image_gauge(log_depth)
        centered = log_depth[:,None]-pose[:,None,None,None]
        coarse = F.adaptive_avg_pool2d(centered,(gh,gw)).to(device)
        absolute = pose[:,None,None,None].expand_as(coarse).to(device)
        trunk = self.input(torch.cat((feature,coarse,absolute),1))
        trunk = self.trunk(trunk+self.context(enc['cls'])[:,:,None,None])
        z_edit = .65*self.scale(trunk.mean((2,3))).squeeze(-1).tanh()
        resolution = gh*2,gw*2
        fields = (F.interpolate(trunk,size=resolution,mode='bilinear',align_corners=False),
                  F.adaptive_avg_pool2d(image,resolution).to(device),
                  F.adaptive_avg_pool2d(centered,resolution).to(device))
        spatial = .45*self.spatial(torch.cat(fields,1)).tanh()
        detail = F.interpolate(spatial,size=log_depth.shape[-2:],mode='bilinear',align_corners=False)[:,0]
        detail = detail-image_gauge(detail)[:,None,None]
        return log_depth.to(device)+z_edit[:,None,None]+detail, z_edit, detail


def radiometry(image, gain):
    linear = torch.where(image<=.04045,image/12.92,((image+.055)/1.055).pow(2.4))
    exposure = (linear*gain).clamp(0.,1.)
    return torch.where(exposure<=.0031308,12.92*exposure,1.055*exposure.pow(1/2.4)-.055)


def transformed(image, depth, variant, rng):
    zoom = variant in ('zoom','offcentre_photometric')
    if zoom:
        span = float(rng.uniform(.68,.85))
        magnitude = (1-span)*.70 if variant=='offcentre_photometric' else 0.
        x,y = magnitude*rng.uniform(-1.,1.,2)
        matrix = image.new_tensor([[[span,0.,x],[0.,span,y]]])
        grid = F.affine_grid(matrix,image.shape,align_corners=False)
        image = F.grid_sample(image,grid,mode='bilinear',align_corners=False)
        depth = F.grid_sample(depth[:,None],grid,mode='nearest',align_corners=False)[:,0]
    if variant in ('exposure','offcentre_photometric'):
        stops = rng.uniform(-.75,.75)
        image = radiometry(image,float(2**stops))
    if variant=='white_balance':
        a = float(rng.uniform(-.24,.24))
        image = radiometry(image,image.new_tensor([np.exp(a),1.,np.exp(-a)])[None,:,None,None])
    return image,depth


def batch(training, step, seed, difficulty, adaptive):
    rng = np.random.default_rng(np.random.SeedSequence([seed,step]))
    domain = step%4
    if domain==3:
        index = int(rng.integers(COUNT))
        image,z,_ = render(TRAIN_START+index,CELLS[index%len(CELLS)])
    else:
        pool = training[sorted(training)[domain]]
        keys = sorted(pool)
        epoch,index = divmod(step//4,len(keys))
        serial = np.random.default_rng(np.random.SeedSequence([seed,epoch,domain])).permutation(len(keys))
        members = pool[keys[int(serial[index])]]
        image,z,_ = source_sample(members[int(rng.integers(len(members)))])
    weights = difficulty[domain]
    learned = np.exp(7*(weights-weights.max()))
    chance = .5/len(VARIANTS)+.5*learned/learned.sum() if adaptive else np.full(len(VARIANTS),1/len(VARIANTS))
    selected = int(rng.choice(len(VARIANTS),p=chance))
    image_aug,z_aug = transformed(image,z,VARIANTS[selected],rng)
    return torch.cat((image,image_aug)),torch.cat((z,z_aug)),domain,selected,float(chance[selected])


def ordinal(log_depth, target, valid):
    losses = []
    for spacing in (1,4):
        for axis in (1,2):
            a = [slice(None)]*3
            b = [slice(None)]*3
            a[axis],b[axis] = slice(spacing,None),slice(None,-spacing)
            a,b = tuple(a),tuple(b)
            correct = target[a]-target[b]
            observed = log_depth[a]-log_depth[b]
            mask = valid[a]&valid[b]
            pixel = F.smooth_l1_loss(observed,correct,beta=.09,reduction='none')
            losses.append(mean_for_views(pixel,mask).mean())
    return torch.stack(losses).mean()


def loss_terms(predicted, labels, raw_only):
    truth = labels.to(predicted.device)
    valid = truth>0
    true_log = truth.clamp_min(.25).log()
    raw_error = ((predicted-true_log).exp()-1.).square().add(1e-6).sqrt()-.001
    raw = mean_for_views(raw_error,valid)
    shape = predicted.new_zeros(()) if raw_only else ordinal(predicted,true_log,valid)
    return raw.mean()+.35*shape,raw,shape


@torch.no_grad()
def assess(model, head, held, arm, device):
    metrics = []
    for key, family, (rgb,z,_) in held:
        seed = int(sha256(key.encode()).hexdigest()[:8],16)
        photo,depth = transformed(rgb,z,'offcentre_photometric',np.random.default_rng(seed))
        images = torch.cat((rgb,photo))
        labels = torch.cat((z,depth))
        enc, base = predict(model,images,device)
        pred = base if head is None else head(enc,base,images)[0].cpu()
        for i in range(len(labels)):
            target = labels[i].numpy()
            mask = target>0
            p = pred[i].exp().numpy()
            if not mask.any() or not np.isfinite(p).all():
                raise ValueError(f'Invalid dense-head development result: {key}')
            values = quality(target[mask],p[mask],0.)
            split = ('near_render' if family=='near_render' else 'real_development')+('_stress' if i else '_native')
            metrics.append(dict(split=split,family=family,group=key,id=key,arm=arm,n=int(mask.sum()),
                                **dict(zip(METRICS,values))))
    return metrics


def train_arm(args,model,dims,fit,held,seed,arm,out,device,deadline,swap,stop):
    tag = f'{seed}-{arm}'
    card,path = out/f'{tag}.json',out/f'{tag}.pt'
    if card.is_file():
        return True
    torch.manual_seed(seed)
    head = DenseResidual(*dims).to(device)
    optimizer = torch.optim.AdamW(head.parameters(),lr=3e-4,weight_decay=.012,foreach=False)
    first,curve = 0,[]
    difficulty = np.zeros((4,len(VARIANTS)),dtype=np.float64)
    if path.is_file():
        cp = torch.load(path,map_location='cpu',weights_only=True)
        first,curve = cp['step'],cp['curve']
        difficulty = np.asarray(cp['difficulty'],dtype=np.float64)
        head.load_state_dict(cp['weights'])
        if 'optimizer' in cp:
            optimizer.load_state_dict(cp['optimizer'])
    for step in range(first,args.steps):
        if stop[0]:
            return False
        images,labels,domain,cell,probability = batch(fit,step,seed,difficulty,arm=='failure_driven')
        enc,base = predict(model,images,device)
        optimizer.zero_grad(set_to_none=True)
        result,_,_ = head(enc,base,images)
        loss,raw,shape = loss_terms(result,labels,arm=='dense_raw')
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
        terms = [float(v.detach().cpu()) for v in (loss,raw[0],raw[1],shape,grad)]
        if not np.isfinite(terms).all():
            raise FloatingPointError(f'Nonfinite dense objective on {tag}/{step+1}')
        optimizer.step()
        record = dict(step=step+1,domain=domain,variant=VARIANTS[cell],draw_probability=probability,
                      **dict(zip(('loss','native','stressed','constraint','grad'),terms)))
        record['raw'] = (record['native']+record['stressed'])/2
        excess = max(0., min(1.,record['stressed']-record['native']))
        difficulty[domain,cell] = .92*difficulty[domain,cell]+.08*excess
        curve.append(record)
        save_now = (step+1)%50==0 or step+1==args.steps or stop[0]
        if save_now:
            if args.stage=='H64':
                state = dict(step=step+1,curve=curve,difficulty=difficulty.tolist(),
                             weights={k:v.cpu() for k,v in head.state_dict().items()})
                if step+1!=args.steps:
                    state['optimizer'] = optimizer.state_dict()
                atomic_weights(path,state)
            print(f'{args.stage} {tag} {step+1}/{args.steps} raw={record["raw"]:.5f}',flush=True)
        if save_now or step%10==0:
            host_guard(device,deadline,swap)
    rows = assess(model,head.eval(),held,arm,device)
    save(card,dict(arm=arm,seed=seed,curve=curve,rows=rows,final_difficulty=difficulty.tolist(),
                   trainable=sum(p.numel() for p in head.parameters()),
                   sha256=ma.sha256_file(path) if path.is_file() else None,
                   resources=host_guard(device,deadline,swap)))
    return True


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('H63','H64'),default='H64')
    parser.add_argument('--steps',type=int,default=STEPS)
    args = parser.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    begin = time.monotonic()
    deadline = begin+10800
    device = torch.device('mps')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple MPS is unavailable')
    swap = swap_mib()
    files = ('dense_curriculum.py','affine_adapt.py','metric_objectives.py','nearfield.py','scale_votes.py','ray_learning.py')
    digests = {name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}
    source = sha256(json.dumps(digests,sort_keys=True).encode()).hexdigest()[:16]
    out = RUNS/f'{args.stage}-{source}-{args.steps}'
    out.mkdir(exist_ok=True)
    if args.stage=='H64' and not (RUNS/f'H63-{source}-5'/'done.json').is_file():
        raise ValueError('Matching H63 pilot required before H64')
    stop = [False]

    def terminate(*_):
        stop[0] = True

    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,terminate)
    try:
        host_guard(device,deadline,swap)
        train,dev = datasets()
        held = [(r['id'],r['source'],source_sample(r)) for r in dev]
        held += [(f'dense_{TEST_START+i}','near_render',render(TEST_START+i,cell)) for i,cell in enumerate(HELD)]
        model,weight = model_cpu('b')
        model.to(device).requires_grad_(False)
        enc,_ = predict(model,held[0][2][0],device)
        dims = enc['features'].shape[1],enc['cls'].shape[1]
        del enc
        seeds = SEEDS if args.stage=='H64' else SEEDS[:1]
        spec = dict(source=source,files=digests,v5_code=code_identity(),weights=weight,
                    tokens=TOKENS,steps=args.steps,arms=list(ARMS),seeds=list(seeds),
                    training=train,development=dev,variants=list(VARIANTS),
                    render_train=[TRAIN_START,TRAIN_START+COUNT-1],
                    render_dev=[TEST_START,TEST_START+len(HELD)-1],
                    rule='Direct dense residual with paired physical augmentations. Only training-view error drives the sampler, with half uniform probability.')
        path = out/'protocol.json'
        if path.is_file() and json.loads(path.read_text())!=spec:
            raise ValueError('Frozen H64 protocol changed on resume')
        if not path.is_file():
            save(path,spec)
        if not (out/'baseline.json').is_file():
            save(out/'baseline.json',assess(model,None,held,'frozen',device))
        append_event(dict(stage=args.stage,status='started',source=source,epoch_s=time.time()))
        for seed in seeds:
            for arm in ARMS:
                if not train_arm(args,model,dims,train,held,seed,arm,out,device,deadline,swap,stop):
                    return 130
    except InterruptedError as error:
        print(str(error),flush=True)
        return 76
    rows = [dict(seed='',**r) for r in json.loads((out/'baseline.json').read_text())]
    curves = []
    for seed in seeds:
        for arm in ARMS:
            record = json.loads((out/f'{seed}-{arm}.json').read_text())
            rows.extend(dict(seed=seed,**r) for r in record['rows'])
            curves.extend(dict(seed=seed,arm=arm,**r) for r in record['curve'])
    for name, values in (('per_frame.csv',rows),('curves.csv',curves)):
        with (out/name).open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=values[0].keys())
            writer.writeheader()
            writer.writerows(values)
    done = dict(stage=args.stage,status='completed',source=source,wall_s=time.monotonic()-begin,
                steps=args.steps,epoch_s=time.time(),command=list(argv),device=device.type)
    save(out/'done.json',done)
    append_event(done)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
