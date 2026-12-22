"""H58/H59: train metric and axial corrections with identical frozen geometry."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F

from depthModelMax.v5.config import code_identity
from research_reset.models import moge_adapter as ma
from ..run import RUNS, append_event, quality, save
from .axial_capacity import FLOOR, LIMIT, coefficient
from .decoder_adapt import atomic_weights, crop_pair, prepare
from .metric_objectives import datasets, mean_for_views, source_sample
from .nearfield import CELLS, HELD, render_pair
from .offaxis import grids, ray_uv
from .ray_learning import host_guard
from .replay_decoder import METRICS
from .rotation_adapt import swap_mib
from .scale_votes import Gauge, TOKENS, image_gauge
from .virtual_camera import model_cpu, norm_focal

ARMS = ('scale', 'affine', 'camera_metric', 'camera_joint')
SEEDS = (937, 1741)
TRAIN_START = 1800000
TRAIN_COUNT = 4096
DEV_START = 1830000
STEPS = 1200


def render(index, cell):
    rgb, z, K = render_pair(index, cell)
    return prepare(rgb[0], z, K)


def draw(training, step, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
    which = step%4
    if which == 3:
        index = int(rng.integers(TRAIN_COUNT))
        sample = render(TRAIN_START+index, CELLS[index%len(CELLS)])
    else:
        groups = training[sorted(training)[which]]
        names = sorted(groups)
        epoch, offset = divmod(step//4, len(names))
        perm = np.random.default_rng(np.random.SeedSequence([seed, epoch, which])).permutation(len(names))
        rows = groups[names[int(perm[offset])]]
        sample = source_sample(rows[int(rng.integers(len(rows)))])
    return crop_pair(*sample, rng)[:3]


@torch.no_grad()
def features(model, rgb, device):
    enc = ma.encode(model, rgb.to(device), TOKENS)
    decoded = {name: value.cpu() for name,value in ma.decode(model,enc).items()}
    stock = ma.recover_depth(decoded['points'], decoded['mask'], decoded['log_scale'])
    base = stock['depth'].clamp_min(FLOOR)
    h, w = base.shape[-2:]
    camera, leverage = [], []
    for i in range(len(base)):
        focal = norm_focal(float(stock['focal'][i]), h, w)
        if not np.isfinite(focal) or focal <= 0:
            raise FloatingPointError('Invalid frozen model focal estimate')
        support = grids(decoded['points'][i].numpy(), decoded['mask'][i].numpy()>.5)
        radial = 0.
        if support is not None:
            p, uv, _ = support
            ray = ray_uv(uv, np.array([focal, focal*w/h, .5, .5]))
            axial = p[:,2]+float(stock['shift'][i])
            residual = np.linalg.norm(p[:,:2]-ray*axial[:,None], axis=1)
            width = max(.0001, .04*float(np.median(np.linalg.norm(p,axis=1))))
            weight = 1/np.sqrt(1+(residual/width)**2)
            radial = max(0., coefficient(p, ray, weight)*float(decoded['log_scale'][i].exp()))
        camera.append(focal)
        leverage.append(radial)
    return enc, base, base.new_tensor(camera), base.new_tensor(leverage)


def corrected(head, enc, depth, radial, arm):
    log_depth = depth.log()
    raw_scale, _, residual_field = head(enc, log_depth, 'global')
    scale = (LIMIT/1.35)*raw_scale
    shift = LIMIT*residual_field.mean((1,2)).tanh()
    if arm == 'scale':
        shift = torch.zeros_like(scale)
    gauge = image_gauge(log_depth).to(scale.device).exp()
    lever = gauge if arm == 'affine' else radial.to(scale.device)
    additive = lever*shift.expm1()
    shifted = depth.to(scale.device)+additive[:,None,None]
    output = (shifted.clamp_min(FLOOR)*scale.exp()[:,None,None]).clamp_min(FLOOR)
    invalid = F.relu(.02-shifted).mean((1,2))/gauge.clamp_min(FLOOR)
    return output, scale, shift, additive, invalid


def objective(head, prepared, gt, K, arm):
    enc, base, f0, radial = prepared
    depth, scale, shift, _, invalid = corrected(head, enc, base, radial, arm)
    labels = gt.to(depth.device)
    relative = depth/labels.clamp_min(.25)-1.
    raw = mean_for_views((relative.square()+1e-6).sqrt()-.001, labels>0).mean()
    penalty = .15*invalid.mean()+.02*(scale.square()+shift.square()).mean()
    optics = raw.new_zeros(())
    if arm=='camera_joint':
        target = (K[:,0,0]/f0).log().clamp(-LIMIT,LIMIT).to(depth.device)
        optics = .35*F.smooth_l1_loss(shift,target,beta=.10)
    return raw+penalty+optics, (raw, penalty, optics)


@torch.no_grad()
def assess(model, head, arm, held, device):
    result = []
    for identity, domain, (rgb,z,K) in held:
        seed = int(sha256(identity.encode()).hexdigest()[:8],16)
        views, labels, optical, _ = crop_pair(rgb,z,K,np.random.default_rng(seed))
        enc, base, f0, radial = features(model, views, device)
        if head is None:
            depth = base
            scale = shift = offset = torch.zeros_like(f0)
        else:
            depth, scale, shift, offset, _ = corrected(head,enc,base,radial,arm)
        d, a, b, t = (v.cpu().numpy() for v in (depth,scale,shift,offset))
        for i in range(len(d)):
            label = labels[i].numpy()
            valid = label>0
            if not valid.any() or not np.isfinite(d[i]).all():
                raise ValueError(f'Invalid affine evaluation on {identity}/{i}')
            split = 'near_render' if domain=='near_render' else 'real_development'
            split += '_crop' if i else '_native'
            stats = quality(label[valid],d[i][valid],0.)
            predicted_focal = float(f0[i])*float(np.exp(b[i])) if arm.startswith('camera') else float(f0[i])
            result.append(dict(split=split,arm=arm,id=identity,group=identity,family=domain,
                               n=int(valid.sum()),focal_error=abs(float(np.log(predicted_focal/float(optical[i,0,0])))),
                               leverage=float(radial[i]), log_scale=float(a[i]), log_shift=float(b[i]),
                               offset_m=float(t[i]), **dict(zip(METRICS,stats))))
    return result


def run_arm(args, model, dims, train, held, seed, arm, out, device, deadline, swap, stop):
    tag = f'{seed}-{arm}'
    detail, path = out/f'{tag}.json', out/f'{tag}.pt'
    if detail.is_file():
        return True
    torch.manual_seed(seed)
    head = Gauge(*dims).to(device)
    optimizer = torch.optim.AdamW(head.parameters(),lr=2.9e-4,weight_decay=.012,foreach=False)
    curve, first = [], 0
    if path.is_file():
        state = torch.load(path,map_location='cpu',weights_only=True)
        first, curve = state['step'], state['curve']
        head.load_state_dict(state['weights'])
        if 'optimizer' in state:
            optimizer.load_state_dict(state['optimizer'])
    for step in range(first,args.steps):
        if stop[0]:
            return False
        views, z, K = draw(train,step,seed)
        optimizer.zero_grad(set_to_none=True)
        loss, (raw, penalty, optics) = objective(head,features(model,views,device),z,K,arm)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
        numbers = [float(x.detach().cpu()) for x in (loss,raw,penalty,optics,grad)]
        if not np.isfinite(numbers).all():
            raise FloatingPointError(f'Nonfinite affine update {tag}/{step+1}')
        optimizer.step()
        record = dict(step=step+1,**dict(zip(('loss','raw','penalty','constraint','grad'),numbers)))
        curve.append(record)
        stored = (step+1)%50==0 or step+1==args.steps or stop[0]
        if stored:
            if args.stage=='H59':
                state = dict(step=step+1,curve=curve,weights={k:v.cpu() for k,v in head.state_dict().items()})
                if step+1!=args.steps:
                    state['optimizer'] = optimizer.state_dict()
                atomic_weights(path,state)
            print(f'{args.stage} {tag} {step+1}/{args.steps} raw={record["raw"]:.5f}',flush=True)
        if stored or step%10==0:
            host_guard(device,deadline,swap)
    rows = assess(model,head.eval(),arm,held,device)
    save(detail,dict(arm=arm,seed=seed,curve=curve,rows=rows,
                     trainable=sum(p.numel() for p in head.parameters()),
                     sha256=ma.sha256_file(path) if path.is_file() else None,
                     resources=host_guard(device,deadline,swap)))
    return True


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('H58','H59'),default='H59')
    parser.add_argument('--steps',type=int,default=STEPS)
    args = parser.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    deadline = start+10800
    device = torch.device('mps')
    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple MPS is unavailable')
    swap = swap_mib()
    files = ('affine_adapt.py','metric_objectives.py','ray_learning.py','nearfield.py','scale_votes.py','axial_capacity.py','decoder_adapt.py')
    digests = {name:sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files}
    source = sha256(json.dumps(digests,sort_keys=True).encode()).hexdigest()[:16]
    out = RUNS/f'{args.stage}-{source}-{args.steps}'
    out.mkdir(exist_ok=True)
    pilot = RUNS/f'H58-{source}-5'/'done.json'
    if args.stage=='H59' and not pilot.is_file():
        raise ValueError('Matching H58 MPS pilot required before H59')
    stop = [False]

    def terminate(*_):
        stop[0] = True

    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,terminate)
    try:
        host_guard(device,deadline,swap)
        train, dev = datasets()
        held = [(r['id'], r['source'], source_sample(r)) for r in dev]
        held += [(f'affine_{DEV_START+i}','near_render',render(DEV_START+i,c)) for i,c in enumerate(HELD)]
        model, weight = model_cpu('b')
        model.to(device).requires_grad_(False)
        enc, *_ = features(model,held[0][2][0],device)
        dims = (enc['features'].shape[1],enc['cls'].shape[1])
        del enc
        seeds = SEEDS if args.stage=='H59' else SEEDS[:1]
        protocol = dict(source=source,files=digests,v5_code=code_identity(),weight=weight,
                        arms=list(ARMS),seeds=list(seeds),tokens=TOKENS,steps=args.steps,training=train,
                        development=dev,render_fit=[TRAIN_START,TRAIN_START+TRAIN_COUNT-1],
                        render_dev=[DEV_START,DEV_START+len(HELD)-1],limit=LIMIT,
                        rule='Matched trained heads with scale, free axial offset and focal-induced axial offset. Camera labels enter camera_joint training only.')
        path = out/'protocol.json'
        if path.is_file() and json.loads(path.read_text())!=protocol:
            raise ValueError('Frozen affine protocol changed on resume')
        if not path.is_file():
            save(path,protocol)
        if not (out/'baseline.json').is_file():
            save(out/'baseline.json',assess(model,None,'frozen',held,device))
        append_event(dict(stage=args.stage,status='started',source=source,epoch_s=time.time()))
        for seed in seeds:
            for arm in ARMS:
                if not run_arm(args,model,dims,train,held,seed,arm,out,device,deadline,swap,stop):
                    return 130
    except InterruptedError as error:
        print(str(error),flush=True)
        return 76
    rows = [dict(seed='',**row) for row in json.loads((out/'baseline.json').read_text())]
    curves = []
    for seed in seeds:
        for arm in ARMS:
            record = json.loads((out/f'{seed}-{arm}.json').read_text())
            rows.extend(dict(seed=seed,**row) for row in record['rows'])
            curves.extend(dict(seed=seed,arm=arm,**row) for row in record['curve'])
    for name, records in (('per_frame.csv',rows),('curves.csv',curves)):
        with (out/name).open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    done = dict(stage=args.stage,status='completed',source=source,wall_s=time.monotonic()-start,
                steps=args.steps,epoch_s=time.time(),command=list(argv),device=device.type)
    save(out/'done.json',done)
    append_event(done)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv), *argv))
