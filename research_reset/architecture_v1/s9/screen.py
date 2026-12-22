"""Matched nonlinear shape screens and a separate frequency-domain detail test."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
import torch.nn.functional as F

from . import data, experiment as ev


def graph():
    y,x = np.divmod(np.arange(ev.N),ev.W)
    steps = ((0,1),(1,0),(0,4),(3,0),(3,5),(3,-5))
    edges = {(int(i),int(j)) for dy,dx in steps
             for i,j in zip(np.arange(ev.N),(y+dy)*ev.W+x+dx)
             if 0 <= y[i]+dy < ev.H and 0 <= x[i]+dx < ev.W}
    left,right = map(np.array,zip(*sorted(edges)))
    a = np.eye(ev.N)[right]-np.eye(ev.N)[left]
    normal = np.einsum('ei,ej->ij',a,a) + np.ones((ev.N,ev.N))/ev.N
    solver = np.linalg.solve(normal,a.T)
    if not np.allclose(np.einsum('ie,ej->ij',solver,a),np.eye(ev.N)-1/ev.N,atol=1e-9):
        raise ArithmeticError('Disconnected graph or a gauge error')
    return torch.from_numpy(left),torch.from_numpy(right),torch.from_numpy(solver.T.astype(np.float32))


class ShapeDecoder(nn.Module):
    def __init__(self, width, relational=False):
        super().__init__()
        self.relational = relational
        hidden = 24 if relational else 48
        self.head = nn.Sequential(nn.Linear(width * (2 if relational else 1), hidden),
                                  nn.GELU(), nn.Linear(hidden,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.left,self.right,self.solve = graph()

    def forward(self,x):
        if self.relational:
            xi,xj = x[:,self.left],x[:,self.right]
            ij = self.head(torch.cat([xi,xj],dim=-1)).squeeze(-1)
            ji = self.head(torch.cat([xj,xi],dim=-1)).squeeze(-1)
            y = ((ij-ji)*.5) @ self.solve
        else:
            y = self.head(x).squeeze(-1)
        return y-y.mean(dim=1,keepdim=True)


def train(train_set, name, seed, steps, checkpoint):
    generator = np.random.default_rng(seed)
    torch.manual_seed(seed)
    use = 'geometry' if name.endswith('_geometry') else 'tokens'
    x = np.stack([s.inputs[use] for s in train_set])
    y = torch.from_numpy(np.stack([s.target for s in train_set]))
    valid = torch.from_numpy(np.stack([s.supervised for s in train_set]))
    weights = ev.train_weights(train_set)
    weights /= weights.sum()
    sd = np.sqrt(np.einsum('b,bnf,bnf->f',weights,x,x,optimize=False)/ev.N).clip(.02)
    x = torch.from_numpy((x/sd).astype(np.float32))
    net = ShapeDecoder(x.shape[-1], name.startswith('graph'))
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    start_loss = last_loss = None
    for step in range(steps):
        idx = generator.choice(len(train_set),8,p=weights)
        residual = net(x[idx])
        target, support = y[idx],valid[idx]
        count = support.sum(1,keepdim=True).clip(1)
        # Gauge chosen using labeled cells only in the loss, never in forward.
        err = residual-target
        err = err - (err*support).sum(1,keepdim=True)/count
        node_loss = (F.huber_loss(err,torch.zeros_like(err),reduction='none',delta=.06)
                     * support).sum(1)/count[:,0]
        loss = node_loss.mean()
        if name in ('direct_pairs','graph_pairs'):
            use_pair = support[:,ev.PA] & support[:,ev.PB]
            pair_error = err[:,ev.PB]-err[:,ev.PA]
            pair_loss = F.huber_loss(pair_error,torch.zeros_like(pair_error),reduction='none',delta=.06)
            loss = .5*loss + .5*((pair_loss*use_pair).sum(1)/use_pair.sum(1).clip(1)).mean()
        if not torch.isfinite(loss):
            raise ArithmeticError(f'Nonfinite loss: {name}, step {step}')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        last_loss = float(loss.detach())
        if start_loss is None:
            start_loss = last_loss
    torch.save({'model':net.state_dict(),'sd':torch.tensor(sd),'seed':seed,'steps':steps},checkpoint)
    return net.eval(),sd,use,{'parameters':sum(p.numel() for p in net.parameters()),
                             'first_loss':start_loss,'last_loss':last_loss}


def nonlinear(samples, args):
    results = []
    ckpt = data.SCRATCH/'screen_checkpoints'
    ckpt.mkdir(parents=True,exist_ok=True)
    arms = ('direct','direct_pairs','graph','graph_pairs','graph_geometry')
    for split, partition, held in ev.partitions(samples):
        train_set = [s for s, h in zip(samples,held) if not h and s.supervised.any()]
        test_set = [s for s, h in zip(samples,held) if h]
        for s in test_set:
            results.append(ev.score(s,'vitl',s.pred['vitl'],s.maps['vitl'],split))
        for seed in args.seeds:
            for name in arms:
                path = ckpt/f'{split}_{partition}_{name}_{seed}.pt'
                net,sd,use,series = train(train_set,name,seed,args.steps,path)
                print(json.dumps(dict(split=split,fold=partition,arm=name,seed=seed,
                                      train=len(train_set),test=len(test_set),**series)),flush=True)
                batch = torch.from_numpy((np.stack([s.inputs[use] for s in test_set])/sd).astype(np.float32))
                with torch.inference_mode():
                    delta = net(batch).numpy()
                for s,d in zip(test_set,delta):
                    results.append(ev.correction_score(s,name,d,split,seed))
    return results


def detail_delta(low, high, sigma):
    l,h = (ev.inpaint_log(z) for z in (low,high))
    difference = h-l
    detail = difference-gaussian_filter(difference,sigma=sigma,mode='reflect')
    return ev.centre(detail.reshape(-1)).reshape(l.shape)


def detail_scores(low, high):
    out = []
    for name,s in [('L1800',low),('L3600',high)]:
        out.append(ev.score(s,name,s.pred['vitl'],s.maps['vitl'],'detail'))
    for tag,reference,donor in [('lo_coarse',low,high),('hi_coarse',high,low)]:
        for sigma in (1.,3.,6.):
            change = detail_delta(reference.maps['vitl'],donor.maps['vitl'],sigma)
            y,x = np.divmod(reference.pick,reference.hw[1])
            unscaled = cv2.resize(change,reference.hw[::-1])[y,x]
            name = f'{tag}_sigma{int(sigma)}'
            out.append(ev.score(reference,name,reference.pred['vitl']*np.exp(unscaled),
                                reference.maps['vitl']*np.exp(change),'detail'))
    return out


def main(argc: int, *argv: str) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('nonlinear','detail'))
    parser.add_argument('--steps',type=int,default=64)
    parser.add_argument('--seeds',type=int,nargs='+',default=[251,252,253])
    parser.add_argument('--output',type=Path,default=data.HERE/'results')
    args = parser.parse_args(argv[1:])
    start = time.monotonic()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows,_ = data.cohort()
    if args.stage == 'detail':
        high = ev.read_samples(rows,data.D004)
        paired = {s.id:s for s in ev.read_samples({s.id:rows[s.id] for s in high})}
        scores = [r for hi in high for r in detail_scores(paired[hi.id],hi)]
        refs = ('L1800','L3600')
    else:
        scores = nonlinear(ev.read_samples(rows,require_features=True),args)
        refs = ('vitl','direct','direct_pairs')
    args.output.mkdir(parents=True,exist_ok=True)
    ev.csv_rows(args.output/f'{args.stage}_per_image.csv',scores)
    data.save_json(args.output/f'{args.stage}.json',ev.summary(scores,refs))
    print(json.dumps({'stage':args.stage,'records':len(scores),'wall_s':time.monotonic()-start}),flush=True)
    return 0


if __name__ == '__main__':
    argv = __import__('sys').argv
    exit(main(len(argv),*argv))
