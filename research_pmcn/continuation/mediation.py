"""H11: matched-token interventions before the frozen depth decoder."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from research_reset.models import moge_adapter as ma
from .activations import B_SHA
from .adversarial import render
from .resources import guard_thermal
from .run import RUNS, append_event, check, save

LAYERS = (2, 6, 11)
CONDITIONS = ('wide', 'deep', 'new_palette')
SEEDS = (1402, 2493, 3583, 4684, 5226, 47902)


def layers(model):
    blocks = model.encoder.backbone.blocks
    if type(blocks[0]).__name__ == 'BlockChunk':
        return [b for chunk in blocks for b in chunk if not isinstance(b,nn.Identity)]
    return list(blocks)


def extract(model,image,tokens,targets):
    cache = {}

    def remember(key):
        def save_output(module, inputs, output):
            if output.ndim != 3:
                raise ValueError(f'Unexpected token rank in block {key}')
            cache[key] = output.detach().clone()
        return save_output

    hook = [block.register_forward_hook(remember(i)) for i,block in targets.items()]
    try:
        encoded = ma.encode(model,torch.from_numpy(image[None]),tokens)
    finally:
        for handle in hook:
            handle.remove()
    return encoded,cache


def patched(model,image,tokens,block,donor,region,count,control=False):
    location = slice(0,1) if region=='cls' else slice(-count,None)

    def intervene(module,inputs,output):
        value = output.clone()
        delta = donor[:,location]-output[:,location]
        if control:
            # Fixed channel permutation, always with the same norm as the
            # physically paired donor change on the intervened token set.
            table = torch.randperm(delta.shape[-1],generator=torch.Generator().manual_seed(707))
            delta = delta[...,table]
        value[:,location] += delta
        return value

    hook=block.register_forward_hook(intervene)
    try:
        enc=ma.encode(model,torch.from_numpy(image[None]),tokens)
    finally:
        hook.remove()
    return enc


def effects(model,ev,baseline,initial):
    now = ma.decode(model,ev)
    current = ma.recover_depth(now['points'],now['mask'],now['log_scale'])
    mask = current['valid'] & baseline['valid']
    dz = current['depth'][mask].log()-baseline['depth'][mask].log()
    if not len(dz):
        raise ArithmeticError('No valid common predictions under intervention')
    align = dz-dz.median()
    return dict(scale=float(now['log_scale'][0]-initial['log_scale'][0]),
                camera=float((current['focal']/baseline['focal']).log()[0]),
                shape=float(align.abs().mean()),total_log_depth=float(dz.abs().mean()),
                z_shift=float(current['shift'][0]-baseline['shift'][0]),
                n=int(mask.sum()))


def main(argc: int,*argv: str)->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens',type=int,default=200)
    parser.add_argument('--seconds',type=int,default=900)
    args=parser.parse_args(argv[1:])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    deadline=start+args.seconds
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H11-{source}-{args.tokens}'
    out.mkdir(exist_ok=True)
    if (out/'done.json').is_file():
        return 0
    append_event(dict(stage='H11',status='started',source=source,epoch_s=time.time()))
    check(deadline)
    guard_thermal()
    model,meta=ma.load_moge2('moge2_vitb','cpu',verify=True)
    if meta['sha256']!=B_SHA:
        raise ValueError('Unexpected ViT-B checkpoint')
    blocks=layers(model)
    if len(blocks)!=12:
        raise ValueError(f'Unexpected backbone block count {len(blocks)}')
    sites={i:blocks[i] for i in LAYERS}
    fields=('seed','condition','layer','role','mode','scale','camera','shape','total_log_depth','z_shift','n')
    result=out/'interventions.csv'
    existing=set()
    if result.exists():
        with result.open(newline='') as file:
            existing={(int(r['seed']),r['condition'],int(r['layer']),r['role'],r['mode'])
                      for r in csv.DictReader(file)}
    with result.open('a',newline='') as file, torch.inference_mode():
        writer=csv.DictWriter(file,fieldnames=fields)
        if not existing:
            writer.writeheader()
        for seed in SEEDS:
            check(deadline)
            guard_thermal()
            original,gt=render(seed,'ordinary')
            base,_=extract(model,original,args.tokens,{})
            initial=ma.decode(model,base)
            reconstructed=ma.recover_depth(initial['points'],initial['mask'],initial['log_scale'])
            n=base['base_h']*base['base_w']
            for condition in CONDITIONS:
                print(f'H11 {seed} {condition}',flush=True)
                foreign,changed=render(seed,condition)
                if condition=='new_palette':
                    np.testing.assert_array_equal(gt,changed)
                donor,cache=extract(model,foreign,args.tokens,sites)
                if (seed,condition,-1,'image','donor') not in existing:
                    writer.writerow(dict(seed=seed,condition=condition,layer=-1,role='image',mode='donor',
                                         **effects(model,donor,reconstructed,initial)))
                for layer,block in sites.items():
                    for role in ('cls','patches'):
                        for mode in ('interchange','channel_control'):
                            if (seed,condition,layer,role,mode) in existing:
                                continue
                            enc=patched(model,original,args.tokens,block,cache[layer],role,n,mode=='channel_control')
                            output=effects(model,enc,reconstructed,initial)
                            if layer==11 and role=='cls' and mode=='interchange':
                                np.testing.assert_allclose(enc['cls'].numpy(),donor['cls'].numpy(),rtol=2e-6,atol=3e-6)
                                assert output['shape'] < 5e-6
                            writer.writerow(dict(seed=seed,condition=condition,layer=layer,role=role,mode=mode,**output))
                    file.flush()
    event=dict(stage='H11',status='completed',source=source,epoch_s=time.time(),wall_s=time.monotonic()-start,
               token_budget=args.tokens,blocks=LAYERS,seeds=SEEDS,conditions=CONDITIONS,
               baseline_sha=B_SHA,bytes_downloaded=0,command=list(argv))
    save(out/'done.json',event)
    append_event(event)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
