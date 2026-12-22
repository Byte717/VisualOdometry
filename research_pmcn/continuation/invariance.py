"""H08: transfer a real scale fit using paired, verifiable nuisance interventions."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from research_pmcn import data
from research_reset.models import moge_adapter as ma
from .activations import B_SHA
from .adversarial import CELLS, render
from .geometry import positive
from .resources import guard_thermal
from .run import RUNS, append_event, check, input_records, quality, save

ARMS = ('base_B','base_L','real_only','paired_uniform','paired_failure','paired_shuffled','synthetic_absolute')
PERTURBATIONS = ('dim','bright','chromatic','gamma')
WEIGHT = .35
L2 = .60
LIMIT = .45


def perturb(image, name):
    gains={'dim':(.55,.55,.55),'bright':(1.38,1.38,1.38),'chromatic':(1.4,.78,.61),'gamma':(1.,1.,1.)}
    out = np.clip(image * np.array(gains[name],dtype=np.float32)[:,None,None],0,1)
    if name=='gamma':
        out = out**2.1
    return out


def model_frame(model, image, tokens):
    with torch.inference_mode():
        enc = ma.encode(model, torch.from_numpy(image[None]), tokens)
        raw = ma.decode(model,enc)
        proposal = ma.recover_depth(raw['points'],raw['mask'],raw['log_scale'])
    depth = proposal['depth'][0].numpy()
    mask = proposal['valid'][0].numpy()
    return enc['cls'][0].numpy().copy(), np.where(mask,depth,0).astype(np.float32)


def execute_pairs(model, out, seed_range, tokens, deadline):
    cache=out/'cache'
    cache.mkdir(exist_ok=True)
    data_keys=[]
    for i,(source,cell,seed,mode) in enumerate(seed_range):
        if i%6==0:
            check(deadline)
            thermal=guard_thermal()
            print(f'H08 pairs {i}/{len(seed_range)} thermal={thermal}',flush=True)
        path=cache/f'{source}_{cell}_{seed}_{mode}_{tokens}.npz'
        if not path.exists():
            rgb, loggt = render(seed,cell)
            other=perturb(rgb,mode)
            x,a=model_frame(model,rgb,tokens)
            v,b=model_frame(model,other,tokens)
            valid=positive(a)&positive(b)
            if valid.sum() < 32:
                raise ValueError(f'Insufficient common synthetic support {cell} {seed}')
            ar=np.log(a[valid])
            br=np.log(b[valid])
            lg=loggt[valid]
            # A radiometric transformation preserves per-ray axial ground truth.
            # Regress the observed *whole-output* drift including any shape-head response.
            pack=dict(x=x,other=v,drift=float(np.median(br-ar)),
                      per_pixel_drift=float(np.abs(br-ar).mean()),target=float(np.median(lg-ar)),
                      other_target=float(np.median(lg-br)),gt_m=float(np.exp(lg.mean())),valid=int(valid.sum()))
            with path.with_suffix('.part').open('wb') as f:
                np.savez_compressed(f,**pack)
            path.with_suffix('.part').replace(path)
        with np.load(path,allow_pickle=False) as f:
            data_keys.append(dict({k:f[k] for k in f.files},source=source,cell=cell,seed=seed,perturbation=mode))
    return data_keys


def real_inputs(model,out,rows,deadline):
    cached={}
    for dataset in sorted({r.domain for r in rows if r.origin=='v5'}):
        with np.load(data.CACHE/f'features_A.vitb_{dataset}.npz',allow_pickle=False) as f:
            cached.update(zip(f['keys'],f['cls']))
    cohort=data.V5Cohort()
    cache=out/'cache'
    cache.mkdir(exist_ok=True)
    records=[]
    for i,row in enumerate(rows):
        if row.origin=='s9' or i%8==0:
            check(deadline)
            guard_thermal()
        path=cache/f'{row.sample_id}.npz'
        if not path.exists():
            rgb,K,a,b,gt,pick,x,y,p,q,n=input_records(row,cohort)
            if row.origin=='v5':
                signal=cached[row.sample_id]
                diff=0.
            else:
                from depthModelMax.v4.evaluation import feed_image
                image,_=feed_image(rgb,'common',None,torch.device('cpu'),short=384)
                # The archived B depth supplies the reconstruction. Only the
                # CLS token needs recomputing for remaining external views.
                with torch.inference_mode():
                    encoded=ma.encode(model,image[None],1800)
                    signal=encoded['cls'][0].numpy().copy()
                diff=-1.
            target=float(np.median(np.log(gt)-np.log(q)))
            with path.with_suffix('.part').open('wb') as f:
                np.savez_compressed(f,x=signal,p=q,primary=p,gt=gt,n=n,target=target,parity=diff)
            path.with_suffix('.part').replace(path)
        with np.load(path,allow_pickle=False) as f:
            records.append({k:f[k] for k in f.files})
    return records


def group_weights(indices,rows):
    count=Counter(rows[i].group for i in indices)
    strata={rows[i].group:rows[i].family for i in indices}
    by_family=Counter(strata.values())
    weights=np.array([1./by_family[rows[i].family]/count[rows[i].group] for i in indices])
    return weights/weights.sum()


def causal_fit(method, train, rows, records, pairs):
    # Dual-free ridge in a training-fold-only whitened CLS basis.  Pair
    # constraints can be evaluated counterfactually and do not need GT at test.
    X=np.stack([records[i]['x'] for i in train]).astype(float)
    y=np.array([records[i]['target'] for i in train])
    w=group_weights(train,rows)
    cls_mu=(X*w[:,None]).sum(axis=0)
    m=(y*w).sum()
    _,_,directions=np.linalg.svd((X-cls_mu)*np.sqrt(w[:,None]),full_matrices=False)
    V=directions[:48]
    z=np.einsum('nd,kd->nk',X-cls_mu,V)
    std=np.maximum(.15,np.sqrt((z**2*w[:,None]).sum(axis=0)))
    V=V/std[:,None]
    z=z/std
    train_matrix=np.einsum('ni,nj,n->ij',z,z,w)+L2*np.eye(len(V))
    rhs=np.einsum('ni,n,n->i',z,y-m,w)
    if method not in ('real_only','base_B','base_L'):
        ref=np.stack([a['x'] for a in pairs])
        alt=np.stack([a['other'] for a in pairs])
        difference=np.asarray([a['drift'] for a in pairs])
        if method=='synthetic_absolute':
            zs=np.einsum('nd,kd->nk',np.vstack((ref,alt))-cls_mu,V)
            target=np.asarray([x['target'] for x in pairs]+[x['other_target'] for x in pairs])-m
            weight=np.full(len(zs),1./len(zs))
        else:
            zs=np.einsum('nd,kd->nk',alt-ref,V)
            target=-difference
            weight=np.full(len(zs),1./len(zs))
            if method=='paired_shuffled':
                for cell in CELLS:
                    idx=[i for i,pair in enumerate(pairs) if pair['cell']==cell]
                    target[idx]=target[np.roll(idx,3)]
            elif method=='paired_failure':
                # Choose harder training variations without looking at any
                # real or synthetic test predictions.
                forecast=np.abs(difference)
                order=np.argsort(np.argsort(forecast))
                weight=.55*weight + .45*np.exp(2.*order/len(zs))/np.exp(2.*order/len(zs)).sum()
        train_matrix+=WEIGHT*np.einsum('ni,nj,n->ij',zs,zs,weight)
        rhs+=WEIGHT*np.einsum('ni,n,n->i',zs,target,weight)
    correction=np.linalg.solve(train_matrix,rhs)
    return np.einsum('kd,k->d',V,correction),cls_mu,float(m)


def predict(x,fit):
    if fit is None:
        return 0.
    coef,mean,offset=fit
    return float(np.clip(np.einsum('i,i->',coef,x-mean)+offset,-LIMIT,LIMIT))


def main(argc: int, *argv: str) -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs-per-cell',type=int,default=12)
    parser.add_argument('--seconds',type=int,default=2400)
    parser.add_argument('--tokens',type=int,default=520)
    args=parser.parse_args(argv[1:])
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started=time.monotonic()
    deadline=started+args.seconds
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H08-{source}-{args.pairs_per_cell}-{args.tokens}'
    out.mkdir(exist_ok=True)
    append_event(dict(stage='H08',status='started',source=source,epoch_s=time.time()))
    check(deadline)
    guard_thermal()
    model,meta=ma.load_moge2('moge2_vitb','cpu',verify=True)
    if meta['sha256']!=B_SHA:
        raise ValueError('Unexpected ViT-B weights')
    pairs_train=[('fit',cell,881_000_000+i*1_000+j,PERTURBATIONS[(i+j)%len(PERTURBATIONS)])
                 for i,cell in enumerate(CELLS) for j in range(args.pairs_per_cell)]
    held=('wide_deep','new_palette','occluding','extreme_fov','deep_relayout')
    pairs_test=[('test',cell,896_000_000+i*1_000+j,PERTURBATIONS[(i+j+1)%len(PERTURBATIONS)])
                for i,cell in enumerate(held) for j in range(12)]
    save(out/'plan.json',dict(train=pairs_train,held=pairs_test,token_count=args.tokens,
                              loss_weight=WEIGHT,l2=L2,max_log_correction=LIMIT,baseline_sha=B_SHA))
    pairs=execute_pairs(model,out,pairs_train+pairs_test,args.tokens,deadline)
    trial=pairs[len(pairs_train):]
    pairs=pairs[:len(pairs_train)]
    rows=data.index()
    records=real_inputs(model,out,rows,deadline)
    del model
    fields=['split','arm','id','family','domain','group','n','input_count','raw_absrel','aligned_absrel','delta1',
            'log_bias','correction','external_parity_error']
    with (out/'per_frame.csv').open('w',newline='') as stream,(out/'counterfactual.csv').open('w',newline='') as c:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        other=csv.DictWriter(c,fieldnames=['arm','seed','cell','perturbation','raw_log_drift','corrected_log_drift',
                                          'base_pixel_log_drift','paired_pixels'])
        other.writeheader()
        for name,tr,ts in data.real_folds(rows):
            check(deadline)
            guard_thermal()
            print(f'H08 {name} train={len(tr)} held={len(ts)}',flush=True)
            for arm in ARMS:
                fit=None if arm.startswith('base_') else causal_fit(arm,tr,rows,records,pairs)
                if fit is not None:
                    coeff,mean,offset=fit
                    np.savez(out/f'{name}-{arm}.npz',coeff=coeff,centre=mean,offset=offset)
                for i in ts:
                    r,rec=rows[i],records[i]
                    predicted=rec['primary'] if arm=='base_L' else rec['p']
                    dx=predict(rec['x'],fit)
                    raw,aligned,d1,bias=quality(rec['gt'],predicted,dx)
                    writer.writerow(dict(split=name,arm=arm,id=r.sample_id,family=r.family,domain=r.domain,group=r.group,
                                         n=len(predicted),input_count=int(rec['n']),raw_absrel=raw,aligned_absrel=aligned,
                                         delta1=d1,log_bias=bias,correction=dx,
                                         external_parity_error=float(rec['parity']) if rec['parity']>=0 else ''))
                if name=='external' and arm!='base_L':
                    for r in trial:
                        delta=float(r['drift'])+predict(r['other'],fit)-predict(r['x'],fit)
                        other.writerow(dict(arm=arm,seed=r['seed'],cell=r['cell'],perturbation=r['perturbation'],
                                            raw_log_drift=float(r['drift']),corrected_log_drift=delta,
                                            base_pixel_log_drift=float(r['per_pixel_drift']),paired_pixels=int(r['valid'])))
                stream.flush()
        c.flush()
    event=dict(stage='H08',status='completed',source=source,epoch_s=time.time(),wall_s=time.monotonic()-started,
               fit_pairs=len(pairs),held_pairs=len(trial),bytes_downloaded=0,tokens=args.tokens,command=list(argv),
               device='cpu',fitting_runs=8,arms=ARMS,baseline_sha=B_SHA)
    save(out/'done.json',event)
    append_event(event)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
