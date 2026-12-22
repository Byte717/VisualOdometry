"""H38 compare supervised expected loss and verified-reward token allocation."""

import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from ..run import RUNS, append_event, check, save
from .compute_actions import ACTIONS

METHODS=('expected_loss','policy_gradient')
SEEDS=(423,711,1627)
STEPS=500
BATCH=16
ROLLOUTS=4
CONTEXT_WIDTH=32


class Allocation(nn.Module):
    def __init__(self, main, observed):
        super().__init__()
        self.select=nn.Sequential(nn.Linear(main,CONTEXT_WIDTH),nn.SiLU(),nn.Linear(CONTEXT_WIDTH,2))
        self.crop=nn.Sequential(nn.Linear(main+observed,CONTEXT_WIDTH),nn.SiLU(),nn.Linear(CONTEXT_WIDTH,3))
        for module in (self.select,self.crop):
            nn.init.zeros_(module[-1].weight)
            nn.init.zeros_(module[-1].bias)

    def probabilities(self, before, after):
        early=self.select(before).softmax(-1)
        later=self.crop(torch.cat((before,after),1)).softmax(-1)
        return torch.cat((early[:,:1],early[:,1:]*later),1)

    @torch.inference_mode()
    def choose(self,before,after):
        # The first decision has no access to outcomes of the crop action.
        first=self.select(before).argmax(1)
        choice=first.clone()
        viewed=first==1
        if viewed.any():
            image=torch.cat((before[viewed],after[viewed]),1)
            choice[viewed]=1+self.crop(image).argmax(1)
        return choice.numpy()


def panels(examples):
    development=[i for i,e in enumerate(examples) if e['actions'][0]['split']=='development']
    by_family=defaultdict(list)
    by_scene=defaultdict(list)
    external=defaultdict(list)
    for i,e in enumerate(examples):
        record=e['actions'][0]
        if i in development:
            by_family[record['family']].append(i)
            key=record['family']+'/'+record['group']
            by_scene[key].append(i)
        else:
            external[record['split']].append(i)
    for family in sorted(by_family):
        test=by_family[family]
        yield f'family_{family}','family',sorted(set(development)-set(test)),test
    for fold in range(3):
        test=[i for key,idx in by_scene.items() if int(sha256(('H38:'+key).encode()).hexdigest()[:8],16)%3==fold for i in idx]
        yield f'scene_{fold}','scene',sorted(set(development)-set(test)),test
    # One full development fit serves all external cohorts. Reusing this fit
    # prevents replay scores from influencing training duration or rank.
    test=[i for indices in external.values() for i in indices]
    yield 'fixed_external','external',development,test


def inputs(examples):
    main=torch.tensor([e['context'] for e in examples],dtype=torch.float32)
    branch=torch.tensor([e['crop_context'] for e in examples],dtype=torch.float32)
    data=[{r['arm']:r for r in e['actions']} for e in examples]
    error=torch.tensor([[r[a]['raw_absrel'] for a in ACTIONS] for r in data],dtype=torch.float32)
    if not all(torch.isfinite(a).all() for a in (main,branch,error)):
        raise ValueError('Non-finite measured inputs or verified rewards')
    return main,branch,error,data


def normalize(x,ids):
    shift=x[ids].mean(0)
    scale=x[ids].std(0,unbiased=False).clamp_min(.025)
    return ((x-shift)/scale).clamp(-8.,8.),shift,scale


def fit(algorithm,seed,fold,indices,x,c,reward,deadline):
    torch.manual_seed(seed)
    a,am,asd=normalize(x,indices)
    b,bm,bsd=normalize(c,indices)
    model=Allocation(a.shape[1],b.shape[1])
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.02,foreach=False)
    rng=np.random.default_rng(np.random.SeedSequence([seed,int(sha256(fold.encode()).hexdigest()[:8],16)]))
    rng_sample=torch.Generator().manual_seed(seed+700)
    history=[]
    for step in range(STEPS):
        if step%60==0:
            check(deadline)
        cells=rng.choice(indices,size=BATCH,replace=True)
        y=reward[cells]
        p=model.probabilities(a[cells],b[cells])
        logp=p.clamp_min(1e-10).log()
        entropy=-(p*logp).sum(1).mean()
        expected=(p*y).sum(1).mean()
        if algorithm=='expected_loss':
            objective=expected
        else:
            target=torch.multinomial(p.detach(),ROLLOUTS,replacement=True,generator=rng_sample)
            action_loss=y.gather(1,target)
            advantage=action_loss-y.mean(1,keepdim=True)
            objective=(logp.gather(1,target)*advantage).mean()
        loss=4.*objective-.008*entropy
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        if step%10==0 or step+1==STEPS:
            history.append(dict(step=step+1,train_expected=float(expected.detach()),
                                entropy=float(entropy.detach()),grad=float(norm.detach())))
    return model.eval(),(a,b),dict(before_mean=am,before_std=asd,crop_mean=bm,crop_std=bsd),history


def main(argc: int,*argv: str)->int:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    manifests=list(RUNS.glob('H37-*/done.json'))
    if len(manifests)!=1:
        raise ValueError('H38 requires one complete H37 action panel')
    previous=manifests[0].parent
    start=time.monotonic()
    deadline=start+2700
    source=sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    out=RUNS/f'H38-{source}'
    out.mkdir(exist_ok=True)
    files=sorted((previous/'frames').glob('*.json'))
    examples=[json.loads(f.read_text()) for f in files]
    x,c,errors,results=inputs(examples)
    split_table=list(panels(examples))
    save(out/'protocol.json',dict(source=source,source_panel=previous.name,steps=STEPS,batch=BATCH,
                                  rollouts=ROLLOUTS,seeds=SEEDS,methods=METHODS,
                                  folds={name:dict(train=[files[i].stem for i in train],
                                                   evaluation=[files[i].stem for i in test])
                                         for name,_,train,test in split_table},
                                  policy='Common RGB context for first action. Crop geometry context only on the crop branch.'))
    append_event(dict(stage='H38',status='started',source=source,epoch_s=time.time()))
    for fold,split,train,test in split_table:
        for seed in SEEDS:
            for method in METHODS:
                tag=f'{fold}-{seed}-{method}'
                path=out/f'{tag}.json'
                if path.exists():
                    continue
                policy,(xb,xc),norm,curve=fit(method,seed,fold,train,x,c,errors,deadline)
                decisions=policy.choose(xb[test],xc[test])
                outcomes=[]
                for i,decision in zip(test,decisions):
                    action=ACTIONS[decision]
                    value=results[i][action]
                    cohort=split if split!='external' else value['split']
                    outcomes.append(dict(value,split=cohort,arm=method,chosen_action=action,seed=seed,fold=fold))
                checkpoint=out/f'{tag}.pt'
                tmp=checkpoint.with_suffix('.part')
                torch.save(dict(state=policy.state_dict(),normalization=norm),tmp)
                tmp.replace(checkpoint)
                save(path,dict(rows=outcomes,curve=curve))
                print(f'H38 {fold} {seed} {method} {np.mean([r["raw_absrel"] for r in outcomes]):.5f}',flush=True)
    rows=[]
    curves=[]
    for fold,split,train,test in split_table:
        for k in test:
            for name in results[k].keys():
                value=results[k][name]
                cohort=split if split!='external' else value['split']
                rows.append(dict(value,split=cohort,arm=name,chosen_action=name,seed='',fold=fold))
        for seed in SEEDS:
            for method in METHODS:
                saved=json.loads((out/f'{fold}-{seed}-{method}.json').read_text())
                rows.extend(saved['rows'])
                curves.extend(dict(fold=fold,seed=seed,algorithm=method,**r) for r in saved['curve'])
    for path,data in (('per_frame.csv',rows),('curves.csv',curves)):
        with (out/path).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    record=dict(stage='H38',status='completed',source=source,wall_s=time.monotonic()-start,
                epoch_s=time.time(),folds=len(split_table),command=list(argv))
    save(out/'done.json',record)
    append_event(record)
    return 0


if __name__=='__main__':
    argv=__import__('sys').argv
    exit(main(len(argv),*argv))
