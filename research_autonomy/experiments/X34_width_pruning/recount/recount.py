import json,numpy as np
import os; D=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'main1', '')   # path made relative when copied into the repo
A={};skip=0;dup=0
for l in open(D+'records.jsonl'):
    try: r=json.loads(l); a=r['arm'];i=r['id']
    except Exception: skip+=1; continue
    d=A.setdefault(a,{}); dup+=i in d; d[i]=r
c=json.load(open(D+'control.json'))
full=A['full'];ids=sorted(full)
keep={a:d for a,d in A.items() if set(d)==set(ids)}
print('skipped',skip,'dup',dup,'n full',len(ids),'kept',len(keep),sorted(keep),'dropped',{a:len(d) for a,d in A.items() if a not in keep})
pl=sorted({full[i]['place'] for i in ids});P=len(pl)
assert all(d[i]['place']==full[i]['place'] for d in keep.values() for i in ids)
cnt=np.array([sum(full[i]['place']==p for i in ids) for p in pl])
def S(a):return np.array([sum(keep[a][i]['K_absrel'] for i in ids if full[i]['place']==p) for p in pl])
def M(a):return float(np.mean([keep[a][i]['K_absrel'] for i in ids]))
nonfin=[a for a in keep if not np.isfinite(M(a))];print('places',P,'nonfinite',nonfin)
rng=np.random.default_rng(20261225)
W=np.array([np.bincount(rng.integers(0,21,21),minlength=21) for _ in range(10000)])
B=lambda a:(W@S(a))/(W@cnt)
ci=lambda x:np.percentile(x,[2.5,97.5]).round(6).tolist()
seeds=[s for s in ['W-R0+KD','W-R1+KD','W-R2+KD'] if s in keep]
X,U,Dn='W-F+KD','W-U+KD','W-D+KD'
for a in [X,U,Dn,*seeds,'full','W-F']:print(a,round(M(a),6),'x full %.2f'%(M(a)/M('full')),'bad %.5f'%(sum(keep[a][i]['K_bad'] for i in ids)/sum(keep[a][i]['K_n'] for i in ids)))
r=1-M(X)/M(U);rb=1-B(X)/B(U);du=B(Dn)-B(U)
Rm=np.mean([M(s) for s in seeds]);xr=B(X)-np.mean([B(s) for s in seeds],0)
print('seeds',seeds)
print('r',r,ci(rb));print('D-U',M(Dn)-M(U),ci(du));print('X-R',M(X)-Rm,ci(xr))
c1=r>=.10 and np.percentile(rb,2.5)>0;c2=np.percentile(du,2.5)>0
c3=all(M(X)<M(s) for s in seeds) and np.percentile(xr,97.5)<0
noise=np.percentile(xr,97.5)>=0
wr=lambda a:M(a)>=3*M('full')
wU=wr(U) or sum(keep[U][i]['K_bad'] for i in ids)/sum(keep[U][i]['K_n'] for i in ids)>.01
prof=wr(X) and all(wr(s) for s in seeds)
print('c1',c1,'c2',c2,'c3',c3,'noise',noise,'wreck X',wr(X),'U',wU,'R',[wr(s) for s in seeds],'prof',prof,'control',c['passed'],c['unit_ranks'],c['head_ranks'],c['unit_rank_limit'])
if not c['passed']:o='CONTROL FAILED'
elif prof and not wU:o='NEITHER (profile wrecks)'
elif prof:o='UNINFORMATIVE'
elif wU:o='KILL' if noise else 'UNINFORMATIVE (W-U wrecked)'
elif c1 and c2 and c3:o='PASS'
elif noise:o='KILL'
else:o='NEITHER'
print('OUTCOME',o)
print('WF/full',M('W-F')/M('full'),ci(B('W-F')/B('full')))
