import json,numpy as np
from score import *
V=json.load(open(R+'../verdict.json')); k=fit(); D=[]
def cmpv(n,mine,theirs,tol):
    d=np.abs(np.array(mine)-np.array(theirs)).max(); D.append((d,n,np.round(mine,4).tolist(),np.round(theirs,4).tolist(),d>tol))
def one(name,sets,theirs,d='panel',num=1,den=0,cons=(k,.0469)):
    T=table('block',list(cons),d,sets=sets); p=point(T); b=boot(T,10000,11)
    cmpv(name+' point',[p[den],p[num]],[theirs['old'],theirs['new']],1e-9); cmpv(name+' gain',[100*(1-p[num]/p[den])],[theirs['gain'][0]],1e-7); cmpv(name+' CI',np.percentile(100*(1-b[:,num]/b[:,den]),[2.5,97.5]),theirs['gain'][1:],.35)
cmpv('shift',[k],[V['shift']],1e-12)
bc=None
e=[];w=[]
for s in S7:
    rows,eo,_=P['panel'][s]; key=[str(s_block(s,r)) for r in rows]; n=C.Counter(key); e+=list(eo); w+=[1/len(n)/n[x] for x in key]
bc=-lad(np.array(e),np.array(w)); cmpv('best const',[bc],[V['best_constant']],1e-9)
for dd,src in(('panel',V),('panel_orig',V['original_photos_reported_only'])):
    for s in S7: one(f'{dd} {s}',[s],src['bench'][s],dd)
    for s in X: one(f'{dd} {s}',[s],src['fresh'][s],dd)
    one(f'{dd} macro',S7,src['macro'],dd); one(f'{dd} fresh macro',X,src['fresh_macro'],dd); one(f'{dd} over shift',S7,src['over_shift'],dd,den=2)
one('over .0469',S7,V['over_shift_refitted'],den=3); one('shift alone',S7,V['shift_alone'],num=2); one('best alone',S7,V['best_constant_alone'],num=2,cons=(bc,)); one('over best',S7,V['over_best_constant'],den=2,cons=(bc,))
for s in S7:
    T=table('block',[k],sets=[x for x in S7 if x!=s]); p=point(T); b=boot(T,10000,11); cmpv('without '+s,[100*(1-p[1]/p[0])],V['macro_without'][s][:1],1e-7); cmpv('without '+s+' CI',np.percentile(100*(1-b[:,1]/b[:,0]),[2.5,97.5]),V['macro_without'][s][1:],.35)
cmpv('per seed',[100*(1-point(table('block',[k],seeds=(j,)))[1]/point(table('block',[k]))[0]) for j in range(3)],V['macro_per_seed'],1e-7)
rows,eo,en=G; GM={}
for f in sorted({r['family'] for r in rows}):
    ix=[i for i,r in enumerate(rows) if r['family']==f and r['role']=='gate']; GM[f]=agg([rows[i]['scene'] for i in ix],[np.abs(eo[ix]),np.abs(en[ix]).mean(1)])[0]; m=GM[f].mean(0); cmpv('gate '+f,m,[V['gate'][f]['old'],V['gate'][f]['new']],1e-9); cmpv('gate sites '+f,[len(GM[f])],[V['gate'][f]['sites']],0)
kn=['ARKitScenes','Argoverse2','Hypersim','TartanAirV2']
for n,F in(('families MoGe-2 trained on',kn),('other families',[f for f in GM if f not in kn])): m=np.mean([GM[f].mean(0) for f in F],0); cmpv('split '+n,m,[V['gate_split'][n]['old'],V['gate_split'][n]['new']],1e-9)
for d,n,a,b,x in sorted(D,key=lambda t:-t[0]):
    if x or 'CI' in n and d>.15: print('DIFF' if x else 'mc  ',n,'%.3g'%d,a,b)
print(len(D),'numbers groups compared; beyond tolerance',sum(x[4] for x in D)); print('largest non-CI diff',max(x[0] for x in D if 'CI' not in x[1]))
