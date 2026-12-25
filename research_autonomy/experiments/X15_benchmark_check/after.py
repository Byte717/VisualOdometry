import json,sys,itertools; import numpy as np; sys.path.insert(0,sys.argv[1]); import gaps as G
o=json.load(open(sys.argv[1]+'/gaps_result.json'))
for t in ('seven','three'):
    P=o[t]['pairs']; v=np.array([p['visible'] for p in P.values()]); s=[p for p in P.values() if p['survives']]; c=[p for p in P.values() if not p['survives']]
    print(t,'visible median %.1f min %.1f max %.1f'%(np.median(v),v.min(),v.max()),'without depth_pro median %.1f'%np.median([p['visible'] for k,p in P.items() if 'depth_pro -' not in k]),'| smallest surviving %.1f largest chance %.1f'%(min(p['gap'] for p in s),max(p['gap'] for p in c)),'| survive',len(s))
    least={h:min((p['tip']['one'][h]['least'] or 9) for p in s) for h in o[t]['places']}; print('  least wrong factor over surviving pairs',{k:round(100*x,1) for k,x in least.items()},'no-figure sets together',min((p['tip']['unknown'] if isinstance(p['tip']['unknown'],float) else 9) for p in s)*100)
z=np.load(sys.argv[2],allow_pickle=False); ds,fn=z['ds'],z['fn']; R=z['runs'].tolist(); E=z['E'][:,[R.index(m) for m in G.MODELS]]; pl=np.array([G.place(a,b) for a,b in zip(ds.tolist(),fn.tolist())])
# after the fact: which set makes the range wide?
sh=[]
D={}
for h in G.SETS:
    i=ds==h; a=np.abs(E[i]); p=pl[i]; n,c=G.draws(p,np.random.default_rng([G.SEED,G.SETS.index(h)]),4000); t=np.array([a[p==q].sum(0) for q in n]); m=np.array([(p==q).sum() for q in n]); D[h]=((c@t)/(c@m)[:,None],len(n))
for a,b in itertools.combinations(range(8),2):
    u=np.array([np.var(D[h][0][:,a]-D[h][0][:,b])*D[h][1]/(D[h][1]-1) for h in G.SETS]); sh.append(u/u.sum())
print('after the fact, median share of the uncertainty by set',dict(zip(G.SETS,np.round(np.median(sh,0),2))))
