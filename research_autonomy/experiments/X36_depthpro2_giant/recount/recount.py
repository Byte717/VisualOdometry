import numpy as np, json, gzip
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/'
z=np.load(R+'dimed_errors/errors_44runs.npz')
E,runs,ds,fn,pl=z['E'],[str(r) for r in z['runs']],z['ds'].astype(str),z['fn'].astype(str),z['pl'].astype(str)
N=len(ds); SETS=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']
key={(ds[i],fn[i]):i for i in range(N)}; assert len(key)==N
place=np.array([str(int(''.join([c for c in f] ) if f.isdigit() else __import__('re').findall(r'\d+',f)[-1])//8) if s=='NYUv2'
                else str(int(f.split('/')[1])//80) if s=='DDAD' else p for s,f,p in zip(ds,fn,pl)])
recs={}; dup=0; unus={}; raw=[]
for path,op in ((R+'x36/depthpro2_h_1.jsonl',open),(R+'x36/depthpro2_h_2.jsonl',open),(R+'x22/records.jsonl.gz',lambda p:gzip.open(p,'rt'))):
    for line in op(path):
        r=json.loads(line)
        if r['model'] not in ('depthpro2_h','moge2') or r['cam'] not in ('U','K'): continue
        if (r['model']=='moge2') != ('x22' in path): continue
        k=(r['model'],r['frame'],r['cam'],r['set'],str(r['id'])); assert (r['set'],str(r['id'])) in key,k
        dup+=k in recs
        bad=r['e'] is None or r['n']<0.99*r['n_truth']
        recs[k]=None if bad else r['e']
        if bad: unus[k]=(r['e'],r['n'],r['n_truth'])
print('duplicates',dup)
MOD=['depthpro2_h','moge2']
npz={(m,c):E[:,runs.index(m+('_withK' if c=='K' else ''))] for m in MOD for c in 'UK'}
# whole-photo vectors
W={}; miss={}; bad={}
for m in MOD:
    for c in 'UK':
        v=np.full(N,np.nan)
        for i in range(N):
            if ds[i]=='DIODE': v[i]=npz[m,c][i]; continue
            k=(m,'W',c,ds[i],fn[i])
            if k not in recs: miss.setdefault((m,c),[]).append(ds[i])
            elif recs[k] is None: bad.setdefault((m,c),[]).append(ds[i])
            else: v[i]=recs[k]
        W[m,c]=v
print('missing W records',{k:len(v) for k,v in miss.items()} or 0)
print('unusable W records',{k:len(v) for k,v in bad.items()} or 0, '| unusable all frames (U,K)',len(unus))
use=np.ones(N,bool)
for m in MOD: use&=np.isfinite(W[m,'K'])&np.isfinite(npz[m,'K'])
print('used per set (K)',{s:int((use&(ds==s)).sum()) for s in SETS},'total',int(use.sum()))
def pm(v,s):  # place means
    m=use&(ds==s); u,inv=np.unique(place[m],return_inverse=True)
    return np.bincount(inv,v[m])/np.bincount(inv)
P={(fr,m,s):pm(np.abs(x[m,'K']),s) for fr,x in (('W',W),('L',npz)) for m in MOD for s in SETS}
S={(fr,m,s):pm(x[m,'K'],s) for fr,x in (('W',W),('L',npz)) for m in MOD for s in SETS}
print('places per set',{s:len(P['W','moge2',s]) for s in SETS})
def boot(seed,B=10000):
    g=np.random.default_rng(seed); out={}
    for s in SETS:
        n=len(P['W','moge2',s]); idx=g.integers(0,n,(B,n))
        for fr in 'WL':
            for m in MOD: out[fr,m,s]=P[fr,m,s][idx].mean(1)
    return out
B=boot(20261225)
def gain(src,fr,sets): 
    return 100*(1-np.mean([src[fr,'depthpro2_h',s] for s in sets],0)/np.mean([src[fr,'moge2',s] for s in sets],0))
pt={k:v.mean() for k,v in P.items()}
def cls(lo,hi): return 'ahead' if lo>0 else 'behind' if hi<0 else 'not shown'
def line(fr,sets,b=B):
    lo,hi=np.percentile(gain(b,fr,sets),[2.5,97.5])
    sc=[np.mean([pt[fr,m,s] for s in sets]) for m in MOD]
    return f'gain {gain(pt,fr,sets):.1f} [{lo:.1f}, {hi:.1f}] {cls(lo,hi)} | giant {sc[0]:.3f} moge2 {sc[1]:.3f}'
print('1 whole',line('W',SETS))
ends=[]; cl=[]
for sd in range(1,21):
    lo,hi=np.percentile(gain(boot(sd),'W',SETS),[2.5,97.5]); ends.append((lo,hi)); cl.append(cls(lo,hi))
e=np.array(ends); print('  20 seeds',{c:cl.count(c) for c in set(cl)},f'low {e[:,0].min():.2f}..{e[:,0].max():.2f} high {e[:,1].min():.2f}..{e[:,1].max():.2f}')
for s in SETS: print('2 without',s,line('W',[x for x in SETS if x!=s]))
print('3 cut',line('L',SETS))
d=gain(B,'W',SETS)-gain(B,'L',SETS); lo,hi=np.percentile(d,[2.5,97.5])
print(f"4 whole-cut {gain(pt,'W',SETS)-gain(pt,'L',SETS):.1f} [{lo:.1f}, {hi:.1f}]")
for s in SETS:
    for fr,nm in (('W','whole'),('L','cut')):
        print(f"5 {s:8s}{nm:6s} |e| giant {pt[fr,'depthpro2_h',s]:.3f} moge2 {pt[fr,'moge2',s]:.3f} signed giant {S[fr,'depthpro2_h',s].mean():+.3f} moge2 {S[fr,'moge2',s].mean():+.3f}", line(fr,[s]).split('|')[0] if fr=='W' else f"(gain {gain(pt,fr,[s]):.1f})")
x=np.array([np.log(pt['W','depthpro2_h',s]/pt['W','moge2',s]) for s in SETS])
print('6 ln ratios',{s:round(float(v),3) for s,v in zip(SETS,x)})
h=2.4469*x.std(ddof=1)/np.sqrt(7); g=lambda v:100*(1-np.exp(v))
print(f'  gain {g(x.mean()):.1f} low {g(x.mean()+h):.1f} high {g(x.mean()-h):.1f}; giant better in {(x<0).sum()}/7')
for c in 'UK':
    d={}
    for (m,fr,cam,s,i),v in recs.items():
        if m=='depthpro2_h' and fr=='L' and cam==c:
            d.setdefault(s,[]).append(np.nan if v is None else abs(v-npz[m,c][key[s,i]]))
    a=np.concatenate([d[s] for s in d])
    print(f'7 {c} n={len(a)} unusable={int(np.isnan(a).sum())} median all {np.nanmedian(a):.5f};',' '.join(f'{s} {np.nanmedian(d[s]):.5f}(n{len(d[s])})' for s in SETS if s in d))
