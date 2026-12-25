import sys, csv, itertools
import numpy as np
R='/Users/<owner>/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy'
sys.path.insert(0,R+'/code/x12'); sys.dont_write_bytecode=True
import e28_without_diode as D, e28_without_diode_2 as D2
S7=D.SEVEN; M=['depth_pro','depthpro2','foundationgeo','metricanything_pointmap','moge2','moge3','unidepth_v2','unik3d']
E,ds,pl,own,bad=D.read_public(); A=np.abs
# G1
Q={m:np.mean([A(E[m][ds==s]).mean() for s in S7]) for m in M}
rows=list(csv.DictReader(open(R+'/experiments/X15_benchmark_check/pairs.csv')))
keys=list(rows[0]); names=keys[:2]; diffs=[]
NM={'Depth Pro':'depth_pro','Depth Pro 2':'depthpro2','FoundationGeo':'foundationgeo','MetricAnything':'metricanything_pointmap','MoGe-2':'moge2','MoGe-3':'moge3','UniDepthV2':'unidepth_v2','UniK3D':'unik3d'}
print(len(rows),sorted({r[k] for r in rows for k in names}))
for r in rows:
    a,b=NM[r[names[0]]],NM[r[names[1]]]
    diffs.append(abs(100*abs(Q[a]-Q[b])/max(Q[a],Q[b])-float(r['gap7_%'])))
print('keys',keys,'G1 n',len(diffs),'max',max(diffs))
P=D.means(np.stack([A(E[m]) for m in M],1),ds,pl); mm=D.mean(P,S7)
oc={m:D2.own_constant(E[m],ds,pl,S7,D.DRAWS) for m in M}
q=lambda x:(x[0],*np.percentile(x[1:],[2.5,97.5]))
f=lambda t:f'{t[0]:.2f} [{t[1]:.2f},{t[2]:.2f}]'
g={m:q(100*(1-oc[m][0]/mm[:,i])) for i,m in enumerate(M)}
o4=lambda m:D2.own_constant(E[m],ds,pl,S7,4000)[0]
L12=q(100*(1-o4('unik3d')/o4('moge2')))
print('G2 L05',f(g['moge2']),'L12',f(L12))
share={}; lost={}
for i,b in enumerate(M):
    o=oc[b][0]; S=[];ab=[];un=[];new=[];border=[];kept=[];detail=[]
    for j,r in enumerate(M):
        if r==b: continue
        raw=q(100*(1-mm[:,j]/mm[:,i])); cor=q(100*(1-mm[:,j]/o))
        if abs(raw[1])<=1 or (raw[1]>0 and abs(cor[1])<=1): border.append((r,round(raw[1],2),round(cor[1],2)))
        if raw[1]>0:
            S.append(r); detail.append(f'{r}: raw {f(raw)} cor {f(cor)}')
            if not cor[1]>0: (ab if cor[0]<=6.85 else un).append(r)
            else: kept.append(r)
        elif cor[1]>0: new.append(r)
    share[b]=len(ab)/len(S) if S else None; lost[b]=len(ab)
    # C1
    k=oc[b][1]; pb=E[b].copy()
    for s in S7: pb[ds==s]+=k[s]
    c1=100*(1-D.mean(D.means(A(pb)[:,None],ds,pl),S7)[0,0]/o[0])
    print(f'\n{b}: gain {f(g[b])} |S|={len(S)} S={S}\n  absorbed={ab}\n  unresolved={un}\n  still shown={kept} new={new} share={share[b]} border={border} C1={c1:.1e}')
    for d in detail: print('    ',d)
# classify
el={b:v for b,v in share.items() if v is not None}
rank=1+sum(v>el['moge2'] for v in el.values()) if 'moge2' in el else None
nlose=sum(lost[b]>0 for b in el); nhalf=sum(v>=.5 for v in el.values())
if len(M)-len(el)>=5: c='KILLED'
elif rank is None: c='NOT ANSWERED'
elif rank<=2 or nlose<3: c='NARROW'
elif nhalf>=5 and rank>1: c='GENERALIZES'
else: c='IN BETWEEN'
print('\neligible',len(el),'moge2 share',share['moge2'],'rank',rank,'lose',nlose,'half+',nhalf,'gen_cond',nhalf>=5 and rank!=1,'class',c)
# controls
def size(v): return np.mean([ (lambda j,c:(np.bincount(j,A(v[ds==s]))/c).mean())(*np.unique(pl[ds==s],return_inverse=True,return_counts=True)[1:]) for s in S7])
idx={s:np.flatnonzero(ds==s) for s in S7}
assert abs(size(E['moge2'])-mm[0,M.index('moge2')])<1e-12
rng=np.random.default_rng(20261225); cal=np.random.default_rng(20261226); T=[];F=[]
for b in M:
    o0=oc[b][0][0]; base=E[b].copy()
    for s in S7: base[idx[s]]+=oc[b][1][s]
    don=[r for r in M if r!=b]; eta={}; C={}
    for r in don:
        h=E[r]-E[b]
        for s in S7: h[idx[s]]-=h[idx[s]].mean()
        eta[r]=h
    def shuf(h,g_):
        x=h.copy()
        for s in S7: x[idx[s]]=g_.permutation(h[idx[s]])
        return x
    for r in don: C[r]=np.mean([size(base+shuf(eta[r],cal)) for _ in range(20)])
    t=[];fa=[]
    for n in range(200):
        r=don[n%7]; z=base+shuf(eta[r],rng); m=size(z)
        t.append(100*(1-(o0/C[r])*m/o0)<=6.85)
        fa.append(100*(1-(1-.137)*(o0/C[r])*m/o0)<=6.85)
    print(f'{b} true {np.mean(t):.3f} false {np.mean(fa):.3f}'); T+=t;F+=fa
print('pooled true',np.mean(T),'false',np.mean(F))
