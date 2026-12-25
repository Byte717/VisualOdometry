import json, numpy as np
D='/private/tmp/claude-501/s/457653932754/scratchpad/x18s1/devpack/'
FAM=['arkv','av2','eth3d']
med=np.median
def look(m,u,v):
    H,W=m.shape
    return m[np.clip((v*H).astype(int),0,H-1),np.clip((u*W).astype(int),0,W-1)].astype(float)
data={}
for fi,f in enumerate(FAM):
    fr=[]
    for i,line in enumerate(open(D+f+'/index.jsonl')):
        j=json.loads(line); z_=np.load(D+f+'/'+j['file'])
        t=z_['truth_uvz'].astype(float); u,v,z=t[:,0],t[:,1],t[:,2]
        hw=z_['hw']; h,w=float(hw[0]),float(hw[1])
        pK=look(z_['moge2_K'],u,v); pU=look(z_['moge2_U'],u,v)
        ok=np.isfinite(z)&(z>0)&np.isfinite(pK)&(pK>0)&np.isfinite(pU)&(pU>0)
        u,v,z,pK,pU=u[ok],v[ok],z[ok],pK[ok],pU[ok]
        x,y=u*w,v*h
        zone=(np.abs(x-w/2)<=.075*w)&(np.abs(y-h/2)<=.075*w)
        d=np.hypot(x-w/2,y-h/2); n=int(np.argmin(d))
        rec=dict(place=j['scene'])
        for c,p in (('K',pK),('U',pU)):
            rec['e'+c]=med(np.log(p)-np.log(z))
            rec['Z1'+c]=np.log(med(p[zone]))-np.log(med(z[zone])) if zone.sum()>=5 else None
            rec['B1'+c]=np.log(p[n])-np.log(z[n]) if d[n]<=.03*w else None
        fr.append(rec)
    data[f]=fr
    pl=sorted({r['place'] for r in fr})
    print(f,len(fr),len(pl),'noZ1',sum(r['Z1K'] is None for r in fr),'noB1',sum(r['B1K'] is None for r in fr))

rng=np.random.default_rng(987123)
def score(f,fi,cls,cam,sig):
    fr=data[f]; out=[]
    for r in fr:
        e=r['e'+cam]; c=r[cls+cam]
        if c is None: out.append(abs(e) if cam=='K' else abs(e+.0407))
        elif sig==0: out.append(abs(e-c))
        else: out.append(np.mean(np.abs(e-(c-sig*rng.standard_normal(200)))))
    return np.array(out)

arms={}; places={}
for fi,f in enumerate(FAM):
    fr=data[f]; pl=sorted({r['place'] for r in fr}); P=np.array([pl.index(r['place']) for r in fr])
    places[f]=(P,len(pl))
    eK=np.array([r['eK'] for r in fr]); eU=np.array([r['eU'] for r in fr])
    cnt=np.bincount(P)
    wt=1/cnt[P]
    o=np.argsort(eK,kind='stable'); cw=np.cumsum(wt[o]); cfam=eK[o][np.searchsorted(cw,cw[-1]/2-1e-9)]
    cpl=np.array([med(eK[P==k]) for k in range(len(pl))])
    a={'R2':np.abs(eU+.0407),'R4':np.abs(eK),'R5':np.abs(eK-cfam),'R7':np.abs(eK-cpl[P])}
    a['KZ']=score(f,fi,'Z1','K',.02); a['UZ']=score(f,fi,'Z1','U',.02)
    a['KB']=score(f,fi,'B1','K',.02); a['UB']=score(f,fi,'B1','U',.02)
    a['KZ0']=score(f,fi,'Z1','K',0); a['junk']=score(f,fi,'Z1','K',.5)
    plc=[]
    for i,r in enumerate(fr):
        o_=[abs(r['eK']-fr[j]['Z1K']) for j in np.where(P==P[i])[0] if j!=i and fr[j]['Z1K'] is not None]
        plc.append(np.mean(o_) if o_ else abs(r['eK']))
    a['plc']=np.array(plc)
    arms[f]=a
    print(f,'cfam',cfam)
# bootstrap
B={}
for fi,f in enumerate(FAM):
    P,n=places[f]
    W=np.vstack([np.ones(n),np.random.default_rng([55,77,fi]).multinomial(n,np.ones(n)/n,size=2000)])
    for k,v in arms[f].items():
        pm=np.bincount(P,v)/np.bincount(P)
        B[f,k]=W@pm/n
    # R5 with the family constant refitted in each redraw
    eK=np.array([r['eK'] for r in data[f]]); cnt=np.bincount(P); o=np.argsort(eK,kind='stable')
    r5=[]
    for row in W:
        wt=row[P]/cnt[P]; cw=np.cumsum(wt[o]); c=eK[o][np.searchsorted(cw,cw[-1]/2-1e-9)]
        r5.append(row@(np.bincount(P,np.abs(eK-c))/cnt)/n)
    B[f,'R5r']=np.array(r5)
def pool(k,fs=FAM): return sum(B[f,k] for f in fs)/len(fs)
def fmt(x): lo,hi=np.percentile(x[1:],[2.5,97.5]); return f'{x[0]:.5f} [{lo:.5f}, {hi:.5f}]'
def D_(a,b,fs=FAM): return pool(a,fs)-pool(b,fs)
def G(a,b,fs=FAM): return 100*(1-pool(a,fs)/pool(b,fs))
for k in ['R2','R4','R5','R7','KZ','UZ','KB','UB','KZ0','plc','junk']:
    print(k,'pooled',fmt(pool(k)),' '.join(f'{f} {B[f,k][0]:.5f}' for f in FAM))
print('D KZ-R5',fmt(D_('KZ','R5')),'| refit',fmt(D_('KZ','R5r')))
for f in FAM: print(' gain KZ over R5',f,fmt(G('KZ','R5',[f])))
print('D UZ-R4',fmt(D_('UZ','R4')))
for fs in [FAM]+[[g for g in FAM if g!=f] for f in FAM]:
    print(fs,'gKZ',fmt(G('KZ','R4',fs)),'gKB',fmt(G('KB','R4',fs)),'DUZ-R4',fmt(D_('UZ','R4',fs)))
print('D KZ0-plc',fmt(D_('KZ0','plc')))
for f in FAM: print('D KZ0-plc',f,fmt(D_('KZ0','plc',[f])), 'junk gain',fmt(G('junk','R4',[f])))
