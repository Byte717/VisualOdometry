# editor's own recount from stored per-photo errors; locked ETH3D rows skipped by name before parsing
import gzip,hashlib,json,re,numpy as np
D='/private/tmp/claude-501/s/926784174036/scratchpad/dimed/results/main/'
B='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/experiments/R2/gate1_records/'
S7=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']
lock=lambda s:int(hashlib.sha256(f'v6split1:eth3d:{s}'.encode()).hexdigest(),16)%100>=80
def pl(f,n):
    p=n.split('/')
    if f in('KITTI','ETH3D'): return p[0]
    if f=='NYUv2': return int(re.findall(r'\d+',n)[-1])//8
    if f=='DDAD': return int(p[1])//80
    if f=='HAMMER': return re.match(r'scene\d+',p[0]).group(0)
    if f=='DIODE': return '/'.join(p[1:4])
    return n
def rd(run):
    o={}
    for f in S7:
        for l in open(D+run+'/'+f+'.jsonl'):
            n=re.search(r'"filename": ?"([^"]+)"',l[:400]).group(1)
            if f=='ETH3D' and lock(n.split('/')[0]): continue
            s=json.loads(l)['metric_scale']; o[f,n]=-np.log(s) if s and s>0 else np.nan
    return o
M=['moge2','metricanything_pointmap','unidepth_v2','unik3d','foundationgeo','depthpro2','depthpro2_h']
def build(suf):
    R={}
    for m in M: R[m]=rd(m+suf)
    ks=sorted(R['moge2']); T={}
    for k in ks: T.setdefault(k[0],{}).setdefault(pl(*k),[]).append([R[m].get(k,np.nan) for m in M])
    return {f:[np.array(v) for v in g.values()] for f,g in T.items()}
def gate(arm):
    out={}
    for z,nm in(('zedd','ZEDD'),('rellis','RELLIS-3D'),('fiord','FIORD')):
        T={}
        for l in gzip.open(B+z+'.jsonl.gz','rt'):
            r=json.loads(l); T.setdefault((r['scene'],r['id']),{})[r['arm']]=r['e_med']
        S={}
        for (s,i),v in T.items(): S.setdefault(s,[]).append([v.get(m+arm,np.nan) for m in M[:5]+['ensemble']])
        out[nm]=[np.array(v) for v in S.values()]
    return out
rms=lambda x:np.sqrt(np.mean(x*x))
def c(a,b): return 2*np.mean(a*b)/(np.mean(a*a)+np.mean(b*b))
rk=lambda x:x.argsort().argsort().astype(float)
if __name__=='__main__':
    rng=np.random.default_rng(77)
    U=build(''); U.update(gate('/U')); K=build('_withK'); K.update(gate('/K'))
    for nm,P in(('U',U),('K',K)):
        print('=====',nm); ab=[]
        for f,g in P.items():
            X=np.array([[v[:,:2].mean(),v[:,2:4].mean()] for v in g]); a,b=X.T
            G=lambda X:(c(X[:,0],X[:,1]),c(X[:,0]-X[:,0].mean(),X[:,1]-X[:,1].mean()),np.corrcoef(rk(X[:,0]),rk(X[:,1]))[0,1],100*(1-rms(X.mean(1))/np.sqrt((np.mean(X[:,0]**2)+np.mean(X[:,1]**2))/2)),100*(1-rms(X.mean(1))/min(rms(X[:,0]),rms(X[:,1]))),100*(1-rms(X.mean(1))/rms(X[:,0])),100*(1-rms(X.mean(1))/rms(X[:,1])))
            bs=[]
            for _ in range(2000):
                Y=X[rng.integers(0,len(X),len(X))]
                if len(np.unique(Y,axis=0))>2: bs.append(G(Y))
            lo,hi=np.nanpercentile(bs,[2.5,97.5],axis=0); p=G(X)
            hold=bool((lo[:3]>=.15).all()); ref=bool(min(hi[0],hi[1])<.25)
            fa=[np.mean([np.abs(q).mean() for q in [v[:,:2].mean(1) for v in g]]),np.mean([np.abs(v[:,2:4].mean(1)).mean() for v in g]),np.mean([np.abs(v[:,:4].mean(1)).mean() for v in g])]
            print('%-9s n%3d av %.3f %.3f | c %.2f [%.2f,%.2f] cp %.2f [%.2f,%.2f] rk %.2f [%.2f,%.2f] | pooled %.1f better %.1f [%.1f,%.1f] overMoGe %.1f overUni %.1f | rms %.3f %.3f %.3f | |e| %.3f %.3f %.3f | hold %s refuted %s'%(f,len(X),a.mean(),b.mean(),p[0],lo[0],hi[0],p[1],lo[1],hi[1],p[2],lo[2],hi[2],p[3],p[4],lo[4],hi[4],p[5],p[6],rms(a),rms(b),rms(X.mean(1)),*fa,hold,ref))
            ab.append([rms(a),rms(b),rms(X.mean(1))]+fa)
        ab=np.array(ab); print('means over ten',ab.mean(0).round(3),'seven',ab[:7].mean(0).round(3))
