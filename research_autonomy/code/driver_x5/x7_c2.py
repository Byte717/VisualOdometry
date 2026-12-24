"""Claim 2 rehearsal on exposed photos. Per set: MoGe-2's offset, what +.0407 brings, what published models bring raw, and what is left when every model loses its own set offset (taken from the other half of the places). Places equal in a set."""
import gzip, json, re, sys, hashlib
import numpy as np
B='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/'; D='/private/tmp/claude-501/s/926784174036/scratchpad/dimed/results/main/'
SETS=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']; M=['moge2','metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']; SH=['MoGe-2','MetricA','FoundG','UniD2','UniK3D']
locked=lambda s:int(hashlib.sha256(f'v6split1:eth3d:{s}'.encode()).hexdigest(),16)%100>=80
def site(f,i):
    p=i.split('/'); return p[0] if f in('KITTI','ETH3D') else re.match(r'scene\d+',p[0]).group(0) if f=='HAMMER' else '/'.join(p[1:4]) if f=='DIODE' else None
def load(ms=M):
    """set -> (sites array, E photos x models)"""
    out={}
    for f in SETS:
        C=[]
        for m in ms:
            d={}
            for l in open(D+m+'/'+f+'.jsonl'):
                n=l[:300].split('"',4)[3]
                if f=='ETH3D' and locked(n.split('/')[0]): continue
                s=json.loads(l)['metric_scale']; d[n]=-np.log(s) if s and s>0 else np.nan
            C.append(d)
        k=[n for n in C[0] if all(n in c and np.isfinite(c[n]) for c in C)]
        if f in('NYUv2','DDAD'): o={n:i for i,n in enumerate(sorted(C[0]))}; g=[str(o[n]//(8 if f=='NYUv2' else 20)) for n in k]
        elif f=='iBims-1': g=k
        else: g=[site(f,n) for n in k]
        out[f]=(np.unique(g,return_inverse=True)[1],np.array([[c[n] for c in C] for n in k]))
    if set(ms)<=set(M):
        for f,z in(('ZEDD','zedd'),('RELLIS-3D','rellis'),('FIORD','fiord')):
            R={}
            for l in gzip.open(B+f'experiments/R2/gate1_records/{z}.jsonl.gz','rt'):
                r=json.loads(l)
                if r['arm'] in [m+'/U' for m in ms]: R.setdefault(r['id'],{'s':r['scene']})[r['arm'][:-2]]=r['e_med']
            v=[r for r in R.values() if all(m in r for m in ms)]; out[f]=(np.unique([r['s'] for r in v],return_inverse=True)[1],np.array([[r[m] for m in ms] for r in v]))
    return out
def wts(g): c=np.bincount(g); return 1/c[g]/len(c)
def wmed(E,w):
    o=np.argsort(E,0); c=np.cumsum(w[o],0); i=(c>=c[-1]/2).argmax(0); return np.take_along_axis(E,o,0)[i,range(E.shape[1])]
def free(g,E,rng,rep=10):
    """mean |e| after removing each model's offset, fitted on the other half of the places"""
    n=g.max()+1; w=wts(g); t=0
    for _ in range(rep):
        h=np.zeros(n,bool); h[rng.permutation(n)[:n//2]]=1; a=h[g]
        for x in(a,~a): t=t+(w[~x,None]*np.abs(E[~x]-wmed(E[x],w[x]))).sum(0)
    return t/rep
def main(argc,*argv):
    T=load(); rng=np.random.default_rng(0); print('gain over MoGe-2 in %; offsets are place-weighted medians')
    for f,(g,E) in T.items():
        w=wts(g); raw=(w[:,None]*np.abs(E)).sum(0); fr=free(g,E,rng); k=[1-(w*np.abs(E[:,0]+c)).sum()/raw[0] for c in(.0407,.0469,.0612)]
        rel=lambda v:np.sqrt(np.mean([(np.log(v[i]/v[j]))**2 for i in range(5) for j in range(i)]))
        print('%-10s places %3d MoGe-2 error %.3f offset %+.3f | constant .0407 %+5.1f, .0469 %+5.1f, .0612 %+5.1f | raw gains'%(f,g.max()+1,raw[0],wmed(E,w)[0],*(100*x for x in k)),' '.join('%s %+4.0f'%(s,100*(1-x/raw[0])) for s,x in zip(SH[1:],raw[1:])),'| offset-free',' '.join('%+4.0f'%(100*(1-x/fr[0])) for x in fr[1:]),'| spread between models raw %.2f free %.2f'%(rel(raw),rel(fr)),'offsets',np.round(wmed(E,w),2))
    return 0
if __name__=='__main__':
    a=sys.argv; exit(main(len(a),*a))
