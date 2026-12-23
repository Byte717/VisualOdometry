import json,gzip,re,sys,hashlib,collections,numpy as np
from pathlib import Path
R=Path(__file__).resolve().parents[2]
S=Path(sys.argv[1])            # results/main of hljiang/DIMED
ENS=['metricanything_pointmap','foundationgeo','unidepth_v2','unik3d']
SETS=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']
def locked(s): return int(hashlib.sha256(f'v6split1:eth3d:{s}'.encode()).hexdigest(),16)%100>=80
def place(s,f):
    p=f.split('/')
    return p[0] if s in('KITTI','ETH3D') else '/'.join(p[1:4]) if s=='DIODE' else re.match(r'scene\d+',p[0])[0] if s=='HAMMER' else int(re.findall(r'\d+',f)[-1])//8 if s=='NYUv2' else int(p[1])//80 if s=='DDAD' else f
D={}   # set -> list (place, id, eU[4], eK[4])
for s in SETS:
    A=[]
    for m in ENS:
        for suf in('','_withK'):
            d={}
            for l in open(S/(m+suf)/f'{s}.jsonl'):
                r=json.loads(l)
                if s=='ETH3D' and locked(r['filename'].split('/')[0]): continue
                if r['metric_scale'] and r['metric_scale']>0: d[r['filename']]=-np.log(r['metric_scale'])
            A.append(d)
    k=sorted(set.intersection(*map(set,A)))
    D[s]=[(place(s,q),q,np.array([A[2*i][q] for i in range(4)]),np.array([A[2*i+1][q] for i in range(4)])) for q in k]
for n,s in(('zedd','ZEDD'),('rellis','RELLIS-3D'),('fiord','FIORD')):
    d=collections.defaultdict(dict)
    for l in gzip.open(R/f'experiments/R2/gate1_records/{n}.jsonl.gz','rt'):
        x=json.loads(l); d[(x['scene'],x['id'])][x['arm']]=x['e_med']
    D[s]=[(c,i,np.array([a[m+'/U'] for m in ENS]),np.array([a[m+'/K'] for m in ENS])) for (c,i),a in d.items() if all(m+t in a for m in ENS for t in('/U','/K'))]
def per(v,pl):   # place means
    u=sorted(set(pl),key=str); return np.array([v[[j for j,q in enumerate(pl) if q==c]].mean() for c in u])
T={}
for s,X in D.items():
    pl=[str(x[0]) for x in X]; if_=np.array(pl); u=np.array([x[2].mean() for x in X]); k=np.array([x[3].mean() for x in X]); L=k-u
    U=sorted(set(pl)); M={c:L[if_==c].mean() for c in U}; tot=sum(M.values()); lo=np.array([(tot-M[c])/(len(U)-1) for c in pl])
    p=k-lo; l4=np.array([x[3]-x[2] for x in X]); l4=l4-l4.mean(0)
    C=np.corrcoef(l4.T)[~np.eye(4,dtype=bool)].mean()
    pm=np.array([L[if_==c].mean() for c in U]); within=np.mean([L[if_==c].var() for c in U]); 
    T[s]=dict(n=len(X),places=len(U),A=np.array([[abs(u[if_==c]).mean(),abs(p[if_==c]).mean(),abs(k[if_==c]).mean()] for c in U]),C=C,sdL=L.std(),between=pm.std(),within=within**.5,mL=L.mean())
if __name__=='__main__':
    rng=np.random.default_rng(0)
    print('%-10s %5s %4s %6s %6s %6s | pooled gain [95%% places]     true-lens gain | corr of lens scatter between members, sd, place sd, in-place sd, mean L'%('set','n','plc','U','pool','K'))
    for s,t in T.items():
        a=t['A']; m=a.mean(0); b=np.array([a[rng.integers(len(a),size=len(a))].mean(0) for _ in range(2000)]); g=100*(1-b[:,1]/b[:,0]); h=100*(1-b[:,2]/b[:,0])
        print('%-10s %5d %4d %6.3f %6.3f %6.3f | %5.1f [%.1f, %.1f]   %6.1f [%.1f, %.1f] | %.2f %.3f %.3f %.3f %+.3f'%(s,t['n'],t['places'],*m,100*(1-m[1]/m[0]),*np.percentile(g,[2.5,97.5]),100*(1-m[2]/m[0]),*np.percentile(h,[2.5,97.5]),t['C'],t['sdL'],t['between'],t['within'],t['mL']))
    def mac(names,j): return np.mean([T[s]['A'].mean(0) for s in names],0)
    def gain(names,B=2000):
        m=mac(names,0); q=[]; 
        for _ in range(B):
            z=np.mean([T[s]['A'][rng.integers(len(T[s]['A']),size=len(T[s]['A']))].mean(0) for s in names],0); q.append([100*(1-z[1]/z[0]),100*(1-z[2]/z[0]),100*(1-z[1]/z[2])])
        q=np.array(q); return [round(100*(1-m[1]/m[0]),1),np.percentile(q[:,0],[2.5,97.5]).round(1).tolist(),'true lens',round(100*(1-m[2]/m[0]),1),np.percentile(q[:,1],[2.5,97.5]).round(1).tolist(),'pooled over true lens',round(100*(1-m[1]/m[2]),1),np.percentile(q[:,2],[2.5,97.5]).round(1).tolist()]
    al=list(T)
    print('ten',gain(al)); print('seven',gain(SETS)); print('three',gain(al[7:]))
    print('no RELLIS, no HAMMER',gain([s for s in al if s not in('RELLIS-3D','HAMMER')]))
    print('no driving (KITTI, DDAD)',gain([s for s in al if s not in('KITTI','DDAD')]))
    print('no driving, no FIORD (4 places)',gain([s for s in al if s not in('KITTI','DDAD','FIORD')]))
