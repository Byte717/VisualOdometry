"""Own recount of the C1 gate. No project scoring code imported."""
import json,re,sys,collections as C
import numpy as np
R='/Users/akellavarun108/Programming/collaborations/VisualOdometry/VisualOdometry/research_autonomy/results/r4_C1/runs/'
S7=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']; X=['ZEDD','RELLIS-3D','FIORD']
L=lambda p:[json.loads(l) for l in open(p)]
def load(f):
    A=[L(R+b+'/'+f) for b in('b0','b1','b2')]
    for a in A[1:]: assert [(r['id'],r['v']) for r in a]==[(r['id'],r['v']) for r in A[0]] and all(x['e_old']==y['e_old'] for x,y in zip(a,A[0]))
    k=[i for i,r in enumerate(A[0]) if r['v']==0]
    return [A[0][i] for i in k],np.array([A[0][i]['e_old'] for i in k]),np.array([[a[i]['e_new'] for a in A] for i in k])
G=load('gate.jsonl'); P={d:{s:load(f'{d}/{s}.jsonl') for s in S7+X} for d in('panel','panel_orig')}
def s_block(f,r):
    i=r['id']
    if f=='NYUv2': return int(i)//8
    if f=='DDAD': return int(i.split('/')[1])//80
    if f=='HAMMER': return re.match(r'scene\d+',i).group(0)
    if f=='DIODE': return '/'.join(i.split('/')[1:4])
    return r['scene']
def s_raw(f,r): return r['scene']
def s_coarse(f,r):
    i=r['id']
    if f=='NYUv2': return int(i)//24
    if f=='DDAD': return int(i.split('/')[1])//160
    if f=='DIODE': return r['scene']
    if f=='KITTI': return r['scene'][:10]
    if f=='ETH3D': return r['scene'].replace('_2','')
    if f=='iBims-1': return i.rsplit('_',1)[0]
    return s_block(f,r)
def s_mid(f,r): return r['scene'] if f=='DIODE' else s_block(f,r)
def s_img(f,r): return r['id']
RULES=dict(block=s_block,raw=s_raw,diode6=s_mid,coarse=s_coarse,image=s_img)
def agg(keys,cols):
    """site means and counts"""
    u,inv=np.unique(np.array([str(k) for k in keys]),return_inverse=True); n=np.bincount(inv)
    return np.stack([np.bincount(inv,c)/n for c in cols],1),n
def lad(e,w):
    o=np.argsort(e); c=np.cumsum(w[o]); return float(e[o][np.searchsorted(c,c[-1]/2)])
def fit(role='stop',carla=True,both=False,wt='site',fams=None):
    rows,eo,_=G if not both else load_both()
    fam=[r['family'] for r in rows]; F=[f for f in sorted(set(fam)) if (carla or f!='CARLA')]
    w=np.zeros(len(rows))
    for f in F:
        ix=[i for i,r in enumerate(rows) if r['family']==f and r['role']==role]; cs=C.Counter(rows[i]['scene'] for i in ix)
        for i in ix: w[i]=1/len(cs)/cs[rows[i]['scene']] if wt=='site' else 1/len(ix)
    return -lad(eo,w)
def load_both():
    a=L(R+'b0/gate.jsonl'); return a,np.array([r['e_old'] for r in a]),None
def table(rule,cons,d='panel',mode='absmean',sets=S7,framewt=False,seeds=(0,1,2)):
    T={}
    for s in sets:
        rows,eo,en=P[d][s]; en=en[:,list(seeds)]
        new=np.abs(en).mean(1) if mode=='absmean' else np.abs(en.mean(1))
        M,n=agg([RULES[rule](s,r) for r in rows],[np.abs(eo),new]+[np.abs(eo+c) for c in cons]); T[s]=(M,n if framewt else np.ones(len(n)))
    return T
def point(T,sets=None):
    return np.mean([np.average(M,0,w) for s,(M,w) in T.items() if sets is None or s in sets],0)
def boot(T,B=10000,seed=1):
    rng=np.random.default_rng(seed); out=0
    for s,(M,w) in T.items():
        k=len(M); W=rng.multinomial(k,np.ones(k)/k,B)*w; out=out+(W@M)/W.sum(1,keepdims=True)/len(T)
    return out
def rep(T,name,B=10000):
    p=point(T); b=boot(T,B); o=[]
    for j,nm in [(0,'moge')]+[(k,f'c{k-2}') for k in range(2,len(p))]:
        r=100*(1-p[1]/p[j]); q=100*(1-b[:,1]/b[:,j]); lo,hi=np.percentile(q,[2.5,97.5]); o.append(f'{nm} {r:.2f} [{lo:.2f},{hi:.2f}]')
    print(f'{name:46s}',' | '.join(o)); return p,b
if __name__=='__main__':
    print('constants: 7fam v0',fit(),' 6fam v0',fit(carla=False),' 7fam both views',fit(both=True),' 6 both',fit(carla=False,both=True),' frame wt',fit(wt='f'), 'gate',fit('gate'))
    print('--- cond 1')
    rows,eo,en=G
    for role in('gate','stop'):
        tot=[]
        for f in sorted({r['family'] for r in rows}):
            ix=np.array([i for i,r in enumerate(rows) if r['family']==f and r['role']==role]); M,n=agg([rows[i]['scene'] for i in ix],[np.abs(eo[ix]),np.abs(en[ix]).mean(1),np.abs(en[ix].mean(1)),*np.abs(en[ix]).T, np.abs(eo[ix]+fit())])
            m=M.mean(0); d=M[:,0]-M[:,1]; k=len(d); rng=np.random.default_rng(0); W=rng.multinomial(k,np.ones(k)/k,10000)@M/k; q=np.percentile(100*(1-W[:,1]/W[:,0]),[2.5,97.5]); fr=[np.abs(eo[ix]).mean(),np.abs(en[ix]).mean()]
            print(role,f'{f:14s} sites {k:3d} old {m[0]:.4f} new {m[1]:.4f} ({100*(1-m[1]/m[0]):.1f}% [{q[0]:.1f},{q[1]:.1f}]) |mean| {m[2]:.4f} seeds {np.round(m[3:6],4)} const {m[6]:.4f} frame-wt {fr[0]:.4f} {fr[1]:.4f}')
            tot.append(m)
        t=np.mean(tot,0); print(role,'macro7',np.round(t,4))
    c=[fit(),.0469]
    print('--- cond 2/3, const',c)
    T=table('block',c); p,b=rep(T,'MAIN block rule'); print('macro',np.round(p,4))
    for s in S7+X:
        t=table('block',c,sets=[s]); q=point(t); bb=boot(t); lo,hi=np.percentile(100*(1-bb[:,1]/bb[:,0]),[2.5,97.5]); l3,h3=np.percentile(100*(1-bb[:,1]/bb[:,2]),[2.5,97.5]); l4,h4=np.percentile(100*(1-bb[:,1]/bb[:,3]),[2.5,97.5])
        print(f'{s:10s} sites {len(t[s][0]):4d} old {q[0]:.4f} new {q[1]:.4f} {100*(1-q[1]/q[0]):6.1f}% [{lo:.1f},{hi:.1f}] | const {q[2]:.4f} {100*(1-q[1]/q[2]):.1f}% [{l3:.1f},{h3:.1f}] | c.0469 {q[3]:.4f} {100*(1-q[1]/q[3]):.1f}% [{l4:.1f},{h4:.1f}]')
    for s in S7: rep(table('block',c,sets=[x for x in S7 if x!=s]),'without '+s)
    print('--- |mean over seeds|'); rep(table('block',c,mode='meanpred'),'MAIN |mean e|')
    for s in S7: rep(table('block',c,mode='meanpred',sets=[x for x in S7 if x!=s]),'|mean e| without '+s)
    print('--- alternatives')
    for r in RULES:
        for fw in(False,True):
            for d in('panel','panel_orig'): rep(table(r,c,d,framewt=fw),f'{r} framewt={fw} {d}')
    for k in range(3): rep(table('block',c,seeds=(k,)),f'seed {k}')
