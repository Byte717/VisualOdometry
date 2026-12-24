import pickle,re,numpy as np
O=pickle.load(open('/private/tmp/claude-501/s/926784174036/scratchpad/paper_numbers/dimed.pkl','rb'))
S=['NYUv2','KITTI','ETH3D','iBims-1','DDAD','DIODE','HAMMER']
ids={s:sorted(set.intersection(*[set(O[m][s]) for m in O if s in O[m]])) for s in S}
def E(m): return {s:np.array([O[m][s][i] for i in ids[s]]) for s in S}
def pl(s,i,mode):
    p=i.split('/')
    if s in('KITTI','ETH3D'): return p[0]
    if s=='DIODE': return '/'.join(p[1:4])
    if s=='HAMMER': return re.match(r'scene\d+',p[0]).group(0)
    if mode=='c1':
        if s=='NYUv2': return int(i)//8
        if s=='DDAD': return int(p[1])//80
    return i
def codes(mode):
    r={}
    for s in S:
        u={}; r[s]=np.array([u.setdefault(pl(s,i,mode),len(u)) for i in ids[s]])
    return r
def mean(ms): 
    e=[E(m) for m in ms]; return {s:np.mean([x[s] for x in e],0) for s in S}
# matrix of per-place sums and counts, to bootstrap fast
def agg(c,vals):
    """vals: set-> photos x k ; returns set-> (sums places x k, counts)"""
    o={}
    for s in S:
        v=np.asarray(vals[s]); v=v.reshape(len(v),-1); n=c[s].max()+1
        sm=np.zeros((n,v.shape[1])); np.add.at(sm,c[s],v); o[s]=(sm,np.bincount(c[s],minlength=n).astype(float))
    return o
def macro(A,mode,rng=None,n=2000,sets=S):
    """mode photo: photos equal in set; place: places equal. returns point (k,) and draws (n,k)"""
    pt=[];dr=[]
    for s in sets:
        sm,ct=A[s]
        if mode=='place': sm=sm/ct[:,None]; ct=np.ones(len(ct))
        pt.append(sm.sum(0)/ct.sum())
        if rng is not None:
            w=rng.multinomial(len(ct),np.ones(len(ct))/len(ct),size=n).astype(float)
            dr.append((w@sm)/(w@ct)[:,None])
    return np.mean(pt,0),(np.mean(dr,0) if dr else None),pt
def ci(x): return np.percentile(x,[2.5,97.5],axis=0)
g=lambda a,b:100*(1-a/b)
